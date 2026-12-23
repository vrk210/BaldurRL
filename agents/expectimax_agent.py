"""Depth-limited expectimax over exact chance outcomes, with pluggable leaf values.

The agent reconstructs the encounter from the observation, asks the stage's
exact `TransitionModel` for legal decisions and merged successor distributions,
and maximizes win probability: max over the active ally's decisions,
expectation over chance outcomes. Depth counts controlled-turn boundaries: each
`END_TURN` (which includes any following automatic enemy phase) consumes one
unit. Boundaries are tested per successor via model.turn_passed: a lethal M6
Advance also consumes depth when it hands play to the next ally. Depth 1 therefore searches the rest of the current ally's turn plus the
transition into the next controlled turn; ongoing states reached with no depth
left are scored by the leaf value. Terminal states score exactly (victory 1,
defeat or truncation 0). `depth=None` searches to termination (exact, feasible
only for small states).

Leaf values are evaluated in one batch per search, after expansion, and a
transposition table is shared by all decisions of the same controlled turn.
With `node_budget`, a search that would expand more decision nodes than the
budget is abandoned and the next shallower depth is used instead (depth 1 is
never budgeted), so deeper search is spent only where it is affordable.

The agent contains no combat rules; all dynamics come from `combat.transitions`.

Search keys transpositions by (state, remaining depth), backs values up after
batched leaf scoring and breaks ties within 1e-12 by lowest action index. Cache
state is cleared at turn/encounter boundaries. Forced (single-action) decisions
are not searched; last_diagnostics is the current decision, not a guarantee of
good play.

The supported exact model is RosterTransitionModel for M0–M4 and the table
model for M5/M6. The replay oracle and tests/m2_oracle.py independently verify
transition/search behavior. Neither oracle proves the shared simulator rules
match BG3. Revisit deeper search only when frontier values and decision latency
justify it. The planner's measured results are cached in docs/RESULTS.md.

"""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from combat.stages import make_env
from combat.transitions import State, Status, TransitionModel, transition_model


LeafValue = Callable[[np.ndarray], np.ndarray]
"""Maps a batch of observations (n, fields) to win probabilities (n,)."""


@dataclass(frozen=True)
class ExpectimaxDiagnostics:
    q_values: tuple[tuple[int, float], ...]
    value: float
    expanded_nodes: int
    leaf_evaluations: int
    planning_seconds: float
    depth_used: int | None = None


class _BudgetExceeded(Exception):
    pass


@dataclass
class _SearchStats:
    expanded: int = 0
    leaves: int = 0
    depth_used: int | None = None


_TIE_TOLERANCE = 1e-12
_MAX_CACHE_ENTRIES = 3_000_000


class ExpectimaxAgent:
    """Maximize exact expected win probability to a fixed turn depth."""

    def __init__(
        self,
        stage: str,
        *,
        depth: int | None = 1,
        leaf_value: LeafValue | None = None,
        node_budget: int | None = None,
    ) -> None:
        if depth is not None and (isinstance(depth, bool) or not isinstance(depth, int) or depth < 1):
            raise ValueError("depth must be a positive integer or None")
        if depth is not None and leaf_value is None:
            raise ValueError("A depth-limited search requires a leaf value")
        env = make_env(stage)
        self.action_count = env.action_space.n
        self.observation_shape = env.observation_space.shape
        env.close()
        self.stage = stage
        self.depth = depth
        self.leaf_value = leaf_value
        if node_budget is not None and (depth is None or node_budget < 1):
            raise ValueError("node_budget requires a finite depth and a positive budget")
        self.node_budget = node_budget
        self._model: TransitionModel | None = None
        self._values: dict[tuple[State, int | None], float] = {}
        self._turn_ended = False
        self.last_diagnostics = ExpectimaxDiagnostics((), float("nan"), 0, 0, 0.0)

    # ---------------------------------------------------------------- policy API
    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        started = perf_counter()
        observation = np.asarray(observation)
        mask = np.asarray(action_mask, dtype=np.bool_)
        if observation.shape != self.observation_shape or mask.shape != (self.action_count,):
            raise ValueError(f"Observation/mask shape does not match {self.stage}")
        legal = np.flatnonzero(mask)
        if not legal.size:
            raise ValueError("No legal actions available")
        model = self.model_for(observation)
        root = model.state_from_observation(observation)
        if tuple(int(a) for a in legal) != model.legal_actions(root):
            raise ValueError("Action mask disagrees with the exact transition model")
        # Entries never outlive a controlled turn: the next turn's root depth differs.
        if self._turn_ended or len(self._values) > _MAX_CACHE_ENTRIES:
            self._values = {}
        if legal.size == 1:
            choice = int(legal[0])
            self.last_diagnostics = ExpectimaxDiagnostics((), float("nan"), 0, 0, perf_counter() - started)
        else:
            q_values, stats = self.action_values(root)
            best = max(q for _, q in q_values)
            choice = next(action for action, q in q_values if q >= best - _TIE_TOLERANCE)
            self.last_diagnostics = ExpectimaxDiagnostics(
                q_values, best, stats.expanded, stats.leaves, perf_counter() - started, stats.depth_used
            )
        self._turn_ended = model.ends_turn(choice)
        return choice

    def model_for(self, observation: np.ndarray) -> TransitionModel:
        """Reuse the bound model (and its caches) while the encounter is unchanged."""
        if self._model is None or not self._model.same_encounter(observation):
            self._model = transition_model(self.stage, observation)
            self._values = {}
        return self._model

    def reset_cache(self) -> None:
        """Clear the per-turn value cache and turn state so the next search runs cold."""
        self._values = {}
        self._turn_ended = False

    # ---------------------------------------------------------------- search
    def action_values(self, root: State) -> tuple[tuple[tuple[int, float], ...], _SearchStats]:
        """Exact-chance Q-values of every legal root decision at the configured depth."""
        model = self._model
        if model is None:
            raise RuntimeError("Call model_for(observation) first")
        stats = _SearchStats()
        depth = self.depth
        while True:
            budget = self.node_budget if depth is not None and depth > 1 else None
            try:
                root_actions = self._search(model, root, depth, stats, budget)
                break
            except _BudgetExceeded:
                depth -= 1
        stats.depth_used = depth
        values = self._values
        q_values = tuple(
            (action, sum(p * values[(child, child_depth)] for p, child, child_depth in outcomes))
            for action, outcomes in root_actions
        )
        return q_values, stats

    def _search(
        self, model: TransitionModel, root: State, depth: int | None, stats: _SearchStats, budget: int | None = None
    ) -> list:
        values = self._values
        expanded: dict[tuple[State, int | None], list] = {}
        post_order: list[tuple[tuple[State, int | None], list]] = []
        leaves: dict[State, None] = {}

        def expand(state: State, remaining: int | None) -> None:
            key = (state, remaining)
            if key in values or key in expanded:
                return
            status = model.status(state)
            if status is not Status.ONGOING:
                values[key] = 1.0 if status is Status.WIN else 0.0
                return
            if remaining == 0:
                leaves[state] = None
                return
            actions: list = []
            expanded[key] = actions
            if budget is not None and len(expanded) > budget:
                raise _BudgetExceeded
            for action in model.legal_actions(state):
                actions.append(child(state, remaining, action))
            post_order.append((key, actions))

        def child(state: State, remaining: int | None, action: int) -> tuple:
            # Depth counts turns: a successor consumes one when the acting ally's turn is over,
            # whether by END_TURN or by its own death passing play on (M6 opportunity attacks).
            children = []
            for p, successor in model.outcomes(state, action):
                passed = remaining is not None and model.turn_passed(state, action, successor)
                child_depth = remaining - 1 if passed else remaining
                expand(successor, child_depth)
                children.append((p, successor, child_depth))
            return action, tuple(children)

        root_key = (root, depth)
        if root_key in values and root_key not in expanded:
            # Root value cached from an earlier decision; recompute its action list.
            root_actions = [child(root, depth, action) for action in model.legal_actions(root)]
        else:
            expand(root, depth)
            root_actions = expanded[root_key]

        if leaves:
            states = list(leaves)
            leaf_values = np.asarray(self.leaf_value(model.observations(states)), dtype=np.float64).reshape(-1)
            if leaf_values.shape != (len(states),):
                raise ValueError("Leaf value must return one value per observation")
            for state, value in zip(states, leaf_values):
                values[(state, 0)] = float(value)
        for key, actions in post_order:
            values[key] = max(
                sum(p * values[(child, child_depth)] for p, child, child_depth in outcomes)
                for _, outcomes in actions
            )
        stats.expanded += len(post_order)
        stats.leaves += len(leaves)
        return root_actions
