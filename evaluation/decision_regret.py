"""Decision-by-decision grading of a policy on its own played trajectories.

    python -m evaluation.decision_regret --stage m2 --policy heuristic \\
        --seed-start 9000 --episodes 400 --workers 4 --out runs/regret/m2_heuristic.json

M2 grades with exact infinite-horizon value iteration built from
``combat.distributions`` (ignoring the round limit, matching H6/H10 and
``tests/m2_oracle.py``) and reports exact regret. M4 grades against cold-cache
depth-2 expectimax (10,000-node budget) with the committed V1 leaf and reports a
planner-estimated action-value gap, not regret. Each M4 decision resets the
reference planner's value cache and turn state so reference values depend only
on the state.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from agents.expectimax_agent import ExpectimaxAgent
from combat.distributions import attack_damage_distribution, second_wind_healing_distribution
from combat.simulation import simulation_from_observation
from combat.stages import make_env
from evaluation.planning_eval import make_policy
from evaluation.seeds import require_not_frozen

MISTAKE_THRESHOLD = 1e-6
M4_REFERENCE_DEPTH = 2
M4_REFERENCE_NODE_BUDGET = 10_000
M4_REFERENCE_LEAF_RELPATH = "evaluation/leaves/v1_outcome.npz"
_M4_REFERENCE_LEAF_PATH = Path(__file__).resolve().parent / "leaves" / "v1_outcome.npz"
_M2_VALUE_TOL = 1e-12
_M2_MAX_ITER = 5000
_M2_CLEAVE_DIVISOR = 2


@dataclass(frozen=True)
class ReferenceSpec:
    stage: str
    metric_kind: str
    depth: int | None
    node_budget: int | None
    leaf_path: str | None
    leaf_sha256: str | None
    always_search: bool = True
    cold_cache: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "metric_kind": self.metric_kind,
            "depth": self.depth,
            "node_budget": self.node_budget,
            "leaf_path": self.leaf_path,
            "leaf_sha256": self.leaf_sha256,
            "always_search": self.always_search,
            "cold_cache": self.cold_cache,
        }


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_commit() -> str:
    root = Path(__file__).resolve().parents[1]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _apply_damage(values: np.ndarray, axis: int, dist: dict[int, float], size: int) -> np.ndarray:
    out = np.zeros_like(values)
    indices = np.arange(size)
    for damage, probability in dist.items():
        out += probability * np.take(values, np.maximum(indices - damage, 0), axis=axis)
    return out


def _apply_healing(values: np.ndarray, dist: dict[int, float], max_hp: int) -> np.ndarray:
    out = np.zeros_like(values)
    indices = np.arange(max_hp + 1)
    for healing, probability in dist.items():
        out += probability * np.take(values, np.minimum(indices + healing, max_hp), axis=0)
    return out


class M2ExactGrader:
    """Exact infinite-horizon M2 value iteration using ``combat.distributions``.

    Shares no code with ``tests/m2_oracle.py``. Solves one encounter table
    ``Q[action, f, e0, e1, sw, su, cl, a, b]`` and caches it until the
    encounter stats change, making every decision lookup O(1).
    """

    def __init__(self, *, tol: float = _M2_VALUE_TOL, max_iter: int = _M2_MAX_ITER) -> None:
        self.tol = tol
        self.max_iter = max_iter
        self._encounter_key: tuple[Any, ...] | None = None
        self._q_table: np.ndarray | None = None

    def _solve(self, observation: np.ndarray) -> np.ndarray:
        env = simulation_from_observation("m2", observation, seed=0)
        try:
            fighter = env.fighter
            enemies = tuple(env.enemies)
        finally:
            env.close()
        fmax = fighter.max_hp
        h0, h1 = enemies[0].max_hp, enemies[1].max_hp
        shape = (fmax + 1, h0 + 1, h1 + 1, 2, 2, 2, 3, 2)
        fighter_attack = [
            dict(attack_damage_distribution(fighter.attack_bonus, enemy.armor_class, fighter.damage))
            for enemy in enemies
        ]
        fighter_cleave = [
            dict(attack_damage_distribution(
                fighter.attack_bonus, enemy.armor_class, fighter.damage, damage_divisor=_M2_CLEAVE_DIVISOR
            ))
            for enemy in enemies
        ]
        enemy_attack = [
            dict(attack_damage_distribution(enemy.attack_bonus, fighter.armor_class, enemy.damage))
            for enemy in enemies
        ]
        healing = dict(second_wind_healing_distribution())

        f_idx = np.arange(fmax + 1).reshape(-1, 1, 1, 1, 1, 1, 1, 1)
        alive0 = np.arange(h0 + 1).reshape(1, -1, 1, 1, 1, 1, 1, 1) > 0
        alive1 = np.arange(h1 + 1).reshape(1, 1, -1, 1, 1, 1, 1, 1) > 0
        win = np.broadcast_to((f_idx > 0) & ~alive0 & ~alive1, shape)
        terminal = win | np.broadcast_to(f_idx == 0, shape)

        values = np.where(win, 1.0, 0.0)
        q_table = np.full((6,) + shape, -1.0)
        for _ in range(self.max_iter):
            q_table.fill(-1.0)
            for slot, axis in ((0, 1), (1, 2)):
                nxt = _apply_damage(values[..., 0:2, :], axis, fighter_attack[slot], shape[axis])
                q_table[slot][..., 1:3, :] = nxt
                alive = alive0 if slot == 0 else alive1
                q_table[slot] = np.where(np.broadcast_to(alive, shape), q_table[slot], -1.0)
            cleaved = _apply_damage(values[:, :, :, :, :, 0, 0:2, :], 1, fighter_cleave[0], h0 + 1)
            q_table[2][:, :, :, :, :, 1, 1:3, :] = _apply_damage(cleaved, 2, fighter_cleave[1], h1 + 1)
            q_table[3][:, :, :, 1, :, :, :, 1] = _apply_healing(values[:, :, :, 0, :, :, :, 0], healing, fmax)
            q_table[3][fmax] = -1.0
            q_table[4][:, :, :, :, 1, :, 0:2, :] = values[:, :, :, :, 0, :, 1:3, :]
            turn_start = values[..., 1, 1]
            after_e1 = np.where(alive1[..., 0, 0], _apply_damage(turn_start, 0, enemy_attack[1], fmax + 1), turn_start)
            after_e0 = np.where(alive0[..., 0, 0], _apply_damage(after_e1, 0, enemy_attack[0], fmax + 1), after_e1)
            q_table[5] = after_e0[..., None, None]

            next_values = np.where(terminal, values, q_table.max(axis=0))
            delta = float(np.abs(next_values - values).max())
            values = next_values
            if delta < self.tol:
                return q_table
        raise RuntimeError(f"M2 value iteration did not converge within {self.max_iter} iterations (delta={delta})")

    def action_values(self, observation: np.ndarray, action_mask: np.ndarray) -> tuple[tuple[int, float], ...]:
        obs = np.asarray(observation, dtype=int)
        key = tuple(obs[7:12].tolist() + obs[13:18].tolist())
        if self._encounter_key != key or self._q_table is None:
            self._q_table = self._solve(observation)
            self._encounter_key = key
        index = (obs[0], obs[6], obs[12], obs[3], obs[4], obs[5], obs[1], obs[2])
        q_slice = self._q_table[(slice(None),) + index]
        legal = np.flatnonzero(action_mask)
        return tuple((int(action), float(q_slice[action])) for action in legal)


def reference_spec(stage: str) -> ReferenceSpec:
    """Return the fixed reference-planner configuration for a supported stage."""
    if stage == "m2":
        return ReferenceSpec(
            stage="m2",
            metric_kind="regret",
            depth=None,
            node_budget=None,
            leaf_path=None,
            leaf_sha256=None,
            cold_cache=False,
        )
    if stage == "m4":
        return ReferenceSpec(
            stage="m4",
            metric_kind="planner_estimated_gap",
            depth=M4_REFERENCE_DEPTH,
            node_budget=M4_REFERENCE_NODE_BUDGET,
            leaf_path=M4_REFERENCE_LEAF_RELPATH,
            leaf_sha256=_sha256(_M4_REFERENCE_LEAF_PATH),
        )
    raise ValueError(f"Unsupported grading stage {stage!r}; expected 'm2' or 'm4'")


def make_reference(stage: str) -> M2ExactGrader | ExpectimaxAgent:
    """Build the stage's reference grader."""
    if stage == "m2":
        return M2ExactGrader()
    if stage == "m4":
        from agents.value_functions import MLPValue

        return ExpectimaxAgent(
            "m4",
            depth=M4_REFERENCE_DEPTH,
            leaf_value=MLPValue.load(str(_M4_REFERENCE_LEAF_PATH)),
            node_budget=M4_REFERENCE_NODE_BUDGET,
            always_search=True,
        )
    raise ValueError(f"Unsupported grading stage {stage!r}; expected 'm2' or 'm4'")


def grade_decision(
    reference: M2ExactGrader | ExpectimaxAgent,
    observation: np.ndarray,
    action_mask: np.ndarray,
    chosen_action: int,
) -> tuple[float, int | None, int]:
    """Score one legal decision against the stage reference.

    Returns ``(gap, depth_used, best_action)`` where ``gap = max_a Q(s, a) - Q(s, chosen)``.
    Ties go to the lowest action index.
    """
    mask = np.asarray(action_mask, dtype=np.bool_)
    legal = np.flatnonzero(mask)
    if legal.size == 0 or not bool(mask[chosen_action]):
        raise ValueError(f"Chosen action {chosen_action} is not legal for mask {mask.tolist()}")
    if isinstance(reference, M2ExactGrader):
        q_values = reference.action_values(observation, mask)
        depth_used: int | None = None
    else:
        reference.reset_cache()
        reference.choose_action(observation, mask)
        diagnostics = reference.last_diagnostics
        q_values = diagnostics.q_values
        depth_used = diagnostics.depth_used
    if len(q_values) != int(legal.size):
        raise ValueError(f"Reference returned {len(q_values)} values for {int(legal.size)} legal actions")
    q_map: dict[int, float] = {}
    for action, value in q_values:
        if not isfinite(value):
            raise ValueError(f"Non-finite reference value {value!r} for action {action}")
        q_map[int(action)] = float(value)
    if set(q_map) != set(legal.tolist()):
        raise ValueError("Reference action set disagrees with legal action mask")
    best_action, best_value = max(q_values, key=lambda pair: pair[1])
    gap = float(best_value - q_map[chosen_action])
    if gap < -1e-12:
        raise ValueError(f"Negative action gap {gap!r} for action {chosen_action}")
    gap = max(0.0, gap)
    return gap, depth_used, int(best_action)


def run_chunk(stage: str, spec: dict[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    policy = make_policy(stage, **spec)
    reference = make_reference(stage)
    env = make_env(stage)
    action_names = tuple(env.action_names)
    rows: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            done = False
            terminated = False
            reward = 0.0
            decisions = 0
            forced = 0
            multi_choice = 0
            summed_gap = 0.0
            mistakes = 0
            depth_counts: dict[str, int] = {}
            action_counts: dict[str, int] = defaultdict(int)
            forced_action_counts: dict[str, int] = defaultdict(int)
            action_mistakes: dict[str, int] = defaultdict(int)
            action_gap: dict[str, float] = defaultdict(float)
            mistake_pairs: dict[str, dict[str, Any]] = {}
            forced_max_gap = 0.0
            while not done:
                mask = env.action_masks()
                action = policy.choose_action(obs, mask)
                gap, depth_used, best_action = grade_decision(reference, obs, mask, action)
                chosen_name = action_names[action]
                decisions += 1
                action_counts[chosen_name] += 1
                action_gap[chosen_name] += gap
                summed_gap += gap
                if int(mask.sum()) == 1:
                    forced += 1
                    forced_action_counts[chosen_name] += 1
                    forced_max_gap = max(forced_max_gap, gap)
                else:
                    multi_choice += 1
                    if depth_used is not None:
                        key = str(depth_used)
                        depth_counts[key] = depth_counts.get(key, 0) + 1
                if gap > MISTAKE_THRESHOLD:
                    mistakes += 1
                    action_mistakes[chosen_name] += 1
                    pair_key = f"{chosen_name}->{action_names[best_action]}"
                    entry = mistake_pairs.get(pair_key)
                    if entry is None:
                        mistake_pairs[pair_key] = {"count": 1, "summed_gap": gap}
                    else:
                        entry["count"] += 1
                        entry["summed_gap"] += gap
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            rows.append(
                {
                    "seed": int(seed),
                    "won": bool(terminated and reward > 0),
                    "decisions": decisions,
                    "forced_decisions": forced,
                    "multi_choice_decisions": multi_choice,
                    "summed_gap": float(summed_gap),
                    "mistakes": mistakes,
                    "forced_max_gap": float(forced_max_gap),
                    "depth_counts": dict(sorted(depth_counts.items())),
                    "action_counts": dict(sorted(action_counts.items())),
                    "forced_action_counts": dict(sorted(forced_action_counts.items())),
                    "action_mistakes": dict(sorted(action_mistakes.items())),
                    "action_gap": dict(sorted(action_gap.items())),
                    "mistake_pairs": dict(sorted(mistake_pairs.items())),
                }
            )
    finally:
        env.close()
    return rows


def grade_parallel(stage: str, spec: dict[str, Any], seeds: list[int], workers: int) -> list[dict[str, Any]]:
    parts = [part for part in np.array_split(np.asarray(seeds, dtype=int), max(1, workers)) if len(part)]
    chunks = [[int(seed) for seed in part] for part in parts]
    if workers <= 1:
        return [row for chunk in chunks for row in run_chunk(stage, spec, chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_chunk, [stage] * len(chunks), [spec] * len(chunks), chunks))
    return [row for chunk in results for row in chunk]


def _mean_and_se(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = float(values.mean())
    se = float(values.std(ddof=1) / sqrt(n)) if n > 1 else 0.0
    return mean, se


def summarize(rows: list[dict[str, Any]], *, action_names: tuple[str, ...], metric_kind: str) -> dict[str, Any]:
    wins = np.asarray([row["won"] for row in rows], dtype=np.float64)
    gaps = np.asarray([row["summed_gap"] for row in rows], dtype=np.float64)
    win_rate, win_rate_se = _mean_and_se(wins)
    gap_ep, gap_ep_se = _mean_and_se(gaps)
    decisions = sum(row["decisions"] for row in rows)
    forced = sum(row["forced_decisions"] for row in rows)
    multi = sum(row["multi_choice_decisions"] for row in rows)
    mistakes = sum(row["mistakes"] for row in rows)
    total_gap = float(gaps.sum())
    depth_counts: dict[str, int] = defaultdict(int)
    per_action: dict[str, dict[str, Any]] = {
        name: {"count": 0, "forced_count": 0, "multi_choice_count": 0, "mistakes": 0, "summed_gap": 0.0}
        for name in action_names
    }
    mistakes_by_pair: dict[str, dict[str, Any]] = {}
    forced_max_gap = 0.0
    for row in rows:
        forced_max_gap = max(forced_max_gap, row["forced_max_gap"])
        for key, count in row["depth_counts"].items():
            depth_counts[key] += count
        for name, count in row["action_counts"].items():
            per_action[name]["count"] += count
        for name, count in row["forced_action_counts"].items():
            per_action[name]["forced_count"] += count
        for name, count in row["action_mistakes"].items():
            per_action[name]["mistakes"] += count
        for name, value in row["action_gap"].items():
            per_action[name]["summed_gap"] += value
        for pair_key, entry in row["mistake_pairs"].items():
            target = mistakes_by_pair.get(pair_key)
            if target is None:
                mistakes_by_pair[pair_key] = {"count": entry["count"], "summed_gap": entry["summed_gap"]}
            else:
                target["count"] += entry["count"]
                target["summed_gap"] += entry["summed_gap"]
    for stats in per_action.values():
        stats["multi_choice_count"] = stats["count"] - stats["forced_count"]
        stats["mean_gap"] = stats["summed_gap"] / stats["count"] if stats["count"] else 0.0
    ordered_pairs = dict(
        sorted(mistakes_by_pair.items(), key=lambda item: (-item[1]["summed_gap"], item[0]))
    )
    return {
        "episodes": len(rows),
        "wins": int(wins.sum()),
        "win_rate": win_rate,
        "win_rate_se": win_rate_se,
        "metric_kind": metric_kind,
        "decisions": decisions,
        "forced_decisions": forced,
        "multi_choice_decisions": multi,
        "gap_per_episode": gap_ep,
        "gap_per_episode_se": gap_ep_se,
        "gap_per_decision": total_gap / decisions if decisions else 0.0,
        "gap_per_multi_choice_decision": total_gap / multi if multi else 0.0,
        "mistake_threshold": MISTAKE_THRESHOLD,
        "mistake_decisions": mistakes,
        "mistake_rate_multi_choice": mistakes / multi if multi else 0.0,
        "forced_max_gap": forced_max_gap,
        "depth_counts": dict(sorted(depth_counts.items())),
        "per_action": per_action,
        "mistakes_by_pair": ordered_pairs,
    }


def main() -> None:
    parser = ArgumentParser(description="Grade a policy decision by decision on its own trajectories")
    parser.add_argument("--stage", default="m4", choices=("m2", "m4"))
    parser.add_argument("--policy", required=True,
                        help="random, heuristic, heuristic:<variant>, threat, ppo, or expectimax")
    parser.add_argument("--model")
    parser.add_argument("--leaf")
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--node-budget", type=int, default=None)
    parser.add_argument("--agent-seed", type=int, default=0)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--final-test", action="store_true",
                        help="Allow a frozen final-test seed range (see evaluation.seeds); use it once")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    try:
        require_not_frozen(range(args.seed_start, args.seed_start + args.episodes), final_test=args.final_test)
    except ValueError as exc:
        parser.error(str(exc))

    ref_spec = reference_spec(args.stage)
    policy_spec = {
        "name": args.policy,
        "model": args.model,
        "leaf": args.leaf,
        "depth": args.depth,
        "node_budget": args.node_budget,
        "agent_seed": args.agent_seed,
    }
    env = make_env(args.stage)
    action_names = tuple(env.action_names)
    env.close()

    tick = perf_counter()
    rows = grade_parallel(args.stage, policy_spec, seeds, args.workers)
    summary = summarize(rows, action_names=action_names, metric_kind=ref_spec.metric_kind)
    summary["wall_seconds"] = perf_counter() - tick

    payload = {
        "config": {
            "stage": args.stage,
            "policy": policy_spec,
            "reference": ref_spec.as_dict(),
            "git_commit": _git_commit(),
            "seed_start": args.seed_start,
            "episodes": args.episodes,
            "workers": args.workers,
        },
        "summary": summary,
        "results": rows,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"stage": args.stage, "policy": args.policy, **{
        k: summary[k] for k in (
            "episodes", "wins", "win_rate", "metric_kind", "gap_per_episode",
            "gap_per_episode_se", "mistake_decisions", "forced_decisions",
            "multi_choice_decisions", "depth_counts", "wall_seconds",
        )
    }}))


if __name__ == "__main__":
    main()
