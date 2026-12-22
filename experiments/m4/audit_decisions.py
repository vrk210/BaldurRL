"""Diagnose M4 policy differences on recorded states with paired replay."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from agents.heuristic_agent import make_heuristic_agent
from combat.simulation import simulation_from_observation
from evaluation.evaluate import evaluate


STAGE = "m4"
TRACE_DIRS = {
    "base": "base",
    "seed_7": "seed_7/eval",
    "seed_107": "seed_107/eval",
    "heuristic": "heuristic",
}
ACTION_NAMES = (
    "ATTACK_ENEMY_0", "ATTACK_ENEMY_1", "ATTACK_ENEMY_2", "CLEAVE",
    "SECOND_WIND", "ACTION_SURGE", "END_TURN",
)
WIND = ACTION_NAMES.index("SECOND_WIND")
SURGE = ACTION_NAMES.index("ACTION_SURGE")
END = ACTION_NAMES.index("END_TURN")
HEURISTIC = make_heuristic_agent(STAGE)


def read_trace(directory: Path) -> dict:
    card = json.loads((directory / "run_card.json").read_text())
    assert card["stage"] == STAGE and tuple(card["action_names"]) == ACTION_NAMES
    rows = {}
    with (directory / "episodes.jsonl").open() as trace:
        for line in trace:
            episode = json.loads(line)
            seed = episode["result"]["seed"]
            assert seed not in rows
            assert not episode["result"]["truncated"]
            for step in episode["steps"]:
                action = step["action_index"]
                assert 0 <= action < len(ACTION_NAMES)
                assert np.isfinite(step["observation"]).all()
                assert step["action_mask"][action] and step["action"] == ACTION_NAMES[action]
            rows[seed] = episode
    assert list(rows) == card["episode_seeds"]
    assert sum(ep["result"]["won"] for ep in rows.values()) == card["summary"]["wins"]
    return rows


def first_difference(steps: list[dict], reference_steps: list[dict]) -> int | None:
    for index, (step, reference) in enumerate(zip(steps, reference_steps)):
        assert step["observation"] == reference["observation"]
        assert step["action_mask"] == reference["action_mask"]
        if step["action_index"] != reference["action_index"]:
            return index
        assert step["next_observation"] == reference["next_observation"]
    assert len(steps) == len(reference_steps)
    return None


def summarize(episodes: dict, reference: dict) -> dict:
    counts: Counter = Counter()
    first_choices: Counter = Counter()
    cases: dict[str, list[dict]] = {"first_difference": [], "first_surge_skip": [], "first_wind_delay": []}
    for seed, ep in episodes.items():
        steps = ep["steps"]
        ref = reference[seed]
        won = ep["result"]["won"]
        heuristic_won = ref["result"]["won"]
        counts["both_won"] += int(won and heuristic_won)
        counts["policy_only_won"] += int(won and not heuristic_won)
        counts["heuristic_only_won"] += int(not won and heuristic_won)
        counts["both_lost"] += int(not won and not heuristic_won)
        divergence = first_difference(steps, ref["steps"])
        seen: set[str] = set()
        for index, step in enumerate(steps):
            observation = np.asarray(step["observation"], dtype=np.float32)
            mask = np.asarray(step["action_mask"], dtype=np.bool_)
            current = step["action_index"]
            alternative = HEURISTIC.choose_action(observation, mask)
            actor = int(observation[0])
            hp = int(observation[1 + 6 * actor])
            legal_targets = np.flatnonzero(mask[:3])
            counts["surge_opportunities"] += int(mask[SURGE])
            counts["wind_opportunities"] += int(mask[WIND])
            counts["surge_uses"] += int(current == SURGE)
            counts["wind_uses"] += int(current == WIND)
            counts["wind_used_above_10_hp"] += int(current == WIND and hp > 10)
            counts["passes_with_attack"] += int(current == END and legal_targets.size > 0)
            categories = []
            if current < 3 and legal_targets.size > 1:
                target_hp = int(observation[13 + 6 * current])
                lowest_hp = min(int(observation[13 + 6 * t]) for t in legal_targets)
                counts["multi_target_attacks"] += 1
                counts["attacks_on_lowest_hp"] += int(target_hp == lowest_hp)
                counts["attacks_on_first_legal_slot"] += int(current == int(legal_targets[0]))
                counts["excess_target_hp_total"] += target_hp - lowest_hp
            if index == divergence:
                first_choices[f"{ACTION_NAMES[current]} vs {ACTION_NAMES[alternative]}"] += 1
                categories.append("first_difference")
            if current == END and alternative == SURGE:
                counts["passed_on_heuristic_surge"] += 1
                categories.append("first_surge_skip")
            if current != WIND and alternative == WIND:
                counts["delayed_heuristic_wind"] += 1
                categories.append("first_wind_delay")
            for kind in categories:
                if kind not in seen:
                    seen.add(kind)
                    cases[kind].append({
                        "seed": seed, "step_index": index, "observed_win": won,
                        "heuristic_observed_win": heuristic_won, "observation": step["observation"],
                        "mask": step["action_mask"], "policy_action": current,
                        "heuristic_action": alternative,
                    })
        terminal_state = steps[-1]["next_observation"]
        for offset in (1, 7):
            if terminal_state[offset] == 0:
                counts["dead_allies"] += 1
                counts["died_with_wind_unused"] += int(terminal_state[offset + 3] > 0)
                counts["died_with_surge_unused"] += int(terminal_state[offset + 4] > 0)
    return {"counts": dict(counts), "first_choices": dict(first_choices), "cases": cases}


def rollout(observation: np.ndarray, first_action: int, seed: int) -> bool:
    env = simulation_from_observation(STAGE, observation, seed=seed)
    try:
        state, reward, done, truncated, _ = env.step(first_action)
        while not (done or truncated):
            action = HEURISTIC.choose_action(state, env.action_masks())
            state, reward, done, truncated, _ = env.step(action)
        return done and reward == 1.0
    finally:
        env.close()


def compare_case(case: dict, seeds: list[int]) -> dict:
    observation = np.array(case["observation"], dtype=np.float32)
    env = simulation_from_observation(STAGE, observation, seed=0)
    try:
        assert env.action_masks().tolist() == case["mask"]
    finally:
        env.close()
    both = Counter(
        (rollout(observation, case["policy_action"], seed),
         rollout(observation, case["heuristic_action"], seed))
        for seed in seeds
    )
    return {
        **case, "rollouts_per_action": len(seeds),
        "policy_wins": both[True, True] + both[True, False],
        "heuristic_wins": both[True, True] + both[False, True],
        "only_policy_wins": both[True, False], "only_heuristic_wins": both[False, True],
    }


class AblatedHeuristic:
    def __init__(self, omit: tuple[int, ...] = (), first_target: bool = False) -> None:
        self.omit = list(omit)
        self.first_target = first_target

    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        menu = action_mask.copy()
        menu[self.omit] = False
        choice = HEURISTIC.choose_action(observation, menu)
        if self.first_target and choice < 3:
            return int(np.flatnonzero(menu[:3])[0])
        return choice


def evaluate_ablations(seeds: list[int]) -> dict:
    configs = {
        "heuristic": AblatedHeuristic(),
        "without_surge": AblatedHeuristic((SURGE,)),
        "without_wind": AblatedHeuristic((WIND,)),
        "without_surge_or_wind": AblatedHeuristic((SURGE, WIND)),
        "first_legal_attack_target": AblatedHeuristic(first_target=True),
    }
    result = {}
    for name, agent in configs.items():
        summary = evaluate(agent, seeds, stage=STAGE)
        result[name] = {
            "summary": summary.as_dict(),
            "win_seeds": [entry.seed for entry in summary.results if entry.won],
        }
        print(f"{name}: {summary.wins}/{summary.episodes}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--replays", type=int, default=512)
    parser.add_argument("--ablation-count", type=int, default=2000)
    args = parser.parse_args()
    arms = {name: read_trace(args.experiment / path) for name, path in TRACE_DIRS.items()}
    summaries = {name: summarize(episodes, arms["heuristic"]) for name, episodes in arms.items()}
    replay_groups = {}
    rng = np.random.default_rng(49182)
    for name, group, selection in (
        ("base", "first_surge_skip", lambda case: True),
        ("seed_107", "first_surge_skip", lambda case: True),
        ("seed_7", "first_difference", lambda case: case["policy_action"] < 3 and case["heuristic_action"] < 3),
        ("seed_7", "first_wind_delay", lambda case: True),
    ):
        cases = [case for case in summaries[name]["cases"][group] if selection(case)]
        results = []
        for case in cases:
            seeds = rng.integers(0, 2**63 - 1, size=args.replays).tolist()
            results.append(compare_case(case, seeds))
        replay_groups[f"{name}_{group}"] = results
        print(f"Replayed {len(results)} {name} {group} states", flush=True)
    seeds = list(range(31000, 31000 + args.ablation_count))
    ablations = evaluate_ablations(seeds)
    result = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "trace_sha256": {name: hashlib.sha256((args.experiment / path / "episodes.jsonl").read_bytes()).hexdigest()
                         for name, path in TRACE_DIRS.items()},
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "replay_seed": 49182, "replays_per_action": args.replays,
        "summaries": {name: {key: value for key, value in result.items() if key != "cases"}
                      for name, result in summaries.items()},
        "replay_groups": replay_groups, "ablation_seeds": seeds, "ablations": ablations,
    }
    output = args.experiment / "decision_audit" / "results.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
