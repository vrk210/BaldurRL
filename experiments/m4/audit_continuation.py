"""Compare the original and continued M4 decision on the same board."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np


def first_differences(root: Path) -> list[dict]:
    def read(name: str) -> list[dict]:
        return [json.loads(line) for line in (root / name / "episodes.jsonl").read_text().splitlines()]

    cases = []
    for before, after in zip(read("start"), read("block_2"), strict=True):
        seed = before["result"]["seed"]
        assert after["result"]["seed"] == seed
        for index, (old, new) in enumerate(zip(before["steps"], after["steps"])):
            assert old["observation"] == new["observation"]
            assert old["action_mask"] == new["action_mask"]
            if old["action_index"] != new["action_index"]:
                cases.append({
                    "seed": seed, "step_index": index, "observation": old["observation"],
                    "mask": old["action_mask"], "before_action": old["action_index"],
                    "after_action": new["action_index"], "before_win": before["result"]["won"],
                    "after_win": after["result"]["won"],
                })
                break
            assert old["next_observation"] == new["next_observation"]
        else:
            assert before == after
    return cases


def compare_rollouts(root: Path, cases: list[dict]) -> dict:
    replay_source = run_path(str(Path(__file__).with_name("audit_decisions.py")))
    compare_case = replay_source["compare_case"]
    probe_source = root.parent / "warm_start_m4/examples.json"
    end_turn_cases = [
        {"seed": row["episode_seed"], "step_index": row["step_index"],
         "observation": row["observation"], "mask": row["action_mask"],
         "before_action": 6, "after_action": 4}
        for row in json.loads(probe_source.read_text())["validation"]
        if row["action_index"] == 6
    ]
    assert all(row["mask"] == [False, False, False, False, True, False, True] for row in end_turn_cases)
    rng = np.random.default_rng(46234)
    data = {}
    for label, rows in (("first_fight_differences", cases), ("heal_instead_of_end_turn", end_turn_cases)):
        data[label] = [
            compare_case(
                {**row, "policy_action": row["after_action"], "heuristic_action": row["before_action"]},
                rng.integers(0, 2**63 - 1, size=512).tolist(),
            )
            for row in rows
        ]
        results = data[label]
        before = np.mean([r["heuristic_wins"] for r in results]) / 512
        after = np.mean([r["policy_wins"] for r in results]) / 512
        print(label, len(results), f"before action {before:.1%}, after action {after:.1%}", flush=True)
    return {"rollouts_per_action": 512, "seed_generator": 46234, "continuation": "m4_heuristic", **data}


def compare_order(root: Path, cases: list[dict]) -> dict:
    from sb3_contrib import MaskablePPO
    import torch

    grouped = run_path(str(Path(__file__).with_name("train_grouped.py")))
    run = json.loads((root / "summary.json").read_text())
    features = grouped["QwenFeatures"](Path(run["encoder"]), run.get("encoder_device", "mps"))
    states = np.array([case["observation"] for case in cases], dtype=np.float32)
    masks = np.array([case["mask"] for case in cases], dtype=np.bool_)
    canonical = features.encode(states, masks)
    reordered = features.encode(states, masks, reverse=True)
    output = {}
    for label, path in (("before", Path(run["checkpoint"])), ("after", root / "block_2.zip")):
        model = MaskablePPO.load(path, device="cpu")
        first, _ = model.predict(canonical, action_masks=masks, deterministic=True)
        second, _ = model.predict(reordered, action_masks=masks, deterministic=True)
        assert all(mask[a] and mask[b] for mask, a, b in zip(masks, first, second, strict=True))
        recorded = [case[f"{label}_action"] for case in cases]
        with torch.inference_mode():
            original_scores = model.policy.action_net(torch.from_numpy(canonical))
            reordered_scores = model.policy.action_net(torch.from_numpy(reordered))
        output[label] = {
            "recorded": recorded, "canonical": first.tolist(), "reordered": second.tolist(),
            "canonical_matches_recorded": int((first == recorded).sum()),
            "flips": int((first != second).sum()),
            "canonical_attack_minus_end_turn": (original_scores[:, 1] - original_scores[:, 6]).tolist(),
            "reordered_attack_minus_end_turn": (reordered_scores[:, 1] - reordered_scores[:, 6]).tolist(),
        }
        print(label, output[label], flush=True)
    return {"seeds": [case["seed"] for case in cases], "actions": output}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mode", choices=("rollout", "order"), required=True)
    args = parser.parse_args()
    cases = first_differences(args.run)
    result = compare_rollouts(args.run, cases) if args.mode == "rollout" else compare_order(args.run, cases)
    (args.run / f"audit_{args.mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
