"""Replay a trained Qwen head while substituting the attack target only."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from sb3_contrib import MaskablePPO
import torch


class EncodedStateAndEnemyHP:
    def __init__(self, features) -> None:
        self.features = features
        self.target_columns = [
            features.schema.fields.index(f"enemy_{slot}_hp") for slot in range(3)
        ]

    def encode(self, observations: np.ndarray, masks: np.ndarray) -> np.ndarray:
        encoded = self.features.encode(observations, masks)
        return np.concatenate((encoded, observations[:, self.target_columns]), axis=1)


class LowestHPTarget:
    def __init__(self, policy: MaskablePPO) -> None:
        self.policy = policy
        self.replacements = 0

    def predict(self, features: np.ndarray, *, action_masks: np.ndarray, deterministic: bool):
        actions, state = self.policy.predict(
            features[:, :-3], action_masks=action_masks, deterministic=deterministic,
        )
        target_hps = np.where(action_masks[:, :3], features[:, -3:], np.inf)
        earliest_lowest_hp = np.argmin(target_hps, axis=1)
        corrected = np.where(actions < 3, earliest_lowest_hp, actions)
        self.replacements += int((corrected != actions).sum())
        return corrected, state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = run_path(str(Path(__file__).with_name("train_grouped.py")))
    metadata = json.loads((args.experiment / "summary.json").read_text())
    settings = metadata["arguments"]
    seed = 7
    head = args.experiment / f"seed_{seed}" / "ppo_head.zip"
    original = args.experiment / f"seed_{seed}" / "eval" / "run_card.json"
    seeds = json.loads(original.read_text())["episode_seeds"]
    features = EncodedStateAndEnemyHP(source["QwenFeatures"](Path(settings["model"]), settings["device"]))
    policy = LowestHPTarget(MaskablePPO.load(head, device="cpu"))
    output = args.experiment / "decision_audit" / "seed_7_lowest_hp"
    summary = source["evaluate_batched"](
        policy, features, seeds, output, "qwen_ppo_lowest_hp", settings["eval_batch_size"], seed,
    )
    (output / "diagnostic.json").write_text(json.dumps({
        "head_checkpoint": str(head), "head_sha256": hashlib.sha256(head.read_bytes()).hexdigest(),
        "changed_targets": policy.replacements, "seeds": seeds, "summary": summary,
    }, indent=2, allow_nan=False) + "\n")
    print(f"Changed {policy.replacements} target selections", flush=True)


if __name__ == "__main__":
    main()
