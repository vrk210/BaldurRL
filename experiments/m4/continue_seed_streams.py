"""Continue a warm-started M4 policy across independently seeded environments."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
import torch

from agents.heuristic_agent import make_heuristic_agent
from evaluation.evaluate import evaluate
from train import make_vec_env


class FightCounts(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes = {"wins": 0, "losses": 0, "round_limits": 0}

    def _on_step(self) -> bool:
        for reward in self.locals["rewards"][np.asarray(self.locals["dones"], dtype=bool)]:
            outcome = {1.0: "wins", -1.0: "losses", 0.0: "round_limits"}[float(reward)]
            self.outcomes[outcome] += 1
        return True


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def optimizer_steps(model: MaskablePPO) -> list[int]:
    return sorted({int(row["step"].item()) for row in model.policy.optimizer.state.values()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-run", type=Path, default=Path("runs/m4_grouped_masked_ppo/warm_start_m4"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-seed", type=int, default=107)
    parser.add_argument("--block-seeds", type=int, nargs="+", default=[42000, 43000])
    parser.add_argument("--block-steps", type=int, default=512)
    parser.add_argument("--eval-seed-start", type=int, default=44000)
    parser.add_argument("--eval-episodes", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True)
    parent = Path(__file__).parent
    source = run_path(str(parent / "train_grouped.py"))
    imitation = run_path(str(parent / "warm_start.py"))
    previous = json.loads((args.prior_run / "summary.json").read_text())
    original = args.prior_run / f"warm_ppo_{args.checkpoint_seed}.zip"
    model = MaskablePPO.load(original, device="cpu")
    if args.block_steps <= 0 or args.block_steps % (model.n_envs * model.n_steps):
        raise ValueError("Block size must be a positive multiple of the rollout length")
    seed_streams = [list(range(seed, seed + model.n_envs)) for seed in args.block_seeds]
    heldout = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes))
    block_env_seeds = [seed for stream in seed_streams for seed in stream]
    if len(set(block_env_seeds + heldout)) != len(block_env_seeds + heldout):
        raise ValueError("Training blocks and held-out fights need distinct seeds")
    old_settings = previous["settings"]
    features = source["QwenFeatures"](Path(old_settings["model"]), old_settings["device"])
    evaluation_features = imitation["EvaluationFeatureCache"](features)
    examples_path = args.prior_run / "examples.json"
    validation = json.loads(examples_path.read_text())["validation"]
    validation_data = imitation["encode_examples"](validation, features, 16, "retention")
    metadata = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(path): digest(path) for path in (
            Path(__file__), parent / "train_grouped.py", parent / "warm_start.py",
            Path("train.py"), Path("combat/stages.py"), Path("evaluation/evaluate.py"),
        )},
        "checkpoint": str(original), "checkpoint_sha256": digest(original),
        "example_source_sha256": digest(examples_path), "encoder": old_settings["model"],
        "encoder_device": old_settings["device"], "encoder_dtype": str(features.dtype),
        "training_seed_streams": seed_streams,
        "block_steps": args.block_steps, "held_out_encounters": heldout,
        "heuristic": evaluate(make_heuristic_agent("m4"), heldout, stage="m4").as_dict(),
        "stages": {},
    }

    def save_summary() -> None:
        temp = args.out / "summary.tmp"
        temp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out / "summary.json")

    def checkpoint_evaluation(name: str, path: Path) -> None:
        saved = MaskablePPO.load(path, device="cpu")
        stage = metadata["stages"][name]
        assert saved.num_timesteps == stage["total_decisions"]
        stage["checkpoint_sha256"] = digest(path)
        stage["optimizer_steps"] = optimizer_steps(saved)
        stage["retention"] = imitation["imitation_metrics"](saved.policy.action_net, validation_data)
        save_summary()
        summary = source["evaluate_batched"](
            saved, evaluation_features, heldout, args.out / name, name,
            old_settings["eval_batch_size"], args.checkpoint_seed,
        )
        stage["heldout_fights"] = summary
        save_summary()

    metadata["stages"]["start"] = {"total_decisions": model.num_timesteps}
    save_summary()
    checkpoint_evaluation("start", original)
    for index, seed in enumerate(args.block_seeds, start=1):
        name = f"block_{index}"
        env = source["FeatureVectorEnv"](
            make_vec_env(model.n_envs, seed, "dummy", "m4"), features,
        )
        try:
            model.set_env(env, force_reset=True)
            assert env.seed(seed) == seed_streams[index - 1]
            before = model.num_timesteps
            before_optimizer = optimizer_steps(model)
            count = FightCounts()
            model.verbose = 1
            start = perf_counter()
            model.learn(
                total_timesteps=args.block_steps, reset_num_timesteps=False, callback=count,
            )
            elapsed = perf_counter() - start
            assert model.num_timesteps == before + args.block_steps
            assert all(later > earlier for earlier, later in zip(before_optimizer, optimizer_steps(model), strict=True))
            path = args.out / f"{name}.zip"
            model.save(path)
            metadata["stages"][name] = {
                "total_decisions": model.num_timesteps, "seconds": elapsed,
                "training_outcomes": count.outcomes,
            }
        finally:
            env.close()
        print(f"Finished {name} with {model.num_timesteps} cumulative decisions", flush=True)
        checkpoint_evaluation(name, path)


if __name__ == "__main__":
    main()
