"""Compare supervised warm-start with the existing M4 PPO experiment."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from sb3_contrib import MaskablePPO
import torch
from torch.nn import functional as F

from agents.heuristic_agent import make_heuristic_agent
from combat.stages import make_env
from evaluation.evaluate import SB3Policy, evaluate, write_run_card


def collect_teacher_examples(seeds: range, rng: np.random.Generator, per_action: int) -> list[dict]:
    teacher = make_heuristic_agent("m4")
    env = make_env("m4")
    try:
        examples = [[] for _ in env.action_names]
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            terminated = truncated = False
            step = 0
            while not (terminated or truncated):
                mask = env.action_masks()
                action = teacher.choose_action(observation, mask)
                if mask.sum() > 1:
                    examples[action].append({
                        "episode_seed": seed, "step_index": step, "observation": observation.tolist(),
                        "action_mask": mask.tolist(), "action_index": action,
                    })
                observation, _, terminated, truncated, _ = env.step(action)
                step += 1
    finally:
        env.close()
    if any(len(bucket) < per_action for bucket in examples):
        raise ValueError(f"Insufficient demonstrations by action: {[len(bucket) for bucket in examples]}")
    selected = [
        bucket[int(index)]
        for bucket in examples
        for index in rng.choice(len(bucket), size=per_action, replace=False)
    ]
    rng.shuffle(selected)
    return selected


def encode_examples(examples: list[dict], encoder, batch_size: int, label: str) -> tuple:
    observations = np.array([row["observation"] for row in examples], dtype=np.float32)
    masks = np.array([row["action_mask"] for row in examples], dtype=np.bool_)
    labels = torch.tensor([row["action_index"] for row in examples], dtype=torch.long)
    features = []
    for offset in range(0, len(examples), batch_size):
        batch = slice(offset, offset + batch_size)
        features.append(encoder.encode(observations[batch], masks[batch]))
        done = min(offset + batch_size, len(examples))
        if done % (batch_size * 4) == 0 or done == len(examples):
            print(f"Encoded {done}/{len(examples)} {label} demonstrations", flush=True)
    return torch.from_numpy(np.concatenate(features)), torch.from_numpy(masks), labels


def masked_logits(head: torch.nn.Linear, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return head(features).masked_fill(~mask, -torch.inf)


@torch.no_grad()
def imitation_metrics(head: torch.nn.Linear, examples: tuple) -> dict:
    features, mask, labels = examples
    prediction = masked_logits(head, features, mask)
    matches = prediction.argmax(dim=-1) == labels
    counts = Counter(labels.tolist())
    return {
        "loss": float(F.cross_entropy(prediction, labels)),
        "correct": int(matches.sum()), "examples": len(labels),
        "per_action": {
            str(action): {"correct": int((matches & (labels == action)).sum()), "examples": count}
            for action, count in sorted(counts.items())
        },
    }


def train_head(head: torch.nn.Linear, train_data: tuple, validation_data: tuple, epochs: int) -> dict:
    metrics = {"before": imitation_metrics(head, validation_data), "epochs": []}
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    rng = torch.Generator().manual_seed(35428)
    features, mask, labels = train_data
    best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
    best_loss = metrics["before"]["loss"]
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        for indices in torch.randperm(len(labels), generator=rng).split(32):
            loss = F.cross_entropy(masked_logits(head, features[indices], mask[indices]), labels[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Supervised policy loss is non-finite")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        validation = imitation_metrics(head, validation_data)
        metrics["epochs"].append({"epoch": epoch, "validation": validation})
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
            best_epoch = epoch
    head.load_state_dict(best_state)
    metrics["selected_epoch"] = best_epoch
    metrics["after"] = imitation_metrics(head, validation_data)
    return metrics


class EvaluationFeatureCache:
    """Reuse exactly the same grouped encoding when policies visit the same state."""

    def __init__(self, encoder) -> None:
        self.encoder = encoder
        self.values: dict[tuple[bytes, bytes], np.ndarray] = {}

    def encode(self, observations: np.ndarray, masks: np.ndarray) -> np.ndarray:
        keys = [(observation.tobytes(), mask.tobytes()) for observation, mask in zip(observations, masks, strict=True)]
        missing = {key: index for index, key in enumerate(keys) if key not in self.values}
        if missing:
            indices = list(missing.values())
            encoded = self.encoder.encode(observations[indices], masks[indices])
            self.values.update(zip(missing, encoded, strict=True))
        return np.stack([self.values[key] for key in keys])


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-episodes", type=int, default=24)
    parser.add_argument("--teacher-per-action", type=int, default=32)
    parser.add_argument("--validation-per-action", type=int, default=12)
    parser.add_argument("--imitation-epochs", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(2)
    runner = Path(__file__).with_name("train_grouped.py")
    source = run_path(str(runner))
    prior = json.loads((args.prior_run / "summary.json").read_text())
    settings = argparse.Namespace(**prior["arguments"])
    for file_name, expected in prior["source_sha256"].items():
        if digest(Path(file_name)) != expected:
            raise RuntimeError(f"Previous run used a different version of {file_name}")
    args.out.mkdir(parents=True)
    train_seeds, validation_seeds = range(35000, 35128), range(35200, 35264)
    fight_seeds = list(range(36000, 36000 + args.eval_episodes))
    demonstration_rng = np.random.default_rng(35605)
    examples = collect_teacher_examples(train_seeds, demonstration_rng, args.teacher_per_action)
    validation = collect_teacher_examples(validation_seeds, demonstration_rng, args.validation_per_action)
    (args.out / "examples.json").write_text(json.dumps(
        {"train": examples, "validation": validation}, allow_nan=False,
    ) + "\n")
    encoder = source["QwenFeatures"](Path(settings.model), settings.device)
    teacher_data = encode_examples(examples, encoder, 16, "training")
    validation_data = encode_examples(validation, encoder, 16, "validation")
    base = MaskablePPO.load(args.prior_run / "base_model.zip", device="cpu")
    imit = MaskablePPO.load(args.prior_run / "base_model.zip", device="cpu")
    warm_metrics = train_head(imit.policy.action_net, teacher_data, validation_data, args.imitation_epochs)
    if warm_metrics["selected_epoch"] == 0:
        raise RuntimeError("Supervised training did not improve validation loss")
    imit.save(args.out / "imitation_head.zip")
    print(
        f"Imitation validation {warm_metrics['before']['correct']}/{len(validation)} → "
        f"{warm_metrics['after']['correct']}/{len(validation)}",
        flush=True,
    )
    prior_checkpoints = {"base": args.prior_run / "base_model.zip"}
    prior_checkpoints.update({
        f"ppo_{seed}": args.prior_run / f"seed_{seed}" / "ppo_head.zip" for seed in settings.seeds
    })
    metadata = {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {**prior["source_sha256"], str(Path(__file__)): digest(Path(__file__))},
        "prior_checkpoint_sha256": {name: digest(path) for name, path in prior_checkpoints.items()},
        "versions": {name: importlib.metadata.version(name) for name in prior["versions"]},
        "settings": vars(settings), "train_teacher_seeds": list(train_seeds),
        "validation_teacher_seeds": list(validation_seeds), "fight_evaluation_seeds": fight_seeds,
        "imitation": {"lr": 1e-4, "batch_size": 32, "metrics": warm_metrics,
                      "train_examples": len(examples), "validation_examples": len(validation)},
        "warm_ppo": {}, "fight_results": {},
    }

    def save_summary() -> None:
        temporary = args.out / "summary.tmp"
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.out / "summary.json")

    save_summary()
    for seed in settings.seeds:
        model, env = source["make_policy"](encoder, settings, seed)
        try:
            model.policy.action_net.load_state_dict(imit.policy.action_net.state_dict())
            before = model.policy.action_net.weight.detach().clone()
            print(f"Training warm-start PPO seed {seed}", flush=True)
            start = perf_counter()
            model.learn(total_timesteps=settings.timesteps)
            elapsed = perf_counter() - start
            delta = float(torch.linalg.vector_norm(model.policy.action_net.weight.detach() - before))
            if not np.isfinite(delta) or delta <= 0:
                raise RuntimeError(f"Invalid PPO update: {delta}")
            model.save(args.out / f"warm_ppo_{seed}.zip")
            metadata["warm_ppo"][str(seed)] = {
                "steps": model.num_timesteps, "seconds": elapsed, "head_weight_change_l2": delta,
                "teacher_validation": imitation_metrics(model.policy.action_net, validation_data),
            }
            save_summary()
            print(f"Saved warm-start PPO seed {seed} after {model.num_timesteps} steps", flush=True)
        finally:
            env.close()

    for name, policy in (
        ("heuristic", make_heuristic_agent("m4")),
        ("mlp_ppo", SB3Policy(MaskablePPO.load(settings.mlp_model, device="cpu"))),
    ):
        output = args.out / name
        summary = evaluate(policy, fight_seeds, output / "episodes.jsonl", stage="m4")
        write_run_card(output / "run_card.json", policy=name, summary=summary, trace_file="episodes.jsonl", stage="m4")
        metadata["fight_results"][name] = summary.as_dict()
        print(f"{name}: {summary.wins}/{summary.episodes} wins", flush=True)

    eval_encoder = EvaluationFeatureCache(encoder)
    checkpoints = dict(prior_checkpoints)
    checkpoints["imitation"] = args.out / "imitation_head.zip"
    checkpoints.update({f"warm_ppo_{seed}": args.out / f"warm_ppo_{seed}.zip" for seed in settings.seeds})
    for name, checkpoint in checkpoints.items():
        policy = MaskablePPO.load(checkpoint, device="cpu")
        metrics = source["evaluate_batched"](
            policy, eval_encoder, fight_seeds, args.out / name, name, settings.eval_batch_size,
        )
        metadata["fight_results"][name] = metrics
        save_summary()
    print(f"Fresh-fight comparison complete. Cached {len(eval_encoder.values)} distinct decisions.", flush=True)


if __name__ == "__main__":
    main()
