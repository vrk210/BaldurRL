"""M4 masked PPO experiment with grouped state and semantic action IDs."""

import argparse
from collections import deque
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from gymnasium.spaces import Box
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.heuristic_agent import make_heuristic_agent
from combat.stages import make_env
from evaluation.evaluate import SB3Policy, evaluate, write_run_card
from train import make_vec_env


STAGE = "m4"
ALLY_FIELDS = {
    "hp": "hp", "actions": "action_count", "bonus_actions": "bonus_action_count",
    "second_wind_uses": "second_wind_count", "action_surge_uses": "action_surge_count",
    "cleave_uses": "cleave_count",
}
ENEMY_FIELDS = ("hp", "max_hp", "ac", "attack_bonus", "damage_die_size", "damage_bonus")
INSTRUCTIONS = (
    "You control the allied Fighters. Defeat all enemies with at least one ally alive. "
    "active_ally identifies the acting ally. Attack spends one action against its target. "
    "Cleave spends one action and attacks each living enemy separately for half damage on a hit. "
    "Second Wind heals the active Fighter. Action Surge grants them one action. "
    "End Turn passes play to the next actor. Choose one legal action and reply with its letter."
)


class GroupedM4:
    def __init__(self) -> None:
        env = make_env(STAGE)
        try:
            self.fields = env.observation_fields
            self.choices = []
            for index, decision in enumerate(env.decisions):
                action = decision.action.name.lower()
                choice = {"letter": chr(ord("A") + index), "action": action, "action_id": action}
                if decision.target_index is not None:
                    target = f"enemy_{decision.target_index}"
                    choice.update(action_id=f"{action}:{target}", target=target)
                self.choices.append(choice)
        finally:
            env.close()

    def payload(self, observation: np.ndarray, mask: np.ndarray, *, reverse: bool = False) -> dict:
        fields = dict(zip(self.fields, map(int, observation), strict=True))
        allies = [
            {"id": f"ally_{i}", **{key: fields[f"ally_{i}_{field}"] for key, field in ALLY_FIELDS.items()}}
            for i in range(2)
        ]
        enemies = [
            {"id": f"enemy_{i}", **{field: fields[f"enemy_{i}_{field}"] for field in ENEMY_FIELDS}}
            for i in range(3)
        ]
        choices = [choice for choice, legal in zip(self.choices, mask, strict=True) if legal]
        # This is the reference ordering from the grouped JSON pilot. Fixed letters
        # stay bound to their semantic actions when the displayed list is reversed.
        if len(choices) == 2 and choices[0]["action"] == "attack" and choices[1]["action"] == "end_turn":
            choices.reverse()
        if reverse:
            choices.reverse()
        return {
            "state": {
                "round_number": fields["round_number"],
                "active_ally": f"ally_{fields['active_actor_index']}",
                "allies": allies,
                "enemies": enemies,
            },
            "legal_actions": choices,
        }


class QwenFeatures:
    def __init__(self, model_path: Path, device: str) -> None:
        self.schema = GroupedM4()
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, padding_side="left",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=self.dtype,
        ).eval().requires_grad_(False).to(self.device)
        choices = self.schema.choices
        ids = [self.tokenizer.encode(choice["letter"], add_special_tokens=False) for choice in choices]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("Each move label must map to one token")
        self.output_weights = self.model.get_output_embeddings().weight[[tokens[0] for tokens in ids]]
        self.size = self.model.config.hidden_size + len(choices)

    @torch.inference_mode()
    def encode(self, observations: np.ndarray, masks: np.ndarray, *, reverse: bool = False) -> np.ndarray:
        prompts = [
            self.tokenizer.apply_chat_template([
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": json.dumps(
                    self.schema.payload(observation, mask, reverse=reverse), separators=(",", ":"),
                )},
            ], tokenize=False, add_generation_prompt=True)
            for observation, mask in zip(observations, masks, strict=True)
        ]
        inputs = self.tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt",
        ).to(self.device)
        positions = (inputs.attention_mask.cumsum(dim=1) - 1).clamp_min(0)
        hidden = self.model.model(**inputs, position_ids=positions, use_cache=False).last_hidden_state
        last_hidden = hidden[:, -1, :].contiguous().float()
        logits = last_hidden @ self.output_weights.float().T
        centered = logits - logits.mean(dim=-1, keepdim=True)
        return torch.cat((centered, last_hidden), dim=-1).cpu().numpy()


class FeatureVectorEnv(VecEnvWrapper):
    def __init__(self, env: VecEnv, features: QwenFeatures) -> None:
        super().__init__(env, observation_space=Box(-np.inf, np.inf, (features.size,), dtype=np.float32))
        self.features = features

    def reset(self) -> np.ndarray:
        observations = self.venv.reset()
        return self.features.encode(observations, get_action_masks(self.venv))

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        observations, rewards, dones, infos = self.venv.step_wait()
        for index in np.flatnonzero(dones):
            # The round limit ends the scored fight with zero reward. A terminal
            # snapshot has no legal moves to encode for value bootstrapping.
            infos[index]["TimeLimit.truncated"] = False
            infos[index]["terminal_observation"] = np.zeros(self.features.size, dtype=np.float32)
        return self.features.encode(observations, get_action_masks(self.venv)), rewards, dones, infos


class ReplayActions:
    def __init__(self, decisions: deque) -> None:
        self.decisions = decisions

    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        expected_state, expected_mask, action = self.decisions.popleft()
        if not np.array_equal(observation, expected_state) or not np.array_equal(action_mask, expected_mask):
            raise RuntimeError("Seeded evaluation diverged from batched inference")
        return action


def evaluate_batched(model: MaskablePPO, features: QwenFeatures, seeds: list[int],
                     path: Path, role: str, batch_size: int, seed: int | None = None) -> dict:
    decisions = deque()
    for start in range(0, len(seeds), batch_size):
        batch_seeds = seeds[start:start + batch_size]
        envs = [make_env(STAGE) for _ in batch_seeds]
        try:
            observations = {i: env.reset(seed=s)[0] for i, (env, s) in enumerate(zip(envs, batch_seeds))}
            episodes = [[] for _ in envs]
            while observations:
                masks = {index: envs[index].action_masks() for index in observations}
                actions = {index: int(np.flatnonzero(mask)[0])
                           for index, mask in masks.items() if mask.sum() == 1}
                choices = [index for index in observations if index not in actions]
                if choices:
                    batch_masks = np.stack([masks[i] for i in choices])
                    encoded = features.encode(np.stack([observations[i] for i in choices]), batch_masks)
                    predicted, _ = model.predict(encoded, action_masks=batch_masks, deterministic=True)
                    actions.update(zip(choices, map(int, predicted), strict=True))
                for index, action in actions.items():
                    episodes[index].append((observations[index], masks[index], action))
                    observation, _, terminated, truncated, _ = envs[index].step(action)
                    if terminated or truncated:
                        del observations[index]
                    else:
                        observations[index] = observation
            for episode in episodes:
                decisions.extend(episode)
        finally:
            for env in envs:
                env.close()

    path.mkdir()
    summary = evaluate(ReplayActions(decisions), seeds, path / "episodes.jsonl", stage=STAGE)
    if decisions:
        raise RuntimeError("Seeded evaluation left unused batched decisions")
    write_run_card(
        path / "run_card.json", policy=role, summary=summary, trace_file="episodes.jsonl",
        model_path=str(path.parent / "ppo_head.zip") if role == "qwen_ppo" else None,
        agent_seed=seed, stage=STAGE,
    )
    print(f"{path.name}: {summary.wins}/{summary.episodes} wins", flush=True)
    return summary.as_dict()


def audit_order(features: QwenFeatures, models: list[tuple[str, MaskablePPO]], trace: Path) -> dict:
    episodes = [json.loads(line) for line in trace.read_text().splitlines()]
    cases = [
        step for episode in episodes[:12]
        for step in [episode["steps"][0], next(
            (row for row in episode["steps"][1:] if sum(row["action_mask"]) > 1), episode["steps"][0],
        )]
    ]
    masks = np.array([step["action_mask"] for step in cases], dtype=np.bool_)
    observations = np.array([step["observation"] for step in cases], dtype=np.float32)
    results = {name: {"states": len(cases), "flips": 0, "choices": []} for name, _ in models}
    for start in range(0, len(cases), 8):
        batch = observations[start:start + 8]
        legal = masks[start:start + 8]
        forward = features.encode(batch, legal)
        reverse = features.encode(batch, legal, reverse=True)
        for name, model in models:
            first, _ = model.predict(forward, action_masks=legal, deterministic=True)
            second, _ = model.predict(reverse, action_masks=legal, deterministic=True)
            results[name]["flips"] += int((first != second).sum())
            results[name]["choices"].extend(zip(first.tolist(), second.tolist()))
    return {"cases": [
        {"observation": step["observation"], "action_mask": step["action_mask"]} for step in cases
    ], "results": results}


def make_policy(features: QwenFeatures, args: argparse.Namespace, seed: int) -> tuple[MaskablePPO, VecEnv]:
    env = FeatureVectorEnv(make_vec_env(args.n_envs, seed, "dummy", STAGE), features)
    model = MaskablePPO(
        "MlpPolicy", env, policy_kwargs={"net_arch": []}, seed=seed, n_steps=args.rollout_steps,
        batch_size=128, n_epochs=4, learning_rate=1e-4, device="cpu", verbose=1,
    )
    with torch.no_grad():
        head = model.policy.action_net
        head.weight.zero_()
        head.bias.zero_()
        head.weight[:, :env.action_space.n].copy_(torch.eye(env.action_space.n))
    return model, env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--timesteps", type=int, default=768)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 107])
    parser.add_argument("--eval-seed-start", type=int, default=24600)
    parser.add_argument("--eval-episodes", type=int, default=24)
    parser.add_argument("--eval-batch-size", type=int, default=12)
    parser.add_argument("--mlp-model", type=Path, default=Path("runs/m4_ppo_1m_s2/final_model.zip"))
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(2)
    seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes))
    features = QwenFeatures(args.model, args.device)
    metadata = {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in (str(Path(__file__)), "train.py", "combat/stages.py", "evaluation/evaluate.py")
        },
        "arguments": {name: str(value) if isinstance(value, Path) else value
                      for name, value in vars(args).items()},
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "sb3-contrib", "stable-baselines3")},
        "stage": STAGE, "reward": "terminal", "encoder_dtype": str(features.dtype),
        "policy": {"layers": [], "ppo_epochs": 4, "batch_size": 128, "learning_rate": 1e-4},
        "results": {},
    }
    results = metadata["results"]

    def save_results() -> None:
        scratch = args.out / "summary.tmp"
        scratch.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        scratch.replace(args.out / "summary.json")

    example = make_env(STAGE)
    try:
        obs, _ = example.reset(seed=seeds[0])
        (args.out / "example.json").write_text(
            json.dumps(features.schema.payload(obs, example.action_masks()), indent=2) + "\n",
        )
    finally:
        example.close()

    for name, policy in (
        ("heuristic", make_heuristic_agent(STAGE)),
        ("mlp_ppo", SB3Policy(MaskablePPO.load(args.mlp_model, device="cpu"))),
    ):
        output = args.out / name
        summary = evaluate(policy, seeds, output / "episodes.jsonl", stage=STAGE)
        write_run_card(
            output / "run_card.json", policy=name, summary=summary, trace_file="episodes.jsonl",
            model_path=str(args.mlp_model) if name == "mlp_ppo" else None, stage=STAGE,
        )
        results[name] = summary.as_dict()
        print(f"{name}: {summary.wins}/{summary.episodes} wins", flush=True)
    save_results()

    trained = []
    for seed in args.seeds:
        model, env = make_policy(features, args, seed)
        try:
            if "base" not in results:
                results["base"] = evaluate_batched(
                    model, features, seeds, args.out / "base", "qwen_base", args.eval_batch_size,
                )
                model.save(args.out / "base_model.zip")
                save_results()
            name = f"seed_{seed}"
            output = args.out / name
            output.mkdir()
            head = model.policy.action_net
            initial = head.weight.detach().clone()
            start = perf_counter()
            model.learn(total_timesteps=args.timesteps)
            elapsed = perf_counter() - start
            delta = float(torch.linalg.vector_norm(head.weight.detach() - initial))
            if not np.isfinite(delta) or not delta > 0:
                raise RuntimeError(f"Expected a finite nonzero parameter update, got {delta}")
            model.save(output / "ppo_head.zip")
            trained.append((name, output))
            results[name] = {
                "timesteps": model.num_timesteps, "training_seconds": elapsed, "head_weight_change_l2": delta,
            }
            save_results()
            print(f"{name}: saved {model.num_timesteps} steps in {elapsed:.1f}s", flush=True)
        finally:
            env.close()

    policies = [("base", MaskablePPO.load(args.out / "base_model.zip", device="cpu"))]
    for name, output in trained:
        model = MaskablePPO.load(output / "ppo_head.zip", device="cpu")
        seed = int(name.removeprefix("seed_"))
        results[name]["eval"] = evaluate_batched(
            model, features, seeds, output / "eval", "qwen_ppo", args.eval_batch_size, seed,
        )
        policies.append((name, model))
        save_results()
    audit = audit_order(features, policies, args.out / "base" / "episodes.jsonl")
    (args.out / "order_probe.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print("Order flips:", {name: row["flips"] for name, row in audit["results"].items()}, flush=True)


if __name__ == "__main__":
    main()
