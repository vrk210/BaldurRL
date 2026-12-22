"""Train a small masked PPO head on frozen Qwen2.5 combat features."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
from time import perf_counter

from gymnasium.spaces import Box
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from combat.stages import make_env
from evaluation.evaluate import evaluate, write_run_card
from train import make_vec_env


class QwenFeatures:
    def __init__(self, model_path: Path, stage: str, device: str) -> None:
        env = make_env(stage)
        try:
            self.fields = env.observation_fields
            self.moves = env.action_names
        finally:
            env.close()
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "mps" else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, padding_side="left"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=dtype
        ).eval().requires_grad_(False).to(self.device)
        self.letters = [chr(ord("A") + index) for index in range(len(self.moves))]
        encoded = [
            self.tokenizer.encode(letter, add_special_tokens=False)
            for letter in self.letters
        ]
        if any(len(tokens) != 1 for tokens in encoded):
            raise ValueError("Each move label must map to one token")
        with torch.no_grad():
            self.output_weights = self.model.get_output_embeddings().weight[
                [tokens[0] for tokens in encoded]
            ]
        self.size = self.model.config.hidden_size + len(self.moves)
        menu = "\n".join(f"{letter}: {name}" for letter, name in zip(self.letters, self.moves))
        self.instructions = (
            "Win the fight by defeating every enemy. Attack targets one enemy. "
            "Cleave attacks all living enemies for half damage each on a hit. "
            "Second Wind heals. Action Surge adds an action. "
            "End Turn passes control and allows the other combatants to act. "
            "Answer with one move letter. Moves:\n" + menu
        )

    @torch.inference_mode()
    def encode(self, batch: np.ndarray) -> np.ndarray:
        prompts = []
        for observation in batch:
            state = "\n".join(
                f"{field}={int(value)}"
                for field, value in zip(self.fields, observation, strict=True)
            )
            prompts.append(self.tokenizer.apply_chat_template(
                [{"role": "system", "content": self.instructions},
                 {"role": "user", "content": state}],
                tokenize=False, add_generation_prompt=True,
            ))
        inputs = self.tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)
        # Derive positions from real tokens so left padding does not change the state.
        positions = (inputs.attention_mask.cumsum(dim=1) - 1).clamp_min(0)
        hidden = self.model.model(**inputs, position_ids=positions, use_cache=False)
        last_hidden = hidden.last_hidden_state[:, -1]
        logits = (last_hidden @ self.output_weights.T).float()
        centered = logits - logits.mean(dim=-1, keepdim=True)
        return torch.cat((centered, last_hidden.float()), dim=-1).cpu().numpy()


class FeatureVectorEnv(VecEnvWrapper):
    def __init__(self, env: VecEnv, features: QwenFeatures) -> None:
        super().__init__(
            env,
            observation_space=Box(-np.inf, np.inf, (features.size,), dtype=np.float32),
        )
        self.features = features

    def reset(self) -> np.ndarray:
        observations = self.venv.reset()
        return self.features.encode(observations)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        observations, rewards, dones, infos = self.venv.step_wait()
        # SB3 uses the terminal observation to bootstrap time-limit truncations.
        terminal_indices = [i for i, done in enumerate(dones) if done]
        batch = np.stack([
            *observations,
            *(infos[i]["terminal_observation"] for i in terminal_indices),
        ])
        features = self.features.encode(batch)
        for offset, index in enumerate(terminal_indices, start=self.num_envs):
            infos[index]["terminal_observation"] = features[offset]
        return features[:self.num_envs], rewards, dones, infos


class QwenPolicy:
    def __init__(self, features: QwenFeatures, model: MaskablePPO) -> None:
        self.features = features
        self.model = model

    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        legal = np.flatnonzero(action_mask)
        if len(legal) == 1:
            return int(legal[0])
        features = self.features.encode(observation[None, :])
        action, _ = self.model.predict(features[0], action_masks=action_mask, deterministic=True)
        return int(action.item())


def save_evaluation(name: str, out: Path, agent: QwenPolicy, seeds: range, stage: str) -> dict:
    path = out / name
    path.mkdir()
    summary = evaluate(agent, seeds, trace_path=path / "episodes.jsonl", stage=stage)
    write_run_card(
        path / "run_card.json", policy=name, summary=summary,
        trace_file="episodes.jsonl", stage=stage,
    )
    print(f"{name}: {summary.wins}/{summary.episodes} wins", flush=True)
    return summary.as_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen snapshot directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("m2", "m4"), default="m2")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--timesteps", type=int, default=256)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-seed-start", type=int, default=28000)
    parser.add_argument("--eval-episodes", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    features = QwenFeatures(args.model, args.stage, args.device)
    env = FeatureVectorEnv(make_vec_env(args.n_envs, args.seed, "dummy", args.stage), features)
    model = MaskablePPO(
        "MlpPolicy", env, policy_kwargs={"net_arch": []}, seed=args.seed,
        n_steps=args.rollout_steps, batch_size=args.n_envs * args.rollout_steps,
        n_epochs=4, learning_rate=1e-4, device="cpu", verbose=1,
    )
    head = model.policy.action_net
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        # Start with Qwen's action-token scores. PPO can then learn how to
        # adjust them from the frozen last-token representation.
        n_actions = env.action_space.n
        head.weight[:, :n_actions].copy_(torch.eye(n_actions))
    initial_weights = head.weight.detach().clone()
    agent = QwenPolicy(features, model)
    seeds = range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes)
    metadata = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in (str(Path(__file__)), "train.py", "combat/stages.py", "evaluation/evaluate.py")
        },
        "arguments": {name: str(value) if isinstance(value, Path) else value
                      for name, value in vars(args).items()},
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "sb3-contrib", "stable-baselines3")},
        "reward": "terminal",
    }
    try:
        before = save_evaluation("base", args.out, agent, seeds, args.stage)
        started = perf_counter()
        model.learn(total_timesteps=args.timesteps)
        elapsed = perf_counter() - started
        delta = float(torch.linalg.vector_norm(head.weight.detach() - initial_weights))
        if not np.isfinite(delta) or delta == 0:
            raise RuntimeError(f"Expected a finite nonzero PPO weight update, got {delta}")
        model.save(args.out / "ppo_head.zip")
        after = save_evaluation("ppo", args.out, agent, seeds, args.stage)
    finally:
        env.close()
    metadata.update(
        num_timesteps=model.num_timesteps, training_seconds=elapsed,
        action_head_weight_change_l2=delta, before=before, after=after,
    )
    (args.out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Head change L2: {delta:.6f}. Training time: {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
