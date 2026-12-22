"""Compare masked Double DQN and MaskablePPO on M4."""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from gymnasium.spaces import Box
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
import torch
from torch import nn
from torch.nn import functional as F

from agents.heuristic_agent import make_heuristic_agent
from combat.stages import make_env
from evaluation.evaluate import evaluate, write_run_card
from train import make_vec_env


STAGE = "m4"
WORKERS = 16
GAMMA = 0.99
COMPACT_STEPS = (768, 4096, 16384, 32768)
COMPACT_TRAIN_SEEDS = (7, 107, 207)
VALIDATION_SEEDS = list(range(37000, 37200))
TEST_SEEDS = list(range(38000, 39000))


class CombatVector:
    def __init__(self) -> None:
        env = make_env(STAGE)
        try:
            self.scale = env.observation_space.high.copy()
            self.size = self.scale.size
        finally:
            env.close()

    def encode(self, observations: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return 2 * observations / self.scale - 1


class CompactVectorEnv(VecEnvWrapper):
    def __init__(self, env: VecEnv, encoder: CombatVector) -> None:
        super().__init__(env, observation_space=Box(-1.0, 1.0, (encoder.size,), dtype=np.float32))
        self.encoder = encoder
        self.completed_fights = 0

    def reset(self) -> np.ndarray:
        observation = self.venv.reset()
        return self.encoder.encode(observation, get_action_masks(self.venv))

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        observation, rewards, dones, infos = self.venv.step_wait()
        self.completed_fights += int(dones.sum())
        for index in np.flatnonzero(dones):
            # M4 treats reaching the round limit as a completed zero-return fight.
            infos[index]["TimeLimit.truncated"] = False
            terminal = infos[index]["terminal_observation"]
            infos[index]["terminal_observation"] = self.encoder.encode(terminal, np.empty(0))
        return self.encoder.encode(observation, get_action_masks(self.venv)), rewards, dones, infos


class EncodedPolicy:
    def __init__(self, policy, encoder) -> None:
        self.policy = policy
        self.encoder = encoder

    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        encoded = self.encoder.encode(observation[None], action_mask[None])[0]
        action, _ = self.policy.predict(encoded, action_masks=action_mask, deterministic=True)
        return int(action.item())


class Replay:
    def __init__(self, capacity: int, size: int, n_actions: int) -> None:
        self.capacity = capacity
        self.states = np.empty((capacity, size), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.next_masks = np.empty((capacity, n_actions), dtype=np.bool_)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.bool_)
        self.written = 0

    def add(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray, dones: np.ndarray,
            next_states: np.ndarray, next_masks: np.ndarray) -> None:
        if len(actions) > self.capacity:
            raise ValueError("Replay capacity is smaller than the incoming batch")
        rows = (self.written + np.arange(len(actions))) % self.capacity
        self.states[rows], self.actions[rows], self.rewards[rows] = states, actions, rewards
        self.dones[rows], self.next_states[rows] = dones, next_states
        # VecEnv has already reset a completed fight. Its next observation and
        # mask must never be used as the successor of the terminal transition.
        self.next_masks[rows] = next_masks & ~dones[:, None]
        self.written += len(actions)

    def sample(self, rng: np.random.Generator, batch_size: int) -> tuple[torch.Tensor, ...]:
        rows = rng.integers(0, min(self.capacity, self.written), size=batch_size)
        return tuple(torch.from_numpy(array[rows]) for array in (
            self.states, self.actions, self.rewards, self.dones, self.next_states, self.next_masks,
        ))


def masked_argmax(scores: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~masks, -torch.inf).argmax(dim=-1)


@torch.no_grad()
def double_dqn_targets(online: nn.Module, target: nn.Module, rewards: torch.Tensor, dones: torch.Tensor,
                       next_states: torch.Tensor, next_masks: torch.Tensor, gamma: float) -> torch.Tensor:
    values = rewards.clone()
    live = ~dones
    if torch.any(live):
        masks = next_masks[live]
        if not torch.all(masks.any(dim=-1)):
            raise ValueError("A nonterminal replay transition needs a legal next action")
        successor = next_states[live]
        chosen = masked_argmax(online(successor), masks)
        values[live] += gamma * target(successor).gather(1, chosen[:, None]).squeeze(1)
    return values


def make_network(size: int, n_actions: int, seed: int, *, qwen: bool) -> nn.Module:
    torch.manual_seed(seed)
    if not qwen:
        return nn.Sequential(nn.Linear(size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_actions))
    head = nn.Linear(size, n_actions)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        # The first features are Qwen action logits. A small positive scale
        # preserves the initial greedy ordering and keeps estimates near zero.
        head.weight[:, :n_actions].copy_(0.05 * torch.eye(n_actions))
    return head


class DQNPolicy:
    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @torch.inference_mode()
    def predict(self, observation: np.ndarray, *, action_masks: np.ndarray, deterministic: bool = True) -> tuple:
        if not deterministic:
            raise ValueError("Exploration is controlled by the DQN trainer")
        scores = self.model(torch.from_numpy(observation))
        actions = masked_argmax(scores, torch.from_numpy(action_masks)).numpy()
        return actions, None


class DoubleDQN:
    def __init__(self, env: VecEnv, seed: int, steps: int, *, qwen: bool) -> None:
        self.env = env
        self.online = make_network(env.observation_space.shape[0], env.action_space.n, seed, qwen=qwen)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.policy = DQNPolicy(self.online)
        self.lr = 1e-4 if qwen else 3e-4
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.lr)
        self.replay = Replay(min(50_000, steps), env.observation_space.shape[0], env.action_space.n)
        self.learning_starts = 128 if qwen else 512
        self.target_interval = 128 if qwen else 512
        self.rng = np.random.default_rng(seed)
        self.steps = steps
        self.decisions = self.fights = self.updates = 0
        self.last_loss = None
        self.env.seed(seed)
        self.state = env.reset()
        self.masks = get_action_masks(env)

    def update(self) -> None:
        states, actions, rewards, dones, next_states, next_masks = self.replay.sample(self.rng, 128)
        values = double_dqn_targets(self.online, self.target, rewards, dones, next_states, next_masks, GAMMA)
        predicted = self.online(states).gather(1, actions[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(predicted, values)
        if not torch.isfinite(loss):
            raise RuntimeError("Double DQN loss diverged")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        self.last_loss = float(loss.detach())

    def train_to(self, limit: int) -> None:
        while self.decisions < limit:
            epsilon = max(0.05, 1.0 - 0.95 * self.decisions / (0.6 * self.steps))
            actions, _ = self.policy.predict(self.state, action_masks=self.masks)
            exploratory = self.rng.random(self.env.num_envs) < epsilon
            for worker in np.flatnonzero(exploratory):
                actions[worker] = self.rng.choice(np.flatnonzero(self.masks[worker]))
            if not np.all(self.masks[np.arange(len(actions)), actions]):
                raise RuntimeError("Double DQN selected an illegal action")
            state, rewards, dones, _ = self.env.step(actions)
            masks = get_action_masks(self.env)
            self.replay.add(self.state, actions, rewards, dones, state, masks)
            self.state, self.masks = state, masks
            self.decisions += self.env.num_envs
            self.fights += int(dones.sum())
            if self.decisions >= self.learning_starts:
                for _ in range(4):
                    self.update()
            if self.decisions % self.target_interval == 0:
                self.target.load_state_dict(self.online.state_dict())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_summary(path: Path, summary: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def evaluate_compact(policy, encoder: CombatVector, seeds: list[int], output: Path | None = None,
                     name: str = "") -> dict:
    trace = output / "episodes.jsonl" if output is not None else None
    summary = evaluate(EncodedPolicy(policy, encoder), seeds, trace_path=trace, stage=STAGE)
    if output is not None:
        write_run_card(output / "run_card.json", policy=name, summary=summary,
                       trace_file="episodes.jsonl", stage=STAGE)
    return summary.as_dict()


def compact_experiment(out: Path, meta: dict) -> None:
    encoder = CombatVector()
    meta["train_seeds"] = COMPACT_TRAIN_SEEDS
    meta["checkpoints"] = COMPACT_STEPS
    meta["validation_seeds"] = [VALIDATION_SEEDS[0], VALIDATION_SEEDS[-1]]
    meta["test_seeds"] = [TEST_SEEDS[0], TEST_SEEDS[-1]]
    meta["heuristic_test"] = evaluate(make_heuristic_agent(STAGE), TEST_SEEDS, stage=STAGE).as_dict()
    for seed in COMPACT_TRAIN_SEEDS:
        for algorithm in ("double_dqn", "ppo"):
            name = f"{algorithm}_{seed}"
            path = out / name
            path.mkdir()
            env = CompactVectorEnv(make_vec_env(WORKERS, seed, "dummy", STAGE), encoder)
            result = meta["results"][name] = {"curve": []}
            try:
                if algorithm == "double_dqn":
                    dqn = DoubleDQN(env, seed, COMPACT_STEPS[-1], qwen=False)
                    policy = dqn.policy
                else:
                    ppo = MaskablePPO(
                        "MlpPolicy", env, seed=seed, n_steps=16, batch_size=128,
                        n_epochs=4, gamma=GAMMA, learning_rate=3e-4, device="cpu",
                    )
                    policy = ppo
                seconds = 0.0
                previous = 0
                for limit in COMPACT_STEPS:
                    start = perf_counter()
                    if algorithm == "double_dqn":
                        dqn.train_to(limit)
                        fights = dqn.fights
                        assert fights == env.completed_fights
                    else:
                        ppo.learn(total_timesteps=limit - previous, reset_num_timesteps=False)
                        assert ppo.num_timesteps == limit
                        fights = env.completed_fights
                    seconds += perf_counter() - start
                    previous = limit
                    validation = evaluate_compact(policy, encoder, VALIDATION_SEEDS)
                    result["curve"].append({
                        "decisions": limit, "fights": fights, "seconds": seconds,
                        "validation_wins": validation["wins"], "validation_episodes": validation["episodes"],
                        "validation_truncations": validation["truncations"],
                    })
                    write_summary(out / "summary.json", meta)
                    print(f"{name} {limit}: {validation['wins']}/{len(VALIDATION_SEEDS)} validation wins ({seconds:.1f}s)", flush=True)
                if algorithm == "double_dqn":
                    torch.save(dqn.online.state_dict(), path / "final.pt")
                    network = make_network(encoder.size, env.action_space.n, seed, qwen=False)
                    network.load_state_dict(torch.load(path / "final.pt", weights_only=True))
                    policy = DQNPolicy(network)
                else:
                    ppo.save(path / "final.zip")
                    policy = MaskablePPO.load(path / "final.zip", device="cpu")
                result["test"] = evaluate_compact(policy, encoder, TEST_SEEDS, path / "test", name)
                write_summary(out / "summary.json", meta)
                print(f"{name} final test: {result['test']['wins']}/{len(TEST_SEEDS)} wins", flush=True)
            finally:
                env.close()


def qwen_experiment(out: Path, reference: Path, meta: dict) -> None:
    old = json.loads((reference / "summary.json").read_text())
    for file_name, expected in old["source_sha256"].items():
        if digest(Path(file_name)) != expected:
            raise RuntimeError(f"Previous experiment used a different version of {file_name}")
    runner = Path(__file__).with_name("train_grouped.py")
    source = run_path(str(runner))
    train_settings = old["settings"]
    features = source["QwenFeatures"](Path(train_settings["model"]), train_settings["device"])
    cache_source = run_path(str(Path(__file__).with_name("warm_start.py")))
    cache = cache_source["EvaluationFeatureCache"](features)
    budget = train_settings["timesteps"]
    seeds = old["fight_evaluation_seeds"]
    meta["reference_summary_sha256"] = digest(reference / "summary.json")
    meta["encoder_source_sha256"] = digest(runner)
    meta["feature_dtype"] = str(features.dtype)
    meta["model"] = train_settings["model"]
    meta["budget"] = budget
    meta["train_seeds"] = train_settings["seeds"]
    meta["fight_evaluation_seeds"] = seeds
    meta["reference_results"] = old["fight_results"]
    for seed in train_settings["seeds"]:
        env = source["FeatureVectorEnv"](
            make_vec_env(train_settings["n_envs"], seed, "dummy", STAGE), features,
        )
        name = f"double_dqn_{seed}"
        path = out / name
        path.mkdir()
        result = meta["results"][name] = {"curve": []}
        try:
            start = perf_counter()
            dqn = DoubleDQN(env, seed, budget, qwen=True)
            stride = env.num_envs * train_settings["rollout_steps"]
            for limit in range(stride, budget + 1, stride):
                dqn.train_to(limit)
                result["curve"].append({
                    "decisions": dqn.decisions, "fights": dqn.fights, "updates": dqn.updates,
                    "seconds": perf_counter() - start, "last_replay_loss": dqn.last_loss,
                })
                write_summary(out / "summary.json", meta)
                print(f"{name} {dqn.decisions} decisions, {dqn.fights} completed fights, {dqn.updates} updates", flush=True)
            torch.save(dqn.online.state_dict(), path / "final.pt")
        finally:
            env.close()
    for seed in train_settings["seeds"]:
        name = f"double_dqn_{seed}"
        path = out / name
        network = make_network(features.size, len(features.schema.choices), seed, qwen=True)
        network.load_state_dict(torch.load(path / "final.pt", weights_only=True))
        meta["results"][name]["test"] = source["evaluate_batched"](
            DQNPolicy(network), cache, seeds, path / "eval", name, train_settings["eval_batch_size"], seed,
        )
        write_summary(out / "summary.json", meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("compact", "qwen"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("runs/m4_grouped_masked_ppo/warm_start_m4"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True)
    meta = {
        "mode": args.mode, "stage": STAGE, "reward": "terminal", "gamma": GAMMA,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {name: digest(Path(name))
                          for name in (str(Path(__file__)), "train.py", "combat/stages.py", "evaluation/evaluate.py")},
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "stable-baselines3", "sb3-contrib")},
        "dqn": {"batch_size": 128, "updates_per_vector_step": 4,
                "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_fraction": 0.6,
                "learning_starts": 128 if args.mode == "qwen" else 512,
                "target_sync_decisions": 128 if args.mode == "qwen" else 512,
                "learning_rate": 1e-4 if args.mode == "qwen" else 3e-4},
        "results": {},
    }
    if args.mode == "compact":
        compact_experiment(args.out, meta)
    else:
        qwen_experiment(args.out, args.reference, meta)


if __name__ == "__main__":
    main()
