"""Train and test menu-independent M4 action scores."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from sb3_contrib import MaskablePPO
import torch
from torch.nn import functional as F

from combat.stages import make_env
from evaluation.evaluate import evaluate
from agents.heuristic_agent import make_heuristic_agent
from experiments.m4.permutation_invariant.shared_action_head import SharedActionPolicy
from train import make_vec_env


BOARD_INSTRUCTIONS = (
    "You control two allied Fighters. Defeat all enemies with at least one ally alive. "
    "The active ally can attack a target, Cleave groups, use Second Wind to heal, "
    "use Action Surge to gain an action, or end the turn. Read the current combat board."
)


class BoardEncoder:
    def __init__(self, frozen_features) -> None:
        self.frozen = frozen_features
        env = make_env("m4")
        try:
            self.maxima = env.observation_space.high.copy()
            self.no_menu = np.zeros(env.action_space.n, dtype=np.bool_)
        finally:
            env.close()
        self.size = frozen_features.model.config.hidden_size + len(self.maxima)

    def board_json(self, observation: np.ndarray) -> str:
        state = self.frozen.schema.payload(observation, self.no_menu)["state"]
        return json.dumps({"state": state}, separators=(",", ":"))

    @torch.inference_mode()
    def encode(self, observations: np.ndarray, masks: np.ndarray) -> np.ndarray:
        prompts = [
            self.frozen.tokenizer.apply_chat_template([
                {"role": "system", "content": BOARD_INSTRUCTIONS},
                {"role": "user", "content": self.board_json(observation)},
            ], tokenize=False, add_generation_prompt=True)
            for observation in observations
        ]
        inputs = self.frozen.tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt",
        ).to(self.frozen.device)
        positions = (inputs.attention_mask.cumsum(dim=1) - 1).clamp_min(0)
        hidden = self.frozen.model.model(**inputs, position_ids=positions, use_cache=False).last_hidden_state
        last_hidden = hidden[:, -1, :].contiguous().float()
        normalized = F.layer_norm(last_hidden, (last_hidden.shape[-1],)).cpu().numpy()
        return np.concatenate((normalized, 2 * observations / self.maxima - 1), axis=1)


def make_policy(encoder: BoardEncoder, source: dict, settings: dict, seed: int) -> tuple:
    env = source["FeatureVectorEnv"](
        make_vec_env(settings["n_envs"], seed, "dummy", "m4"), encoder,
    )
    model = MaskablePPO(
        SharedActionPolicy, env, policy_kwargs={"net_arch": []},
        seed=seed, n_steps=settings["rollout_steps"], batch_size=128, n_epochs=4,
        learning_rate=1e-4, device="cpu", verbose=1,
    )
    return model, env


@torch.inference_mode()
def audit_candidate_order(model: MaskablePPO, probes: tuple) -> dict:
    features, masks, _ = probes
    head = model.policy.action_net
    reference = head(features)
    best = reference.masked_fill(~masks, -torch.inf).argmax(dim=-1)
    rng = torch.Generator().manual_seed(43923)
    orders = [head.action_ids.flip(dims=(0,))]
    orders += [torch.randperm(len(head.action_ids), generator=rng) for _ in range(8)]
    maximum_change = 0.0
    flips = 0
    for order in orders:
        reordered = head.score_candidates(features, order)[:, torch.argsort(order)]
        torch.testing.assert_close(reference, reordered, rtol=1e-6, atol=1e-6)
        maximum_change = max(maximum_change, float((reference - reordered).abs().max()))
        flips += int((reordered.masked_fill(~masks, -torch.inf).argmax(dim=-1) != best).sum())
    if flips:
        raise RuntimeError("Reordering candidate scores changed a masked decision")
    return {"states": len(features), "permutations": len(orders),
            "max_abs_logit_change": maximum_change, "action_flips": flips}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True)
    experiments = Path(__file__).parent.parent
    source = run_path(str(experiments / "train_grouped.py"))
    imitation = run_path(str(experiments / "warm_start.py"))
    original = json.loads((args.reference / "summary.json").read_text())
    settings = original["settings"]
    eval_seeds = original["fight_evaluation_seeds"]
    teacher_path = args.reference / "examples.json"
    demonstrations = json.loads(teacher_path.read_text())
    encoder = BoardEncoder(source["QwenFeatures"](Path(settings["model"]), settings["device"]))
    train_data = imitation["encode_examples"](demonstrations["train"], encoder, 16, "training")
    validation = imitation["encode_examples"](demonstrations["validation"], encoder, 16, "validation")
    audit_path = Path(__file__).with_name("attack_vs_end_turn.json")
    cases = json.loads(audit_path.read_text())
    affected_states = np.array([case["observation"] for case in cases], dtype=np.float32)
    affected_masks = np.array([case["mask"] for case in cases], dtype=np.bool_)
    affected = (
        torch.from_numpy(encoder.encode(affected_states, affected_masks)),
        torch.from_numpy(affected_masks),
        torch.tensor([case["before_action"] for case in cases]),
    )
    order_cases = tuple(torch.cat((old, new)) for old, new in zip(validation, affected, strict=True))
    metadata = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(path): imitation["digest"](path) for path in (
            Path(__file__), Path(__file__).with_name("shared_action_head.py"),
            experiments / "train_grouped.py", experiments / "warm_start.py",
            Path("combat/stages.py"), Path("train.py"), Path("evaluation/evaluate.py"),
        )},
        "input_sha256": {str(path): imitation["digest"](path) for path in
                         (args.reference / "summary.json", teacher_path, audit_path)},
        "settings": settings, "board_instructions": BOARD_INSTRUCTIONS,
        "demonstrations": len(demonstrations["train"]), "validation_demonstrations": len(demonstrations["validation"]),
        "fight_evaluation_seeds": eval_seeds, "affected_states": [case["seed"] for case in cases],
        "reference_fight_results": original["fight_results"],
        "training": {}, "results": {},
    }

    def save_summary() -> None:
        temp = args.out / "summary.tmp"
        temp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out / "summary.json")

    imitation_policy, env = make_policy(encoder, source, settings, settings["seeds"][0])
    try:
        metrics = imitation["train_head"](imitation_policy.policy.action_net, train_data, validation, 12)
        if metrics["selected_epoch"] == 0:
            raise RuntimeError("Imitation did not improve held-out loss")
        metadata["imitation"] = metrics
        imitation_policy.save(args.out / "imitation.zip")
        save_summary()
        print(f"Imitation agreement: {metrics['before']['correct']}/{len(validation[2])} "
              f"to {metrics['after']['correct']}/{len(validation[2])}", flush=True)
    finally:
        env.close()

    for seed in settings["seeds"]:
        model, env = make_policy(encoder, source, settings, seed)
        try:
            model.policy.action_net.load_state_dict(imitation_policy.policy.action_net.state_dict())
            before = model.policy.action_net.score[-1].weight.detach().clone()
            start = perf_counter()
            model.learn(total_timesteps=settings["timesteps"])
            delta = float(torch.linalg.vector_norm(model.policy.action_net.score[-1].weight.detach() - before))
            if not np.isfinite(delta) or delta <= 0:
                raise RuntimeError("PPO did not update the shared action head")
            name = f"ppo_{seed}"
            model.save(args.out / f"{name}.zip")
            metadata["training"][name] = {
                "seed": seed, "decisions": model.num_timesteps, "training_seconds": perf_counter() - start,
                "output_weight_l2_change": delta,
            }
            save_summary()
            print(f"Saved {name} at {model.num_timesteps} decisions", flush=True)
        finally:
            env.close()

    # The earlier run used this same holdout. Reuse frozen board features
    # between policies wherever they visit the same state.
    cache = imitation["EvaluationFeatureCache"](encoder)
    for name in ("imitation", *(f"ppo_{seed}" for seed in settings["seeds"])):
        loaded = MaskablePPO.load(args.out / f"{name}.zip", device="cpu")
        retention = imitation["imitation_metrics"](loaded.policy.action_net, validation)
        order = audit_candidate_order(loaded, order_cases)
        masks = affected[1]
        probes, _ = loaded.predict(affected[0].numpy(), action_masks=masks.numpy(), deterministic=True)
        metadata["results"][name] = {
            "teacher_agreement": retention, "order_audit": order,
            "affected_state_choices": probes.tolist(),
            "fights": source["evaluate_batched"](
                loaded, cache, eval_seeds, args.out / name, name, settings["eval_batch_size"],
            ),
        }
        save_summary()
        print(f"{name}: {order['action_flips']} order flips, attack on "
              f"{int((probes == affected[2].numpy()).sum())}/{len(probes)} disputed states", flush=True)


if __name__ == "__main__":
    main()
