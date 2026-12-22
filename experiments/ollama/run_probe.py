"""Replay local-model decisions with one prompt or state change at a time."""

import copy
import hashlib
import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from unittest.mock import patch

import numpy as np

from experiments.ollama import previous_ollama_policy
from experiments.ollama.previous_ollama_policy import OllamaPolicy


BASE_URL = "http://127.0.0.1:11434"
SELECTION_SEED = 60727
ORDER_SEED = 60728
VARIANTS = (
    "original", "repeat_original", "reverse_options", "swap_action_ids", "live_enemy_slot_0",
    "enemy_hp_1", "turn_mechanics", "worked_example",
)
MECHANICS = (
    " The encounter continues until one side has no living fighters. END_TURN passes play "
    "and forfeits the active Fighter's unused Actions. Actions reset at the start of that "
    "Fighter's next turn. An attack can reduce the enemy's HP."
)
EXAMPLE = (
    " Example: the last enemy is alive and the active Fighter has one Action. When the "
    "choices are attacking that living enemy or ending the turn, choose the attack to "
    "damage the enemy before passing play."
)


def server_get(route):
    with urlopen(f"{BASE_URL}/api/{route}", timeout=5) as response:
        return json.load(response)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def collect_cases(root):
    selection = random.Random(SELECTION_SEED)
    selected = []
    for stage in ("m2", "m3", "m4"):
        run_dir = root / stage / "ollama"
        card = json.loads((run_dir / "run_card.json").read_text())
        groups = defaultdict(list)
        names = card["action_names"]
        end = names.index("END_TURN")
        for line in (run_dir / card["trace_file"]).read_text().splitlines():
            episode = json.loads(line)
            for step_index, step in enumerate(episode["steps"]):
                mask = step["action_mask"]
                legal = [index for index, flag in enumerate(mask) if flag]
                if len(legal) != 2 or legal[-1] != end or step["policy_decision"]["source"] != "model":
                    continue
                attack_name = names[legal[0]]
                if not attack_name.startswith("ATTACK_ENEMY_"):
                    continue
                slot = int(attack_name.rsplit("_", 1)[-1])
                if slot == 0:
                    continue
                tag = "previous_pass" if step["action_index"] == end else "previous_attack"
                groups[(slot, tag)].append({
                    "stage": stage,
                    "episode_seed": episode["result"]["seed"],
                    "decision_index": step_index,
                    "original_action_id": step["action_index"],
                    "group": tag,
                    "live_slot": slot,
                    "observation": step["observation"],
                    "action_mask": mask,
                })
        slots = (1, 2) if stage == "m4" else (1,)
        for slot in slots:
            for tag, count in (("previous_pass", 8 // len(slots)), ("previous_attack", 4 // len(slots))):
                candidates = groups[(slot, tag)].copy()
                selection.shuffle(candidates)
                diverse = {}
                for case in candidates:
                    diverse.setdefault(case["episode_seed"], case)
                picked = list(diverse.values())[:count]
                if len(picked) < count:
                    picked.extend([case for case in candidates if case not in picked][:count - len(picked)])
                assert len(picked) == count
                selected.extend(picked)
    return selected


def get_original_payload(policy, case):
    captured = []
    answer = json.dumps({"action_id": case["original_action_id"]})
    envelope = {"message": {"content": answer}}

    def capture(request, *, timeout):
        assert timeout == 30
        captured.append(json.loads(request.data))
        return io.BytesIO(json.dumps(envelope).encode("utf-8"))

    with patch.object(previous_ollama_policy, "urlopen", capture):
        chosen = policy.choose_action(np.array(case["observation"], dtype=np.float32),
                                      np.array(case["action_mask"], dtype=bool))
    assert chosen == case["original_action_id"]
    payload, = captured
    return payload


def change(original, case, variant):
    payload = copy.deepcopy(original)
    instruction, user = payload["messages"]
    prompt = json.loads(user["content"])
    actions = prompt["legal_actions"]
    attack, end_turn = actions
    assert attack["name"] == f"ATTACK_ENEMY_{case['live_slot']}"
    assert end_turn["name"] == "END_TURN"
    if variant == "reverse_options":
        actions.reverse()
    elif variant == "swap_action_ids":
        attack["action_id"], end_turn["action_id"] = end_turn["action_id"], attack["action_id"]
    elif variant == "live_enemy_slot_0":
        state = prompt["state"]
        target_slot = case["live_slot"]
        assert state["enemy_0_hp"] == 0 < state[f"enemy_{target_slot}_hp"]
        prefix = "enemy_0_"
        for key in state:
            if key.startswith(prefix):
                other_key = f"enemy_{target_slot}_{key[len(prefix):]}"
                state[key], state[other_key] = state[other_key], state[key]
        attack["name"] = "ATTACK_ENEMY_0"
    elif variant == "enemy_hp_1":
        prompt["state"][f"enemy_{case['live_slot']}_hp"] = 1.0
    elif variant == "turn_mechanics":
        instruction["content"] += MECHANICS
    elif variant == "worked_example":
        instruction["content"] += EXAMPLE
    if variant in {"reverse_options", "swap_action_ids", "live_enemy_slot_0", "enemy_hp_1"}:
        user["content"] = json.dumps(prompt)
    decode = {option["action_id"]: "attack" if option["name"].startswith("ATTACK_") else "end_turn"
              for option in actions}
    assert sorted(decode) == payload["format"]["properties"]["action_id"]["enum"]
    return payload, decode


def invoke(payload, decode):
    request = Request(
        f"{BASE_URL}/api/chat", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = perf_counter()
    try:
        with urlopen(request, timeout=30) as response:
            raw = json.load(response)
        content = raw["message"]["content"]
        parsed = json.loads(content)
        action_id = parsed["action_id"]
        if type(action_id) is not int or action_id not in decode:
            raise ValueError(f"Invalid action ID {action_id!r}")
        return {
            "content": content, "action_id": action_id, "choice": decode[action_id],
            "wall_ms": (perf_counter() - started) * 1000,
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"error": str(error), "wall_ms": (perf_counter() - started) * 1000}


def main(root):
    base_meta = json.loads((root / "benchmark.json").read_text())
    model = base_meta["ollama_model"]
    digest = next(item["digest"] for item in server_get("tags")["models"] if item["name"] == model)
    assert digest == base_meta["ollama_model_digest"]
    adapter_digest = file_digest(Path(previous_ollama_policy.__file__))
    assert adapter_digest == base_meta["code_sha256"]["agents/ollama_policy.py"]
    cases = collect_cases(root)
    for case_id, case in enumerate(cases):
        case["case_id"] = case_id
    directory = Path(tempfile.mkdtemp(prefix="turn_choice_probe.", dir=root))
    shutil.copy2(__file__, directory / "run_probe.py")
    version = server_get("version")["version"]
    metadata = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "adapter_sha256": adapter_digest, "source_benchmark": "../benchmark.json",
        "ollama_version": version, "model": model, "model_digest": digest,
        "selection_seed": SELECTION_SEED, "request_order_seed": ORDER_SEED,
        "variants": VARIANTS, "cases": cases,
    }
    (directory / "setup.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Probe directory: {directory}")
    policies = {stage: OllamaPolicy(model, stage=stage) for stage in ("m2", "m3", "m4")}
    jobs = [(case, variant) for case in cases for variant in VARIANTS]
    random.Random(ORDER_SEED).shuffle(jobs)
    with (directory / "responses.jsonl").open("w", buffering=1) as log:
        for index, (case, variant) in enumerate(jobs, start=1):
            payload = get_original_payload(policies[case["stage"]], case)
            payload, decode = change(payload, case, variant)
            result = invoke(payload, decode)
            log.write(json.dumps({"case_id": case["case_id"], "variant": variant, **result}) + "\n")
            if index % len(cases) == 0:
                print(f"{index}/{len(jobs)} decisions replayed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
