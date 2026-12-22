"""Run the matched M4 prompt-format and checkpoint pilot via the existing evaluator."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from unittest.mock import patch

from agents.heuristic_agent import make_heuristic_agent
from agents.ollama_policy import OllamaPolicy
from evaluation.evaluate import evaluate, write_run_card


BASE_URL = "http://127.0.0.1:11434"
SEEDS = list(range(24000, 24012))
MODEL_Q4 = "qwen2.5:1.5b"
MODEL_FP16 = "qwen2.5:1.5b-instruct-fp16"
MODEL_LARGER = "qwen2.5:3b-instruct-q4_K_M"
FIRST_ARMS = {
    "flat_q4": (MODEL_Q4, "flat"),
    "grouped_q4": (MODEL_Q4, "grouped"),
    "grouped_fp16": (MODEL_FP16, "grouped"),
}
LARGE_ARM = ("grouped_3b_q4", MODEL_LARGER, "grouped")


def api(route, payload=None, timeout=30):
    target = f"{BASE_URL}/api/{route}"
    if payload is not None:
        target = Request(target, data=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"})
    with urlopen(target, timeout=timeout) as response:
        return json.load(response)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def grouped_state(source):
    fields = {name: int(value) for name, value in source.items()}
    assert all(source[name] == value for name, value in fields.items())
    actor = fields.pop("active_actor_index")
    round_number = fields.pop("round_number")
    allies = []
    for slot in range(2):
        prefix = f"ally_{slot}"
        hp, actions, bonus, wind, surge, cleave = (
            fields.pop(f"{prefix}_{suffix}") for suffix in
            ("hp", "action_count", "bonus_action_count", "second_wind_count", "action_surge_count", "cleave_count")
        )
        allies.append({"id": prefix, "hp": hp, "actions": actions, "bonus_actions": bonus,
                       "second_wind_uses": wind, "action_surge_uses": surge, "cleave_uses": cleave})
    enemies = []
    for slot in range(3):
        prefix = f"enemy_{slot}"
        values = {suffix: fields.pop(f"{prefix}_{suffix}") for suffix in
                  ("hp", "max_hp", "ac", "attack_bonus", "damage_die_size", "damage_bonus")}
        enemies.append({"id": prefix, **values})
    assert not fields, fields
    return {"round_number": round_number, "active_ally": f"ally_{actor}", "allies": allies, "enemies": enemies}


def grouped_payload(payload):
    system, user = payload["messages"]
    original = json.loads(user["content"])
    actions = sorted(original["legal_actions"], key=lambda action: action["action_id"])
    if len(actions) == 2 and actions[0]["name"].startswith("ATTACK_ENEMY_") and actions[1]["name"] == "END_TURN":
        actions.reverse()
    choices, decode = [], {}
    for action in actions:
        name = action["name"].lower()
        if name.startswith("attack_enemy_"):
            target = name.removeprefix("attack_")
            action_id = f"attack:{target}"
            choice = {"action_id": action_id, "action": "attack", "target": target}
        else:
            action_id = name
            choice = {"action_id": action_id, "action": name}
        choices.append(choice)
        decode[action_id] = action["action_id"]
    state = grouped_state(original["state"])
    user["content"] = json.dumps({"state": state, "legal_actions": choices})
    system["content"] = (
        "You control the allied Fighters. Defeat all enemies with at least one ally alive. "
        "Attack spends one action and targets the enemy named in its target field. "
        "Second Wind heals the active Fighter. Action Surge grants the active Fighter one action. "
        "End Turn passes play to the next actor. active_ally identifies the acting ally. "
        "Cleave spends one action and attacks each living enemy separately for half damage on a hit. "
        "Choose one listed legal action and reply with a JSON object containing its string action_id."
    )
    payload["format"]["properties"]["action_id"] = {
        "type": "string", "enum": sorted(decode, key=decode.get),
    }
    return decode


def bridge(format_name, telemetry):
    def send(request, *, timeout):
        payload = json.loads(request.data)
        decode = None
        if format_name == "grouped":
            decode = grouped_payload(payload)
            request = Request(request.full_url, data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
        telemetry["requests"] += 1
        try:
            envelope = json.loads(raw)
        except (ValueError, TypeError):
            return io.BytesIO(raw)
        if not isinstance(envelope, dict):
            return io.BytesIO(raw)
        for key in ("prompt_eval_count", "eval_count"):
            value = envelope.get(key)
            if type(value) is int and value >= 0:
                telemetry[key] += value
                telemetry[f"{key}_reported"] += 1
        if decode is not None:
            try:
                content = json.loads(envelope["message"]["content"])
                candidate = content["action_id"]
                mapped = decode.get(candidate) if isinstance(candidate, str) else None
                envelope["message"]["content"] = json.dumps({"action_id": mapped})
            except (ValueError, KeyError, TypeError):
                return io.BytesIO(raw)
            raw = json.dumps(envelope).encode()
        return io.BytesIO(raw)

    return send


def checkpoint(model):
    entry = next(item for item in api("tags")["models"] if item["name"] == model)
    config = api("show", {"model": model})
    return {
        "digest": entry["digest"], "size_bytes": entry["size"],
        "details": entry["details"], "template": config.get("template"),
        "parameters": config.get("parameters"),
    }


def write_metadata(root, metadata):
    (root / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def run_arm(root, metadata, name, model, format_name):
    print(f"Starting {name} on {len(SEEDS)} matched M4 seeds", flush=True)
    output = root / name
    assert not output.exists(), output
    stats = {"requests": 0, "prompt_eval_count": 0, "prompt_eval_count_reported": 0,
             "eval_count": 0, "eval_count_reported": 0}
    start = perf_counter()
    if model is None:
        summary = evaluate(make_heuristic_agent("m4"), SEEDS, output / "episodes.jsonl", stage="m4")
        policy_name, ollama_settings = "heuristic", None
    else:
        policy = OllamaPolicy(model, stage="m4")
        with patch("agents.ollama_policy.urlopen", bridge(format_name, stats)):
            summary = evaluate(policy, SEEDS, output / "episodes.jsonl", stage="m4")
        policy_name = "ollama"
        ollama_settings = {"model": model, "timeout_seconds": policy.timeout_seconds, "format": format_name}
    write_run_card(output / "run_card.json", policy=policy_name, summary=summary, stage="m4",
                   trace_file="episodes.jsonl", ollama_settings=ollama_settings)
    wall = perf_counter() - start
    metadata["results"][name] = {"model": model, "format": format_name, "wins": summary.wins,
                                 "wall_seconds": wall, "telemetry": stats}
    write_metadata(root, metadata)
    print(f"{name}: {summary.wins}/{len(SEEDS)} wins, {summary.truncations} truncations in {wall:.1f}s", flush=True)


def main():
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
        metadata = json.loads((root / "benchmark.json").read_text())
        name, model, format_name = LARGE_ARM
        assert metadata["episode_seeds"] == SEEDS
        metadata["checkpoints"][model] = checkpoint(model)
        run_arm(root, metadata, name, model, format_name)
        return

    checkpoints = {model: checkpoint(model) for model in (MODEL_Q4, MODEL_FP16)}
    assert checkpoints[MODEL_Q4]["details"]["quantization_level"] == "Q4_K_M"
    assert checkpoints[MODEL_FP16]["details"]["quantization_level"] == "F16"
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="m4_format_checkpoint.", dir=runs))
    shutil.copy2(__file__, root / "pilot.py")
    metadata = {
        "stage": "m4", "episode_seeds": SEEDS, "temperature": 0,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "code_sha256": {path: digest(path) for path in ("agents/ollama_policy.py", "evaluation/evaluate.py")},
        "runner_sha256": digest(__file__), "ollama_version": api("version")["version"],
        "checkpoints": checkpoints, "results": {},
    }
    write_metadata(root, metadata)
    print(f"Pilot directory: {root}", flush=True)
    run_arm(root, metadata, "heuristic", None, None)
    for name, (model, format_name) in FIRST_ARMS.items():
        run_arm(root, metadata, name, model, format_name)


if __name__ == "__main__":
    main()
