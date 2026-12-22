"""Reverse the display order only, on fixed states from the fresh M4 pilot."""

import copy
import io
import json
import random
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from agents.ollama_policy import OllamaPolicy
from experiments.ollama.format_pilot import MODEL_Q4, api, grouped_payload


ORDER_SEED = 24024


def select_cases(root):
    directory = root / "flat_q4"
    card = json.loads((directory / "run_card.json").read_text())
    labels = card["action_names"]
    cases = []

    def is_binary(step):
        legal = [name for name, allowed in zip(labels, step["action_mask"], strict=True) if allowed]
        return len(legal) == 2 and legal[-1] == "END_TURN" and legal[0].startswith("ATTACK_ENEMY_")

    for line in (directory / card["trace_file"]).read_text().splitlines():
        episode = json.loads(line)
        steps = episode["steps"]
        if len(steps) < 2:
            continue
        later = [index for index, step in enumerate(steps) if index and sum(step["action_mask"]) > 1]
        binary = [index for index in later if is_binary(steps[index])]
        picks = [(0, "opening")]
        if binary:
            picks.append((binary[0], "attack_vs_end_turn"))
        elif later:
            picks.append((later[len(later) // 2], "later"))
        for index, group in picks:
            step = steps[index]
            assert sum(step["action_mask"]) > 1
            cases.append({
                "case_id": len(cases), "seed": episode["result"]["seed"], "step": index, "group": group,
                "observation": step["observation"], "mask": step["action_mask"], "sampled_action": step["action_index"],
            })
    return labels, cases


def exact_request(policy, case):
    captured = []
    answer = json.dumps({"action_id": case["sampled_action"]})
    envelope = json.dumps({"message": {"content": answer}}).encode()

    def capture(request, *, timeout):
        captured.append(json.loads(request.data))
        return io.BytesIO(envelope)

    with patch("agents.ollama_policy.urlopen", capture):
        assert policy.choose_action(np.array(case["observation"], dtype=np.float32),
                                    np.array(case["mask"], dtype=bool)) == case["sampled_action"]
    payload, = captured
    return payload


def main(root):
    meta = json.loads((root / "benchmark.json").read_text())
    expected = meta["checkpoints"][MODEL_Q4]["digest"]
    assert any(item["name"] == MODEL_Q4 and item["digest"] == expected for item in api("tags")["models"])
    labels, cases = select_cases(root)
    output = root / "order_probe"
    output.mkdir()
    shutil.copy2(__file__, output / "order_probe.py")
    (output / "cases.json").write_text(json.dumps({
        "seed": ORDER_SEED, "source": "../flat_q4/episodes.jsonl", "labels": labels, "cases": cases,
    }, indent=2) + "\n")
    policy = OllamaPolicy(MODEL_Q4, stage="m4")
    prompts = {case["case_id"]: exact_request(policy, case) for case in cases}
    jobs = [(case, format_name, reverse) for case in cases for format_name in ("flat", "grouped")
            for reverse in (False, True)]
    jobs.extend((case, fmt, False) for case in cases if case["group"] == "opening"
                for fmt in ("flat_semantic", "grouped_numeric"))
    random.Random(ORDER_SEED).shuffle(jobs)
    with (output / "responses.jsonl").open("w", buffering=1) as handle:
        for index, (case, format_name, reverse) in enumerate(jobs, start=1):
            payload = copy.deepcopy(prompts[case["case_id"]])
            numeric_decode = {
                action_id: action_id for action_id in payload["format"]["properties"]["action_id"]["enum"]
            }
            decode = numeric_decode
            if format_name == "grouped":
                decode = grouped_payload(payload)
            elif format_name == "flat_semantic":
                old_system = payload["messages"][0]["content"]
                old_state = json.loads(payload["messages"][1]["content"])["state"]
                decode = grouped_payload(payload)
                user = payload["messages"][1]
                grouped = json.loads(user["content"])
                grouped["state"] = old_state
                user["content"] = json.dumps(grouped)
                payload["messages"][0]["content"] = old_system.replace(
                    "ATTACK_ENEMY_N targets enemy slot N", "attack:enemy_N targets enemy slot N"
                ).replace("integer action_id", "string action_id")
            elif format_name == "grouped_numeric":
                numeric_format = payload["format"]
                numeric_format = copy.deepcopy(numeric_format)
                numeric_actions = json.loads(payload["messages"][1]["content"])["legal_actions"]
                grouped_payload(payload)
                user = payload["messages"][1]
                grouped = json.loads(user["content"])
                grouped["legal_actions"] = numeric_actions
                user["content"] = json.dumps(grouped)
                payload["format"] = numeric_format
                payload["messages"][0]["content"] = payload["messages"][0]["content"].replace(
                    "targets the enemy named in its target field",
                    "targets enemy_N when the action name is ATTACK_ENEMY_N"
                ).replace("string action_id", "integer action_id")
            if reverse:
                user = payload["messages"][1]
                body = json.loads(user["content"])
                body["legal_actions"].reverse()
                user["content"] = json.dumps(body)
            result = {"case_id": case["case_id"], "format": format_name, "reverse": reverse}
            try:
                response = api("chat", payload)
                action_id = json.loads(response["message"]["content"])["action_id"]
                action = decode[action_id]
                assert case["mask"][action]
                result.update({"action_id": action, "choice": labels[action]})
            except (OSError, ValueError, KeyError, TypeError) as error:
                result["error"] = str(error)
            handle.write(json.dumps(result) + "\n")
            if index % len(cases) == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} order probes completed", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
