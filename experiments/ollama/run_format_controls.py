"""Run format controls on the same sampled decisions as run_probe.py."""

import json
import random
import shutil
import sys
from pathlib import Path

from experiments.ollama import previous_ollama_policy
from experiments.ollama.previous_ollama_policy import OllamaPolicy
from experiments.ollama.run_probe import change, file_digest, get_original_payload, invoke, server_get


FORMAT_REMINDER = (
    " The observation fields are named and use numeric values. The action choices appear in "
    "a separate list with a name and an ID. Read the current observation and listed choices, "
    "then send a single JSON object containing one of the listed IDs."
)
EXTRA_VARIANTS = ("format_reminder", "reverse_and_swap")


def main(directory):
    metadata = json.loads((directory / "setup.json").read_text())
    cases = metadata["cases"]
    completed = (directory / "responses.jsonl").read_text().splitlines()
    assert len(completed) == len(cases) * len(metadata["variants"])
    model = metadata["model"]
    assert server_get("version")["version"] == metadata["ollama_version"]
    assert any(item["name"] == model and item["digest"] == metadata["model_digest"]
               for item in server_get("tags")["models"])
    assert file_digest(Path(previous_ollama_policy.__file__)) == metadata["adapter_sha256"]
    policies = {stage: OllamaPolicy(model, stage=stage) for stage in ("m2", "m3", "m4")}
    jobs = [(case, variant) for case in cases for variant in EXTRA_VARIANTS]
    random.Random(metadata["request_order_seed"] + 1).shuffle(jobs)
    shutil.copy2(__file__, directory / "run_format_controls.py")
    with (directory / "format_controls.jsonl").open("x", buffering=1) as handle:
        for index, (case, variant) in enumerate(jobs, start=1):
            original = get_original_payload(policies[case["stage"]], case)
            if variant == "format_reminder":
                payload, decode = change(original, case, "original")
                payload["messages"][0]["content"] += FORMAT_REMINDER
            else:
                payload, decode = change(original, case, "swap_action_ids")
                user = payload["messages"][1]
                prompt = json.loads(user["content"])
                prompt["legal_actions"].reverse()
                user["content"] = json.dumps(prompt)
            result = invoke(payload, decode)
            handle.write(json.dumps({"case_id": case["case_id"], "variant": variant, **result}) + "\n")
            if index % len(cases) == 0:
                print(f"{index}/{len(jobs)} format controls replayed", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
