"""Patch the candidate attention sublayer and two comparison sublayers."""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.ollama.activation_trace.trace_actions import (
    capture_run, choice_rows, replace_vector, run, token_inputs,
)


def main(probe, model_path, output):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(5)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), gguf_file="served.gguf", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), gguf_file="served.gguf", dtype=torch.float16,
        attn_implementation="sdpa", local_files_only=True,
    ).eval().to(device)
    cases, previous_code = choice_rows(probe)
    components = {
        ("attention", 23): model.model.layers[22].self_attn,
        ("attention", 24): model.model.layers[23].self_attn,
        ("mlp", 24): model.model.layers[23].mlp,
    }
    results = []
    for case in cases:
        if case["group"] != "previous_pass":
            continue
        tokens, ids = token_inputs(tokenizer, case, previous_code)
        projection = model.lm_head.weight[ids[0]].float() - model.lm_head.weight[ids[1]].float()
        original, original_vectors = capture_run(model, tokens[0], projection, device)
        reversed_order, reversed_vectors = capture_run(model, tokens[1], projection, device)
        assert original < 0 < reversed_order
        patches = {}
        for key, module in components.items():
            patches[":".join(map(str, key))] = [
                run(model, tokens[0], projection, device, [(module, replace_vector(reversed_vectors[key]))]),
                run(model, tokens[1], projection, device, [(module, replace_vector(original_vectors[key]))]),
            ]
        control = run(model, tokens[0], projection, device,
                      [(components[("attention", 24)], replace_vector(original_vectors[("attention", 24)]))])
        results.append({
            "case_id": case["case_id"], "stage": case["stage"],
            "margins": [original, reversed_order], "component_patches": patches, "self_patch": control,
        })
        print(case["case_id"], case["stage"], {key: [round(score, 3) for score in scores]
                                             for key, scores in patches.items()}, flush=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
