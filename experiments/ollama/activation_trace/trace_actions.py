"""Trace choice margins in ordinary and reversed BaldurRL prompts."""

import hashlib
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.ollama import previous_ollama_policy


def choice_rows(probe_path):
    metadata = json.loads((probe_path / "setup.json").read_text())
    previous_code = Path(previous_ollama_policy.__file__)
    assert hashlib.sha256(previous_code.read_bytes()).hexdigest() == metadata["adapter_sha256"]
    rows = [json.loads(line) for line in (probe_path / "responses.jsonl").read_text().splitlines()]
    by_case = {(row["case_id"], row["variant"]): row for row in rows}
    stage_fields = {}
    for stage in ("m2", "m3", "m4"):
        card_path = probe_path.parent / stage / "ollama/run_card.json"
        stage_fields[stage] = json.loads(card_path.read_text())
    cases = []
    for stage in stage_fields:
        stage_cases = [case for case in metadata["cases"] if case["stage"] == stage]
        passes = [case for case in stage_cases if case["group"] == "previous_pass"]
        controls = [case for case in stage_cases if case["group"] == "previous_attack"]
        for case in [*passes[:2], controls[0]]:
            original = by_case[case["case_id"], "original"]
            reversed_order = by_case[case["case_id"], "reverse_options"]
            card = stage_fields[stage]
            case["observation_fields"] = card["observation_fields"]
            case["action_names"] = card["action_names"]
            case["served_choices"] = [original["choice"], reversed_order["choice"]]
            original_prefix = re.match(r'^\{"action_id":\s*', original["content"])
            reversed_prefix = re.match(r'^\{"action_id":\s*', reversed_order["content"])
            assert original_prefix and reversed_prefix and original_prefix[0] == reversed_prefix[0]
            case["answer_prefix"] = original_prefix[0]
            cases.append(case)
    return cases, previous_code


def prior_system(previous_code, stage):
    import importlib.util

    spec = importlib.util.spec_from_file_location("previous_ollama_policy", previous_code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OllamaPolicy(stage=stage)._instructions


def token_inputs(tokenizer, case, previous_code):
    state = dict(zip(case["observation_fields"], case["observation"], strict=True))
    legal = [i for i, allowed in enumerate(case["action_mask"]) if allowed]
    actions = [{"action_id": i, "name": case["action_names"][i]} for i in legal]
    assert len(actions) == 2 and actions[0]["name"].startswith("ATTACK_ENEMY_") and actions[1]["name"] == "END_TURN"
    system = prior_system(previous_code, case["stage"])

    def render(option_list):
        user = json.dumps({"state": state, "legal_actions": option_list})
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n{case['answer_prefix']}")

    prompts = [render(actions), render(actions[::-1])]
    tokenized = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    decision_ids = []
    for action in legal:
        full = tokenizer.encode(prompts[0] + str(action) + "}", add_special_tokens=False)
        assert full[:len(tokenized[0])] == tokenized[0], (full[-10:], tokenized[0][-10:])
        token_id = full[len(tokenized[0])]
        assert tokenizer.decode([token_id]) == str(action)
        decision_ids.append(token_id)
    return tokenized, decision_ids


@contextmanager
def register_hooks(hooks):
    handles = [module.register_forward_hook(hook) for module, hook in hooks]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def tensor_output(output):
    return output[0] if isinstance(output, tuple) else output


def capture_vector(destination, key):
    def capture(module, args, output):
        destination[key] = tensor_output(output)[0, -1].detach().clone()
    return capture


def replace_vector(donor):
    def transplant(module, args, output):
        patched = tensor_output(output).clone()
        patched[0, -1] = donor
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched
    return transplant


@torch.inference_mode()
def run(model, tokens, projection, device, hooks=()):
    with register_hooks(hooks):
        result = model.model(input_ids=torch.tensor([tokens], device=device), use_cache=False)
        final_token = result.last_hidden_state[0, -1].float()
        return float(final_token.dot(projection).item())


def capture_run(model, tokens, projection, device):
    values = {}
    layers = model.model.layers
    hooks = [(model.model.embed_tokens, capture_vector(values, ("residual", 0)))]
    for layer_number, layer in enumerate(layers, start=1):
        hooks.extend((
            (layer, capture_vector(values, ("residual", layer_number))),
            (layer.self_attn, capture_vector(values, ("attention", layer_number))),
            (layer.mlp, capture_vector(values, ("mlp", layer_number))),
        ))
    margin = run(model, tokens, projection, device, hooks)
    return margin, values


def weight_contributions(model, values, projection):
    layers = len(model.model.layers)
    last = values[("residual", layers)].float()
    norm = model.model.norm
    # The final RMS denominator is shared by all contributions for this forward pass.
    denominator = (last.square().mean() + norm.variance_epsilon).sqrt()
    direction = norm.weight.float() * projection / denominator
    contributions = {f"{kind}:{index}": float(vector.float().dot(direction).item())
                     for (kind, index), vector in values.items() if kind != "residual" or index == 0}
    return contributions


def main(probe_path, model_path, output_file, baseline_only=False, original_checkpoint=False):
    torch.set_num_threads(5)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    checkpoint_name = "original checkpoint" if original_checkpoint else "served GGUF"
    print(f"Loading {checkpoint_name} through Transformers on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), gguf_file="served.gguf", local_files_only=True)
    weight_options = {} if original_checkpoint else {"gguf_file": "served.gguf"}
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), **weight_options, dtype=torch.float16,
        attn_implementation="sdpa", local_files_only=True,
    ).eval().to(device)
    print(f"Loaded {len(model.model.layers)} blocks", flush=True)
    cases, previous_code = choice_rows(probe_path)
    measurements = []
    for case in cases:
        tokenized, decision_ids = token_inputs(tokenizer, case, previous_code)
        assert len(tokenized[0]) == len(tokenized[1])
        projection = model.lm_head.weight[decision_ids[0]].float() - model.lm_head.weight[decision_ids[1]].float()
        original_margin, original_vectors = capture_run(model, tokenized[0], projection, device)
        reversed_margin, reversed_vectors = capture_run(model, tokenized[1], projection, device)
        record = {
            "case_id": case["case_id"], "stage": case["stage"], "seed": case["episode_seed"],
            "group": case["group"], "served_choices": case["served_choices"], "margins": [original_margin, reversed_margin],
            "decision_token_ids": decision_ids, "token_count": len(tokenized[0]),
            "original_weight_projection": weight_contributions(model, original_vectors, projection),
            "reversed_weight_projection": weight_contributions(model, reversed_vectors, projection),
        }
        print(f"Case {case['case_id']} {case['stage']}: attack margins {original_margin:.3f} → {reversed_margin:.3f}", flush=True)
        measurements.append(record)
        should_patch = (
            not baseline_only and case["group"] == "previous_pass"
            and original_margin < 0 < reversed_margin
            and not any(other.get("patches") and other["stage"] == case["stage"] for other in measurements[:-1])
        )
        if should_patch:
            layers = model.model.layers
            points = (4, 8, 12, 16, 20, 24, 26, len(layers))
            patches = {}
            for point in dict.fromkeys(points):
                layer = layers[point - 1]
                patches[point] = {
                    "reversed_into_original": run(
                        model, tokenized[0], projection, device,
                        [(layer, replace_vector(reversed_vectors[("residual", point)]))],
                    ),
                    "original_into_reversed": run(
                        model, tokenized[1], projection, device,
                        [(layer, replace_vector(original_vectors[("residual", point)]))],
                    ),
                }
            record["patches"] = patches
            record["self_patch_control"] = run(
                model, tokenized[0], projection, device,
                [(layers[15], replace_vector(original_vectors[("residual", 16)]))],
            )
            print(f"Case {case['case_id']} patches: {patches}", flush=True)
    metadata = {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": device, "dtype": str(model.dtype),
        "weight_source": "original_checkpoint" if original_checkpoint else "served_gguf",
        "weight_file_sha256": (model_path / ("model.safetensors" if original_checkpoint else "served.gguf")).resolve().name.removeprefix("sha256-"),
        "probe_path": str(probe_path), "measurements": measurements,
    }
    output_file.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]),
         "--baseline-only" in sys.argv[4:], "--original-checkpoint" in sys.argv[4:])
