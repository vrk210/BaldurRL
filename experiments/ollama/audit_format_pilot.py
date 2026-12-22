import json
import sys
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, quantiles


def assert_finite(value):
    if type(value) is float:
        assert isfinite(value), value
    elif isinstance(value, list):
        for item in value:
            assert_finite(item)
    elif isinstance(value, dict):
        for item in value.values():
            assert_finite(item)


def audit_arm(root, metadata, name):
    server_meta = metadata["results"][name]
    output = root / name
    card = json.loads((output / "run_card.json").read_text())
    episodes = [json.loads(line) for line in (output / card["trace_file"]).read_text().splitlines()]
    seeds = metadata["episode_seeds"]
    assert card["stage"] == "m4" and card["episode_seeds"] == seeds
    assert [episode["result"]["seed"] for episode in episodes] == seeds
    assert server_meta["wins"] == card["summary"]["wins"] == sum(ep["result"]["won"] for ep in episodes)
    assert card["summary"]["truncations"] == sum(ep["result"]["truncated"] for ep in episodes)
    assert card["summary"]["losses"] == sum(ep["result"]["lost"] for ep in episodes)
    assert_finite(card)
    assert_finite(episodes)
    labels = card["action_names"]
    fields = card["observation_fields"]
    attack_indices = [index for index, label in enumerate(labels) if label.startswith("ATTACK_")]
    assert attack_indices == [0, 1, 2]
    counts = Counter()
    sources = Counter()
    latencies = []
    fallback_reasons = Counter()
    for episode in episodes:
        steps = episode["steps"]
        assert steps and (steps[-1]["terminated"] or steps[-1]["truncated"])
        for previous, after in zip(steps, steps[1:]):
            assert not (previous["terminated"] or previous["truncated"])
            assert previous["next_observation"] == after["observation"]
        for step in steps:
            assert len(step["observation"]) == len(fields)
            assert len(step["action_mask"]) == len(labels)
            assert step["action_mask"][step["action_index"]] and labels[step["action_index"]] == step["action"]
            possible = [i for i in attack_indices if step["action_mask"][i]]
            if possible:
                counts["attack_opportunities"] += 1
                if step["action"] == "END_TURN":
                    counts["skipped_attacks"] += 1
                if step["action_index"] in possible and len(possible) > 1:
                    counts["target_choices"] += 1
                    state = dict(zip(fields, step["observation"], strict=True))
                    counts["selected_lowest_hp"] += (
                        state[f"enemy_{step['action_index']}_hp"] == min(state[f"enemy_{i}_hp"] for i in possible)
                    )
                if sum(step["action_mask"]) == 2 and len(possible) == 1 and step["action_mask"][-1]:
                    counts["binary_opportunities"] += 1
                    counts["binary_passes"] += step["action"] == "END_TURN"
            if name != "heuristic":
                diag = step["policy_decision"]
                sources[diag["source"]] += 1
                assert diag["source"] in ("model", "forced", "heuristic_fallback")
                assert (diag["source"] == "forced") == (sum(step["action_mask"]) == 1)
                if diag["request_ms"] is not None:
                    latencies.append(diag["request_ms"])
                if diag["fallback_reason"]:
                    fallback_reasons[diag["fallback_reason"]] += 1
    telemetry = server_meta["telemetry"]
    stats = {
        "wins": card["summary"]["wins"], "truncations": card["summary"]["truncations"],
        "mean_rounds": round(card["summary"]["mean_rounds"], 2),
        "mean_final_ally_hp": round(card["summary"]["mean_fighter_hp"], 2),
        "cleave_usage": card["summary"]["cleave_use_rate"],
        "second_wind_usage": card["summary"]["second_wind_use_rate"],
        **dict(counts), "sources": dict(sources), "fallbacks": dict(fallback_reasons),
    }
    if latencies:
        stats["p95_ms"] = round(quantiles(latencies, n=100, method="inclusive")[94])
        stats["mean_prompt_tokens"] = round(telemetry["prompt_eval_count"] / telemetry["prompt_eval_count_reported"])
        stats["mean_response_tokens"] = round(telemetry["eval_count"] / telemetry["eval_count_reported"])
    return stats, episodes


def paired(first, second):
    counts = Counter()
    for old, new in zip(first, second, strict=True):
        assert old["result"]["seed"] == new["result"]["seed"]
        before, after = old["steps"][0], new["steps"][0]
        assert before["observation"] == after["observation"] and before["action_mask"] == after["action_mask"]
        prior_won, next_won = old["result"]["won"], new["result"]["won"]
        counts[f"{int(prior_won)}→{int(next_won)}"] += 1
    return dict(counts)


def audit_probe(root):
    directory = root / "order_probe"
    case_meta = json.loads((directory / "cases.json").read_text())
    labels = case_meta["labels"]
    cases = case_meta["cases"]
    rows = [json.loads(line) for line in (directory / "responses.jsonl").read_text().splitlines()]
    opening = [case for case in cases if case["group"] == "opening"]
    assert len(rows) == 4 * len(cases) + 2 * len(opening)
    index = {(row["case_id"], row["format"], row["reverse"]): row for row in rows}
    assert len(index) == len(rows)
    counts = {}
    for format_name in ("flat", "grouped"):
        by_group = Counter(case["group"] for case in cases)
        changed = Counter()
        frequencies = Counter()
        for case in cases:
            first, second = (index[(case["case_id"], format_name, order)] for order in (False, True))
            if "error" in first or "error" in second:
                frequencies["errors"] += sum("error" in row for row in (first, second))
                by_group[case["group"]] -= 1
                continue
            for row in (first, second):
                assert case["mask"][row["action_id"]] and labels[row["action_id"]] == row["choice"]
            if first["action_id"] != second["action_id"]:
                changed[case["group"]] += 1
                frequencies[(first["choice"], second["choice"])] += 1
        result = {"tested": dict(by_group), "flips": dict(changed), "counts": dict(frequencies)}
        counts[format_name] = result
    counts["opening_encoding_controls"] = {
        fmt: dict(Counter(index[(case["case_id"], fmt, False)].get("choice", "error") for case in opening))
        for fmt in ("flat", "flat_semantic", "grouped_numeric", "grouped")
    }
    return counts


def main(root):
    metadata = json.loads((root / "benchmark.json").read_text())
    audited = {name: audit_arm(root, metadata, name) for name in metadata["results"]}
    for name, (stats, episodes) in audited.items():
        print(name, stats)
    pairs = [("flat_q4", "grouped_q4"), ("grouped_q4", "grouped_fp16"),
             ("grouped_q4", "grouped_3b_q4"), ("heuristic", "grouped_fp16"),
             ("heuristic", "grouped_3b_q4")]
    for first, second in pairs:
        if first in audited and second in audited:
            print(first, "vs", second, paired(audited[first][1], audited[second][1]))
    if (root / "order_probe/responses.jsonl").is_file():
        for fmt, stats in audit_probe(root).items():
            print("order probe", fmt, stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
