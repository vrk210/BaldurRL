# BaldurRL

BaldurRL is a project for training an agent to play Baldur's Gate 3. In progress

## Simulator stages

M0 is the fixed 1v1 regression baseline. M1A varies one opponent's statistics. M1B has two opponents and target choice. M2 adds a one-use simplified Cleave. M3 controls two allies against two enemies. M4 is 2v3 with scaled enemies. See [M0 specification](docs/M0_SPEC.md) and [stage specifications](docs/STAGES_SPEC.md).

Train or evaluate by stage:

```bash
.venv/bin/python train.py --stage m1b --seed 0 --timesteps 200000 --save-dir runs/m1b_ppo_s0
.venv/bin/python -m evaluation.evaluate --stage m1b --agent heuristic --seed-start 3000 --episodes 1000 --trace-dir runs/m1b_heldout/heuristic
```

The M1A, M1B, and M2 baseline training reward is terminal win/loss. M2 also supports an isolated `--reward damage` training experiment after the terminal baseline is established. Evaluation reports combat outcomes on explicit environment seeds.

Evaluate rollout planning with a fixed heuristic or PPO continuation policy:

```bash
.venv/bin/python -m evaluation.evaluate --stage m4 --agent rollout --rollout-policy heuristic --rollouts-per-action 32 --agent-seed 0 --seed-start 3000 --episodes 10
.venv/bin/python -m evaluation.evaluate --stage m4 --agent rollout --rollout-policy ppo --model runs/m4_ppo_s0/final_model.zip --rollouts-per-action 32 --agent-seed 0 --seed-start 3000 --episodes 10
```

The default budget runs 32 complete independent simulated episodes per legal
action at every decision. It chooses the highest estimated win probability and
uses seeds independent of actual combat rolls. See [rollout planning](docs/ROLLOUT_PLANNING.md)
for the simulation API, continuation-policy factories, diagnostics, and cost.

## Local model policy

The Ollama policy supports M0 through M4. It sends the stage's named observation
fields and legal action IDs to a local model, including the target slots and
active-ally index where applicable. The policy validates the returned index
against the mask. A forced move skips inference, and a failed request or invalid
reply uses the stage's heuristic. Decision traces record the source, request time,
and any fallback reason. For Qwen2.5-1.5B, when a targeted attack and End Turn
are the only legal moves, the prompt lists End Turn first and the attack
second, following the [decision replay](reports/m4_heldout_3000_3999.md#why-qwen-passed-with-an-attack-available).

With [Ollama](https://docs.ollama.com/cli) listening on `127.0.0.1:11434`, pull
the default model with `ollama pull qwen2.5:1.5b`. To evaluate one seeded fight:

```bash
.venv/bin/python -m evaluation.evaluate --stage m4 --agent ollama --episodes 1 --seed-start 3000 --trace-dir runs/m4_ollama
```

Use `--ollama-model` to select a different locally installed model. The Python
adapter uses the standard library for the HTTP request.

## Reproducing model experiments

For the experiment rationale and examples of the prompts, action masks, and
supervised labels, see the [M4 policy experiments guide](docs/M4_POLICY_EXPERIMENTS.md).

The [M2 smoke test](reports/m2_ppo_1m_followup.md#frozen-qwen-policy-head-smoke-test)
and [M4 results](reports/m4_heldout_3000_3999.md#masked-ppo-with-grouped-m4-json)
record the original runs on simulator revision `4060b68`. Run the commands
below from the repository root. Use a Python 3.11 environment with NumPy,
Gymnasium, PyTorch, Stable-Baselines3, and SB3 Contrib. The M4 training
runners used PyTorch 2.14.0, SB3 and SB3 Contrib 2.9.0, and Transformers
5.13.1. Set `QWEN_SNAPSHOT` to a local copy of
`Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4c`.
The reported training used Apple MPS. The initial runners also accept
`--device cuda` or `--device cpu`. CPU uses BF16.

```bash
source .venv/bin/activate
M4_RUNS=runs/m4_grouped_masked_ppo

python -m experiments.qwen_m2_pilot --model "$QWEN_SNAPSHOT" --out runs/qwen_masked_ppo_pilot/m2_s7
python train.py --stage m4 --seed 2 --timesteps 1000000 --save-dir runs/m4_ppo_1m_s2

python -m experiments.m4.train_grouped --model "$QWEN_SNAPSHOT" --out "$M4_RUNS/fp16_m4"
python -m experiments.m4.warm_start --prior-run "$M4_RUNS/fp16_m4" --out "$M4_RUNS/warm_start_m4"
python -m experiments.m4.continue_seed_streams --prior-run "$M4_RUNS/warm_start_m4" --out "$M4_RUNS/continued_seed_streams_m4"
python -m experiments.m4.permutation_invariant.run --reference "$M4_RUNS/warm_start_m4" --out "$M4_RUNS/permutation_invariant/pilot"

python -m experiments.m4.double_dqn --mode compact --out runs/m4_double_dqn/compact
python -m experiments.m4.double_dqn --mode qwen --reference "$M4_RUNS/warm_start_m4" --out runs/m4_double_dqn/qwen
```

Use fresh output directories. The warm-start runner generates its own expert
demonstrations from the seeded heuristic. The shared-scorer runner uses a
[seven-state regression fixture](experiments/m4/permutation_invariant/attack_vs_end_turn.json)
from the original continuation audit to check the attack-versus-End-Turn
failure alongside the generated validation examples.

The M4 diagnostics consume the run outputs above:

```bash
python -m experiments.m4.audit_decisions "$M4_RUNS/fp16_m4"
python -m experiments.m4.replay_targeting "$M4_RUNS/fp16_m4"
python -m experiments.m4.audit_continuation "$M4_RUNS/continued_seed_streams_m4" --mode rollout
python -m experiments.m4.audit_continuation "$M4_RUNS/continued_seed_streams_m4" --mode order
```

For the [Ollama format comparison](reports/m4_heldout_3000_3999.md#fresh-m4-json-and-checkpoint-pilot),
install the Q4 and FP16 model tags listed in [the format runner](experiments/ollama/format_pilot.py)
and run `python -m experiments.ollama.format_pilot`. Pass its printed run
directory to `experiments.ollama.audit_format_pilot` and
`experiments.ollama.order_probe` via `python -m`. Passing that same directory
to `format_pilot` adds the optional 3B arm. The earlier turn-choice and
activation replay scripts in `experiments/ollama/` consume the original pilot
traces identified in the M4 report. They use the preserved prior adapter to
recreate the original prompt. The activation replay used Transformers
4.57.6 and the optional `gguf` package. Run metadata, checkpoints, and full
traces stay under ignored `runs/` directories.

## Inspecting decisions

Evaluate a saved policy on a fresh seed range and write a run card plus one JSONL trace per episode:

```bash
.venv/bin/python -m evaluation.evaluate --agent heuristic --seed-start 3000 --episodes 1000 --trace-dir runs/heldout/heuristic
.venv/bin/python -m evaluation.evaluate --agent ppo --model runs/m0_ppo_s0/final_model.zip --seed-start 3000 --episodes 1000 --trace-dir runs/heldout/ppo
```

`run_card.json` lists loss seeds and summary metrics. `episodes.jsonl` records observations, masks, actions, rolls, and resulting states for each fight. Use the same seed range for policies being compared, and keep that range separate from seeds used to select a PPO checkpoint.

Compare two run cards to list seeds where either policy lost and the first decision where their traces diverged:

```bash
.venv/bin/python -m evaluation.compare runs/heldout/heuristic/run_card.json runs/heldout/ppo/run_card.json --output runs/heldout/comparison.json
```

After that first divergence, the policies may consume random rolls in a different order, even when they share an episode seed.
