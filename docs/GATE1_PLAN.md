# Gate 1 plan: decision grader and tiny pretraining

**Temporary working plan, 2026-12-23. Delete this file (and its branch) once both
pieces below have landed or been archived.** It expands Gate 1 items 1–2 of the
[small-model plan](https://github.com/vrk210/BaldurRL/blob/docs/small-model-plan/docs/SMALL_MODEL_PLAN.md#gate-1-the-simulator-ml-loop-on-the-mac)
(PR #19). Labels as there: **Proposed** needs the owner's confirmation;
**Estimate** is arithmetic or judgment, not a measurement.

Two pieces, in order:

1. **The decision grader**: outcome work, merges to `main`.
2. **Tiny pretraining**: exploration on `explore/tiny-pretraining`; its code
   doesn't merge, and it uses the grader.

Both run on the Mac with what's installed (torch with MPS, gymnasium,
sb3_contrib); neither needs a model download.

## Owner decisions needed

1. Confirm the grader's outcome (below).
2. Confirm the seed reservations (below). Under AGENTS.md they go in first, as a
   seeds-only PR that skips review.
3. Confirm the pretraining hypothesis and its decision rule before it runs.
4. Fixed-state grading (step 4 of the grader) in the first grader PR, or a second
   one? *Proposed:* a second PR, so the first is small.

## Seed reservations

*Proposed*, all in the free gap 240000–299999 (`python -m evaluation.seeds`):

| Range | Status | Use |
|---|---|---|
| 240000–240999 | reserved | Grader development and method checks, M2 and M4 |
| 241000–241999 | reserved | Fixed decision-state sets for Gate 1, M2 and M4 |
| 242000–243999 | reserved | Gate 1 selection: checkpoints and configurations, by paired outcomes |
| 244000–245999 | frozen | Gate 1 final test: each Gate 1 comparison uses it once |
| 250000–289999 | reserved | Tiny pretraining: pretraining corpus |
| 290000–294999 | reserved | Tiny pretraining: fine-tuning labels |

## 1. The decision grader

### What exists

- Paired win rates: [evaluation/paired.py](../evaluation/paired.py) and
  per-seed runs in [evaluation/planning_eval.py](../evaluation/planning_eval.py).
- Exact M2 action values: `ExpectimaxAgent("m2", depth=None, always_search=True)`
  ([agents/expectimax_agent.py](../agents/expectimax_agent.py)); after each
  `choose_action`, `last_diagnostics` holds every legal action's value. It
  already agrees with the independent oracle
  ([tests/test_expectimax_agent.py](../tests/test_expectimax_agent.py) against
  [tests/m2_oracle.py](../tests/m2_oracle.py)).
- Prior art: history entries H6 and H10 measured M2 regret per episode with a
  throwaway script (`runs/m2_exact_optimum_9000_13999/m2_regret.py`, scored
  against H6's DP solver). It never reached the repository.
- The M4 planner's best leaf, V1, survives only in the archive:
  `~/BaldurRL-archive/planning-scale/runs/value/v1_outcome.npz`, a copy of H10's
  final leaf. Do not delete it in the disk cleanup.

### Outcome

*Proposed:*

- **What is true afterwards:** one command grades a policy decision by decision.
  For each decision on the policy's own trajectories it records the gap between
  the best legal action's value and the chosen action's value. M2 uses exact
  values. M4 uses the depth-2 planner with the V1 leaf, reported as a
  planner-estimated gap, not regret. Output: per-seed rows (summed gap, decision
  count, mistakes, win) for pairing, a breakdown by action, and the costliest
  mistakes (as in `m2_regret.py`: "ATTACK_1 → CLEAVE").
- **Why it matters:** every Gate 1 comparison (the Qwen arms, SFT, GRPO, grading
  the teacher) needs a finer measure than wins over 24 fights. On M2 the summed
  exact gap along a policy's trajectory is an unbiased estimate of its
  per-episode regret (the performance-difference lemma), so far fewer episodes
  separate two policies.
- **How we will know:**
  1. It reproduces the recorded M2 numbers on the same (already used) seeds:
     heuristic 0.0594 per episode on 9000–9999 (H10) and 0.0561 on 9000–9399
     (H6), and PPO 1M seed 2 0.0162 on 9000–9399 (H6). The policies are
     deterministic, so the match should be exact to float precision.
  2. The exact planner grades itself at zero gap on M2; the depth-2 planner
     grades itself at zero on M4.
  3. On M4 the ranking by gap matches the recorded ranking by win rate: threat-aware
     ahead of the stage heuristic, both ahead of random.
  4. A policy compared with itself through `evaluation/paired.py` shows no
     difference.
- **What the code looks like:** one module, `evaluation/decision_regret.py`, with
  a CLI in the style of `planning_eval.py` (seeds split into chunks, workers,
  JSON out to `runs/`), reusing `make_policy` and `make_leaf`. One test against
  the independent oracle: on a few M2 seeds, the heuristic's gaps computed from
  `m2_oracle.solve`'s Q equal the grader's. An inventory row in ARCHITECTURE.md.
  No RESULTS.md entry until a decision rests on it.

### Steps

1. Reserve the seeds (separate PR).
2. Write the grader: play the graded policy; at each decision, run a reference
   `ExpectimaxAgent` on the same observation and mask, read the action values
   from `last_diagnostics`, record the gap. **Pitfall:** the reference agent's
   per-turn cache follows its own choices, not the graded policy's, so it must be
   rebuilt (or its turn state reset) for every graded decision. Check a sample
   against a fresh agent per decision.
3. Run checks 1–4, pilot timing on 10 seeds per stage, then the PR.
4. *Proposed second PR:* fixed-state grading. Store observations and masks
   reached by a reference mix of policies on 241000–241999 once; grade any
   policy on exactly those states. Needed for LLM policies and the teacher pilot,
   where playing whole episodes costs time or money. It measures decision
   quality on shared states, not per-episode regret.

### Cost

*Estimate.* M2 exact search per decision is unmeasured (the pilot sets it). M4
depth 2 with V1 took about 299 ms per decision in H10; 1,000 episodes at about
15 decisions each is about 75 CPU-minutes, about 15 minutes on 5 workers.

## 2. Tiny pretraining (exploration)

### Hypothesis

Next-token pretraining on simulator combat text lets a tiny transformer learn
M2/M4 action choice from fewer labels, and transfer better to encounters outside
its fine-tuning data, than the same architecture trained from random weights.

### Design

*Proposed.*

- **Renderer:** a deterministic text line per decision (the active ally,
  allies, enemies with HP/AC/attack/damage, resources, legal actions, the action
  taken), followed by an outcome line (hit or miss, roll, damage, new HP).
  Character-level tokens (about 60 symbols), so no tokenizer to train.
- **Model:** a small GPT-style decoder in plain PyTorch: 6 layers, width 256, 4
  heads, context 1,024 characters, about 4.7M parameters (12·L·d²). Trained on
  MPS.
- **Pretraining corpus:** episodes from random, heuristic and ε-heuristic play
  on 250000–289999. The planner is left out of the corpus, so a gain can't come
  from having seen the label policy play.
- **Fine-tuning task:** given a rendered state and its legal actions, choose an
  action; loss is cross-entropy over the legal actions only. Labels are the
  planner's choices on 290000–294999: exact on M2, depth 2 with V1 on M4.
- **Arms:**
  - A: random initialisation, then fine-tuning;
  - B: pretraining, then the same fine-tuning.

  Each arm runs at label budgets of 300, 3,000 and 30,000 decisions, with three
  learner seeds each: 18 fine-tunes. Every stage checks that loss falls and the
  weights move from where the stage started.
- **Evaluation:**
  - the grader on the fixed state sets (exact on M2, planner gap on M4);
  - paired win rate on selection seeds;
  - two held-out tests needing no simulator change:
    - encounters whose enemy stats fall outside the fine-tuning range, selected
      by filtering seeds;
    - cross-stage transfer: fine-tune on M2 and M3, test on M4.

  Held-out ability descriptions would need new abilities in the frozen
  simulator, so they are out of scope here.

### Decision rule, written before running

- **Pretraining helps** if, at the two smallest label budgets, arm B's mean
  per-decision gap on M4 is lower than arm A's by more than twice the seed-to-seed
  standard error, and B's paired win rate against A on selection seeds has a 95%
  interval above zero.
- **Inconclusive** (overlapping intervals) is recorded as "no measurable benefit
  at this corpus size and model scale". It still answers the learning question.
- **Method check:** arm A seed 0 against arm A seed 1 shows no difference beyond
  noise.

### Steps

1. Branch `explore/tiny-pretraining` from `main` once the grader merges, or from
   the grader branch if it hasn't.
2. Renderer and corpus generation, and a pilot of about 1,000 episodes to measure
   characters per episode and generation speed.
3. Model and pretraining loop; a pilot run to measure tokens per second on MPS.
4. Label generation (M4 planner labels are the slow part).
5. The 18 fine-tunes, evaluation, decision rule.
6. History entry, tag `archive/tiny-pretraining`, delete the branch.

### Cost

*Estimate*, all on the Mac:

- corpus: about 40,000 episodes, a few minutes, about 160 MB of text;
- pretraining: tens of minutes per run (the pilot measures it);
- M4 labels: 30,000 decisions at about 0.3 s, about 30 minutes on 5 workers;
- fine-tunes: minutes each.

## After these

The Qwen feature ladder (Gate 1 item 1 of the small-model plan) reuses the
renderer and the grader. It needs Qwen2.5 weights and `transformers`, so it
waits for disk space.
