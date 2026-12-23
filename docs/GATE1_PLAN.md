# Gate 1 plan: decision grader and tiny pretraining

**Temporary working plan, 2026-12-23, revised after the PR #20 review. Delete this
file once both parts below have landed or been archived.** It expands Gate 1
items 1–2 of the
[small-model plan](SMALL_MODEL_PLAN.md#gate-1-the-simulator-ml-loop-on-the-mac).
Labels as there: **Decided** was confirmed by the owner (all four owner
decisions, 2026-12-23); **Estimate** is arithmetic or judgment, not a
measurement.

## For the implementing agent

Read [AGENTS.md](../AGENTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md) first. This
plan is written to be implemented as it stands; where it and those files
disagree, they win, and you stop and ask.

Order of work:

1. **Seeds PR** (#21): the reservations below, alone, in `evaluation/seeds.py`.
2. **Grader PR** (#27, part 1): outcome work, merges to `main` after the owner's
   review.
3. **Tiny pretraining pilot** (part 2): exploration on `explore/tiny-pretraining`;
   its code doesn't merge.
4. **Fixed-state grading PR** (part 1, second PR): may run alongside step 3.

Ground rules that apply here:

- The outcome, seeds, V1's home and the pretraining rule are decided
  ([Owner decisions](#owner-decisions)). Still, don't touch an encounter seed
  until the seeds PR has merged, and don't change a decided item without asking
  the owner.
- New files need an inventory row in ARCHITECTURE.md; the owner approves its
  status.
- Run `python scripts/check_repository.py` before every push. Never force-push;
  the owner merges.
- Every number in a PR body says whether it was measured or estimated.

Local artifacts the checks need. None is in git (`runs/` is ignored); verify the
hash before use:

| Artifact | Path on the owner's Mac | sha256 | Used by |
|---|---|---|---|
| V1 leaf (H10's final M4 leaf); the grader PR commits it as `evaluation/leaves/v1_outcome.npz` | `~/BaldurRL-archive/planning-scale/runs/value/v1_outcome.npz`; an identical copy is in `planning-search/` | `822bdf0171c5cc2b86d1f41195fdf50b85518e30bc9aa385e041360198c51f2a` | M4 reference planner, M4 labels |
| PPO 1M seed 2 (M2) | `~/PycharmProjects/BaldurRL/runs/m2_ppo_1m_s2/final_model.zip` | `5f6904839fef3f689bbdc1964dd052813b255080e3140ce32fa0c7ac7ecce09a` | Grader check 1 |
| PPO 1M seed 0 (M2) | `~/PycharmProjects/BaldurRL/runs/m2_ppo_1m_s0/final_model.zip` | `eaf2acfeb65ce5f08dd5b49649df65ba05cb819ff50d7171773ba54ea6ec6f9b` | Grader check 1 |
| M2 V0 leaf | `~/BaldurRL-archive/planning-search/runs/value_m2/v0.npz` | `a792c38734a455349f5794cd0cf596fb4e3f0189b99d7861b4d2f95531c043d9` | Grader check 1 |
| M2 V1 leaf | `~/BaldurRL-archive/planning-search/runs/value_m2/v1_outcome.npz` | `6baf48f098329dc29adc2d9a362af53533f80200651b78dbf9dc86029d558243` | Grader check 1 |
| H6 regret script and results | `~/PycharmProjects/BaldurRL/runs/m2_exact_optimum_9000_13999/` (`m2_regret.py`, `m2_dp.py`, `regret.json`) | — | Definition and reference numbers for check 1 |
| H10 M2 planner-regret script and results | `~/BaldurRL-archive/planning-search/runs/m2_validation/` (`m2_planner_regret.py`, `run_regret*.sh`, `regret_*_summary.json`) | — | Reference numbers for check 1 |

## Owner decisions

All **decided by the owner on 2026-12-23**:

1. The grader's outcome, as written in [part 1](#outcome).
2. The seed reservations below.
3. Where V1 lives: the grader PR commits the 88 KB file as
   `evaluation/leaves/v1_outcome.npz`, with its sha256 checked by a test, so any
   checkout can run the M4 grader. It is the repository's first binary file.
4. The pretraining hypothesis, primary outcome and decision rule, as written in
   [part 2](#decision-rule-written-before-running).

Also settled in review: fixed-state grading is a second PR; Qwen base versus
LoRA SFT follows the tiny pilot rather than a full tiny sweep.

## Seed reservations

*Decided*, all in the free gap 240000–299999 (`python -m evaluation.seeds`).
Ranges are inclusive here; `SeedRange` takes half-open `[start, end)`.

| Range | Status | Use |
|---|---|---|
| 240000–240999 | reserved | Grader development, method checks and timing pilots, M2 and M4 |
| 241000–241999 | reserved | Fixed decision-state sets, M2 and M4 (second grader PR) |
| 242000–243999 | reserved | Gate 1 selection, M4: label budget and checkpoint choices |
| 244000–245999 | frozen | Gate 1 final test, M4; each Gate 1 comparison uses it once |
| 250000–259999 | reserved | Pretraining corpus, M2 |
| 260000–269999 | reserved | Pretraining corpus, M3 |
| 270000–279999 | reserved | Pretraining corpus, M4 |
| 290000–291999 | reserved | Fine-tuning labels, M2 (exact planner) |
| 292000–295999 | reserved | Fine-tuning labels, M4 (depth-2 planner with V1), before the AC filter |

M3 gets no label range: there is no M3 reference planner (no M3 value leaf, and
exact M3 search is unpiloted), so M3 appears only in the corpus. 246000–249999,
280000–289999 and 296000–299999 stay free.

## 1. The decision grader

### What exists

- **Exact M2 values:** `ExpectimaxAgent("m2", depth=None)`
  ([agents/expectimax_agent.py](../agents/expectimax_agent.py)).
  `action_values(state)` returns `(action, value)` for every legal action of
  any state, forced decisions included, with search stats whose `depth_used` is
  the depth actually searched; build the state with
  `agent.model_for(observation).state_from_observation(observation)`. Values
  are win probabilities (terminal win 1, loss 0), so gaps are in
  win-probability units. It is exact but slow: 2,186 s on one M2 encounter
  (#27), which is why the grader uses a value-iteration table instead.
  Ties within 1e-12 go to the lowest action index. It agrees with the independent
  oracle ([tests/test_expectimax_agent.py](../tests/test_expectimax_agent.py)
  against [tests/m2_oracle.py](../tests/m2_oracle.py)).
- **The node budget depends on cache state.** The agent's value cache persists
  within a controlled turn and is cleared at turn and encounter boundaries. In
  `_search`, `expand` returns early for keys already in the cache, before the
  budget check, so cached nodes don't count toward `node_budget`. The same
  planner can therefore complete depth 2 with a warm cache and fall back to
  depth 1 from a cold one (depth 1 is never budgeted). H10's 299 ms per planned
  decision was measured warm; its worst decision took about 4.6 s.
- **Policies and leaves:** `make_policy` and `make_leaf` in
  [evaluation/planning_eval.py](../evaluation/planning_eval.py) (heuristic,
  threat, ppo, expectimax). `run_chunk` already records `depth_counts` for
  planned (multi-choice) decisions. `RandomAgent(seed=...)` is in
  [agents/random_agent.py](../agents/random_agent.py) but not in `make_policy`.
- **Pairing:** `paired_comparison(first, second)` in
  [evaluation/paired.py](../evaluation/paired.py) takes per-seed values and works
  for summed gaps as well as wins.
- **Prior art:** H6's `m2_regret.py` and H10's `m2_planner_regret.py` (see the
  artifact table) use the definition to keep: for each decision on the policy's
  own played trajectory, gap = max over legal actions of Q*(s, a) − Q*(s, chosen);
  per-episode regret = the sum of the gaps; a mistake is a gap above 1e-6;
  mistakes are keyed `CHOSEN->BEST`. Their recorded results, per episode (read
  2026-12-23 from the result files):

  | Policy | Seeds | Regret |
  |---|---|---|
  | Stage heuristic | 9000–9399 | 0.0561 |
  | PPO 1M seed 2 (`final_model.zip`) | 9000–9399 | 0.0162 |
  | PPO 1M seed 0 (`final_model.zip`) | 9000–9399 | 0.0255 |
  | Stage heuristic | 9000–9999, 9667 twice | 0.0594 |
  | Expectimax depth 1, M2 V0 leaf | 9000–9999, 9667 twice | 0.0193 |
  | Expectimax depth 1, race leaf (scale 2.7834, bias −0.0003) | 9000–9999, 9667 twice | 0.0948 |
  | Expectimax depth 1, M2 V1 leaf | 9000–9399 | 0.0130 |
  | Expectimax depth 2, M2 V1 leaf | 9000–9399 | 0.0040 |

  HISTORY's H10 says "9000–9999, n=1,000", but its chunk files hold 1,001
  rows: 9000–9333, 9334–9667 and 9667–9999, so seed 9667 was graded twice and
  10000 never (found in #27). Those rows match only on that seed list; without
  the duplicate, regret moves by at most 0.00014. H10's planners played with
  default settings: no node budget.

### Outcome

*Decided:*

- **What is true afterwards:** `python -m evaluation.decision_regret` grades a
  policy decision by decision on its own trajectories.
  - M2: exact values from value iteration over the encounter's whole state
    space (1.8 s per encounter against 2,186 s for unbounded expectimax; the
    owner agreed to the switch in #27), reported as regret.
  - M4: the reference is depth 2, 10,000-node budget, V1 leaf, searched at
    every decision including forced ones, with its value cache cleared before
    every graded decision so each value is a function of the state alone. Reported as a
    planner-estimated gap, not regret, with the depth used at every decision.
- **Why it matters:** every Gate 1 comparison (the Qwen arms, SFT, GRPO, grading
  the teacher) needs a finer measure than wins over a few dozen fights. On M2 the
  summed exact gap along a policy's trajectory is an unbiased estimate of its
  per-episode regret (the performance-difference lemma), so far fewer episodes
  separate two policies.
- **How we will know:**
  1. **M2 reproduces the recorded numbers:** every row of the prior-art table, on
     the same seeds, with each policy configured as it was then. Policies are
     deterministic and seeds fix the dice, so trajectories are identical: each
     number must match to its recorded four decimals, and the per-action mistake
     counts must equal those in the result files.
  2. **Oracle agreement** (the committed test): on three M2 seeds, the
     heuristic's per-decision gaps from the grader equal those computed from
     `tests/m2_oracle.py` to 1e-12.
  3. **M4 validity:** at every decision every legal action has a value; two runs
     give identical gaps, values and depths; the reference planner, playing in the same
     cold-cache regime, grades itself at zero (every gap within 1e-12) on
     240000–240099.
  4. **Recorded as findings, not pass or fail:** the gap ranking of random, the
     stage heuristic and threat-aware against their win rates (they can disagree
     because V1 is learned); and the warm planner as it normally plays, graded by
     the cold reference: how often the depth used differs, and the gaps at those
     decisions.
  5. **Identity:** a policy's per-seed results compared with themselves through
     `paired_comparison` give exactly zero.
- **What the code looks like:**
  - One module, `evaluation/decision_regret.py`, with a CLI in the style of
    `planning_eval.py`: `--stage --policy --model --leaf --depth --node-budget
    --agent-seed --seed-start --episodes --workers --out --final-test`, seeds in
    contiguous chunks, frozen ranges refused through `require_not_frozen`.
  - `random` added to `make_policy` (taking the agent seed), so both CLIs build
    every policy the same way.
  - The reference is built once per worker and its value cache and turn state
    reset before each graded decision. Check on a sample that this gives exactly
    the values of a newly constructed agent; if it doesn't, construct one per
    decision.
  - JSON output:
    - the configuration: stage, policy, reference spec, leaf path and sha256,
      node budget, git commit;
    - per-seed rows: seed, won, decisions, multi-choice decisions, summed gap,
      mistakes, depth counts;
    - a per-action breakdown and the costliest mistakes (`CHOSEN->BEST` with
      summed gap);
    - forced and multi-choice decisions reported separately (a forced gap is zero
      by construction).
  - V1 committed as `evaluation/leaves/v1_outcome.npz`; the M4 reference loads
    it as `mlp:evaluation/leaves/v1_outcome.npz`.
  - One test file, `tests/test_decision_regret.py`: check 2, and V1's sha256
    against the value in the artifact table.
  - Inventory rows in ARCHITECTURE.md for the module, the test and the V1 file; no
    RESULTS.md entry until a decision rests on it.

### Steps

1. Reserve the seeds (separate PR).
2. Write the grader and its test; commit V1 (copy it from the archive path in the
   artifact table and check the hash).
3. Run checks 1–5. Pilot timing on 240000–240009 per stage, cold-cache, recording
   seconds per decision and depth used; put the measurements in the PR body.
4. Open the PR; the owner merges.

### Second PR: fixed-state grading

- **Purpose:** grade any checkpoint on identical states without playing
  episodes. LLM checkpoints and the teacher pilot need this, since their
  episodes cost time or money.
- **Build once:** play a reference mix (random, the stage heuristic,
  threat-aware on M4, and the reference planner, equal episode shares) on
  241000–241999 for M2 and M4. At every decision store the stage, encounter seed,
  step index, the policy that reached it, the observation, the mask, every legal
  action's reference value, the depth used and whether it was forced. Store the
  reference configuration with the set (stage, depth, node budget, leaf sha256,
  commit). The set lives under `runs/` with its hash recorded; loading it must not
  need the planner.
- **Grade:** the policy chooses at each stored observation and mask; gap = best
  value − value of the chosen action. Report the mean gap and mistake rate over
  multi-choice states, a per-action breakdown, and forced states separately.
  Re-grading a checkpoint is a lookup: no planner calls after the set is built.
- **Caveat:** this measures decision quality on shared states, not per-episode
  regret; the reference mix decides which states count.

### Cost

*Estimate.* M2 grading takes about 2 s per encounter (measured in #27). M4 cold-cache search is
slower than H10's warm 299 ms, so 1,000 M4 episodes at about 15 decisions each
take at least 75 CPU-minutes; the step 3 pilot sets the real figure.

## 2. Tiny pretraining (exploration)

### Hypothesis

Next-token pretraining on simulator play traces (M2, M3 and M4 combat text) lets
a tiny transformer learn M4 action choice from fewer planner labels than the
same architecture trained from random weights.

Secondary questions: whether a gain survives when the chosen actions are masked
out of the pretraining loss (learning the dynamics versus imitating the corpus
policies), and how far the model transfers to enemy stats outside its labels and
to M4 without M4 labels.

### Design

*Decided.*

- **Renderer:** deterministic text per decision. The state block and legal
  moves are implemented in [text_decisions.py](../text_decisions.py); the
  `Action:` and outcome lines are not yet. It leaves out the stage, which a game
  capture doesn't have, and shows each legal move's hover information (hit
  chance, damage or healing range), per decision 7 of
  [SMALL_MODEL_PLAN.md](SMALL_MODEL_PLAN.md); move names stay plain.
  - A state block: round, active ally; each ally's HP and remaining
    resources; each enemy's HP and max HP, AC, attack bonus and damage dice; the
    legal actions by name ("Attack Enemy 1", "Cleave", "Second Wind",
    "Action Surge", "End Turn"). Enemy attack bonus and damage dice stay until a
    live session shows whether a player sees them (open question 6 of
    [SMALL_MODEL_PLAN.md](SMALL_MODEL_PLAN.md#open-questions)).
  - Then `Action: <name>`, and an outcome line built from the step's `info`
    (`fighter_attack`, `cleave_attacks`, `healed`, `enemy_attacks`, HP after).
  - Character-level vocabulary (about 60 symbols) fixed from the renderer's
    alphabet. The same renderer is reused for Qwen later.
- **Model:** a GPT-style decoder in plain PyTorch: 6 layers, width 256, 4 heads,
  context 1,024 characters, about 4.7M parameters (12·L·d²), trained on MPS.
- **Corpus:** random, stage-heuristic and ε-heuristic (ε = 0.15) play, 10,000
  episodes per stage on 250000–279999. No planner play. The heuristic is a decent
  policy (about 6 points of win probability below optimal on M2), so the corpus
  teaches its choices as well as the dynamics; results are described as
  pretraining on play traces.
- **Arms**, same architecture and same fine-tuning:
  - **A:** random initialisation, then fine-tuning.
  - **B:** pretraining on the corpus, then fine-tuning.
  - **B-masked:** pretraining with zero loss weight on the characters of each
    `Action:` value (still present as context for the outcome line), then
    fine-tuning.

  Report pretraining compute (characters seen, wall-clock) for B and B-masked;
  A has none.
- **Fine-tuning:** given the state block, score each legal action by the summed
  log-probability of its name; softmax over the legal actions; cross-entropy
  against the planner's choice. The policy acts by argmax. Labels are the
  planner's choices on its own trajectories, and only multi-choice decisions count
  toward a label budget.
  - M4 labels: depth 2 with V1 (the grader's reference configuration) on
    292000–295999, **excluding every encounter with an enemy at AC 18**. M4 AC is
    sampled from 12–18, so about (6/7)³ ≈ 63% of encounters survive (*Estimate*).
  - M2 labels: the grader's exact value-iteration table on 290000–291999 (not
    unbounded expectimax, which takes over half an hour per encounter).
- **Sanity checks** at every training stage: the loss falls, and the weights move
  from where the stage started.

### Evaluation

- **Selection** (242000–243999, M4): the label-budget choice and checkpoint
  choices.
- **Frozen test** (244000–245999, M4), used once at the end, split by the same
  filter:
  - **in-band** (no enemy at AC 18, about 63%): the primary test;
  - **held-out band** (at least one enemy at AC 18, about 37%): stats outside the
    labels.
- **Transfer to M4 without M4 labels:** A and B fine-tuned on M2 labels only,
  tested on the frozen in-band M4 set. B's corpus contains M4 play, which is the
  realistic case: plenty of unlabelled play, few labels. M4 differs from M2 in
  three ways at once (a second ally, a third enemy whose "Attack Enemy 3" never
  appears in the labels, and higher stat ranges: HP up to 24 against 20, attack up
  to +7 against +6, damage bonus up to 6 against 4), so the result is read as one
  combined shift. A fully unseen stage (M4 excluded from pretraining too) is out
  of scope for the pilot.
- **Grader:** the planner-estimated gap on M4 (the fixed state set once the
  second PR lands, otherwise on the policy's own trajectories). It explains
  results; it doesn't decide them.

### Decision rule, written before running

- **Budget choice, before any B run:** train A alone at 300, 3,000 and 30,000 M4
  labels (learner seed 0) and evaluate on the selection seeds, alongside random
  and the reference planner on the same seeds. The primary budget is the one
  whose win rate for A is nearest the midpoint between random's and the planner's;
  on a tie, the smaller. Commit the choice to the branch before training B.
- **Primary outcome:** the paired win-rate difference B − A on the frozen in-band
  M4 set, at the primary budget.
  - For each matched learner seed k = 0, 1, 2: B_k − A_k over the same
    encounters, with its paired 95% interval (encounter uncertainty). Show all
    three.
  - The spread of the three is learner-seed variation, reported separately.
- **Pretraining on play traces helps** if all three B_k − A_k are above zero and
  the 95% interval of their mean is above zero. The mean is taken per encounter,
  averaging the three pairs' differences, and the interval is over encounters.
- **Inconclusive** otherwise, recorded as "no measurable benefit at this corpus
  size and model scale". It still answers the learning question.
- **The same rule for B-masked against A** is the secondary result. The held-out
  band, the transfer test, the gaps and any other budgets explain the result;
  they don't change it.
- **Identity check:** one checkpoint against itself shows exactly zero
  difference. Differences between learner seeds of the same arm are evidence about
  training stability, not a failed check.

### Steps

1. Branch `explore/tiny-pretraining` from `main` once the grader merges, or from
   the grader branch if it hasn't.
2. Renderer and corpus; a pilot of 1,000 episodes to measure characters per
   episode and generation speed.
3. Model and pretraining loop; a pilot run to measure characters per second on
   MPS. Then pretrain B and B-masked once each.
4. Labels: M2 on 290000–291999, M4 on 292000–295999 after the AC filter; measure
   planner seconds per label. If the filtered M4 range yields fewer than 30,000
   multi-choice decisions, stop and ask; don't widen the range.
5. The budget choice (A only, selection seeds).
6. The primary comparison: A, B and B-masked × 3 learner seeds at the primary
   budget, plus the transfer arms (A and B on M2 labels × 3 seeds). Frozen test
   once.
7. A sweep across all three budgets only if step 6 shows a gain worth
   characterising.
8. History entry, tag `archive/tiny-pretraining`, delete the branch.

### Cost

*Estimate*, all on the Mac:

- corpus: 30,000 episodes, minutes, about 120 MB of text;
- pretraining: tens of minutes per run, two runs (the pilot measures it);
- labels: about 30,000 M4 decisions at 0.3 s or more each with a cold cache, at
  least 30 minutes on 5 workers;
- fine-tunes: minutes each; 3 for the budget choice, 9 for the primary
  comparison, 6 for transfer.

## After these

Qwen2.5 0.5B and 1.5B, base against LoRA SFT, on the same renderer, action
scoring and grader (Gate 1 item 2 of the small-model plan), directly after the
tiny pilot. Disk space is no longer a blocker (213 GB free on 2026-12-23). It
needs `transformers`, `peft` and `trl` (or `mlx-lm`) in the environment. The
local Qwen2.5-0.5B-Instruct download is incomplete (11 MB) and must be fetched
again; Qwen2.5-1.5B-Instruct is complete (2.9 GB). With 18 GB of RAM, LoRA at
0.5B and 1.5B fits; 3B is tight. Choices use the selection seeds, and the frozen
test is used once.
