# Small-model agent plan

The plan for the small-model agent: what the owner decided, what is proposed and
what is open. Nothing here has run against the live game.

Labels used below:

- **Decided:** the owner chose this.
- **Proposed:** recommended, not yet confirmed by the owner.
- **Open:** needs an owner decision.
- **Estimate:** arithmetic or judgment, not a measurement.
- **TODO_VERIFY:** a game fact not yet checked in a BaldurRL live session, as
  [GAME_KNOWLEDGE.md](GAME_KNOWLEDGE.md) uses the label. Most come from the
  [unverified reports](GAME_KNOWLEDGE.md#unverified-reports-todo_verify)
  recorded there.
- **Unverified:** a reported number about how LLM agents played, not reproduced
  by us.

## Goal

Beat Baldur's Gate 3 with the smallest open model that can do it, and use the
project to learn pretraining, SFT and RL hands-on. A frontier model beating the
game is not the goal. Combat comes first; the end goal is the full game, including
dialogue, exploration and navigation.

## Where we are

- **Simulator.** M0–M6 are frozen as a test bed and stand-in game
  ([ARCHITECTURE.md](ARCHITECTURE.md#stage-progression)). M5/M6 positioning is an
  abstract two-rank model with no coordinates.
- **Planners.** Exact chance-node expectimax is the maintained M0–M4 planner. M2
  has an exact optimum ([tests/m2_oracle.py](../tests/m2_oracle.py)). On M4 the
  planner is depth-limited with learned leaves; it beats the threat-aware
  heuristic by +2.98 points at depth 2 and takes about 299 ms per decision
  ([RESULTS.md](RESULTS.md#expectimax-planner-and-value-leaves)). On M5/M6 no planner
  has been shown to beat the best heuristic.
- **M4 LLM experiments** (history entry H20; code at tag
  `archive/m4-policy-review-2026-12-22`): frozen Qwen2.5-1.5B features feed small
  trained heads, warm-started by imitation, then MaskablePPO. What this plan
  builds on:
  - the initial frozen-Qwen PPO runs took 24 Adam steps each (768 decisions,
    read from the saved optimizer state), so RL was effectively untested;
    continuing one to 56 steps (1,792 decisions) dropped its held-out wins from
    9/24 to 4/24 as it began passing up legal attacks;
  - the frozen-Qwen policies were compared on 24 fights, a 95% interval of about
    ±18–20 points (the compact-observation PPO/DQN comparison used 1,000);
  - the displayed menu order moved the model's choices;
  - raw state reaches the scorer alongside the Qwen features
    (`experiments/m4/permutation_invariant/run.py:60` and
    `shared_action_head.py:45-46` at that tag), so Qwen's contribution is
    unidentified.
- **Game side.** The schema ([integration/schema.py](../integration/schema.py)),
  a passive collector ([bg3/h0](../bg3/h0/README.md)), and a file-based command
  protocol whose only actions are `use_ability` and `end_turn`
  ([integration/commands.py](../integration/commands.py)). None of it has been
  loaded in the game.
- **Execution decision of 2026-10-09:** send actions through the normal UI
  ([BG3_INTEGRATION.md](BG3_INTEGRATION.md#windows-verification-and-future-execution-path)),
  because `Osi.UseSpell` skips player preconditions.
- **Reference point:** a frontier model (Claude Opus 5.5) is reported to have
  played the whole game on Explorer: 38.9 hours, 20,809 tool calls, $711, with 91
  of 149 fights reloaded, while its setup was being fixed during the run.
  *Unverified.*

## Decisions

All **decided** by the owner on 2026-12-22 unless marked.

1. **The model makes every choice.** The harness never filters, ranks,
   recommends or automates a choice. If it ever says "best move: …", the wins
   become the harness's. Leaving out what the game itself rules illegal (greyed
   out or refused), and rejecting a stale command, are not filtering. Where
   legality is unknown, the option stays, marked unknown. This changes the v1
   command contract, whose `use_ability` accepts only a verified `LEGAL`
   candidate ([integration/commands.py](../integration/commands.py)): before the
   first live model trial, the contract is revised so an `UNKNOWN` candidate can
   be submitted and the game's refusal comes back as its result. v1 stays as it
   is for Gate 2's human-played capture and single-ability check.
2. **Division of labour.**
   - The **model** does every choice, plus the odds and arithmetic beyond what the
     game shows a player: expected damage, whether a kill is possible, how
     attacks combine over a turn. It also does planning, memory use and knowledge
     use.
   - The **harness** owns rules and legality, geometry, and perception: legal
     actions as the game shows them, the game's refusal reasons, what the game
     shows on hover (damage range, hit chance), distances, reach this turn
     ("melee now / needs Dash / out of range"), line of sight, the game's path
     preview, who an area effect would hit, high ground, hazards and surfaces.
   - Why: geometry from text coordinates is a representation problem. An Opus agent
     made 17 moves beyond its remaining movement until reach labels were added
     (*unverified*). A human gets this information from the screen.
3. **Teacher–student is the main data source.** A larger model plays the real
   game and its play is recorded in the student's exact format. A planner and the
   student itself also play and label.
4. **Search at play time** (option C below) is viable and worth building for
   combat.
5. **The small model gets player-legitimate tools:** wiki lookup, notes, the quest
   journal and the map. A cheaper path than full teacher playthroughs is wanted:
   the student plays itself and calls the teacher only when stuck.
6. **Platform: Windows.** The game runs on the Windows PC with Norbyte's Script
   Extender (BaldurRL's collector, runbook and CI already target it); training
   runs on its RTX 4070 under WSL2; the Mac does offline work now. See
   [Compute and hosting](#compute-and-hosting).
7. **Hover information is shown.** The observation includes what BG3 shows a
   player on hover: an ability's damage range and the hit chance against the
   target. Hiding hit chance is kept as an ablation
   ([section 7](#7-experiments-that-measure-what-the-model-carries)).
8. **Gated sequence.** Work proceeds in three gates: the simulator ML loop on the
   Mac, then a minimal live probe on the PC, then the full-game harness designed
   from real captures ([Work plan](#work-plan)). The first deliverable is a
   controlled M4 comparison plus one replayable live fight.
9. **Teacher: a frontier API or a large open-weight model,** chosen later by a
   cost analysis on a measured pilot. Fine-tuning existing open models on a
   frontier teacher's outputs is treated as ordinary practice; the providers'
   clauses are recorded in [Licensing and terms](#licensing-and-terms).

## How the model plays

### Stack

```text
BG3 + Script Extender
 └─ Lua mod: reads what a player can see, carries out orders, reports what happened
      ↕ transport: files (current BaldurRL design) or a socket
Python bridge
 └─ tool layer: player actions + info tools, perception rendering, validation, recorder
      ├─ our agent loop → small model (local) / open teacher (Modal) / frontier API
      └─ thin MCP server → Claude Code or any MCP client playing as teacher
```

*Proposed:* each call to the game answers in under 1 s, and long actions become
jobs the bridge polls; one function sends all traffic to the mod. That shape is
what lets an offline fake and recorded traffic stand in for the game.

### One step

1. The mod takes a snapshot. The bridge renders it as text, always in the same
   field order, plus everything that happened since the last step.
2. The model writes one action in the action language. Constrained decoding
   guarantees the syntax; which action it chooses is entirely the model's.
3. Info tools (wiki, notes, journal, map) are answered in Python without touching
   the game. Game actions become orders to the mod.
4. The mod carries out the order and reports the outcome from what changed in the
   game: success, the game's refusal reason, or never started. Outcomes come from
   state differences, not from the game's success and failure events, which mislead
   (*TODO_VERIFY*).
5. The recorder saves the observation, the action and the result.

Combat waits for the model. Outside combat the world keeps running while the model
thinks (the Esc menu doesn't pause BG3, *TODO_VERIFY*), so it needs a fast local
model.

Some turns belong to the game
([turns](GAME_KNOWLEDGE.md#turns-reach-and-reactions), *TODO_VERIFY*).
*Proposed:* the record notes who controls each turn; on a turn the game plays,
the model is not asked and no training sample is logged.

### Observation

Only what a player could see: entities only when a party member perceives them,
fields the game's UI shows, no internal ids or story flags. On top of that, the
harness's perception and geometry facts from decision 2. HP is exact
(current/max), never a rounded percentage. Hiding enemy armor class would hide
nothing: the hover hit chance and the attacker's own attack bonus give it away.
Whether a player sees an enemy's attack bonus and damage dice is open (open
question 6).

Hover information is shown as a player sees it (decision 7): each ability's
damage range and the hit chance against each target. The model still does the
arithmetic a player does in their head: expected damage, kill chance, and how
attacks combine over a turn. Hit chance may not be in the server-side state the
mod reads (*TODO_VERIFY*); if not, the mod either reads it from the UI or
recomputes it with the game's formula, and a live session checks the
recomputation against the UI before it is trusted.

*Proposed*, each answering a failure logged in reported play (*unverified*):

- **Name the acting character first,** and tie every candidate to it. End-turn
  orders went to turns already over (24 calls), and on a shared turn one
  character's leftover resources were read as another's.
- **Show the action economy,** for example `Action 1 · Bonus 1 · Extra Attack
  free`, and on the end-turn candidate what ending the turn leaves unused. A
  rerun left 7 free Extra Attacks unused even when they were tagged.
- **Show lasting threats every step,** not once as a change: conditions,
  hazards, concentration and turn limits. A sleeping party member shown once
  was forgotten for three rounds.
- **Never truncate enemy turns** from what happened since the last step: 264 of
  283 truncated results were in fights, and the rows cut were the enemies' turns.
- **Give the full candidate list every step,** in terse rows (`e12 Goblin
  7/12 4.5m`). Terse rows saved about 20% of tokens with no facts lost, but
  shortcuts such as "actions as listed before" assume a memory a small model
  lacks.
- **Build candidates from the game's own list,** under its own names, with each
  upcast and variant a separate candidate. A tabletop Dodge that BG3 lacks was
  once suggested, and spell variants failed across several sessions.

### Action interface

*Decided.* Not JSON tool calls: small models handle them badly (Qwen3-1.7B
described the tools instead of calling them, *unverified*), and JSON wastes
tokens.

- **Main interface:** a compact action language such as `cast fire_bolt e12`,
  `move_to e7`, `say 2`, `wiki "Sleep"`. A grammar constrains generation, so every
  output is well formed.
- **For combat, optionally:** list the candidate actions and have the model score
  each one with its own token probabilities. Nothing is generated, so nothing can
  be malformed, and it suits RL. Movement then has to target an entity or landmark
  rather than free coordinates. In the simulator, legality is exact. In live BG3,
  target legality often can't be known before trying (*TODO_VERIFY*), so the list
  holds what the game shows as available, targets of unknown legality stay in it
  marked unknown, and a refusal is an outcome, not a filter.

### Tools

*Decided.* About 20 verbs with arguments. A frontier model copes with dozens of
specialised tools; a small model learns a few verbs more easily.

| Group | Tools |
|---|---|
| Look | `examine(entity)`, `inventory(character)`, `journal()`, `map()` |
| Move | `move_to(point or entity)`, `fast_travel(waypoint)`, `switch_character(name)` |
| Act | `use_ability(ability, target)`, `interact(object)`, `talk_to(npc)`, `choose(option)`, `use_item`, `equip`, `rest(short or long)`, `end_turn()` |
| Level up | `level_up(choices)`, `prepare_spells(list)` |
| Think | `wiki(query)`, `note(text)`, `read_notes()` |

The current observation comes with every step, so the model never spends an action
asking for it. Route-finding is left to the model: the map shows explored areas, as
it does for a player, but no computed routes.

### Action results

*Decided.* Every game action returns a result record. It extends
`CommandAcknowledgement` ([integration/commands.py](../integration/commands.py)),
which today carries a status (accepted, rejected, resolved, failed, uncertain) and
a free-text reason, with:

| Field | Meaning |
|---|---|
| `reason_code` | The game's own outcome or refusal code (from `SpellCastOutcome.Result`, *TODO_VERIFY*), not our paraphrase |
| `spent` | What the action used: action, bonus action, movement, spell slot, item; read from state differences |
| `roll` | The attack or save roll and its total, when there was one, shown only if the game shows it to the player; otherwise it stays in logs and labels (from `SpellCastRolls`, *TODO_VERIFY*) |
| `changes` | The state difference: HP, conditions, positions, deaths |
| `moved_m`, `stopped`, `movement_left_m` | For moves: distance covered, why it stopped early, movement left |

Three seconds is an observation timeout, not a verdict. An order with no
visible effect by then is `uncertain`, and the harness reconciles it (watches
until the order either takes effect or provably can't, for example because the
turn ended) before sending another game command, so a late cast is never
credited to the next action. The reason `NotStarted` is reported only with that
evidence.
Nothing is retried automatically; the model decides what to do next.

JSON travels between the mod and the bridge. The model reads one compact line per
result, for example `fire_bolt e12: hit (17 vs AC 13), 9 dmg, e12 4/13 HP; spent
action` or `move_to e7: stopped after 4.5 m (blocked); 0 m left`.

- Results state facts, never advice: what happened and the game's reason, not what
  to do instead.
- A refusal is a training signal. It stays in the trajectory and in the next
  observation.
- Refusals per turn are capped (the value set from pilots). Hitting the cap ends
  the episode, or hands over to the teacher, and is logged as a failure, so a
  confused model can't spin.
- The simulator will emit the same records through
  [combat/legality.py](../combat/legality.py), so the student sees the same result
  lines in training and in play.

### Token budget

*Estimate.* The prompt is rebuilt each step from the current observation, recent
events, notes and the last few results, so it has a bounded size and a run's
tokens grow linearly with steps, not quadratically. For a full game of about 20k
steps: observations 6–20M tokens, notes 4–10M, events and results 1–3M, model
output 0.3–3M. Result records are about 2–3% of the total. The levers are a
compact observation, bounded notes, short or no written working, and a low refusal
rate.

### Our loop, and MCP only as a convenience

- Training data must match exactly what the model sees at play time. MCP clients
  add their own hidden system prompt and tool formatting, which a trained model
  can't reproduce.
- The loop needs control of generation: constrained decoding, token probabilities
  for distillation, trimming context for a small window, batching.
- MCP is still useful as the zero-effort way to let Claude Code play, and for
  poking the game by hand while building. For distillation data, run the teacher
  through our loop so it sees exactly the student's prompt.
- Recording happens at the tool layer, so every source of play produces the same
  records.

### Records

*Proposed:* events are captured with listeners and sequence numbers, and no
training target depends on event order, which varied between loads
([orders and events](GAME_KNOWLEDGE.md#orders-and-events), *TODO_VERIFY*). An
episode with repeated `NotStarted` results is discarded, not trained on.

*Decided.* One trajectory format for teacher, student and planner:

- each step's rendered observation, action and result;
- the raw snapshot and events (so rendering can change later);
- who acted (teacher, student, planner) and, for a teacher handover, why;
- reload links: two attempts from the same save, so the pair is usable as
  preference data;
- provenance: game build, extender version, mod and harness commits, model and
  revision, seed.

### How orders reach the game

The 2026-10-09 decision (UI first) stands. It says to revisit on new evidence, and
there is some (*TODO_VERIFY*): removing three ignore flags made the game itself
refuse illegal casts (4 of 4), though costs then need checking after each action.
The sequence and the evidence criteria below are **decided**; the route itself
stays open until that evidence is in.

| Route | For | Against |
|---|---|---|
| Script calls with the flags removed | Much less work; reliable targeting | Costs must be audited after every action; not human input |
| UI input (extender key presses, Windows input as fallback) | Most faithful to human play | Focus, targeting and timing are hard; unproven |

Level-up screens, menus and reaction prompts need a UI layer either way.

Sequence:

1. Keep the first live capture passive and human-played, with the existing H0
   collector.
2. Verify one ability and End Turn through the existing UI-first path.
3. Probe the script route separately.

The evidence that would justify changing the 2026-10-09 decision: with the flags
removed, the engine refuses illegal targets; audited costs come out right; and the
script route matches UI play on the same encounter.

## How the model learns

### 1. Measure first

Before training anything new, make results trustworthy. All of this runs on the
current simulator.

- **Diagnostics and outcome, kept apart.**
  - Diagnostics on fixed states: exact regret on M2 (against
    [tests/m2_oracle.py](../tests/m2_oracle.py)), and action-value gaps against the
    M4 planner. The M4 planner is depth-limited with a learned leaf, so its gaps
    are estimates and it can misrank actions.
  - Outcome: paired win rate on fresh encounters, with a separate final test
    cohort reserved. A 24-fight evaluation can't separate the models.
  - Select checkpoints by paired fight outcomes, not validation loss
    ([RESULTS.md](RESULTS.md#expectimax-planner-and-value-leaves) already found
    validation loss misleads).
- **Answer the Qwen question** from the M4 work (H20), all arms under the same
  scorer and label budget:
  1. Numeric only; numeric plus pretrained Qwen; numeric plus shuffled Qwen
     features. A Qwen-only arm must also remove the scorer's separate numeric
     target-stat inputs.
  2. Drop the scorer's `target_slot`, then test enemy-order equivariance end to
     end: permute the enemy records, remap candidates and masks, and check the
     scores match once the permutation is undone. The board encoder still reads
     enemies in order, so dropping `target_slot` alone doesn't make it
     equivariant.
  3. Probe board facts (lowest-HP enemy, living count, active HP ≤ 10) on frozen
     and fine-tuned Qwen, to see whether the backbone reads the board at all.
  4. One generalisation test where raw vectors shouldn't win: cross-stage transfer
     (M1B/M2/M3 to M4) or held-out ability descriptions.
  5. Then base versus LoRA SFT at 0.5B and 1.5B on the same action interface,
     which tests the training step directly.

  Random-projection and random-init-Qwen arms are optional extensions. Randomise
  the displayed action order in all training, and check every training stage
  converged: training loss falls, and each trained layer's weights move measurably
  from where that stage started.
- Pair seeds through [evaluation/seeds.py](../evaluation/seeds.py) as the repo
  already does.

### 2. Teacher–student

1. **Pick and grade the teacher in the simulator first.** The teacher plays
   simulator fights through the same text interface and is graded against the
   planner. That shows how far to trust its combat labels before any money goes to
   the real game.
   - **Frontier API** (decision 9): the strongest, and Opus has finished the game
     (*unverified*). Which provider and model is a cost analysis: run the same
     pilot on each candidate (simulator fights graded against the planner, plus a
     few Nautiloid escapes), log tokens in and out, cache hits and dollars, and
     compare cost per good decision, not price per token. Thinking tokens are
     billed as output and are likely the largest cost, so the effort setting is
     part of the comparison.
   - **Large open model on Modal (70B and up):** equally eligible (decision 9),
     and the drop-in replacement if a provider objects. It exposes its full
     probability over answers, so a student from the same model family can learn
     the whole distribution (logit distillation), not only the chosen action.
     With candidate scoring that is one distribution per decision; with the
     multi-token action language it is a per-token, teacher-forced KL on the
     exact student prompt, which needs matching tokenizers. Weaker; nobody knows
     whether it can finish the game.
2. **The teacher plays the real game**, recorded in the student's format. Variety
   comes from many short runs (the opening chapter with different seeds, parties
   and choices), not one long playthrough. Opus runs from a new game to escaping the
   Nautiloid have taken 9–13 minutes and $1.46–4.34 each (*unverified*); 100 such
   runs would be about $150–450 at those rates (*estimate*). Measure a pilot
   before budgeting anything longer.
3. **Filter and relabel.**
   - Keep clean fights and steps that moved a quest forward.
   - Reloads link attempts from the same save: useful trajectory comparisons.
     Using them for action-level preference training (DPO) needs a shared
     observation and action set at the point where the attempts diverge, and
     accounting for dice and other later differences.
   - Keep failed attempts too, as material for recovery labels.
   - Where the simulator can model a fight, the planner's choice replaces the
     teacher's.
4. **Train the student** with SFT.
5. **DAgger.** The student plays; the teacher and planner label the states it
   actually reaches; retrain. Imitation alone drifts off the teacher's path and has
   never seen how to recover, which matters most over long play.

### 3. Self-play with the teacher on call

The cheaper path the owner asked for:

- **Rewards from in-game progress:** XP, journal updates, newly discovered areas
  and waypoints, level-ups, items.
- **A curriculum from saves:** start each attempt just before an objective, then
  move the starting save earlier as the student improves.
- **Train on its own successes** (expert iteration): many attempts at the same
  task, keep those that made progress, fine-tune on them.
- **Teacher on demand:** when the student is stuck (no progress for N steps, or a
  run of refused actions), the teacher plays a short stretch, and that stretch
  becomes training data. You pay for the hard moments only. Sample ordinary
  student states alongside the stuck ones, or the data covers only failure.

*Proposed:* script-generated real-game fights add volume only if each start
state is read back and passes a check
([dice, pause and resets](GAME_KNOWLEDGE.md#dice-pause-and-resets), *TODO_VERIFY*).

The first real-game experiment is cheap: give the tool-equipped student the opening
chapter and see how far it gets. That baseline decides how much teacher data is
needed.

### 4. Search at play time (option C)

For combat: snapshot the game, translate it into the simulator, run a short
lookahead in which the student narrows the candidates and scores positions, then
act in the real game. **Open:** this needs a simulator that matches BG3's combat
far more closely than M0–M6, which conflicts with the freeze. The freeze's own
revisit condition is logged BG3 encounters, so this waits for real captures unless
the owner decides otherwise.

### 5. RL

Last, as fine-tuning: GRPO with group rollouts from the same state and a KL
penalty anchoring it to the SFT model, at scale in the simulator, and in short
in-game episodes. Seeded dice (`ServerRollStreams`, *TODO_VERIFY*) make paired
in-game comparisons possible. A fight takes minutes, so in-game RL means hundreds
of episodes, not millions.

### 6. Knowledge: lookup or weights

- Start with wiki lookup: cheap, reliable for rare facts, and fair play.
- Try continued pretraining on BG3 text as an experiment: broad knowledge sticks
  well, but rare facts need many repetitions to memorise.
- **Hands-on pretraining with no IP risk:** one tiny transformer architecture
  (about 1M–10M parameters), two arms with the same task fine-tuning: one starts
  from random weights; the other is first pretrained by us, with next-token
  prediction on simulator combat trajectories or synthetic combat descriptions.
  Evaluated on held-out encounters (enemy stats outside the fine-tuning range,
  and cross-stage transfer); held-out abilities would need new abilities in the
  frozen simulator. It runs on the Mac and anchors the bottom of the size ladder.
- Training on game or wiki text is private until the questions in
  [Licensing and terms](#licensing-and-terms) are settled.

### 7. Experiments that measure what the model carries

Each design choice has a model-only counterpart worth testing:

| Comparison | What it shows |
|---|---|
| Odds computed by the model in written steps vs by intuition, at each model size | Whether a small model needs to show its working |
| With vs without the harness's derived combat facts (reach, damage ranges) | How much of the skill the harness carries |
| Wiki lookup vs continued pretraining | Where knowledge should live in a small model |
| Planner labels vs teacher labels vs both | Which teacher the student learns more from |
| Feature ladder (section 1) | What a pretrained LLM adds over raw state |
| Hit chance shown (as on hover) vs hidden | What the arithmetic costs a small model |
| Tiny transformer from random weights vs the same one pretrained by us | What pretraining contributes |
| Base vs LoRA SFT at 0.5B and 1.5B | What the training step contributes |

Comparing harness geometry against raw coordinates needs a simulator with
coordinates, so it waits on the same freeze decision as option C.

### 8. Model size

*Estimate, not a measurement.* Combat and dialogue may work at 1.5–4B with good
data; the full game with navigation and memory more like 7–14B. The size ladder
answers it. Opus's recorded mistakes were zero-shot habits, which training fixes;
they don't bound a trained specialist. A report ranks them
(*unverified*; Opus on Explorer before script casts rolled dice, from records that
skew toward fights that went badly):

1. Reloading and repeating the plan that lost: the final fight took 12 or more
   tries, and some reloads came after one round of a fight that was going fine.
2. The back line going down first (a back-line caster first in 12 of 15 fights
   with a down), and the party stringing out.
3. Hoarding the item that would save someone (a Revivify scroll still carried in
   7 of 10 fights with a party death).
4. Wasting the action economy: the bonus action unused at 27 of 29 turn ends in
   one session, an upper bound on waste since not every character has a useful
   one. This is the failure Qwen showed by ending turns with an attack available.
5. Fighting from bad ground (enemies on high ground in 9 of 24 fights) and taking
   damage from enemies they can't see (434 of 666 damage taken over six sessions).
6. Then leaving a fight instead of winning it, the wrong target, hitting their
   own side, leaving downed allies to die, and buffs that backfire.

## Compute and hosting

### Mac (M3 Pro, 18 GB unified memory), available now

- The simulator, the planners, the offline fake game and all harness code.
- Local inference behind an OpenAI-compatible server: Ollama (the archived M4
  experiments' client used it), MLX-LM's server, or llama.cpp's server, which
  supports grammars for constrained decoding. Up to about 8B at 4-bit
  comfortably.
- LoRA training on 0.5–1.5B models with MLX.
- Later, the Mac can serve a 4–14B model over the home network while the PC runs
  the game.

### PC (Ryzen 7800X3D, RTX 4070 12 GB, 32 GB RAM, 2 TB)

*Estimates* from bytes per parameter:

- Full fine-tune with AdamW in mixed precision takes about 16–18 bytes per
  parameter before activations, depending on the setup. Qwen2.5-0.5B (0.49B) is
  about 8–9 GB, tight on 12 GB once activations and the CUDA context (about
  0.5–1 GB) are added: expect gradient checkpointing and a micro-batch of 1.
  1.5B (about 24–27 GB) doesn't fit.
- Treat every fit as a smoke test at the intended context length and micro-batch,
  and measure throughput before budgeting cloud runs.
- LoRA in bf16: 1.5B and 3B fit; 7B needs 4-bit QLoRA (weights about 4–5 GB).
- During live play, BG3 and the policy share the 12 GB. A 1.5B model at bf16 is
  about 3 GB. Lower BG3's graphics settings, and collect and train at different
  times.
- CUDA tooling (PyTorch, TRL, PEFT, bitsandbytes, vLLM) runs under WSL2; vLLM
  needs Linux.

### Cloud

Prices fetched 2026-12-22; Modal's per-second prices are multiplied out to an
hour. RunPod's page was updated 2026-12-15.

| GPU | Modal (per hour) | RunPod on-demand (per hour) |
|---|---:|---:|
| L4 | $0.74 | — |
| L40S | $1.99 | $1.09 |
| A100 80 GB | $2.69 | $2.09 (PCIe), $2.19 (SXM) |
| H100 | $4.29 | $2.89 (PCIe), $4.39 (SXM) |
| H200 | $4.99 | $5.29 |
| RTX 4090 | — | $0.89 |

- **Modal:** Python functions on GPUs that scale to zero and bill per second,
  with workspace budgets and spend limits. Its pricing page mentions about $30 a
  month of included compute on the Starter plan (not checked verbatim). The
  default for bursty experiments.
- **RunPod pods:** cheaper per hour for runs of several hours; you manage the
  machine and pay while it's idle.
- **Per-token APIs** (Together, Fireworks, DeepInfra, OpenRouter): large open
  models with no machines to manage; for teacher data and upper-bound tests.
  Prices not checked.
- **Tinker** (Thinking Machines): you write the SFT/RL loop and it runs on their
  GPUs. Availability and pricing not checked.

**Two ways to use the cloud:**

1. **A remote model endpoint.** vLLM on Modal behind an OpenAI-compatible API, so
   local Ollama, Modal and hosted APIs are interchangeable through config. vLLM
   can restrict output to the action grammar. Each call takes roughly 0.1–1 s:
   fine for the live game and evaluations, too slow for millions of simulator
   steps.
2. **Ship the job.** The simulator is plain Python (gymnasium, numpy, torch) and
   runs inside the same container as the model, so rollouts batch through vLLM with
   no network trip per step. Modal's `.map` spreads evaluation seeds across cheap
   CPU containers.

**Rough costs** (*estimate*):

- A 7B LoRA SFT run over about 50M tokens: 1–3 hours on one H100, about $5–15 on
  Modal.
- GRPO: unknown until measured. Multi-turn rollouts are much slower than SFT;
  benchmark a short smoke run (about 50 steps) before projecting cost.
- Planner labels on CPU: from the M4 planner latencies in
  [RESULTS.md](RESULTS.md#expectimax-planner-and-value-leaves), a million depth-1
  labels is about 12 CPU-hours and depth-2 about 83, which parallelises across
  cores or cheap cloud CPUs.

**Guardrails:** a timeout on every cloud function, a workspace budget, a small
smoke run before every large one, weights cached on a Volume, and every run stamped
with commit, image, GPU type and model revision. CI never needs cloud credentials,
so cloud code stays a thin wrapper.

## Licensing and terms

Read from the documents themselves on 2026-12-22. This is our reading, not legal
advice, and nobody has been asked.

| Source | What it says | What it means here |
|---|---|---|
| Larian's general Fan Content Policy (updated 31 July 2025) | §4.5: "Do not prompt or train generative AI tools using Larian Studios IP"; it also bans extracting game audio "for any machine learning purposes" | It sends BG3 fan content to the separate BG3 Fan Content Terms, "not the terms of this Policy", so §4.5 doesn't bind BG3 directly. It still shows Larian's stance. |
| BG3 Fan Content Terms (updated 31 July 2025) | No AI or machine-learning clause. Fan content means art, fiction, cosplay, videos and streams, and Larian-supported mods. No compensation beyond what Wizards of the Coast's policy allows; the rights end on a breach of the BG3 EULA | They don't say whether a trained model or a dataset is fan content. |
| Wizards of the Coast Fan Content Policy (2017), incorporated by the BG3 terms | Fan content must be free; sponsorships, ads and donations are allowed; no paywalls | Anything published stays free. |
| BG3 EULA | Not read yet | Read it (it ships with the game) before running the extender at scale or publishing anything; look for clauses on third-party software and automation. |
| bg3.wiki | Text since 20 July 2024 is dual-licensed CC BY-SA 4.0 and CC BY-NC-SA 4.0; older text is CC BY-NC-SA 4.0 only; material owned by Larian or Wizards of the Coast is excluded; nothing on scraping or AI training | Lookup at play time is fine. A published dataset of wiki text carries attribution and the share-alike licence, and the NC text rules out commercial use. Whether weights trained on it are adapted material is unsettled. |
| Frontier API terms | Anthropic's Commercial Terms (D.4): no using the Services "to build a competing product or service, including to train competing AI models". OpenAI's Terms of Use: no using Output "to develop models that compete with OpenAI". Gemini API terms: no using the Services "to develop models that compete with the Services". All three give the customer the outputs | The owner treats fine-tuning existing open models on teacher outputs as ordinary practice, so a frontier teacher is allowed (decision 9). Revisit if a provider objects; an open-weight teacher replaces it. |
| Open-weight models | Qwen2.5 0.5B, 1.5B and 7B Instruct: Apache 2.0. Qwen2.5 3B: Qwen's research licence | Read the licence of every model on the size ladder before publishing weights. |

*Proposed working rule:* play, record and train privately. Publish no weights or
datasets containing game text or teacher outputs until the EULA is read and the
permissions above are settled. Code and the simulator are unaffected.

## Work plan

Under [AGENTS.md](../AGENTS.md), each item starts as exploration on an
`explore/<name>` branch, or as outcome work once the owner confirms the outcome.
New files need an inventory row in [ARCHITECTURE.md](ARCHITECTURE.md).

Three gates (decision 8). A gate's work can start early only where it doesn't
depend on what the previous gate is meant to find out.

### Gate 1: the simulator ML loop, on the Mac

Exit: the Qwen question answered with paired outcomes, and a student trained on
teacher and planner labels compared in the simulator.

1. **Regret grading and the feature ladder** (section 1). This answers the Qwen
   question and gives every later experiment a trustworthy measure.
2. **The training-step experiments:** the tiny transformer from random weights
   against the same one pretrained by us (section 6), base versus LoRA SFT at 0.5B and
   1.5B, and a GRPO smoke run (about 50 steps, KL-anchored to the SFT model) to
   measure its cost.
3. **Local hosting:** Ollama, MLX-LM or llama.cpp behind an OpenAI-compatible
   server, with the action grammar for constrained decoding.
4. **Rehearse teacher–student in the simulator:**
   - the teacher plays simulator fights and is graded against the planner; the
     same runs are the teacher cost pilot;
   - the student is trained with SFT on teacher labels and on planner labels;
   - a DAgger round with the planner on demand when the student blunders;
   - expert iteration on the student's own successes.
5. **A fight debrief** for simulator fights, reused for game fights later,
   computed only from what a player could see, so both give one set of
   diagnostics:
   - **grade:** *wipe* (everyone down at once); *near-wipe* (a member or allied
     NPC died, or at least 2 were down at once and that was half the party or
     all but one); *costly* (someone went down, or the party lost 30% or more
     of its max HP); *clean*;
   - **per turn:** action and bonus action left at the turn's end, failed orders
     by reason, unused free Extra Attacks;
   - **per fight:** rounds; per member, damage dealt and taken, downs, death and
     HP at the end; each down (who, which round, by whom, with what) and the kill
     order; per ability, casts, hits, misses, saves and damage, with the hit rate
     compared against the expected rate for each harness version; consumables
     used and still carried; friendly hits, damage from unseen sources, being
     surrounded (3+ enemies within 2.5 m), height differences of 2 m or more;
   - **flags:** *fled* (only Dash or Disengage, no damage dealt); *thin* (one
     member fought alone, or the fight lasted one round or less; not learned
     from); the same member down first again;
   - **traps** (*unverified*): naive "damage type did little" flags were nearly
     all false (about 80 over 30 sessions), so require at least 3 non-killing
     hits doing under half of what the same attack did elsewhere; polling
     undercounts downs ([orders and events](GAME_KNOWLEDGE.md#orders-and-events)),
     so count them from events; paired matches
     share dice, so resample by pair, not by match.
6. **A ledger of guesses about the engine,** each naming the live check that
   settles it, and a first-session script with `--check` and `--dry-run` modes so a
   live session isn't wasted on a typo.

### Gate 2: a minimal live probe, on the PC

Exit: one human-played fight captured with H0 that replays through the pipeline,
and the engine-guess ledger updated from what the session showed.

1. **First live session,** read-only checks first:
   - does `Osi.UseSpell` roll dice, and do the ignore flags matter;
   - dice seeding and pause behaviour;
   - which events actually fire;
   - whether hit chance can be read or recomputed (decision 7).

   Back up the saves: they are the scarcest thing we'll have.
2. **One human-played fight,** captured with the existing H0 collector.
3. **One ability and End Turn** through the UI-first path; the script route is
   probed separately ([How orders reach the game](#how-orders-reach-the-game)).

*Proposed* for every live session: the Gate 1 script runs only after its
`--check` and `--dry-run` modes pass, and both modes also run in CI. All traffic
is recorded from the first session on, one fight per file, with personal paths
removed and the raw engine events kept, so tests replay it offline and
recordings can be rebuilt after the code changes. Combat checks start from saves
made mid-fight on our own turn. Every load is verified with a marker and
followed by purging Osiris task queues, saves are sorted by their own time
rather than file dates, and each launch is health-checked
([reset traps](GAME_KNOWLEDGE.md#dice-pause-and-resets), *TODO_VERIFY*).

*Proposed* for the offline fake and probes: the fake learns our extender's
connection rules in the first live session (a rule found late, such as one
debugger client only, forces rework); every live bug becomes an offline test
with the live numbers; a probe makes no model calls, runs on a throwaway save,
writes one evidence file per question and decides its verdict with a pure
function tested offline, and never samples per tick (one stalled the game
5.9–7.5 s a tick); a check that a finished session's own logs can settle is
settled from them, with no game running. Avoid writing engine internals, tests
that can reach a live game's port, and test matrices nobody runs.

The passive capture (items 1–2) needs only the PC, so it can start whenever
Windows is available, alongside Gate 1.

### Between Gates 2 and 3: a narrow live comparison

Once one encounter replays and the basic UI commands work, and the command
contract accepts `UNKNOWN` candidates (decision 1): run Gate 1's base and SFT
checkpoints on the same repeatable starts (saves), with the same tools and no
teacher handoff. The result shows which full-game schema and tool work is worth
doing first.

### Gate 3: the full-game harness, designed from real captures

1. **Extend the schema to the full game:** dialogue, interaction, move-to,
   inventory, journal and notes, plus the harness's perception and geometry
   fields and the [action results](#action-results). The active turn becomes a
   set of entities, and events cover failed casts with their reason, downs,
   revivals, statuses applied and removed, and reactions used.
2. **The trajectory format** (see [Records](#records)).
3. **Tool layer, agent loop and recorder,** with the action grammar and
   constrained decoding. Model backends: local, any OpenAI-compatible endpoint,
   and a frontier API.
4. **Put the simulator behind the combat tools and a fake game behind the rest,**
   using a layered fake (a scripted game, then recorded traffic, then "unknown
   op"). Render simulator states through the schema, randomising fields the
   simulator doesn't model, so the student sees game-shaped input.
5. **The Modal app:** `serve` (vLLM), `train` (the same script as on the 4070),
   `evaluate` (fans out seeds), with the guardrails above.
6. **Opening-chapter runs:** the tool-equipped student alone first (the baseline),
   then teacher runs, the first student, and DAgger.
7. Then Act 1's fights, Act 1, the full game.

## Open questions

1. **Execution route:** script calls with the flags removed, UI input, or both.
   The sequence and evidence criteria are decided
   ([How orders reach the game](#how-orders-reach-the-game)).
2. **Which teacher:** frontier or open-weight, decided by the cost pilot
   (decision 9).
3. **Simulator freeze:** extend the simulator for option C and the geometry
   experiment before real captures, or wait for them as the freeze says (the
   default under the gated sequence)?
4. **Milestone values.** The structure is decided: the primary milestone is the
   smallest tested checkpoint that clears a preset success threshold using the
   same player-information tools, with difficulty, starts, reload allowance and
   success criteria fixed in advance; planner-assisted and teacher-assisted runs
   are reported separately. Open: the values.
5. **Licensing:** what the BG3 EULA says, whether trained weights or datasets count
   as fan content ([Licensing and terms](#licensing-and-terms)).
6. **Enemy attack bonus and damage dice:** does a player see them, through
   Examine or a tooltip (*TODO_VERIFY*)? They aren't in the hover information,
   and they decide how dangerous an enemy is. Until the first live session
   checks, the simulator text shows them. If the game hides them, the text drops
   them and shows what a player has instead, such as what each enemy did on its
   last turn.

## Risks

- **Simulator mismatch.** Planner labels, option C and simulator-trained skills
  are only as good as the simulator's match to BG3.
- **Live access is scarce.** Mitigated by the offline fake, recorded traffic, the
  engine-guess ledger and mid-fight saves.
- **Harness bugs become model mistakes.** A reach formula off by 0.5 m kept an
  agent from closing in (*unverified*). Every perception fact needs a live check.
- **Interface text drifts toward one model's failures.** Freeze the observation
  and action text between SFT and RL, and log every change made to fix a student
  failure.
- **Long-horizon play may need a larger model than hoped.** The size ladder
  measures it.
- **Terms read differently from how we read them.** Larian may count a trained
  model as fan content, or a provider may object to training on its outputs.
  Mitigated by keeping weights and data private until cleared, and by an
  open-weight teacher as a drop-in replacement.
