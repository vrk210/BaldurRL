# Small-model agent plan

**Status: draft for review, 2026-12-22.** Nothing here has run against the live
game. It records decisions the owner made in discussion, proposals that still need
the owner's confirmation, and open questions. Reviewers: see
[How to review](#how-to-review) at the end.

Labels used below:

- **Decided:** the owner chose this.
- **Proposed:** recommended, not yet confirmed by the owner.
- **Open:** needs an owner decision.
- **Estimate:** arithmetic or judgment, not a measurement.
- **Third-party:** evidence from [bg3-agent-harness](BG3_HARNESS_LESSONS.md), not
  verified by us.

## Goal

Beat Baldur's Gate 3 with the smallest open model that can do it, and use the
project to learn pretraining, SFT and RL hands-on. A frontier model beating the
game is not the goal. Combat comes first; the end goal is the full game, including
dialogue, exploration and navigation.

## Where we are

- **Simulator.** M0–M6 are frozen as a test bed and stand-in game
  ([ARCHITECTURE.md](ARCHITECTURE.md#stage-progression)). M5/M6 positioning is an
  abstract two-rank model with no coordinates. The freeze is revisited only when
  logged BG3 encounters show missing mechanics that matter.
- **Planners.** Exact chance-node expectimax is the maintained M0–M4 planner.
  Unbounded search matches the M2 dynamic-programming solver
  ([tests/m2_oracle.py](../tests/m2_oracle.py)), so M2 has an exact optimum. On M4
  the planner is depth-limited with learned leaves; it beats the threat-aware
  heuristic by +2.98 points at depth 2 and takes about 299 ms per decision
  ([RESULTS.md](RESULTS.md#expectimax-planner-and-value-leaves)). On M5/M6 no planner
  has been shown to beat the best heuristic.
- **M4 LLM experiments**, on branch
  [codex/m4-policy-review](https://github.com/vrk210/BaldurRL/tree/codex/m4-policy-review)
  (forked from 4060b68, well behind main):
  - Frozen Qwen2.5-1.5B features feed a linear or shared scorer, warm-started by
    imitation, then trained with MaskablePPO.
  - Every PPO run was 24 Adam steps (768 decisions), checked from the saved
    optimizer state. RL was effectively not tested.
  - Every evaluation was n=24 fights, a 95% interval of about ±18 points.
  - Raw state reaches the scorer alongside the Qwen features (`run.py:60`,
    `shared_action_head.py:45-46`), so Qwen's contribution is unidentified.
- **Game side.** The schema ([integration/schema.py](../integration/schema.py)),
  a passive collector ([bg3/h0](../bg3/h0/README.md)), and a file-based command
  protocol whose only actions are `use_ability` and `end_turn`
  ([integration/commands.py](../integration/commands.py)). None of it has been
  loaded in the game.
- **Execution decision of 2026-10-09:** send actions through the normal UI
  ([BG3_INTEGRATION.md](BG3_INTEGRATION.md#windows-verification-and-future-execution-path)),
  because `Osi.UseSpell` skips player preconditions.
- **Prior art.** [BG3_HARNESS_LESSONS.md](BG3_HARNESS_LESSONS.md) collects what
  bg3-agent-harness learned. Their Claude Opus 5.5 played the whole game on
  Explorer: 38.9 hours, 20,809 tool calls, $711, with 91 of 149 fights reloaded,
  on a harness fixed during the run. *Third-party.*

## Decisions

All **decided** by the owner on 2026-12-22 unless marked.

1. **The model makes every choice.** The harness never filters, ranks,
   recommends or automates a choice. If it ever says "best move: …", the wins
   become the harness's.
2. **Division of labour.**
   - The **model** does every choice, plus odds and arithmetic: hit chance,
     expected damage, whether a kill is possible. It also does planning, memory
     use and knowledge use.
   - The **harness** owns rules and legality, geometry, and perception: legal
     actions as the game shows them, the game's refusal reasons, distances, reach
     this turn ("melee now / needs Dash / out of range"), line of sight, the
     game's path preview, who an area effect would hit, high ground, hazards and
     surfaces.
   - Why: geometry from text coordinates is a representation problem. Opus made
     17 moves beyond its remaining movement before their harness added reach
     labels (*third-party*). A human gets this information from the screen.
3. **Teacher–student is the main data source.** A larger model plays the real
   game and its play is recorded in the student's exact format. A planner and the
   student itself also play and label.
4. **Search at play time** (option C below) is viable and worth building for
   combat.
5. **The small model gets player-legitimate tools:** wiki lookup, notes, the quest
   journal and the map. A cheaper path than full teacher playthroughs is wanted:
   the student plays itself and calls the teacher only when stuck.
6. **Platform.** *Proposed.* Game on the Windows PC with Norbyte's Script Extender
   (BaldurRL's collector, runbook and CI already target it); training on its RTX
   4070 under WSL2; the Mac for offline work now. See
   [Compute and hosting](#compute-and-hosting).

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
   (*third-party*).
5. The recorder saves the observation, the action and the result.

Combat waits for the model. Outside combat the world keeps running while the model
thinks (the Esc menu doesn't pause BG3, *third-party*), so it needs a fast local
model.

### Observation

Only what a player could see, following bg3-agent-harness's fair-play rule:
entities only when a party member perceives them, fields the game's UI shows, no
internal ids or story flags. On top of that, the harness's perception and geometry
facts from decision 2. HP is exact (current/max), never a rounded percentage.
Enemy AC appears only once the game reveals it. Hit chance is **not** shown, because
odds are the model's job; see [Open questions](#open-questions).

### Action interface

*Proposed.* Not JSON tool calls: small models handle them badly (Qwen3-1.7B
described the tools instead of calling them, *third-party*), and JSON wastes
tokens.

- **Main interface:** a compact action language such as `cast fire_bolt e12`,
  `move_to e7`, `say 2`, `wiki "Sleep"`. A grammar constrains generation, so every
  output is well formed.
- **For combat, optionally:** list the actions the game currently allows and have
  the model score each one with its own token probabilities. Nothing is generated,
  so nothing can be malformed, and it suits RL. Movement then has to target an
  entity or landmark rather than free coordinates.

### Tools

*Proposed.* About 20 verbs with arguments. bg3-agent-harness ended with 94 tools,
fine for Opus and too many for a small model.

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

*Proposed.* One trajectory format for teacher, student and planner:

- each step's rendered observation, action and result;
- the raw snapshot and events (so rendering can change later);
- who acted (teacher, student, planner) and, for a teacher handover, why;
- reload links: two attempts from the same save, so the pair is usable as
  preference data;
- provenance: game build, extender version, mod and harness commits, model and
  revision, seed.

### How orders reach the game

**Open.** The 2026-10-09 decision says to revisit it on new evidence, and
bg3-agent-harness supplies some (*third-party*). Removing three ignore flags made the
game itself refuse illegal casts (4 of 4), though costs then need checking after
each action.

| Route | For | Against |
|---|---|---|
| Script calls with the flags removed | Much less work; reliable targeting | Costs must be audited after every action; not human input |
| UI input (extender key presses, Windows input as fallback) | Most faithful to human play | Focus, targeting and timing are hard; unproven |

Level-up screens, menus and reaction prompts need a UI layer either way. Probe both
routes in the first live session.

## How the model learns

### 1. Measure first

Before training anything new, make results trustworthy. All of this runs on the
current simulator.

- **Grade decisions by regret, not win rate.** Use the M2 exact optimum and the M4
  planner as references. A 24-fight evaluation can't separate the models.
- **Answer the Qwen question** from the M4 work with a feature ladder: raw state,
  a random projection, randomly initialised Qwen, pretrained Qwen, and pretrained
  Qwen plus raw state. Each is trained the same way and graded by regret. Also
  ablate inputs on the existing heads.
- Pair seeds through [evaluation/seeds.py](../evaluation/seeds.py) as the repo
  already does.

### 2. Teacher–student

1. **Pick and grade the teacher in the simulator first.** The teacher plays
   simulator fights through the same text interface and is graded against the
   planner. That shows how far to trust its combat labels before any money goes to
   the real game.
   - **Frontier API (Opus and similar):** the strongest, and it finished the game
     (*third-party*). **Open:** check the provider's terms on training models with
     its outputs; several restrict it.
   - **Large open model on Modal (70B and up):** no terms problem. It exposes its
     full probability over answers, so a student from the same model family can
     learn the whole distribution (logit distillation), not only the chosen
     action. Weaker; nobody knows whether it can finish the game.
2. **The teacher plays the real game**, recorded in the student's format. Variety
   comes from many short runs (the opening chapter with different seeds, parties
   and choices), not one long playthrough. Their opening-chapter runs took 9–13
   minutes and $1.46–4.34 each (*third-party*); 100 such runs would be about
   $150–450 at those rates (*estimate*).
3. **Filter and relabel.**
   - Keep clean fights and steps that moved a quest forward.
   - Reloads give pairs for free: a losing and a winning attempt from the same
     save, usable for preference training (DPO).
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
  becomes training data. You pay for the hard moments only.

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

Last, as fine-tuning: GRPO with group rollouts from the same state, at scale in
the simulator, and in short in-game episodes. Seeded dice (`ServerRollStreams`,
*third-party*) make paired in-game comparisons possible. A fight takes minutes, so
in-game RL means hundreds of episodes, not millions.

### 6. Knowledge: lookup or weights

- Start with wiki lookup: cheap, reliable for rare facts, and fair play.
- Try continued pretraining on BG3 text as an experiment: broad knowledge sticks
  well, but rare facts need many repetitions to memorise.
- **Open:** check the wiki's licence, and Larian's fan-content line "Do not prompt
  or train generative AI tools using Larian Studios IP" (flagged as unsettled in
  bg3-agent-harness's launch checklist), before training on game text or
  publishing anything trained on game data.

### 7. Experiments that measure what the model carries

Each design choice has a model-only counterpart worth testing:

| Comparison | What it shows |
|---|---|
| Odds computed by the model in written steps vs by intuition, at each model size | Whether a small model needs to show its working |
| With vs without the harness's derived combat facts (reach, damage ranges) | How much of the skill the harness carries |
| Wiki lookup vs continued pretraining | Where knowledge should live in a small model |
| Planner labels vs teacher labels vs both | Which teacher the student learns more from |
| Feature ladder (section 1) | What a pretrained LLM adds over raw state |

Comparing harness geometry against raw coordinates needs a simulator with
coordinates, so it waits on the same freeze decision as option C.

### 8. Model size

*Estimate, not a measurement.* Combat and dialogue may work at 1.5–4B with good
data; the full game with navigation and memory more like 7–14B. The size ladder
answers it. Opus's mistakes in bg3-agent-harness (unused bonus actions, hoarded
Revivify scrolls, the back line falling first) were zero-shot habits, which training
fixes; they don't bound a trained specialist.

## Compute and hosting

### Mac (M3 Pro, 18 GB unified memory), available now

- The simulator, the planners, the offline fake game and all harness code.
- Local inference behind an OpenAI-compatible server: Ollama (the M4 branch's
  client already uses it), MLX-LM's server, or llama.cpp's server, which supports
  grammars for constrained decoding. Up to about 8B at 4-bit comfortably.
- LoRA training on 0.5–1.5B models with MLX.
- Later, the Mac can serve a 4–14B model over the home network while the PC runs
  the game.

### PC (Ryzen 7800X3D, RTX 4070 12 GB, 32 GB RAM, 2 TB)

*Estimates* from bytes per parameter:

- Full fine-tune with AdamW in mixed precision takes about 16 bytes per parameter
  plus activations: 0.5B fits (about 8 GB), 1.5B doesn't (about 24 GB).
- LoRA in bf16: 1.5B and 3B fit; 7B needs 4-bit QLoRA (weights about 4–5 GB).
- During live play, BG3 and the policy share the 12 GB. A 1.5B model at bf16 is
  about 3 GB. Lower BG3's graphics settings, and collect and train at different
  times.
- CUDA tooling (PyTorch, TRL, PEFT, bitsandbytes, vLLM) runs under WSL2; vLLM
  needs Linux.

### Cloud

Prices fetched 2026-12-22. Modal lists per-second prices, multiplied out here.
RunPod's page was updated 2026-12-15.

| GPU | Modal (per hour) | RunPod on-demand (per hour) |
|---|---:|---:|
| L4 | $0.74 | — |
| L40S | $1.99 | $1.09 |
| A100 80 GB | $2.69 | $2.09 (PCIe), $2.19 (SXM) |
| H100 | $4.29 | $2.89 (PCIe), $4.39 (SXM) |
| H200 | $4.99 | $5.29 |
| RTX 4090 | — | $0.89 |

- **Modal:** Python functions run on GPUs, scale to zero, and bill per second. It
  has workspace budgets and spend limits. Its pricing page mentions about $30 a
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

1. **A remote model endpoint.** vLLM on Modal behind an OpenAI-compatible API;
   local Ollama, Modal and hosted APIs become interchangeable through config. vLLM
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
- A GRPO run: a few hours.
- Planner labels on CPU: from the M4 latencies above, a million depth-1 labels is
  about 12 CPU-hours and depth-2 about 83, which parallelises across cores or
  cheap cloud CPUs.

**Guardrails:** a timeout on every cloud function, a workspace budget, a small
smoke run before every large one, weights cached on a Volume, and every run stamped
with commit, image, GPU type and model revision. CI never needs cloud credentials,
so cloud code stays a thin wrapper.

## Work plan

Under [AGENTS.md](../AGENTS.md), each item starts as exploration on an
`explore/<name>` branch, or as outcome work once the owner confirms the outcome.
New files need an inventory row in [ARCHITECTURE.md](ARCHITECTURE.md).

### On the Mac now

1. **Regret grading and the feature ladder** (section 1). This answers the Qwen
   question and gives every later experiment a trustworthy measure.
2. **Extend the schema to the full game:** dialogue, interaction, move-to,
   inventory, journal and notes, plus the harness's perception and geometry
   fields.
3. **The trajectory format** (see [Records](#records)).
4. **Tool layer, agent loop and recorder,** with the action grammar and
   constrained decoding. Model backends: local (Ollama, MLX or llama.cpp), any
   OpenAI-compatible endpoint, and a frontier API.
5. **Put the simulator behind the combat tools and a fake game behind the rest,**
   following bg3-agent-harness's layered fake. Render simulator states through the
   schema, randomising fields the simulator doesn't model, so the student sees
   game-shaped input from day one.
6. **Rehearse teacher–student in the simulator:**
   - the teacher plays simulator fights and is graded against the planner;
   - the student is trained with SFT on teacher labels and on planner labels;
   - a DAgger round with the planner on demand when the student blunders;
   - expert iteration on the student's own successes.
7. **The Modal app:** `serve` (vLLM), `train` (the same script as on the 4070),
   `evaluate` (fans out seeds), with the guardrails above.
8. **A fight debrief** for simulator and game fights: grade (wipe, near-wipe,
   costly, clean), unused actions and bonus actions at turn end, consumables
   carried, first member down, fled and thin fights. The same diagnostics apply to
   both.
9. **A ledger of guesses about the engine,** each naming the live check that
   settles it, and a first-session script with `--check` and `--dry-run` modes so a
   live session isn't wasted on a typo.

### Needs the PC

1. **First live session**, read-only checks first:
   - does `Osi.UseSpell` roll dice, and do the ignore flags matter;
   - dice seeding and pause behaviour;
   - which events actually fire;
   - both execution routes.
   Back up the saves.
2. **A minimal harness:** observe, act, record.
3. **Opening-chapter runs:** the tool-equipped student alone first (the baseline),
   then teacher runs, the first student, and DAgger.
4. Then Act 1's fights, Act 1, the full game.

## Open questions

1. **Platform:** Windows with Norbyte's Script Extender (proposed), or Linux
   dual-boot with bg3le, bg3-agent-harness's reference platform?
2. **Execution route:** script calls with the flags removed, UI input, or both.
3. **Teacher:** a frontier API (check its terms on training with outputs) or a
   large open model.
4. **Hit chance:** the game shows it to a human on hover. Keep it hidden because
   odds are the model's job (current default), or show it as something a player
   sees?
5. **Simulator freeze:** extend the simulator for option C and the geometry
   experiment before real captures, or wait for them as the freeze says?
6. **Difficulty and milestones:** which difficulty counts, whether reloads are
   allowed, and what counts as beating each rung of the ladder.
7. **Licensing:** Larian's fan-content line and the wiki's licence, before
   training on game text or publishing models or data.

## Risks

- **Simulator mismatch.** Planner labels, option C and simulator-trained skills
  are only as good as the simulator's match to BG3.
- **Live access is scarce.** Mitigated by the offline fake, recorded traffic, the
  engine-guess ledger and mid-fight saves.
- **Harness bugs become model mistakes.** bg3-agent-harness's reach formula was
  off by 0.5 m and its agent kept failing to close in (*third-party*). Every
  perception fact needs a live check.
- **Interface text drifts toward one model's failures.** Freeze the observation
  and action text between SFT and RL, and log every change made to fix a student
  failure.
- **Long-horizon play may need a larger model than hoped.** The size ladder
  measures it.

## How to review

Reviewers get this document and the repository. Check:

1. **Consistency with recorded decisions:** AGENTS.md, ARCHITECTURE.md (the
   simulator freeze), RESULTS.md (planner numbers) and BG3_INTEGRATION.md (the
   execution decision). Flag every place this plan would change a recorded
   decision without saying so.
2. **Every number:** the repo's own numbers against RESULTS.md; third-party
   numbers against [BG3_HARNESS_LESSONS.md](BG3_HARNESS_LESSONS.md) and its
   sources; estimates for arithmetic errors.
3. **Feasibility on the hardware stated,** especially the memory claims.
4. **Whether any proposed harness feature filters, ranks, recommends or automates
   a choice,** which decision 1 forbids.
5. **Missing alternatives** that would reach the goal with less work.

Findings follow the repo's rule: a reproduction, a measurement or a cited source,
or else they are questions.
