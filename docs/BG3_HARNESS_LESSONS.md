# BG3 harness lessons

Lessons for building a harness in which a language model plays Baldur's Gate 3,
sorted by where each lands in BaldurRL.

**Evidence status.** None of this has been checked in a BaldurRL live session.
Treat every game fact here as `TODO_VERIFY` in the sense of
[GAME_KNOWLEDGE.md](GAME_KNOWLEDGE.md) until our own live session settles it.

- The game facts were observed on Patch 8 Hotfix 11 (Steam build 27290467).
- Numbers about how LLM agents play come from recorded frontier-model play
  (mostly Claude Opus 5.5) on Explorer difficulty, most of it before scripted
  casts rolled dice (see [Script casts](#script-casts-skip-their-dice-and-the-games-rules)).
  They describe kinds of failure, not rates to fit the simulator to.

## Five things that change our plan

1. **Probe dice, legality flags and pause in the first live session.** Script
   casts auto-hit and skip the game's rules unless three flags are removed. Every
   load reseeds the dice from the clock, but the dice can be seeded. The Esc menu
   doesn't pause the game. These decide whether any data we collect reflects the
   real game.
2. **Let the engine judge legality, and read outcomes from state changes.** The
   game can't be asked in advance, but with the flags removed it refuses illegal
   targets itself. Its success and failure events mislead; HP, resource and status
   changes don't.
3. **One action per decision, with fresh state and a list of what changed.**
   Whole-turn plans made from one read went badly. Reach labels, persistent hazard
   lines and an explicit action economy each fixed a logged failure. This matches
   the simulator's one-decision-per-step design ([Model interface](#model-interface)).
4. **LLM agents waste turns the way Qwen did in the M4 policy experiments.** In
   one session the bonus action was still unused at 27 of 29 turn ends. A Fighter
   ended its turn after Action Surge with 2 actions unused. These can be counted in
   simulator and game fights alike ([How agents fail](#how-llm-agents-fail-in-real-fights)).
5. **Most of the harness can be built and tested without the game.** Numbered
   guesses about the engine settled by live checks, an offline fake of the game,
   and recorded live traffic replayed in tests ([Process](#working-with-scarce-live-access)).

## Platforms

- **Linux, the game's native build, with [bg3le](https://github.com/lenonk/bg3le)**,
  a Linux port of Norbyte's Script Extender.
- **Windows, with [Norbyte's Script Extender](https://github.com/Norbyte/bg3se):**
  version 33.0.0.0 loads on Patch 8 Hotfix 11.
- **macOS:** [tdimino/bg3se-macos](https://github.com/tdimino/bg3se-macos) (MIT,
  v0.44.0, 2026-09-15) is a separate rewrite of the extender for Apple Silicon. It
  has Osiris, about 73% of `Ext.Entity`, and a Unix-socket console at
  `/tmp/bg3se.sock`. It has no Lua debugger, no input injection and only a stub
  UI.
- BaldurRL's own collector, [bg3/h0](../bg3/h0/README.md), targets Windows with
  Norbyte's Script Extender.

## Talking to the game

How to send commands, detect outcomes and reset fights through the Script
Extender.

### Script casts skip their dice and the game's rules

`Osi.UseSpell` casts carry `IgnoreSpellRolls`, `IgnoreCastChecks` and
`IgnoreTargetChecks`. They can be removed in a `SpellCastState` creation hook,
before the roll. With the flags left on: 8 of 8 hits at AC 35, 368 of 368 weapon
attacks dealt damage, and Rage went off out of combat. `IgnoreHasSpell` must stay;
removing it refused every cast.

**For us:** probe this first on whichever extender we use. Track hit rate against
the expected rate for every harness version.

### The engine is the legality oracle, but only after the order

With the flags gone, the game refused all four illegal targets tried (Sleep on a
48 HP target, Healing Word on an undead, a swing at a corpse, Help on a healthy
ally), with nothing spent. The reason is in `SpellCastOutcome.Result`
(InvalidTarget, CantSpendUseCosts, Countered). A pre-check still has to cover what
the engine skips, such as Hide while Flanked, and a hand-written pre-check makes
its own mistakes: one refused a level-12 Fighter's extra attacks.

**For us:** take `ILLEGAL` labels from engine refusals. Keep target legality
`UNKNOWN` until a cast is tried. Log refusals as negative examples.

### Script casts don't always pay their full cost

An item spell recorded no cooldown, spell slots came back free 3 times, and a
countered cast paid only its action. The harness has to charge whatever the engine
didn't.

**For us:** compare resources before and after every action, or demonstrations
will teach free spell slots.

### Orders can vanish without an event, and retrying can double-spend

In combat, a cast that hasn't started after 3 s (8 s for jumps) is lost. Orders
drop right after the caster is hit or while an enemy reaction plays. An automatic
re-send 1 s after a Counterspell bought two casts for one action.

**For us:** return a `NOT_STARTED` outcome and never retry. Hold the next order
until the cast lands, its cost is taken, or 10 s after a reaction prompt closes.

### Success and failure events mislead; state changes don't

- `CastSpellFailed (Canceled)` can follow a hit that landed, and hovering a spell
  emits `CastSpellFailed`.
- A late hit can be credited to the next order.
- There are no miss or crit events. A miss shows as a 0-damage row, or as nothing.
- StoryActionID is 0 for bombs, and hits land up to 1.5 s after the cast.
- A Throw's hits arrived 10 ms before its `CastedSpell` on one load and 224 ms
  after it on the next.
- A 15 s poll recorded 21 of 35 downs.

**For us:** take a snapshot before and after each decision and define its outcome
as the difference. Capture events with listeners and sequence numbers. Train on no
target that depends on event order.

### Some turns belong to the game, and some turns are shared

Goaded, Commanded and Confused characters are played by the game's AI. Surprised
turns pass by themselves. A Fear walk drops orders. A character at 0 HP without
Downed keeps the turn open. Party members can share one turn group, and the new
round's TurnStarted arrives before the old round's TurnEnded.

**For us:** record who controls each turn. Don't query the policy, or log a
training sample, on a turn the game plays.

### Melee reach is the weapon's range plus both creatures' movement radii

The engine cast from 2.0 m and refused at 2.05 m: 1.5 + 0.249 + 0.249 m. An
estimate off by 0.5 m kept an agent from closing in.

**For us:** copy the exact geometry into simulator legality, or attacks near the
edge get the wrong label.

### Reactions only work through the UI, and they're fragile

Prompt layouts vary. Back-to-back prompts arrive 30-82 ms apart, and orders paused
by a prompt didn't resume.

**For us:** start with fixed Always/Never reaction settings. Make reactions their
own decision type later.

### Dice can be seeded, but the game can't be paused

Every load reseeds from the wall clock. Writing `ServerRollStreams` (BaseSeed,
`Streams[i].Seed`, `NumRolls=0`) right after the load repeats the roll sequence, as
long as rolls happen in the same order. Turn Karmic Dice off. The Esc menu doesn't
pause BG3: NPCs walk and game time runs 1:1. Whether enemy AI is deterministic
under a seed is untested.

**For us:** this makes paired-seed comparison of policies possible in the real
game. Turn-based combat waits for the model; exploration doesn't.

### Resetting between episodes has traps

- A load is finished when a new server Lua state exists. The UI lags, and pressing
  again loads the save twice.
- Osiris task queues are saved with the game and replay after a reload.
- Steam Cloud restores old saves with new file dates.
- A revived character stuck in an unfinished action can only be cleared by a
  reload.
- 14 of 685 launches started broken without any error.

**For us:** verify every load with a marker. Purge task queues. Sort saves by the
save's own time. Health-check each launch. Discard an episode after repeated
`NOT_STARTED` results.

### Scripted fight setups need every step read back

`SetRelation` alone didn't make two teams enemies; `SetHostileAndEnterCombat` did.
Joining the party cut one character from 52 to 11 max HP. Saves dropped stat
grants. Teleports landed 0.4-2.6 m off target.

**For us:** generated real-game fights can add volume, but only if each start
state passes a check.

### Each Script Extender build fails differently, and silently

- On bg3le, creation events arrive a tick late, and the roll-finished and
  DealDamage events never fired.
- On Norbyte's Windows extender, a UI command outside `Ext.UI.Defer` returns OK and
  does nothing, and only one debugger client can connect.
- Everywhere, a listener with the wrong argument count registers fine and never
  fires.

**For us:** test every event source and command path on our extender before
building on it.

### Keep each game call short, and send all traffic through one function

Calls should answer in under 1 s; long actions become jobs the bridge polls. One
function sends all the Lua.

**For us:** this shape is also what makes the offline fake possible
([Process](#working-with-scarce-live-access)).

## Schema changes

Changes to [integration/schema.py](../integration/schema.py), based on what the
game exposes and how.

| Field | Change |
|---|---|
| Active turn | A set of entities, not one. Each has initiative, can-act, acted, ended, and who controls the turn. |
| Resources | `{name, level, amount, max}` from `ActionResources`, named via `Ext.StaticData`. Movement is in metres, as a float. |
| Armor class | `Resistances.AC`. Always for the party; for enemies only through Examine, when visible. Can be missing. |
| HP | Current and max, never a rounded percentage: a character at 1/218 HP read as 0% was treated as downed. Add temporary HP. |
| Abilities | Prepared, on cooldown, cost (from the stats `UseCosts`), range and target kind. Each upcast and variant is its own candidate. A prepared caster's spellbook lists the whole class. |
| Legality | Keep our pre-check separate from the engine's after-the-fact result. Target conditions stay `UNKNOWN` until the cast is tried. |
| Targets | At most 2 per `Osi.UseSpell`. Two-step spells (Revivify, Dimension Door) don't fit. |
| Events | Add cast_failed with its reason, downed, revived, status applied and removed, and reaction used. StoryActionID is optional. There are no miss or crit events. |
| Hit chance, dice | Hit chance isn't available server-side; only the targeting UI computes it. The real d20, total and target AC are readable from `SpellCastRolls`. That suits logs and labels; showing it to the policy would leak information a player doesn't have. |
| Provenance | Stamp every episode with the game build, extender, mod and harness hashes. A harness bug changes the game's dynamics. |

## Model interface

Changes to what a model sees and does, each prompted by a logged failure. Each
lesson says whether the effect was measured.

- **One action per call, followed by what changed.** *Design decision.* A
  whole-turn tool let agents play fights as whole turns planned from one read,
  with automatic heals, retargeting and fallbacks baked in. Replacing it with one
  action per call, each returning what changed, removed that.
  **For us:** attach the events since the last decision to each snapshot.
- **Work out reach for the model.** *Failure measured.* 17 moves failed as
  "beyond remaining movement" (164 s), aimed at enemies 12-20 m away. A REACH line
  (melee this turn, with Dash, or farther) addressed it.
  **For us:** label every attack candidate "melee now", "needs Dash" or "ranged
  only".
- **Offer only actions the game lists, under its own names.** A playbook once
  suggested a tabletop Dodge action that BG3 doesn't have. Spell variants failed
  across several sessions. Engine ids took up a third of a 2.5 KB action list.
  **For us:** build candidates from the game's own list, with variants as separate
  named candidates.
- **Never let a choice be refused after it costs something.** Bless on 3 targets
  was refused and lost the whole action (the engine call takes 2).
  **For us:** run legality while building the candidate list, so the policy can't
  pick a refusable action.
- **Show lasting threats in every state, not once as a change.** *Failure
  measured.* A sleeping party member was shown once and then forgotten for three
  rounds. In all 11 lost runs of one fight, a Cloudkill cloud sat on the party.
  **For us:** render conditions, hazards, concentration and turn limits at every
  step.
- **Show the action economy, and what ending the turn gives up.** Even with free
  attacks tagged (`[Extra Attack: free]`), a level-12 rerun left 7 free Extra
  Attacks unused.
  **For us:** render "Action 1 · Bonus 1 · Extra Attack free" and label the
  end-turn candidate with what it forfeits. This targets the early end-turn
  failure seen in the M4 policy experiments.
- **Name the acting character first.** 24 end-turn calls went to turns already
  over, and on a shared turn one character's leftover resources were read as
  another's.
  **For us:** start each rendering with "ACTING: name", and tie every candidate to
  that character.
- **Give feedback as facts, not advice.** A hint ("probably just outside reach:
  step closer") sent a Sneak Attack into the same refusal twice.
  **For us:** state the game's own reason an action is unavailable.
- **Never truncate enemy turns out of the log.** *Measured.* 264 of 283 truncated
  results were in fights, and the rows cut were the enemies' turns.
  **For us:** include a short log of everything since the last decision.
- **Render in a fixed order, and group the clutter.** Cost text came out in
  different orders on different runs. One session listed 60 spent actions, and
  unavailable ones took about 1.2 KB per turn. The M4 policy experiments found
  candidate order matters.
  **For us:** fix the field order, drop unavailable actions from the candidates,
  and shuffle candidate order in training.
- **Terse lines save about 20%, but "as before" shortcuts assume a long memory.**
  *Measured.* Compaction cut 18-22% of tokens across 310 results with no facts
  lost, but some results said "actions as listed before".
  **For us:** use terse rows (`e12 Goblin 7/12 4.5m`), but give a small model the
  full candidate list every step.
- **Small Qwen models struggle with tool calling.** *Measured once.* Qwen3-1.7B
  described the tools instead of calling them. Qwen3-4B made five correct calls
  with thinking off, and with thinking on was still thinking after 3,000 tokens.
  **For us:** pick from candidates or use a compact action grammar rather than
  tool calls, and cap reasoning tokens.
- **Interface text drifts toward one model's failures.** Rules and result texts
  tuned to one model's mistakes bias any comparison between models. The fix: split
  rules from coaching, freeze the text, and test on held-out starts.
  **For us:** log every text change made to fix a Qwen failure. Keep the text
  frozen between SFT and RL, and evaluate on held-out fights.

## How LLM agents fail in real fights

Ranked by how often or how badly each failure hurt. Counts come from 24 per-fight
records, two full session transcripts and 67 lessons an agent wrote for itself
during a full-game run. They are from Claude Opus on Explorer before scripted casts
rolled dice, and skew toward fights that went badly (22 of the 24 were reloaded).

| Count | What |
|---|---|
| 91 of 149 | fights in a full-game run needed a reload |
| 27 of 29 | turn ends in one session with the bonus action unused |
| 7 of 10 | fights with a party death ended with a Revivify scroll still carried |
| 12 of 15 | fights with a down where a back-line caster went down first |

1. **Reloading and repeating the plan that lost.** The final fight took 12 or more
   tries. Some reloads came after a single round of a fight that was going fine.
2. **The back line goes down first, and the party strings out.** Wyll went down
   first in 8 of the 15 fights with a down. 11 of the 67 lessons say some version
   of "stay together" or "keep back".
3. **Hoarding the item that would save someone.** In 9 of the 15 fights with a
   down, a healing potion was still carried at the end. Only 11 of the 24 fights
   used any consumable at all.
4. **Wasting the action economy.** The bonus action was left unused at 27 of 29
   turn ends in one session and 14 of 34 in another; the main action at only 2 and
   1. Not every character has a useful bonus action, so these are upper bounds on
   waste. With dice working, a GPT-6 Fighter used Action Surge and then ended the
   turn with 2 actions, the bonus action and 10.5 m of movement unused.
   **For us:** this is the same failure as Qwen ending turns with an attack
   available, so the diagnostic carries straight over.
5. **Fighting from bad ground, and taking damage from enemies they can't see.**
   Enemies held high ground (2 m or more) in 9 of 24 fights, and a member was
   surrounded by 3 or more in 7 of 24. Over six sessions, unseen attackers dealt
   434 of 666 damage taken.
6. **Leaving the fight instead of winning it.** With dice working, 4 of the 6 runs
   counted as wins in one scenario were the party fleeing to camp or hiding.
7. **Picking the wrong target.** About 18 of the 67 lessons correct the kill order.
8. **Hitting their own side.** No counts. One example: Silence cast on the party's
   own cluster blocked its own smites and heals.
9. **Leaving downed allies to die.** In one match a downed Wizard went unhelped for
   a round, then died.
10. **Buffs that backfire.** A Haste spell lapsed, the character was left
    Lethargic, and a death followed.

## Tactics, graded

What recorded LLM play says about tactics the simulator suggests, and what it
converged on that the simulator can't express yet. Grades: *measured*, *repeated
observation*, or *advice only*. All of it is from before dice worked unless marked.

Hypotheses from the simulator:

- **Focus fire holds, if weighted by threat.** *Repeated observation.* Kill
  casters, revivers, bombers and spawners first (about 18 lessons).
- **Healing at an HP threshold has no real-game number.** *Advice only.* What was
  observed is "get the downed up at once" (9 lessons).
- **Coordinated positioning splits into two rules.** *Repeated observation.* Hold
  chokepoints with casters behind; spread more than 4.5 m apart against area
  damage.
- **Early Action Surge: no evidence** either way.

New candidates:

- **Take high ground, or break line of sight.** *Repeated observation.* One fight
  took three reloads against enemies on high ground, then a clean win once the
  party took it.
- **Multi-hit attacks against per-hit damage caps.** *Measured once.* 11 of 14 hits
  on one boss did 1 damage each.
- **Open with control, area spells or summons.** *Repeated observation.* Without
  dice, saves always failed, so this is overstated.
- **Prepare before boss fights:** rest, Aid, a save. *Repeated observation.*
- **Spend consumables during the fight.** *Advice.* Measured as not done (see
  above).
- **No first-mover edge detected.** *Measured, with dice working.* The side acting
  first won 8 of 20 matches (95% interval 22-61%). That's too few matches to rule
  out a moderate edge.

## Fight debrief

A per-fight record computed from what a player could see. Computed the same way for
simulator fights and game fights, it gives one set of diagnostics across both.

**Grade:**

- **wipe:** everyone down at once.
- **near_wipe:** a member or allied NPC died, or at least 2 were down at once and
  that was half the party or all but one.
- **costly:** someone went down, or the party lost 30% or more of its max HP.
- **clean:** none of these.

**Per turn:** action and bonus action left at the turn's end, failed orders by
reason, and unused free Extra Attacks.

**Per fight:**

- Rounds. Per member: damage dealt and taken, downs, death, HP at the end.
- Each down: who, in which round, by whom and with what. The kill order.
- Per ability: casts, hits, misses, saves and damage. Consumables used and still
  carried.
- Friendly hits, damage from unseen sources, surrounded (3+ enemies within 2.5 m),
  height difference of 2 m or more.
- Flags: **fled** (only Dash or Disengage, no damage dealt); **thin** (one member
  fought alone, or the fight lasted one round or less; don't learn from it); the
  same member down first again.

**Traps:**

- "Damage type did little" flags are nearly all false when computed naively (about
  80 false flags over 30 sessions, mostly riders and per-hit caps). Require at
  least 3 non-killing hits doing under half of what the same attack did elsewhere.
- Polling undercounts downs (21 against 35). Count from events.
- Paired matches share dice, so resample by pair, not by match.

## Working with scarce live access

How to develop against a game you can rarely run. Most of the work can be built and
tested offline; live sessions are for settling specific questions.

- **Keep a numbered list of guesses about the engine, each with the live check
  that settles it.** Write each verdict back in place. Expect many to fail: half of
  one set of six UI guesses failed on first contact with the game.
  **For us:** every `TODO_VERIFY` and `UNKNOWN` names its probe.
- **Make the live script fail offline first.** An offline checker validates tool
  names, ops, Lua syntax and saves so a live window isn't spent on a typo. Without
  one, every live window can die at launch on a single coding error.
  **For us:** give the live runner `--check` and `--dry-run` modes, and run both in
  CI.
- **Run each live session with one command, in a fixed order.** Read-only checks
  first, then checks that change state, then ones likely to crash. The output is a
  PASS/FAIL/SKIP table with evidence. A first live window of 97 checks found 7 real
  failures.
- **Start combat checks from saves made mid-fight, on your own turn, and verify
  every load.** A check that walks toward enemies may find none in view and skip
  its rows. Losing the saves blocks live checks on the next game update.
  **For us:** back up the saves. They're the scarcest thing we'll have.
- **Record every live session's traffic from day one, with personal paths
  removed, and replay it offline.** Keep the raw engine events too, so recordings
  can be rebuilt after the code changes.
  **For us:** record one fight per file.
- **Build the offline fake in layers, and copy the real connection rules.** It
  answers from a scripted game first, then from recordings, then with "unknown op",
  and it never sleeps. Plain-Lua stand-ins for engine APIs let the real mod code run
  offline. An extender rule discovered late (only one debugger client) forces
  rework.
  **For us:** learn our extender's connection rules in the first live session, and
  build them into the fake.
- **Turn every live bug into an offline test that uses the live numbers.** The
  commit names the session that found it, and every fix needs a failing test.
- **Keep probes cheap.** A probe makes no model calls, runs on a throwaway save,
  writes one evidence file per question, and decides its verdict with a pure
  function tested offline. Beware probes that freeze the game: a per-tick sampler
  stalled 5.9-7.5 s a tick.
- **Probe the assumptions the design depends on before building on them.** A
  planned think-pause had to be dropped once a probe showed the game can't be
  paused; a probe also showed the roll-finished event never fired on Linux.
- **Get verification out of sessions that ran anyway.** A checker can settle
  "needs a live test" items from a finished session's own logs, with no game
  running.
- **Pin the game build, and say which checks a build change actually ran.**
  Fingerprint the executable and data packs, and separate checks run live, offline
  and not at all.
  **For us:** also record the extender version.
- **Things to avoid.** Writing engine internals (a crash came from a write at a
  wrong offset). Monolith files. Tests that can reach the live game's port (one
  sent a command to a live run). A large test matrix that nobody runs.

## Before publishing anything trained on game data

Larian's general fan-content policy says "Do not prompt or train generative AI
tools using Larian Studios IP", but sends BG3 fan content to separate terms that
have no AI clause. Read
[Licensing and terms](SMALL_MODEL_PLAN.md#licensing-and-terms) before publishing a
model or dataset trained on game data.
