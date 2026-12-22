# Lessons from bg3-agent-harness

What [Bogzx/bg3-agent-harness](https://github.com/Bogzx/bg3-agent-harness) (MIT)
learned from 1,358 commits of making language models play Baldur's Gate 3, sorted
by where each lesson lands in BaldurRL. It was read at commit
[19c3c22](https://github.com/Bogzx/bg3-agent-harness/tree/19c3c22) (2026-12-21),
and every link below is pinned to that commit.

**Evidence status.** Everything here is third-party evidence: their changelogs,
code comments, fixtures and commit messages. Many of the live notes their commits
cite are not public. None of it is BaldurRL live verification. Treat every game
fact here as `TODO_VERIFY` in the sense of [GAME_KNOWLEDGE.md](GAME_KNOWLEDGE.md)
until our own live session settles it.

- They pinned the game to Patch 8 Hotfix 11 (Steam build 27290467).
- Their fight statistics come mostly from Claude Opus 5.5 on Explorer difficulty,
  before their 2026-11-03 fix that made scripted casts roll dice. Those numbers
  describe kinds of failure, not rates to fit the simulator to.
- Counts marked *recomputed* were rerun from the fixtures in their repo.

## Five things that change our plan

1. **Probe dice, legality flags and pause in the first live session.** Script
   casts auto-hit and skip the game's rules unless three flags are removed
   ([Script casts](#script-casts-skip-their-dice-and-the-games-rules)). Every load
   reseeds the dice from the clock, but the dice can be seeded. The Esc menu
   doesn't pause the game ([Seeding](#dice-can-be-seeded-but-the-game-cant-be-paused)).
   These decide whether any data we collect reflects the real game.
2. **Let the engine judge legality, and read outcomes from state changes.** The
   game can't be asked in advance, but with the flags removed it refuses illegal
   targets itself. Its success and failure events mislead; HP, resource and
   status changes don't.
3. **One action per decision, with fresh state and a list of what changed.** They
   deleted their whole-turn tool. Reach labels, persistent hazard lines and an
   explicit action economy each fixed a logged failure. This matches the
   simulator's one-decision-per-step design ([Model interface](#model-interface)).
4. **Their agents waste turns the way Qwen did in the M4 policy experiments.** In
   one session the bonus action was still unused at 27 of 29 turn ends. A Fighter
   ended its turn after Action Surge with 2 actions unused. These can be counted
   in simulator and game fights alike ([How agents fail](#how-llm-agents-fail-in-real-fights)).
5. **Copy their method, not their data.** They have about 24 fight records, almost
   all from before the dice fix. What transfers is the process: numbered guesses
   about the engine settled by live checks, an offline fake of the game, and
   recorded live traffic replayed in tests ([Process](#working-with-scarce-live-access)).

## Platforms

- **Linux, the game's native build, with [bg3le](https://github.com/lenonk/bg3le)**
  (a Linux port of Norbyte's Script Extender): their reference platform
  ([README.md:43](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/README.md#L43)).
- **Windows, with [Norbyte's Script Extender](https://github.com/Norbyte/bg3se)
  33.0.0.0:** experimental. Whole runs were played there, but parity with Linux
  is unchecked. Their Windows pins were checked on a Windows 11 PC with an
  NVIDIA RTX 4070 on 2026-12-16
  ([WINDOWS.md:8-9, 31-34](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/WINDOWS.md#L31-L34)).
- **macOS:** they don't support it. [tdimino/bg3se-macos](https://github.com/tdimino/bg3se-macos)
  (MIT, v0.44.0, 2026-09-15) is a separate rewrite of the extender for Apple
  Silicon. It has Osiris, about 73% of `Ext.Entity`, and a Unix-socket console
  at `/tmp/bg3se.sock`. It has no Lua debugger, no input injection and only a
  stub UI. Nobody in their project has run their mod on it.
- BaldurRL's own collector, [bg3/h0](../bg3/h0/README.md), targets Windows with
  Norbyte's Script Extender.

## Talking to the game

How they sent commands, detected outcomes and reset fights through the Script
Extender. Each lesson was settled in one of their live sessions.

### Script casts skip their dice and the game's rules

`Osi.UseSpell` casts carry `IgnoreSpellRolls`, `IgnoreCastChecks` and
`IgnoreTargetChecks`. The mod removes them in a `SpellCastState` creation hook,
before the roll. Before the fix: 8 of 8 hits at AC 35, 368 of 368 weapon attacks
dealt damage, and Rage went off out of combat. `IgnoreHasSpell` must stay;
removing it refused every cast.

- Evidence: [CHANGELOG.md:352-380](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L352-L380),
  [Server/ActionsRolls.lua:1-40](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/ActionsRolls.lua#L1-L40)
- **For us:** probe this first on whichever extender we use. Track hit rate
  against the expected rate for every harness version.

### The engine is the legality oracle, but only after the order

With the flags gone, the game refused all four illegal targets they tried (Sleep
on a 48 HP target, Healing Word on an undead, a swing at a corpse, Help on a
healthy ally), with nothing spent. The reason is in `SpellCastOutcome.Result`
(InvalidTarget, CantSpendUseCosts, Countered). Their own pre-check still had to
cover what the engine skips, such as Hide while Flanked, and it made mistakes: it
refused a level-12 Fighter's extra attacks.

- Evidence: [CHANGELOG.md:366-380](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L366-L380),
  [ActionsRolls.lua:208-232](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/ActionsRolls.lua#L208-L232),
  [807dce16](https://github.com/Bogzx/bg3-agent-harness/commit/807dce16)
- **For us:** take `ILLEGAL` labels from engine refusals. Keep target legality
  `UNKNOWN` until a cast is tried. Log refusals as negative examples.

### Script casts don't always pay their full cost

The mod charges whatever the engine didn't. An item spell recorded no cooldown,
spell slots came back free 3 times, and a countered cast paid only its action.

- Evidence: [ActionsCast.lua:965-993](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/ActionsCast.lua#L965-L993),
  [GuardSpells.lua:517-520](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/GuardSpells.lua#L517-L520),
  [CHANGELOG.md:136](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L136)
- **For us:** compare resources before and after every action, or
  demonstrations will teach free spell slots.

### Orders can vanish without an event, and retrying can double-spend

In combat, a cast that hasn't started after 3 s (8 s for jumps) is lost. Orders
drop right after the caster is hit or while an enemy reaction plays. One order
sent 1 s after a Counterspell bought two casts for one action, so they removed
automatic re-sends.

- Evidence: [Actions.lua:52-77](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Actions.lua#L52-L77),
  [CHANGELOG.md:186-195](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L186-L195),
  [bridge/CHANGELOG.md:203-207](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/CHANGELOG.md#L203-L207)
- **For us:** return a `NOT_STARTED` outcome and never retry. Hold the next
  order until the cast lands, its cost is taken, or 10 s after a reaction prompt
  closes.

### Success and failure events mislead; state changes don't

- `CastSpellFailed (Canceled)` can follow a hit that landed, and hovering a spell
  emits `CastSpellFailed`.
- A late hit was credited to the next order.
- There are no miss or crit events. A miss shows as a 0-damage row, or as nothing.
- StoryActionID is 0 for bombs, and hits land up to 1.5 s after the cast.
- A Throw's hits arrived 10 ms before its `CastedSpell` on one load and 224 ms
  after it on the next.
- A 15 s poll recorded 21 of 35 downs.

Evidence: [CHANGELOG.md:122-126](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L122-L126),
[218](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L218),
[229-233](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L229-L233),
[329-333](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L329-L333),
[Events.lua:169-175](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Events.lua#L169-L175)

**For us:** take a snapshot before and after each decision and define its outcome
as the difference. Capture events with listeners and sequence numbers. Train on
no target that depends on event order.

### Some turns belong to the game, and some turns are shared

Goaded, Commanded and Confused characters are played by the game's AI. Surprised
turns pass by themselves. A Fear walk drops orders. A character at 0 HP without
Downed keeps the turn open. Party members can share one turn group, and the new
round's TurnStarted arrives before the old round's TurnEnded.

- Evidence: [CHANGELOG.md:152-170](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L152-L170),
  [249-255](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L249-L255),
  [334-337](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L334-L337),
  [Guard.lua:349-355](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Guard.lua#L349-L355)
- **For us:** record who controls each turn. Don't query the policy, or log a
  training sample, on a turn the game plays.

### Melee reach is the weapon's range plus both creatures' movement radii

The engine cast from 2.0 m and refused at 2.05 m: 1.5 + 0.249 + 0.249 m. Their
earlier estimate was off by 0.5 m, so their agent couldn't close in.

- Evidence: [CHANGELOG.md:398-405](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L398-L405)
- **For us:** copy the exact geometry into simulator legality, or attacks near
  the edge get the wrong label.

### Reactions only work through the UI, and they're fragile

Prompt layouts vary. Back-to-back prompts arrive 30-82 ms apart, and orders
paused by a prompt didn't resume.

- Evidence: [bridge/CHANGELOG.md:421-433](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/CHANGELOG.md#L421-L433),
  [reactclick.py:3-8](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/reactclick.py#L3-L8)
- **For us:** start with fixed Always/Never reaction settings. Make reactions
  their own decision type later.

### Dice can be seeded, but the game can't be paused

Every load reseeds from the wall clock. Writing `ServerRollStreams` (BaseSeed,
`Streams[i].Seed`, `NumRolls=0`) right after the load repeats the roll sequence,
as long as rolls happen in the same order. Karmic Dice was turned off. The Esc
menu doesn't pause BG3: NPCs walk and game time runs 1:1. They never tested
whether enemy AI is deterministic under a seed.

- Evidence: [OVERHAUL-PLAN.md:36-38](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/OVERHAUL-PLAN.md#L36-L38),
  [Scenario.lua:73-97](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Scenario.lua#L73-L97)
- **For us:** this makes paired-seed comparison of policies possible in the real
  game. Turn-based combat waits for the model; exploration doesn't.

### Resetting between episodes has traps

- A load is finished when a new server Lua state exists. The UI lags, and
  pressing again loaded the save twice.
- Osiris task queues are saved with the game and replay after a reload.
- Steam Cloud restores old saves with new file dates.
- A revived character stuck in an unfinished action could only be cleared by a
  reload.
- 14 of 685 launches started broken without any error.

Evidence: [ef4f6ed5](https://github.com/Bogzx/bg3-agent-harness/commit/ef4f6ed5),
[41bd6bab](https://github.com/Bogzx/bg3-agent-harness/commit/41bd6bab),
[d972b8c3](https://github.com/Bogzx/bg3-agent-harness/commit/d972b8c3),
[Actions.lua:15-21](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Actions.lua#L15-L21),
[CHANGELOG.md:464](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L464)

**For us:** verify every load with a marker. Purge task queues. Sort saves by the
save's own time. Health-check each launch. Discard an episode after repeated
`NOT_STARTED` results.

### Scripted fight setups need every step read back

`SetRelation` alone didn't make two teams enemies; `SetHostileAndEnterCombat`
did. Joining the party cut one character from 52 to 11 max HP. Saves dropped stat
grants. Teleports landed 0.4-2.6 m off target.

- Evidence: [ArenaSetup.lua:19-69](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/ArenaSetup.lua#L19-L69),
  [probe_spawn_heights.py](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/probe_spawn_heights.py)
- **For us:** generated real-game fights can add volume, but only if each start
  state passes a check.

### Each Script Extender build fails differently, and silently

- On bg3le, creation events arrive a tick late, and the roll-finished and
  DealDamage events never fired.
- On Norbyte's Windows extender, a UI command outside `Ext.UI.Defer` returns OK
  and does nothing, and only one debugger client can connect.
- Everywhere, a listener with the wrong argument count registers fine and never
  fires.

Evidence: [18b1f9cd](https://github.com/Bogzx/bg3-agent-harness/commit/18b1f9cd),
[f4528dce](https://github.com/Bogzx/bg3-agent-harness/commit/f4528dce),
[83195dc2](https://github.com/Bogzx/bg3-agent-harness/commit/83195dc2),
[Referee.lua:9-11](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Referee.lua#L9-L11)

**For us:** test every event source and command path on our extender before
building on it.

### Keep each game call short, and send all traffic through one function

Calls must answer in under 1 s; long actions become jobs the bridge polls. One
function sends all the Lua.

- Evidence: [PROTOCOL.md:8-28](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/PROTOCOL.md#L8-L28)
- **For us:** use the same shape. It's also what makes the offline fake possible
  ([Process](#working-with-scarce-live-access)).

## Schema changes

Changes to [integration/schema.py](../integration/schema.py), based on what their
mod reads and how it reads it.

| Field | Change | Evidence |
|---|---|---|
| Active turn | A set of entities, not one. Each has initiative, can-act, acted, ended, and who controls the turn. | [StateWorld.lua:393-525](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/StateWorld.lua#L393-L525) |
| Resources | `{name, level, amount, max}` from `ActionResources`, named via `Ext.StaticData`. Movement is in metres, as a float. | [State.lua:362-391](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/State.lua#L362-L391) |
| Armor class | `Resistances.AC`. Always for the party; for enemies only through Examine, when visible. Can be missing. | [State.lua:214-219](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/State.lua#L214-L219) |
| HP | Current and max, never a rounded percentage. A character at 1/218 HP read as 0% was treated as downed. Add temporary HP. | [turn.py:84-90](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/turn.py#L84-L90) |
| Abilities | Prepared, on cooldown, cost (from the stats `UseCosts`), range and target kind. Each upcast and variant is its own candidate. A prepared caster's spellbook lists the whole class. | [GuardSpells.lua:25-40](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/GuardSpells.lua#L25-L40) |
| Legality | Keep our pre-check separate from the engine's after-the-fact result. Target conditions stay `UNKNOWN` until the cast is tried. | [above](#the-engine-is-the-legality-oracle-but-only-after-the-order) |
| Targets | At most 2 per `Osi.UseSpell`. Two-step spells (Revivify, Dimension Door) don't fit. | [combat.py:76-90](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/tools/combat.py#L76-L90) |
| Events | Add cast_failed with its reason, downed, revived, status applied and removed, and reaction used. StoryActionID is optional. There are no miss or crit events. | [Events.lua:75-258](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/Events.lua#L75-L258) |
| Hit chance, dice | Hit chance isn't available server-side; only the targeting UI computes it. The real d20, total and target AC are readable from `SpellCastRolls`. That suits logs and labels; showing it to the policy would leak information a player doesn't have. | [RollLog.lua:25-38](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Server/RollLog.lua#L25-L38) |
| Provenance | Stamp every episode with the game build, extender, mod and harness hashes. A harness bug changes the game's dynamics. | [CHANGELOG.md:362-366](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L362-L366) |

## Model interface

What they changed in what models see and do after logging specific failures,
mostly by Claude Opus. Each lesson says whether the effect of the fix was
measured.

- **One action per call, followed by what changed.** *Design decision.* Their
  whole-turn tool, `combat_turn`, was removed because "agents played fights as
  whole turns planned from one read"; the commit deleted 5,691 lines. Every action
  now returns a CHANGES block.
  Evidence: [d82ad41a](https://github.com/Bogzx/bg3-agent-harness/commit/d82ad41a),
  [bridge/CHANGELOG.md:646-661](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/CHANGELOG.md#L646-L661).
  **For us:** attach the events since the last decision to each snapshot.
- **Work out reach for the model.** *Failure measured.* 17 moves failed as
  "beyond remaining movement" (164 s), aimed at enemies 12-20 m away. They added a
  REACH line: melee this turn, with Dash, or farther.
  Evidence: [turn.py:15-20](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/turn.py#L15-L20).
  **For us:** label every attack candidate "melee now", "needs Dash" or "ranged
  only", and never offer an unreachable one.
- **Offer only actions the game lists, under its own names.** Their playbook once
  suggested a tabletop Dodge action that BG3 doesn't have. Spell variants failed
  in every session from S023 to S025. Engine ids took up a third of a 2.5 KB
  action list.
  Evidence: [fb6290b6](https://github.com/Bogzx/bg3-agent-harness/commit/fb6290b6),
  [render.py:441-443](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/render.py#L441-L443).
  **For us:** build candidates from the game's own list, with variants as
  separate named candidates.
- **Never let a choice be refused after it costs something.** Bless on 3 targets
  was refused and lost the whole action (the engine call takes 2). They now cast
  on the first two and say who was left out, and their pre-check refuses with
  "no action lost".
  Evidence: [combat.py:76-82](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/tools/combat.py#L76-L82),
  [CHANGELOG.md:373](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L373).
  **For us:** run legality while building the candidate list, so the policy can't
  pick a refusable action.
- **Show lasting threats in every state, not once as a change.** *Failure
  measured.* A sleeping party member was shown once and then forgotten for three
  rounds. In all 11 lost runs of one fight, a Cloudkill cloud sat on the party.
  They added DISABLED and HAZARD lines to every read.
  Evidence: [turn.py:98-105](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/turn.py#L98-L105),
  [bridge/CHANGELOG.md:497-499](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/CHANGELOG.md#L497-L499).
  **For us:** render conditions, hazards, concentration and turn limits at every
  step.
- **Show the action economy, and what ending the turn gives up.** Their lists tag
  `[Extra Attack: free]`. A level-12 rerun still left 7 free Extra Attacks unused.
  Evidence: [render.py:466](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/render.py#L466),
  [CHANGELOG.md:176-179](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L176-L179).
  **For us:** render "Action 1 · Bonus 1 · Extra Attack free" and label the
  end-turn candidate with what it forfeits. This targets the early end-turn
  failure seen in the M4 policy experiments.
- **Name the acting character first.** 24 end-turn calls went to turns already
  over, and on a shared turn one character's leftover resources were read as
  another's.
  Evidence: [combat.py:451-462](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/tools/combat.py#L451-L462).
  **For us:** start each rendering with "ACTING: name", and tie every candidate to
  that character.
- **Give feedback as facts, not advice.** A hint ("probably just outside reach:
  step closer") sent a Sneak Attack into the same refusal twice. On 2026-11-04
  about 100 result texts lost their advice.
  Evidence: [CHANGELOG.md:386-388](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CHANGELOG.md#L386-L388),
  [bridge/CHANGELOG.md:243-247](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/CHANGELOG.md#L243-L247).
  **For us:** state the game's own reason an action is unavailable.
- **Never truncate enemy turns out of the log.** *Measured.* 264 of 283
  truncated results were in fights, and the rows cut were the enemies' turns.
  Evidence: [bridge/CHANGELOG.md:253-256](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/CHANGELOG.md#L253-L256).
  **For us:** include a short log of everything since the last decision.
- **Render in a fixed order, and group the clutter.** Cost text came out in
  different orders on different runs. One session listed 60 spent actions, and
  unavailable ones took about 1.2 KB per turn. They never tested whether
  candidate order matters; the M4 policy experiments found it does.
  Evidence: [render.py:370-372](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/render.py#L370-L372),
  [479-501](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/render.py#L479-L501).
  **For us:** fix the field order, drop unavailable actions from the candidates,
  and shuffle candidate order in training.
- **Terse lines save about 20%, but "as before" shortcuts assume a long
  memory.** *Measured.* Compaction cut 18-22% of tokens across 310 results with
  no facts lost, but some results say "actions as listed before".
  Evidence: [3d0eb272](https://github.com/Bogzx/bg3-agent-harness/commit/3d0eb272),
  [compact.py:108-121](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/compact.py#L108-L121).
  **For us:** use terse rows (`e12 Goblin 7/12 4.5m`), but give a small model the
  full candidate list every step.
- **Small Qwen models struggle with tool calling.** *Measured once.* Qwen3-1.7B
  described the tools instead of calling them. Qwen3-4B made five correct calls
  with thinking off, and with thinking on was still thinking after 3,000 tokens.
  Evidence: [QUICKSTART.md:66-73](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/QUICKSTART.md#L66-L73).
  **For us:** pick from candidates rather than calling tools, and cap reasoning
  tokens.
- **Interface text drifts toward one model's failures.** Their own audit found
  the rules and result texts were tuned to Claude's mistakes. Their fix: split
  rules from coaching, freeze the text, and test on held-out starts.
  Evidence: [BENCHMARK-BIAS.md:7-12](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/BENCHMARK-BIAS.md#L7-L12).
  **For us:** log every text change made to fix a Qwen failure. Keep the text
  frozen between SFT and RL, and evaluate on held-out fights.

## How LLM agents fail in real fights

Ranked by how often or how badly each failure hurt. Counts come from the 24
per-fight records and two full session transcripts in their repo, plus the 67
lessons their full-game run wrote for itself. They are pre-fix, from Claude Opus
on Explorer, and skew toward fights that went badly (22 of the 24 were reloaded).
The counts below were recomputed from the files.

| Count | What |
|---|---|
| 91 of 149 | fights in the full-game run needed a reload |
| 27 of 29 | turn ends in one session with the bonus action unused |
| 7 of 10 | fights with a party death ended with a Revivify scroll still carried |
| 12 of 15 | fights with a down where a back-line caster went down first |

1. **Reloading and repeating the plan that lost.** The final fight took 12 or
   more tries. Some reloads came after a single round of a fight that was going
   fine.
   Evidence: [README.md:183](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/README.md#L183),
   [debrief_text.py:286-296](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/debrief_text.py#L286-L296).
2. **The back line goes down first, and the party strings out.** Wyll went down
   first in 8 of the 15 fights with a down. 11 of the 67 lessons say some version
   of "stay together" or "keep back".
   Evidence: [claude-run-2 lessons.md](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/packages/playthrough/tests/fixtures/run/playthroughs/claude-run-2/memory/lessons.md),
   fight records in `bridge/tests/golden/`.
3. **Hoarding the item that would save someone.** In 9 of the 15 fights with a
   down, a healing potion was still carried at the end. Only 11 of the 24 fights
   used any consumable at all. Evidence: the fight records' `consumables` field.
4. **Wasting the action economy.** The bonus action was left unused at 27 of 29
   turn ends in S050 and 14 of 34 in S065; the main action at only 2 and 1. Not
   every character has a useful bonus action, so these are upper bounds on waste.
   After the fix, a GPT-6 Fighter used Action Surge and then ended the turn with 2
   actions, the bonus action and 10.5 m of movement unused.
   Evidence: `tools/logs/fixtures/review_sessions.json.gz`, arena fixture
   `v011-r11-m1-A.events.jsonl`.
   **For us:** this is the same failure as Qwen ending turns with an attack
   available, so the diagnostic carries straight over.
5. **Fighting from bad ground, and taking damage from enemies they can't see.**
   Enemies held high ground (2 m or more) in 9 of 24 fights, and a member was
   surrounded by 3 or more in 7 of 24. In S059-S064, unseen attackers dealt 434 of
   666 damage taken.
   Evidence: [debrief.py:302-303](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/debrief.py#L302-L303).
6. **Leaving the fight instead of winning it.** After the fix, 4 of the 6 runs
   counted as wins in one scenario were the party fleeing to camp or hiding.
   Evidence: [test_graders.py:338-343](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/packages/bench/tests/test_graders.py#L338-L343).
7. **Picking the wrong target.** About 18 of the 67 lessons correct the kill
   order.
8. **Hitting their own side.** There are no counts, because the field was added
   after this run. One example: Silence cast on their own cluster blocked their
   own smites and heals.
   Evidence: [86c0febb](https://github.com/Bogzx/bg3-agent-harness/commit/86c0febb).
9. **Leaving downed allies to die.** In one arena match a downed Wizard went
   unhelped for a round, then died.
10. **Buffs that backfire.** A Haste spell lapsed, the character was left
    Lethargic, and a death followed.

## Tactics, graded

What their runs say about tactics the simulator suggests, and what they converged
on that the simulator can't express yet. Grades: *measured*, *repeated
observation*, or *advice only*. All of it is pre-fix unless marked.

Hypotheses from the simulator:

- **Focus fire holds, if weighted by threat.** *Repeated observation.* Kill
  casters, revivers, bombers and spawners first (about 18 lessons).
- **Healing at an HP threshold has no real-game number.** *Advice only.* What
  they observed is "get the downed up at once" (9 lessons). Their 35% threshold
  is only advice.
- **Coordinated positioning splits into two rules.** *Repeated observation.* Hold
  chokepoints with casters behind; spread more than 4.5 m apart against area
  damage.
- **Early Action Surge: no evidence.** The full-game run had no Fighter, and
  arena anecdotes go both ways.

New candidates:

- **Take high ground, or break line of sight.** *Repeated observation.* One fight
  took three reloads against enemies on high ground, then a clean win once the
  party took it.
- **Multi-hit attacks against per-hit damage caps.** *Measured once.* 11 of 14
  hits on one boss did 1 damage each.
- **Open with control, area spells or summons.** *Repeated observation.* Before
  the fix, saves always failed, so this is overstated.
- **Prepare before boss fights:** rest, Aid, a save. *Repeated observation.*
- **Spend consumables during the fight.** *Advice.* Measured as not done (see
  above).
- **No first-mover edge detected.** *Measured, after the fix.* The side acting
  first won 8 of 20 arena matches (95% interval 22-61%). That's too few matches to
  rule out a moderate edge.
  Evidence: [ARENA-RESULTS.md:32-34](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/ARENA-RESULTS.md#L32-L34).

## Fight debrief

Their per-fight record, computed from what a player could see. Computing it the
same way for simulator fights and game fights gives one set of diagnostics across
both.

**Grade** ([debrief.py:624-638](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/debrief.py#L624-L638)):

- **wipe:** everyone down at once.
- **near_wipe:** a member or allied NPC died, or at least 2 were down at once and
  that was half the party or all but one.
- **costly:** someone went down, or the party lost 30% or more of its max HP.
- **clean:** none of these.

**Per turn** ([combat_review.py](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/combat_review.py)):
action and bonus action left at the turn's end, failed orders by reason, and
unused free Extra Attacks.

**Per fight** ([debrief.py:545-700](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/debrief.py#L545-L700),
[debrief_text.py:124-133](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/debrief_text.py#L124-L133)):

- Rounds. Per member: damage dealt and taken, downs, death, HP at the end.
- Each down: who, in which round, by whom and with what. The kill order.
- Per ability: casts, hits, misses, saves and damage. Consumables used and still
  carried.
- Friendly hits, damage from unseen sources, surrounded (3+ enemies within
  2.5 m), height difference of 2 m or more.
- Flags: **fled** (only Dash or Disengage, no damage dealt); **thin** (one member
  fought alone, or the fight lasted one round or less; don't learn from it); the
  same member down first again.

**Traps they hit:**

- Their "damage type did little" flags were nearly all false: about 80 in
  S035-S065, mostly riders and per-hit caps. They now require at least 3
  non-killing hits doing under half of what the same attack did elsewhere
  ([debrief.py:596-620](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/debrief.py#L596-L620)).
- Polling undercounted downs, 21 against 35. Count from events.
- Paired matches share dice, so resample by pair, not by match
  ([ARENA-RESULTS.md:103-127](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/ARENA-RESULTS.md#L103-L127)).

## Working with scarce live access

How they developed against a game they could rarely run. Only about 1 in 9 of
their commit subjects mentions a live session; the rest was built and tested
offline.

- **Keep a numbered list of guesses about the engine, each with the live check
  that settles it.** Write each verdict back in place. Half their first hotbar
  guesses (G1, G2 and G4 of G1-G6) failed on first contact with the game.
  Evidence: [Client/Hotbar.lua:47-66](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/mod/Mods/BG3AI/ScriptExtender/Lua/Client/Hotbar.lua#L47-L66).
  **For us:** every `TODO_VERIFY` and `UNKNOWN` names its probe.
- **Make the live script fail offline first.** An offline checker validates tool
  names, ops, Lua syntax and saves "so a live window isn't spent on a typo". Once
  every live window died at launch with an AttributeError.
  Evidence: [acceptance_check.py:1-17](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/acceptance_check.py#L1-L17),
  [0890bc3e](https://github.com/Bogzx/bg3-agent-harness/commit/0890bc3e).
  **For us:** give the live runner `--check` and `--dry-run` modes, and run both
  in CI.
- **Run each live session with one command, in a fixed order.** Read-only checks
  first, then checks that change state, then ones likely to crash. The output is
  a PASS/FAIL/SKIP table with evidence. Their first live window ran 97 checks and
  found 7 real failures.
  Evidence: [live_window.py:1-32](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/live_window.py#L1-L32),
  [a74a7831](https://github.com/Bogzx/bg3-agent-harness/commit/a74a7831).
- **Start combat checks from saves made mid-fight, on your own turn, and verify
  every load.** A check that walked toward enemies found none in view, and three
  of its test rows never ran. They lost 7 needed saves, so live acceptance
  couldn't run on a new hotfix.
  Evidence: [cba51db2](https://github.com/Bogzx/bg3-agent-harness/commit/cba51db2),
  [acceptance/core.py:324-351](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/acceptance/core.py#L324-L351),
  [GAME-UPDATES.md:29-30](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/GAME-UPDATES.md#L29-L30).
  **For us:** back up the saves. They're the scarcest thing we'll have.
- **Record every live session's traffic from day one, with personal paths
  removed, and replay it offline.** Their recorder arrived two weeks in. They now
  rebuild recordings from raw engine events after the code changes.
  Evidence: [rpc_record.py](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/bridge/src/bg3ai/rpc_record.py).
  **For us:** record one fight per file, and keep the raw events too.
- **Build the offline fake in layers, and copy the real connection rules.** It
  answers from a scripted game first, then from recordings, then with "unknown
  op", and it never sleeps. Norbyte's extender allows one debugger client, which
  forced a burst of rework later.
  Evidence: [fakemod.py:1-11](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/packages/harness/src/bg3harness/testing/fakemod.py#L1-L11).
  **For us:** learn our extender's connection rules in the first live session,
  and build them into the fake.
- **Turn every live bug into an offline test that uses the live numbers.** The
  commit names the session that found it, and every fix needs a failing test.
  Evidence: [CONTRIBUTING.md:16](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/CONTRIBUTING.md#L16).
- **Keep probes cheap.** A probe makes no model calls, runs on a throwaway save,
  writes one evidence file per question, and decides its verdict with a pure
  function tested offline. Beware probes that freeze the game: one per-tick
  sampler stalled 5.9-7.5 s a tick.
  Evidence: [probelib.py](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/stress/probes/probelib.py),
  [probe_walk_stop.py:3](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/probe_walk_stop.py#L3).
- **Probe the assumptions the design depends on before building on them.** They
  dropped a planned think-pause once a probe showed the game can't be paused, and
  found the roll-finished event never fired on Linux.
  Evidence: [OVERHAUL-PLAN.md:36](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/OVERHAUL-PLAN.md#L36),
  [d0913025](https://github.com/Bogzx/bg3-agent-harness/commit/d0913025).
- **Get verification out of sessions that ran anyway.** A checker settles "needs
  a live test" items from a finished session's own logs, with no game running.
  Evidence: [check_session.py](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/tools/dev/check_session.py).
- **Pin the game build, and say which checks a build change actually ran.** They
  fingerprint the executable and data packs, and separate checks run live,
  offline and not at all.
  Evidence: [GAME-UPDATES.md:16-37](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/GAME-UPDATES.md#L16-L37).
  **For us:** also record the extender version.
- **Things to avoid.** Writing engine internals (a crash came from their own
  write at a wrong offset). Monolith files (their `server.py` reached 11,152
  lines). Tests that can reach the live game's port (one sent a command to a paid
  live run). A 154-row test matrix that nobody runs.
  Evidence: [18df2ef1](https://github.com/Bogzx/bg3-agent-harness/commit/18df2ef1),
  [TARGET-ARCHITECTURE.md:107-115](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/TARGET-ARCHITECTURE.md#L107-L115),
  [liveport.py](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/packages/harness/src/bg3harness/testing/liveport.py).

## What to copy

Their repository is MIT. bg3le bundles Norbyte's Script Extender, whose licence
adds the Commons Clause: it can be shared but not sold
([RELEASING.md:92](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/RELEASING.md#L92)).

In-game Lua, under `mod/Mods/BG3AI/ScriptExtender/Lua/`:

- `Shared/RPC.lua`: the request and job pattern.
- `Server/State*.lua`, `StateWorld.lua`: entity, resource and turn-order reads.
- `Server/Guard*.lua`: the legality pre-check.
- `Server/ActionsCast.lua`, `ActionsRolls.lua`: the cast path, flag removal and
  resource audit.
- `Server/Events.lua`, `RollLog.lua`: listeners and dice.
- `Server/Scenario.lua`, `ArenaSetup.lua`: dice seeding and fight setup.

Testing without the game:

- `packages/harness/src/bg3harness/testing/fakemod.py`, `fixtures.py`,
  `scripted.py`: a fake game server, recording replay and a scripted fight with a
  fake clock.
- `bridge/src/bg3ai/rpc_record.py`: the traffic recorder and path scrubber.
- `tools/dev/test_act_lua.lua`: plain-Lua stand-ins for engine APIs, so the real
  mod code runs offline.
- `tools/dev/acceptance_check.py`, `tools/stress/probes/probelib.py`,
  `packages/harness/src/bg3harness/testing/liveport.py`.

Interface and evaluation:

- `bridge/src/bg3ai/turn.py`: the REACH, DISABLED and HAZARD lines.
- `bridge/src/bg3ai/debrief.py`, `debrief_text.py`: the fight debrief.
- `bridge/src/bg3ai/luadebug.py`: the transport over the extender's Lua debugger
  (Windows and Linux only).

## Before publishing anything trained on game data

Their launch checklist lists as unsettled Larian's fan-content line "Do not prompt
or train generative AI tools using Larian Studios IP"
([LAUNCH-GATE.md:19](https://github.com/Bogzx/bg3-agent-harness/blob/19c3c22/docs/LAUNCH-GATE.md#L19)).
Read it before publishing a model or dataset trained on game data.
