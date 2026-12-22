# M4 policy experiments

We used the M4 simulator to test a training loop for a small open-weight
model before wiring it into Baldur's Gate 3. M4 is two allied Fighters against
three enemies at fixed melee range. Each step asks one question: which legal
action should the active Fighter take? The simulator supplies the state and
legal-action mask, resolves the selected action, and gives a terminal reward.
This gives us seeded fights and replayable decisions without needing recorded
gameplay. The [stage spec](STAGES_SPEC.md) defines the combat rules.

## What we tried and why

1. **Serve Qwen locally and inspect decisions.** The Ollama adapter sent a
   named combat state and a constrained action list to Qwen2.5-1.5B. The
   harness recorded the selected action and whether it came from the model,
   a forced move, or the heuristic fallback. The model often chose End Turn
   when a targeted attack was available. On 24 sampled prior passes,
   reversing the same two options recovered all 24 attacks. On a separate
   12-fight M4 pilot, the 1.5B Q4 model went from 2/12 wins with flat JSON to
   5/12 with grouped JSON and semantic IDs. Grouped 1.5B FP16 won 7/12 and
   grouped 3B Q4 won 5/12. Grouping and labeling changed together, and the
   size comparison used a small sample.
2. **Train small policy heads on simulator reward.** We froze Qwen's weights
   and gave MaskablePPO an action head and a value head. The action head
   started from Qwen's scores for fixed action-letter tokens. PPO could
   sample legal actions directly and update the heads from simulated
   fights. An M2 smoke test verified that the head updated and reloaded. In
   M4, one PPO seed learned to use Action Surge and Second Wind and the
   other left both unused. Decision traces and paired simulator replays
   helped separate resource use from target selection.
3. **Warm-start from the simulator heuristic.** We generated 224 labeled
   decisions, 32 per action, and used masked cross-entropy to teach the
   action head to imitate those choices before PPO. The 84 validation
   decisions came from separate encounters. Then each PPO seed collected
   768 decisions using its own policy. On the same 24 held-out M4 fights,
   warm-started PPO won 16/24 and 15/24 versus 10/24 and 2/24 for the
   corresponding PPO-only policies. The heuristic won 17/24. This was
   supervised training of the head followed by RL, with Qwen frozen
   throughout.
4. **Compare algorithms and continue a checkpoint.** We tried masked Double
   DQN to see whether replaying experience helped. With the same compact
   observation and 32,768 training decisions per seed, it averaged 42%
   wins across three seeds versus 56% for PPO on 1,000 test fights. With
   frozen Qwen features and only 768 decisions per seed, Double DQN won
   0/24 and 14/24. Resuming a single warm-started PPO checkpoint for two
   512-decision blocks on fresh seed streams took it from 9/24 wins to
   9/24 and then 4/24 on a separate holdout. The new checkpoint had
   started passing up a legal attack again.
5. **Remove menu order from the policy input.** The shared scorer encodes
   the grouped board by itself, then scores each engine action with the
   same network using the board, action kind, and target features. The
   simulator mask still controls legality. This addresses the ordering
   problem at the interface: across nine candidate permutations on 91
   states, none of the three saved heads changed a choice. The two
   shared-head PPO runs won 13/24 and 15/24 on the warm-start holdout.
   The earlier menu-based warm-start runs won 16/24 and 15/24 there.
   The order fix held on these probes, and fight performance remained
   mixed.

## What the JSON looks like

This round-three state came from encounter seed `44002`, step index `12`.
Enemy slot 1 is the only living enemy. Ally 0 can attack or end the turn.
Below is the grouped PPO user message for that state, decoded from the chat
message string and formatted for readability. The letters are fixed per
engine action, so reversing the list leaves `B` bound to the same target.

```json
{
  "state": {
    "round_number": 3,
    "active_ally": "ally_0",
    "allies": [
      {"id": "ally_0", "hp": 20, "actions": 1, "bonus_actions": 1, "second_wind_uses": 1, "action_surge_uses": 0, "cleave_uses": 0},
      {"id": "ally_1", "hp": 20, "actions": 0, "bonus_actions": 1, "second_wind_uses": 1, "action_surge_uses": 0, "cleave_uses": 0}
    ],
    "enemies": [
      {"id": "enemy_0", "hp": 0, "max_hp": 16, "ac": 13, "attack_bonus": 4, "damage_die_size": 4, "damage_bonus": 3},
      {"id": "enemy_1", "hp": 12, "max_hp": 24, "ac": 12, "attack_bonus": 3, "damage_die_size": 8, "damage_bonus": 4},
      {"id": "enemy_2", "hp": 0, "max_hp": 15, "ac": 13, "attack_bonus": 4, "damage_die_size": 6, "damage_bonus": 6}
    ]
  },
  "legal_actions": [
    {"letter": "G", "action": "end_turn", "action_id": "end_turn"},
    {"letter": "B", "action": "attack", "action_id": "attack:enemy_1", "target": "enemy_1"}
  ]
}
```

The flat Ollama adapter represents that attack on the wire as
`{"action_id": 1}`. The grouped Ollama prototype uses
`{"action_id": "attack:enemy_1"}` and maps it back to index `1`. PPO reads the
letter-token scores internally and picks an engine index. The shared scorer
sends only the `state` object under its top-level `state` key and applies the
engine mask after scoring candidates. In the [regression fixture](../experiments/m4/permutation_invariant/attack_vs_end_turn.json)
for this state, the mask is `[false, true, false, false, false, false, true]`.
The recorded action switched from index `1` (Attack Enemy 1) to index `6`
(End Turn) after continuation.

The supervised path uses the same observation and mask contract. This row
from the generated teacher data records a different encounter, where the
heuristic chose Action Surge (index `5`) over End Turn (index `6`).
The chosen index is the cross-entropy label.

```json
{
  "episode_seed": 35057,
  "step_index": 1,
  "observation": [
    0.0, 20.0, 0.0, 1.0, 1.0, 1.0, 0.0, 20.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    17.0, 17.0, 18.0, 7.0, 6.0, 2.0, 18.0, 18.0, 13.0, 5.0, 6.0, 4.0,
    21.0, 23.0, 14.0, 7.0, 6.0, 6.0, 1.0
  ],
  "action_mask": [false, false, false, false, false, true, true],
  "action_index": 5
}
```

## Review and reproduction

The [M4 results report](../reports/m4_heldout_3000_3999.md) records the paired
cohorts, trace diagnostics, and limitations. The pilot results used simulator
revision `4060b68`. The [README reproduction section](../README.md#reproducing-model-experiments)
links the training and replay commands. The main open questions are whether
warm-start gains hold across more training seeds and independently sampled
demonstrations, and whether menu-independent scoring improves outcomes on
larger held-out cohorts. This work measures simulated combat decisions.
