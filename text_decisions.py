"""Plain-text combat decisions for language models, with exact move labels for stage m2.

A decision renders as the text a player would read: the round; each fighter's
hit points, armor class, attack and remaining resources; each enemy's stats;
and the legal moves by name, with what the game shows on hover (hit chance and
damage or healing range). A model answers with one move name exactly as listed.
Nothing in the text is simulator-specific, so game captures can fill the same
format. Rendering supports the stages with Cleave (m2, m3, m4).

    python text_decisions.py --seed-start 290000 --episodes 2000 --workers 8 --out runs/text/m2.jsonl

The command plays stage m2 fights in which the exact best-move table (the
grader's reference) chooses every move, and writes one JSON line per decision:
its text, the legal moves, every move tied for best (within the grader's mistake
threshold), the move played (the first tied move in move order), and each move's
chance of winning with best play afterwards, ignoring the 50-round cap. Seeds must
not touch a frozen range.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import json_io
from combat.actions import Action
from combat.characters import Character
from combat.damage import DamageSpec
from combat.distributions import second_wind_healing_distribution
from combat.mechanics import CLEAVE_DAMAGE_DIVISOR, D20_SIZE, attack_hit, damage_from_dice, scale_damage
from combat.resources import Resource
from combat.simulation import simulation_from_observation
from combat.stages import make_env
from evaluation.decision_regret import MISTAKE_THRESHOLD, M2ExactGrader
from evaluation.seeds import Status, overlapping

FORMAT_VERSION = 1
STAGES = ("m2", "m3", "m4")


def _dice(damage: DamageSpec) -> str:
    return f"{damage.dice_count}d{damage.die_size}" + (f"{damage.bonus:+d}" if damage.bonus else "")


def _damage_range(damage: DamageSpec, divisor: int = 1) -> str:
    """Damage of a normal (not critical) hit, as the game's tooltip shows it."""
    low, high = (scale_damage(damage_from_dice(total, damage), divisor)
                 for total in (damage.dice_count, damage.dice_count * damage.die_size))
    return f"{low}-{high}"


def _hit_chance(attacker: Character, defender: Character) -> int:
    hits = sum(attack_hit(roll, attacker.attack_bonus, defender.armor_class)[0] for roll in range(1, D20_SIZE + 1))
    return 100 * hits // D20_SIZE


def _stats(character: Character) -> str:
    return (f"{character.hp}/{character.max_hp} HP, armor class {character.armor_class}, "
            f"attack {character.attack_bonus:+d} to hit, {_dice(character.damage)} damage")


def _move(action: Action, target: int | None, actor: Character, enemies: tuple[Character, ...]) -> str:
    if action is Action.ATTACK:
        enemy = enemies[target]
        return (f"Attack Enemy {target + 1}: {_hit_chance(actor, enemy)}% to hit, "
                f"{_damage_range(actor.damage)} damage")
    if action is Action.CLEAVE:
        chances = "/".join(f"{_hit_chance(actor, enemy)}%" for enemy in enemies if enemy.alive)
        return (f"Cleave: every enemy, {chances} to hit, "
                f"{_damage_range(actor.damage, CLEAVE_DAMAGE_DIVISOR)} damage each")
    if action is Action.SECOND_WIND:
        healing = second_wind_healing_distribution()
        return f"Second Wind: bonus action, heals {min(healing)}-{max(healing)}"
    if action is Action.ACTION_SURGE:
        return "Action Surge: one more action this turn"
    return "End Turn"


def render(stage: str, observation: np.ndarray, action_mask: np.ndarray) -> tuple[str, tuple[str, ...]]:
    """Return one decision's text and its legal move names, in the stage's move order."""
    if stage not in STAGES:
        raise ValueError(f"Stage {stage!r} has no text format; supported stages are {', '.join(STAGES)}")
    sim = simulation_from_observation(stage, observation, seed=0)
    try:
        allies, enemies = tuple(sim.allies), tuple(sim.enemies)
        acting, round_number, decisions = sim.turns.current.slot, sim.round_number, sim.decisions
    finally:
        sim.close()
    lines = [f"Round {round_number}."]
    for slot, ally in enumerate(allies):
        name = "Fighter" if len(allies) == 1 else f"Fighter {slot + 1}"
        if not ally.alive:
            lines.append(f"{name}: down.")
            continue
        lines.append(f"{name}{' (your turn)' if slot == acting else ''}: {_stats(ally)}.")
        left = ally.resources.get
        turn = (f"Left this turn: actions {left(Resource.ACTION)}, bonus actions {left(Resource.BONUS_ACTION)}. "
                if slot == acting else "")
        lines.append(f"  {turn}Left this fight: Second Wind {left(Resource.SECOND_WIND)}, "
                     f"Action Surge {left(Resource.ACTION_SURGE)}, Cleave {left(Resource.CLEAVE)}.")
    for slot, enemy in enumerate(enemies):
        lines.append(f"Enemy {slot + 1}: {_stats(enemy)}." if enemy.alive else f"Enemy {slot + 1}: down.")
    moves = [_move(decision.action, decision.target_index, allies[acting], enemies)
             for decision, legal in zip(decisions, action_mask) if legal]
    lines.append("Legal moves:")
    lines.extend(f"{move}." for move in moves)
    return "\n".join(lines), tuple(move.split(":")[0] for move in moves)


def label_fights(seeds: list[int]) -> list[dict[str, Any]]:
    """Play stage m2 fights with the exact best move and return one labeled row per decision."""
    grader, env, rows = M2ExactGrader(), make_env("m2"), []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            done, decision = False, 0
            while not done:
                mask = env.action_masks()
                text, moves = render("m2", observation, mask)
                values = grader.action_values(observation, mask)
                top = max(value for _, value in values)
                best = [index for index, (_, value) in enumerate(values) if value >= top - MISTAKE_THRESHOLD]
                rows.append(dict(format_version=FORMAT_VERSION, stage="m2", seed=seed, decision=decision,
                                 text=text, moves=list(moves), best_moves=[moves[index] for index in best],
                                 best_move=moves[best[0]],
                                 win_chance={move: value for move, (_, value) in zip(moves, values, strict=True)}))
                observation, _, terminated, truncated, _ = env.step(values[best[0]][0])
                done, decision = terminated or truncated, decision + 1
    finally:
        env.close()
    return rows


def main() -> None:
    parser = ArgumentParser(description="Write exact-labeled stage m2 decisions as plain text, one JSON line each")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed_start < 0:
        parser.error(f"--seed-start must be at least 0; got {args.seed_start}")
    if args.episodes < 1:
        parser.error(f"--episodes must be at least 1; got {args.episodes}")
    if args.workers < 1:
        parser.error(f"--workers must be at least 1; got {args.workers}")
    if not args.out.parent.is_dir() or args.out.is_dir():
        parser.error(f"--out must name a file in an existing folder; got {args.out}")
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    frozen = [entry for entry in overlapping(seeds) if entry.status is Status.FROZEN]
    if frozen:
        parser.error(f"Seeds {seeds.start}-{seeds.stop - 1} overlap the frozen final-test range {frozen[0]}; "
                     "training data never uses a frozen range")
    chunks = [[int(seed) for seed in part] for part in np.array_split(np.asarray(seeds), args.workers) if len(part)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for chunk in pool.map(label_fights, chunks) for row in chunk]
    args.out.write_text("".join(json_io.dumps(row) + "\n" for row in rows), encoding="utf-8")
    choices = sum(len(row["moves"]) > 1 for row in rows)
    print(f"{len(rows)} decisions ({choices} with more than one legal move) from {args.episodes} fights -> {args.out}")


if __name__ == "__main__":
    main()
