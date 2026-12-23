import sys

import pytest

from combat.distributions import attack_damage_distribution
from combat.stages import make_env
from evaluation.decision_regret import MISTAKE_THRESHOLD, M2ExactGrader
from text_decisions import label_fights, main, render

M2_MOVES = ("Attack Enemy 1", "Attack Enemy 2", "Cleave", "Second Wind", "Action Surge", "End Turn")


def test_text_shows_each_fighter_and_lists_only_legal_moves() -> None:
    env = make_env("m2")
    observation, _ = env.reset(seed=290000)
    text, moves = render("m2", observation, env.action_masks())
    assert text.splitlines()[:5] == [
        "Round 1.",
        "Fighter (your turn): 20/20 HP, armor class 16, attack +5 to hit, 1d8+3 damage.",
        "  Left this turn: actions 1, bonus actions 1. Left this fight: Second Wind 1, Action Surge 1, Cleave 1.",
        "Enemy 1: 18/18 HP, armor class 16, attack +4 to hit, 1d6 damage.",
        "Enemy 2: 20/20 HP, armor class 15, attack +2 to hit, 1d8+4 damage.",
    ]
    # Second Wind is illegal at full health, so it is neither listed nor answerable.
    assert moves == ("Attack Enemy 1", "Attack Enemy 2", "Cleave", "Action Surge", "End Turn")
    assert not any(line.startswith("Second Wind") for line in text.split("Legal moves:")[1].splitlines())


def test_hover_numbers_follow_the_attack_rules() -> None:
    env = make_env("m2")
    observation, _ = env.reset(seed=290000)
    text, _ = render("m2", observation, env.action_masks())
    fighter, enemies = env.unwrapped.fighter, env.unwrapped.enemies
    for slot, enemy in enumerate(enemies):
        # The fighter's damage is never 0 on a hit, so a miss is the only way to deal 0.
        miss = attack_damage_distribution(fighter.attack_bonus, enemy.armor_class, fighter.damage)[0]
        assert f"Attack Enemy {slot + 1}: {round(100 * (1 - miss))}% to hit, 4-11 damage." in text
    assert "2-5 damage each" in text  # Cleave halves 4-11


def test_text_marks_which_fighter_acts_when_there_are_two() -> None:
    env = make_env("m4")
    env.reset(seed=5)
    env.step(0)
    observation, *_ = env.step(int(env.action_masks().nonzero()[0][-1]))  # Fighter 1 ends its turn
    text, moves = render("m4", observation, env.action_masks())
    assert "Fighter 2 (your turn):" in text and "Fighter 1:" in text
    assert text.count("Left this turn") == 1
    assert moves[:3] == ("Attack Enemy 1", "Attack Enemy 2", "Attack Enemy 3")


def test_text_shows_downed_characters_and_cleave_counts_only_living_enemies() -> None:
    env = make_env("m2")
    observation, _ = env.reset(seed=290001)
    for action in (0, 5, 0, 5, 0, 5):  # attack Enemy 1 until it drops
        observation, *_ = env.step(action)
    text, _ = render("m2", observation, env.action_masks())
    assert "Enemy 1: down." in text
    assert "Cleave: every enemy, 70% to hit, 2-5 damage each." in text

    env = make_env("m4")
    observation, _ = env.reset(seed=290000)
    for _ in range(4):  # end every turn until Fighter 1 drops
        observation, *_ = env.step(int(env.action_masks().nonzero()[0][-1]))
    text, _ = render("m4", observation, env.action_masks())
    assert text.splitlines()[1:3] == [
        "Fighter 1: down.",
        "Fighter 2 (your turn): 14/20 HP, armor class 16, attack +5 to hit, 1d8+3 damage.",
    ]


def test_text_refuses_stages_without_a_format() -> None:
    env = make_env("m5")
    observation, _ = env.reset(seed=0)
    with pytest.raises(ValueError, match="Stage 'm5' has no text format; supported stages are m2, m3, m4"):
        render("m5", observation, env.action_masks())


def test_labels_are_the_exact_win_chances_of_each_named_move() -> None:
    env = make_env("m2")
    observation, _ = env.reset(seed=290000)
    values = dict(M2ExactGrader().action_values(observation, env.action_masks()))
    assert label_fights([290000])[0]["win_chance"] == {M2_MOVES[index]: value for index, value in values.items()}


def test_ties_go_to_the_first_tied_move_which_is_the_move_played() -> None:
    # On seed 290003 two moves differ only by rounding in the last digit, and the later one is larger.
    rows = label_fights([290000, 290003])
    assert rows == label_fights([290000, 290003])
    assert any(len(row["best_moves"]) > 1 for row in rows if row["seed"] == 290003)
    for row in rows:
        best = max(row["win_chance"].values())
        assert list(row["win_chance"]) == row["moves"]
        assert row["best_moves"] == [move for move, value in row["win_chance"].items()
                                     if value >= best - MISTAKE_THRESHOLD]
        assert row["best_move"] == row["best_moves"][0]
    env = make_env("m2")
    for seed in (290000, 290003):
        observation, _ = env.reset(seed=seed)
        for row in (row for row in rows if row["seed"] == seed):
            assert render("m2", observation, env.action_masks())[0] == row["text"]
            observation, *_ = env.step(M2_MOVES.index(row["best_move"]))


@pytest.mark.parametrize("arguments, message", [
    (["--episodes", "0", "--out", "{tmp}/m2.jsonl"], "--episodes must be at least 1; got 0"),
    (["--episodes", "1", "--workers", "0", "--out", "{tmp}/m2.jsonl"], "--workers must be at least 1; got 0"),
    (["--seed-start", "-1", "--episodes", "1", "--out", "{tmp}/m2.jsonl"], "--seed-start must be at least 0; got -1"),
    (["--episodes", "1", "--out", "{tmp}/missing/m2.jsonl"], "--out must name a file in an existing folder"),
    (["--episodes", "1", "--out", "{tmp}"], "--out must name a file in an existing folder"),
    (["--seed-start", "130000", "--episodes", "1", "--out", "{tmp}/m2.jsonl"],
     "training data never uses a frozen range"),
])
def test_command_refuses_bad_arguments_before_playing(tmp_path, monkeypatch, capsys, arguments, message) -> None:
    arguments = [argument.replace("{tmp}", str(tmp_path)) for argument in arguments]
    if "--seed-start" not in arguments:
        arguments = ["--seed-start", "290000", *arguments]
    monkeypatch.setattr(sys, "argv", ["text_decisions.py", *arguments])
    with pytest.raises(SystemExit):
        main()
    assert message in capsys.readouterr().err
    assert not (tmp_path / "m2.jsonl").exists()
