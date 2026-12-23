"""Tests for the decision-by-decision grader and committed M4 V1 leaf."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import m2_oracle
from agents.expectimax_agent import ExpectimaxAgent
from agents.heuristic_agent import make_heuristic_agent
from combat.stages import make_env
from evaluation.decision_regret import (
    M4_REFERENCE_LEAF_RELPATH,
    grade_decision,
    make_reference,
    reference_spec,
    run_chunk,
    summarize,
)
from evaluation.paired import paired_comparison
from evaluation.planning_eval import make_policy

EXPECTED_V1_SHA256 = "822bdf0171c5cc2b86d1f41195fdf50b85518e30bc9aa385e041360198c51f2a"


def _oracle_index(obs: np.ndarray) -> tuple[int, ...]:
    o = obs.astype(int)
    return (o[0], o[6], o[12], o[3], o[4], o[5], o[1], o[2])


def _m2_enemies(env) -> list[dict]:
    return [
        dict(hp=e.max_hp, ac=e.armor_class, atk=e.attack_bonus, die=e.damage.die_size, bonus=e.damage.bonus)
        for e in env.enemies
    ]


def test_committed_v1_leaf_matches_expected_sha256():
    leaf_path = Path(__file__).resolve().parents[1] / M4_REFERENCE_LEAF_RELPATH
    digest = hashlib.sha256(leaf_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_V1_SHA256
    assert reference_spec("m4").leaf_sha256 == EXPECTED_V1_SHA256


def test_m2_heuristic_gaps_match_independent_oracle():
    heuristic = make_heuristic_agent("m2")
    reference = make_reference("m2")
    env = make_env("m2")
    try:
        for seed in (9000, 9001, 9002):
            obs, _ = env.reset(seed=seed)
            _, q_table = m2_oracle.solve(_m2_enemies(env))
            done = False
            while not done:
                mask = env.action_masks()
                action = heuristic.choose_action(obs, mask)
                gap, _, best_action = grade_decision(reference, obs, mask, action)
                q = q_table[(slice(None),) + _oracle_index(obs)]
                legal_q = np.where(mask, q, -np.inf)
                expected_gap = float(legal_q.max() - q[action])
                assert gap == pytest.approx(expected_gap, abs=1e-12)
                assert best_action == int(legal_q.argmax())
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
    finally:
        env.close()


def test_reused_cold_cache_matches_fresh_reference():
    heuristic = make_heuristic_agent("m4")
    reused = make_reference("m4")
    env = make_env("m4")
    try:
        obs, _ = env.reset(seed=0)
        done = False
        steps = 0
        while not done and steps < 6:
            mask = env.action_masks()
            action = heuristic.choose_action(obs, mask)
            reused_gap, reused_depth, reused_best = grade_decision(reused, obs, mask, action)
            fresh = make_reference("m4")
            fresh_gap, fresh_depth, fresh_best = grade_decision(fresh, obs, mask, action)
            assert reused_gap == fresh_gap
            assert reused_depth == fresh_depth
            assert reused_best == fresh_best
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
    finally:
        env.close()


def test_make_policy_random_is_deterministic_by_agent_seed():
    env = make_env("m4")
    try:
        obs, _ = env.reset(seed=1)
        mask = env.action_masks()
        first = make_policy("m4", "random", agent_seed=7)
        second = make_policy("m4", "random", agent_seed=7)
        choices_first = [first.choose_action(obs, mask) for _ in range(10)]
        choices_second = [second.choose_action(obs, mask) for _ in range(10)]
        assert choices_first == choices_second
    finally:
        env.close()


def test_paired_comparison_identity_and_forced_gap_zero():
    rows = run_chunk("m2", {"name": "heuristic"}, [9000, 9001, 9002])
    env = make_env("m2")
    action_names = tuple(env.action_names)
    env.close()
    summary = summarize(rows, action_names=action_names, metric_kind="regret")
    assert summary["forced_max_gap"] == 0.0
    assert summary["decisions"] == summary["forced_decisions"] + summary["multi_choice_decisions"]
    per_seed = {row["seed"]: row["summed_gap"] for row in rows}
    identity = paired_comparison(per_seed, per_seed)
    assert identity["difference"] == 0.0
    assert identity["paired_se"] == 0.0


def test_rejects_illegal_action():
    reference = ExpectimaxAgent("m2", depth=None, always_search=True)
    env = make_env("m2")
    try:
        obs, _ = env.reset(seed=0)
        mask = env.action_masks()
        illegal = int(np.flatnonzero(~mask)[0])
        with pytest.raises(ValueError, match="not legal"):
            grade_decision(reference, obs, mask, illegal)
    finally:
        env.close()
