"""Leaf value functions, value-training utilities, threat-aware agent, planning evaluation."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import pytest

from agents.heuristic_agent import M4ThreatAwareAgent
from agents.value_functions import MLPValue, RaceValue, make_layout, value_features
from combat.stages import make_env
from evaluation.evaluate import evaluate
from evaluation.planning_eval import run_chunk, summarize
import json_io
from value_training import EpsilonPolicy, collect, fit, save_value


def m4_obs(seed=0):
    env = make_env("m4")
    obs, _ = env.reset(seed=seed)
    return env, obs


def test_race_value_is_a_monotone_probability():
    _, obs = m4_obs(1)
    race = RaceValue("m4", scale=3.0, bias=0.0)
    weaker_enemy, hurt_ally = obs.copy(), obs.copy()
    weaker_enemy[13] = 1
    hurt_ally[1] = 3
    values = race(np.stack([obs, weaker_enemy, hurt_ally]))
    assert np.all((values > 0) & (values < 1))
    assert values[1] > values[0] > values[2]
    for stage in ("m0", "m1a", "m1b", "m2", "m3"):
        env = make_env(stage)
        stage_obs, _ = env.reset(seed=2)
        assert 0 < RaceValue(stage)(stage_obs[None])[0] < 1


def test_value_network_trained_for_another_stage_is_refused(tmp_path):
    weights = [(np.zeros((32, 1)), np.zeros(1))]
    save_value(str(tmp_path / "v.npz"), weights, dict(stage="m4", layers=1))
    with pytest.raises(ValueError, match="v.npz: the network was trained for stage m4, but is used at stage m2"):
        MLPValue.load(tmp_path / "v.npz", stage="m2")


def test_value_functions_refuse_observations_from_another_stage():
    # 63 rows of 32-value m4 observations would reshape cleanly into one 63-value m5 row each.
    m4_rows = np.zeros((63, 32))
    message = r"Observations of shape \(63, 32\) are not from stage m5, whose observations have 63 values"
    with pytest.raises(ValueError, match=message):
        value_features(make_layout("m5"), m4_rows)
    with pytest.raises(ValueError, match=message):
        RaceValue("m5").margin(m4_rows)


def test_mlp_value_round_trip_and_canonical_inputs(tmp_path):
    rng = np.random.default_rng(0)
    layout = make_layout("m4")
    weights = [(rng.normal(size=(32, 8)), rng.normal(size=8)), (rng.normal(size=(8, 1)), rng.normal(size=1))]
    path = tmp_path / "v.npz"
    save_value(str(path), weights, dict(stage="m4", layers=2))
    value = MLPValue.load(path, stage="m4")
    save_value(str(tmp_path / "after.npz"), weights, dict(stage="m4", layers=2, afterstate=True))
    with pytest.raises(ValueError, match="after.npz: afterstate"):
        MLPValue.load(tmp_path / "after.npz", stage="m4")
    arrays = {f"{kind}{i}": array for i, layer in enumerate(weights) for kind, array in zip("wb", layer)}
    np.savez(tmp_path / "dup.npz", meta='{"stage": "m4", "layers": 2, "layers": 1}', **arrays)
    with pytest.raises(ValueError, match="dup.npz: invalid metadata: Duplicate JSON field 'layers'"):
        MLPValue.load(tmp_path / "dup.npz", stage="m4")
    _, obs = m4_obs(3)
    expected_hidden = np.maximum(value_features(layout, obs[None]) @ weights[0][0] + weights[0][1], 0)
    expected = 1 / (1 + np.exp(-(expected_hidden @ weights[1][0] + weights[1][1])[:, 0]))
    assert value(obs[None]) == pytest.approx(expected)
    # Inactive ally per-turn counts are refreshed (set) before that ally acts again.
    changed = obs.copy()
    changed[8], changed[9] = 0, 0  # ally 1 action / bonus action while ally 0 is active
    assert value(changed[None]) == pytest.approx(value(obs[None]))
    active_changed = obs.copy()
    active_changed[2] = 0
    assert not np.allclose(value_features(layout, active_changed[None]), value_features(layout, obs[None]))
    assert np.all(value_features(layout, obs[None]) <= 1.0)


@pytest.mark.parametrize("good_epochs", [2, 0])
def test_fit_stops_where_training_diverges(monkeypatch, good_epochs):
    import torch

    data = collect("m4", M4ThreatAwareAgent(), range(500, 503))

    class Diverging(torch.optim.AdamW):
        """One step per epoch (batch = all data); weights turn NaN after the good epochs."""
        steps = 0

        def step(self, closure=None):
            result = super().step(closure)
            Diverging.steps += 1
            if Diverging.steps > good_epochs:
                with torch.no_grad():
                    for group in self.param_groups:
                        for parameter in group["params"]:
                            parameter.fill_(float("nan"))
            return result

    monkeypatch.setattr(torch.optim, "AdamW", Diverging)
    options = dict(hidden=[8], epochs=5, batch_size=len(data["win"]), lr=1e-3, weight_decay=0.0, seed=0, threads=1)
    if not good_epochs:
        with pytest.raises(ValueError, match="No usable epoch: the loss was not finite from epoch 0 on"):
            fit("m4", data, data, **options)
        return
    weights, info = fit("m4", data, data, **options)
    assert Diverging.steps == good_epochs + 1  # training stopped at the first diverged epoch
    assert info["diverged_at_epoch"] == good_epochs
    assert [row["epoch"] for row in info["history"]] == list(range(good_epochs))
    assert all(np.all(np.isfinite(array)) for layer in weights for array in layer)
    json_io.dumps(info)


def test_fit_refuses_empty_data_and_zero_epochs():
    data = collect("m4", M4ThreatAwareAgent(), range(500, 501))
    options = dict(hidden=[8], batch_size=8, lr=1e-3, weight_decay=0.0, seed=0, threads=1)
    empty = {key: value[:0] for key, value in data.items()}
    with pytest.raises(ValueError, match="fit needs non-empty data; got .* training and 0 validation rows"):
        fit("m4", data, empty, epochs=1, **options)
    with pytest.raises(ValueError, match="fit needs at least one epoch"):
        fit("m4", data, data, epochs=0, **options)


def test_collect_labels_every_decision_with_the_episode_outcome():
    data = collect("m4", M4ThreatAwareAgent(), range(500, 503))
    summary = evaluate(M4ThreatAwareAgent(), range(500, 503), stage="m4")
    assert len(data["win"]) == sum(sum(r.action_counts) for r in summary.results)
    for result in summary.results:
        labels = set(data["win"][data["seed"] == result.seed])
        assert labels == {int(result.won)}


def test_planning_eval_matches_evaluate():
    rows = run_chunk("m4", dict(name="threat"), [900, 901, 902, 903])
    summary = evaluate(M4ThreatAwareAgent(), range(900, 904), stage="m4")
    assert [row["won"] for row in rows] == [result.won for result in summary.results]
    assert summarize(rows)["wins"] == summary.wins


# Independent restatement of the M4 policy-probe scoring (closed forms), as an oracle.
def _probe_attacks_to_kill(hp, ac):
    @lru_cache(None)
    def go(h):
        if h <= 0:
            return 0.0
        probs = defaultdict(float)
        for roll in range(1, 21):
            if roll == 20:
                for d1 in range(1, 9):
                    for d2 in range(1, 9):
                        probs[d1 + d2 + 3] += 1 / 20 / 64
            elif roll != 1 and roll + 5 >= ac:
                for d in range(1, 9):
                    probs[d + 3] += 1 / 20 / 8
            else:
                probs[0] += 1 / 20
        return (1 + sum(p * go(h - d) for d, p in probs.items() if d > 0)) / (1 - probs[0])
    return go(hp)


def _probe_score(obs, i):
    hp, _, ac, attack, die, bonus = (int(v) for v in obs[13 + 6 * i:19 + 6 * i])
    threat = np.clip((21 + attack - 16) / 20, .05, .95) * ((die + 1) / 2 + bonus) + .05 * (die + 1) / 2
    return _probe_attacks_to_kill(hp, ac) / threat


def test_threat_agent_targets_like_the_probe_formula():
    agent = M4ThreatAwareAgent()
    rng = np.random.default_rng(1)
    for seed in range(40):
        env, obs = m4_obs(seed)
        obs[[13, 19, 25]] = rng.integers(1, 13, 3)
        mask = np.array([True, True, True, False, False, False, True])
        expected = min(range(3), key=lambda i: (_probe_score(obs, i), i))
        assert agent.choose_action(obs, mask) == expected
    env, obs = m4_obs(5)
    assert agent.choose_action(obs, env.action_masks()) == 3  # Cleave with three living enemies
    obs[1] = 9
    mask = env.action_masks().copy()
    mask[4] = True
    assert agent.choose_action(obs, mask) == 4  # Second Wind at <= 10 HP


def test_epsilon_policy_follows_its_base_policy_unless_exploring():
    data = collect("m4", EpsilonPolicy(M4ThreatAwareAgent(), 1e-12, seed=0), range(500, 502))
    reference = collect("m4", M4ThreatAwareAgent(), range(500, 502))
    np.testing.assert_array_equal(data["action"], reference["action"])
    env, obs = m4_obs(3)
    mask = env.action_masks()
    explorer = EpsilonPolicy(M4ThreatAwareAgent(), 1.0, seed=0)
    assert {explorer.choose_action(obs, mask) for _ in range(100)} == set(np.flatnonzero(mask).tolist())
    for epsilon in (-0.1, 1.5):
        with pytest.raises(ValueError):
            EpsilonPolicy(M4ThreatAwareAgent(), epsilon, seed=0)
