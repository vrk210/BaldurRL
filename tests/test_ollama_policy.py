import io
import json

import numpy as np
import pytest

from agents import ollama_policy
from agents.ollama_policy import OllamaPolicy
from combat.stages import make_env


_OBSERVATION = np.array([20, 1, 1, 1, 0, 6, 2], dtype=np.float32)
_LEGAL_MASK = np.array([True, False, False, True])


def _reply(content: str) -> io.BytesIO:
    envelope = {"message": {"content": content}}
    return io.BytesIO(json.dumps(envelope).encode("utf-8"))


def test_sends_named_state_and_only_legal_action_ids(monkeypatch) -> None:
    def request_reply(request, *, timeout):
        assert request.full_url == "http://127.0.0.1:11434/api/chat"
        assert timeout == 30.0
        payload = json.loads(request.data)
        assert payload["model"] == "qwen2.5:1.5b"
        assert payload["stream"] is False
        decision = json.loads(payload["messages"][-1]["content"])
        assert decision["state"]["goblin_hp"] == 6
        assert decision["legal_actions"] == [
            {"action_id": 0, "name": "ATTACK"},
            {"action_id": 3, "name": "END_TURN"},
        ]
        assert payload["format"]["properties"]["action_id"]["enum"] == [0, 3]
        return _reply('{"action_id": 3}')

    monkeypatch.setattr(ollama_policy, "urlopen", request_reply)
    policy = OllamaPolicy()

    assert policy.choose_action(_OBSERVATION, _LEGAL_MASK) == 3
    assert policy.last_decision["source"] == "model"
    assert policy.last_decision["fallback_reason"] is None


@pytest.mark.parametrize("content", ['{"action_id": 1}', '{"action_id": false}', "bad JSON"])
def test_malformed_or_masked_choice_uses_heuristic(monkeypatch, content) -> None:
    monkeypatch.setattr(ollama_policy, "urlopen", lambda *args, **kwargs: _reply(content))
    policy = OllamaPolicy()

    assert policy.choose_action(_OBSERVATION, _LEGAL_MASK) == 0
    assert policy.last_decision["source"] == "heuristic_fallback"
    assert policy.last_decision["fallback_reason"]


def test_timeout_uses_heuristic(monkeypatch) -> None:
    def timed_out(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(ollama_policy, "urlopen", timed_out)
    policy = OllamaPolicy()

    assert policy.choose_action(_OBSERVATION, _LEGAL_MASK) == 0
    assert policy.last_decision["source"] == "heuristic_fallback"
    assert "timed out" in policy.last_decision["fallback_reason"]


def test_only_legal_action_skips_the_server(monkeypatch) -> None:
    def unexpected_request(*args, **kwargs):
        pytest.fail("A forced action should not call the model")

    monkeypatch.setattr(ollama_policy, "urlopen", unexpected_request)
    policy = OllamaPolicy()

    assert policy.choose_action(_OBSERVATION, np.array([False, False, False, True])) == 3
    assert policy.last_decision == {"source": "forced", "request_ms": None, "fallback_reason": None}



@pytest.mark.parametrize("stage", ["m1a", "m1b", "m2", "m3", "m4"])
def test_staged_policy_preserves_named_observation_and_decision_indices(monkeypatch, stage) -> None:
    env = make_env(stage)
    observation, _ = env.reset(seed=3000)
    if stage in ("m3", "m4"):
        observation, _, _, _, _ = env.step(env.action_names.index("END_TURN"))
    mask = env.action_masks()
    requested_action = 0 if stage == "m1a" else env.action_names.index("ATTACK_ENEMY_1")

    def request_reply(request, *, timeout):
        payload = json.loads(request.data)
        instructions = payload["messages"][0]["content"]
        decision = json.loads(payload["messages"][1]["content"])
        assert decision["state"] == dict(zip(env.observation_fields, observation.tolist(), strict=True))
        legal_ids = np.flatnonzero(mask).tolist()
        assert payload["format"]["properties"]["action_id"]["enum"] == legal_ids
        assert decision["legal_actions"] == [
            {"action_id": index, "name": env.action_names[index]} for index in legal_ids
        ]
        if stage in ("m3", "m4"):
            assert decision["state"]["active_actor_index"] == 1
            assert "acting ally slot" in instructions
        if stage in ("m2", "m3", "m4"):
            assert "half damage" in instructions
        return _reply(json.dumps({"action_id": requested_action}))

    monkeypatch.setattr(ollama_policy, "urlopen", request_reply)
    try:
        policy = OllamaPolicy(stage=stage)
        assert policy.choose_action(observation, mask) == requested_action
        assert policy.last_decision["source"] == "model"
    finally:
        env.close()


def test_staged_fallback_uses_stage_heuristic(monkeypatch) -> None:
    env = make_env("m4")
    try:
        observation, _ = env.reset(seed=3000)
        mask = env.action_masks()
        monkeypatch.setattr(ollama_policy, "urlopen", lambda *args, **kwargs: _reply('{"action_id": 9}'))
        policy = OllamaPolicy(stage="m4")

        assert policy.choose_action(observation, mask) == env.action_names.index("CLEAVE")
        assert policy.last_decision["source"] == "heuristic_fallback"
    finally:
        env.close()


@pytest.mark.parametrize(
    ("stage", "target", "model", "end_turn_first"),
    [
        ("m1b", 1, "qwen2.5:1.5b", True),
        ("m2", 1, "qwen2.5:1.5b", True),
        ("m3", 1, "qwen2.5:1.5b", True),
        ("m4", 2, "qwen2.5:1.5b", True),
        ("m4", 2, "other-local-model", False),
    ],
)
def test_two_choice_target_prompt_order_preserves_action_ids(
    monkeypatch: pytest.MonkeyPatch, stage: str, target: int, model: str, end_turn_first: bool
) -> None:
    env = make_env(stage)
    try:
        observation, _ = env.reset(seed=3000)
        attack_name = f"ATTACK_ENEMY_{target}"
        attack_id = env.action_names.index(attack_name)
        end_turn_id = env.action_names.index("END_TURN")
        mask = np.zeros(len(env.action_names), dtype=bool)
        mask[[attack_id, end_turn_id]] = True
    finally:
        env.close()

    def request_reply(request, *, timeout):
        payload = json.loads(request.data)
        attack = {"action_id": attack_id, "name": attack_name}
        end_turn = {"action_id": end_turn_id, "name": "END_TURN"}
        expected = [end_turn, attack] if end_turn_first else [attack, end_turn]
        assert json.loads(payload["messages"][-1]["content"])["legal_actions"] == expected
        assert payload["format"]["properties"]["action_id"]["enum"] == [attack_id, end_turn_id]
        return _reply(json.dumps({"action_id": attack_id}))

    monkeypatch.setattr(ollama_policy, "urlopen", request_reply)
    policy = OllamaPolicy(model, stage=stage)

    assert policy.choose_action(observation, mask) == attack_id
    assert policy.last_decision["source"] == "model"
