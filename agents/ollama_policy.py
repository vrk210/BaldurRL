"""Staged combat action selection through a local Ollama server."""

import json
from http.client import HTTPException
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np

from agents.heuristic_agent import make_heuristic_agent
from combat.stages import make_env


DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
_CHAT_URL = "http://127.0.0.1:11434/api/chat"
_M0_INSTRUCTIONS = (
    "You control the Fighter and must defeat the Goblin. Attack spends one action. "
    "Second Wind heals you. Action Surge gives you one action. End Turn lets the Goblin attack. "
    "Choose one listed legal action and reply with a JSON object containing its integer action_id."
)


_STAGED_INSTRUCTIONS = (
    "You control the allied Fighters. Defeat all enemies with at least one ally alive. "
    "ATTACK spends one action. ATTACK_ENEMY_N targets enemy slot N, whose state fields start "
    "with enemy_N_. SECOND_WIND heals the active Fighter. ACTION_SURGE grants the active "
    "Fighter one action. END_TURN passes play to the next actor."
)
_CHOOSE_ACTION = "Choose one listed legal action and reply with a JSON object containing its integer action_id."


class OllamaPolicy:
    """Choose from the supplied mask, with a heuristic fallback for serving failures."""

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, *, stage: str = "m0") -> None:
        self.model = model
        self.stage = stage
        self.timeout_seconds = 30.0
        env = make_env(stage)
        try:
            self._observation_fields = tuple(env.observation_fields)
            self._action_names = tuple(env.action_names)
        finally:
            env.close()
        self._fallback = make_heuristic_agent(stage)
        self.last_decision: dict[str, str | float | None] = {}

        if stage == "m0":
            self._instructions = _M0_INSTRUCTIONS
        else:
            instructions = [_STAGED_INSTRUCTIONS]
            if "active_actor_index" in self._observation_fields:
                instructions.append("active_actor_index gives the acting ally slot N, whose fields start with ally_N_.")
            if "CLEAVE" in self._action_names:
                instructions.append("CLEAVE spends one action and attacks each living enemy separately for half damage on a hit.")
            self._instructions = " ".join([*instructions, _CHOOSE_ACTION])

    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        if observation.shape != (len(self._observation_fields),):
            raise ValueError(f"OllamaPolicy requires a {self.stage.upper()} observation")
        if action_mask.shape != (len(self._action_names),):
            raise ValueError(f"OllamaPolicy requires a {self.stage.upper()} action mask")
        legal_ids = np.flatnonzero(action_mask).tolist()
        if not legal_ids:
            raise ValueError("No legal actions available")
        if len(legal_ids) == 1:
            self.last_decision = {"source": "forced", "request_ms": None, "fallback_reason": None}
            return legal_ids[0]

        state = dict(zip(self._observation_fields, observation.tolist(), strict=True))
        actions = [
            {"action_id": index, "name": self._action_names[index]}
            for index in legal_ids
        ]
        # Qwen's paired replay corrected the observed passes by putting the
        # targeted attack last. Recheck this presentation when changing models
        # or prompts. Keep the schema and environment indices in their own order.
        if (
            self.model == "qwen2.5:1.5b"
            and len(actions) == 2
            and actions[0]["name"].startswith("ATTACK_ENEMY_")
            and actions[1]["name"] == "END_TURN"
        ):
            actions.reverse()

        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": self._instructions},
                {"role": "user", "content": json.dumps({"state": state, "legal_actions": actions})},
            ],
            "format": {
                "type": "object",
                "properties": {"action_id": {"type": "integer", "enum": legal_ids}},
                "required": ["action_id"],
                "additionalProperties": False,
            },
            "options": {"temperature": 0, "num_predict": 48},
        }
        request = Request(
            _CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        start = perf_counter()
        action = None
        fallback_reason = None
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw_response = response.read()
        except (OSError, HTTPException) as exc:
            fallback_reason = f"Ollama request failed: {exc}"
        else:
            try:
                envelope = json.loads(raw_response)
                content = envelope["message"]["content"]
                answer = json.loads(content)
                candidate = answer["action_id"]
            except (ValueError, KeyError, TypeError):
                fallback_reason = "Malformed Ollama response"
            else:
                if type(candidate) is int and candidate in legal_ids:
                    action = candidate
                else:
                    fallback_reason = "Ollama returned an invalid or masked action"

        self.last_decision = {
            "source": "heuristic_fallback" if fallback_reason else "model",
            "request_ms": (perf_counter() - start) * 1000,
            "fallback_reason": fallback_reason,
        }
        if action is None:
            return self._fallback.choose_action(observation, action_mask)
        return action
