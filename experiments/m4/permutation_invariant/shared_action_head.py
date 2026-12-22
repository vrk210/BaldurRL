"""An M4 actor that scores each semantic move with shared weights."""

import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from torch import nn

from combat.stages import make_env


class SharedActionScorer(nn.Module):
    def __init__(self, board_size: int) -> None:
        super().__init__()
        env = make_env("m4")
        try:
            fields = tuple(env.observation_fields)
            decisions = tuple(env.decisions)
        finally:
            env.close()
        enemy_fields = ("hp", "max_hp", "ac", "attack_bonus", "damage_die_size", "damage_bonus")
        kinds = list(dict.fromkeys(decision.action for decision in decisions))
        kinds_per_move = torch.tensor([kinds.index(decision.action) for decision in decisions])
        target_slots = [decision.target_index for decision in decisions]
        # Non-targeted moves get zero target features. Indexing slot 0 for
        # them avoids a separate branch in the shared forward pass.
        target_columns = [
            [fields.index(f"enemy_{slot if slot is not None else 0}_{name}") for name in enemy_fields]
            for slot in target_slots
        ]
        self.register_buffer("action_ids", torch.arange(len(decisions)))
        self.register_buffer("action_kind", torch.nn.functional.one_hot(kinds_per_move).float())
        self.register_buffer("target_columns", torch.tensor(target_columns))
        self.register_buffer("is_targeted", torch.tensor([slot is not None for slot in target_slots]).float())
        self.register_buffer("target_slot", torch.tensor([slot / 2 if slot is not None else 0.0 for slot in target_slots]))
        self.raw_size = len(fields)
        self.board = nn.Sequential(nn.Linear(board_size, 64), nn.Tanh())
        self.score = nn.Sequential(
            nn.Linear(64 + len(kinds) + len(enemy_fields) + 1, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def score_candidates(self, board: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        shared = self.board(board)[:, None, :].expand(-1, action_ids.numel(), -1)
        raw = board[:, -self.raw_size:]
        enemy = raw[:, self.target_columns[action_ids]] * self.is_targeted[action_ids][None, :, None]
        kind = self.action_kind[action_ids][None, :, :].expand(board.shape[0], -1, -1)
        slot = self.target_slot[action_ids][None, :, None].expand(board.shape[0], -1, -1)
        return self.score(torch.cat((shared, enemy, kind, slot), dim=-1)).squeeze(-1)

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        # The engine's fixed semantic indices give argmax a stable tie-break.
        return self.score_candidates(board, self.action_ids)


class SharedActionPolicy(MaskableActorCriticPolicy):
    def _build(self, lr_schedule: Schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = SharedActionScorer(self.mlp_extractor.latent_dim_pi)
        # Include the shared scorer in PPO's optimizer instead of the linear
        # actor head created by the default builder.
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs,
        )
