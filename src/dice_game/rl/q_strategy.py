"""Strategy wrapper for a trained Q-table.

Lets you plug a Q-learning agent into the existing ``Runner`` /
``compare_strategies`` benchmarking pipeline.
"""

from __future__ import annotations

import numpy as np

from dice_game.rl.env import DiceGameEnv
from dice_game.strategies.base import Strategy
from dice_game.types import Action, GameState


class QLearningStrategy(Strategy):
    """Strategy that acts greedily with respect to a trained Q-table.

    Parameters
    ----------
    Q : np.ndarray
        Q-table of shape ``(T+1, D+1, 2)`` from :func:`~dice_game.rl.q_learning.train_q_learning`.
    name : str, optional
        Display name for results tables.
    """

    name = "Q-Learning"

    def __init__(
        self,
        Q: np.ndarray,
        name: str = "Q-Learning",
    ) -> None:
        self._Q = Q
        if name:
            self.name = name

    def decide(self, state: GameState) -> Action:
        """Choose the action with the higher Q-value in *state*.

        On ties, defaults to ROLL (conservative — roll for a better value).
        """
        t = state.turns_remaining
        x = state.current_value

        q_take = self._Q[t, x, DiceGameEnv.TAKE]
        q_roll = self._Q[t, x, DiceGameEnv.ROLL]

        if q_take >= q_roll:
            return Action.TAKE
        return Action.ROLL
