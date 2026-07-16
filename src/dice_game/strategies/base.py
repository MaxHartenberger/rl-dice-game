"""Strategy interface and built-in baseline strategies."""

import random
from abc import ABC, abstractmethod

from dice_game.types import Action, GameState


class Strategy(ABC):
    """Abstract base class for a dice game strategy.

    Subclass this and implement ``decide()`` to create a new strategy.
    Set the ``name`` class attribute for identification in results.
    """

    name: str = "BaseStrategy"

    @abstractmethod
    def decide(self, state: GameState) -> Action:
        """Given the current game state, return the action to take.

        Both ROLL and TAKE are always valid — ``current_value`` is never None.
        """
        ...


class RandomStrategy(Strategy):
    """Baseline strategy that picks ROLL or TAKE with equal probability."""

    name = "Random"

    def decide(self, state: GameState) -> Action:
        return random.choice([Action.ROLL, Action.TAKE])