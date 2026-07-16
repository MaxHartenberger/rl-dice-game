"""Built-in and base strategies."""

from dice_game.strategies.always_take import AlwaysTakeStrategy
from dice_game.strategies.base import RandomStrategy, Strategy
from dice_game.strategies.my_strategy import MyStrategy
from dice_game.strategies.optimal import OptimalStrategy

__all__ = [
    "AlwaysTakeStrategy",
    "MyStrategy",
    "OptimalStrategy",
    "RandomStrategy",
    "Strategy",
]
