"""Always-take baseline strategy — banks every roll immediately."""

from dice_game.strategies.base import Strategy
from dice_game.types import Action, GameState


class AlwaysTakeStrategy(Strategy):
    """Baseline strategy that always TAKEs — useful as a lower bound.

    Banks the current value on every single turn without rolling again.
    Expected score = num_turns * (die_faces + 1) / 2.
    """

    name = "AlwaysTake"

    def decide(self, state: GameState) -> Action:
        return Action.TAKE
