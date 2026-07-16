"""My heuristic strategy for the dice game — a close approximation of optimal play."""

from dice_game.strategies.base import Strategy
from dice_game.types import Action, GameConfig, GameState


class MyStrategy(Strategy):
    """Heuristic strategy: TAKE when value exceeds expected-roll * (t-1)/t.

    This is a very good approximation of the true optimal strategy.
    It's a bit too eager to TAKE — the true optimal threshold is slightly
    higher because optimal play extracts more value per turn than the
    average roll (10.5 for a d20).
    """

    name = "MyStrategy"

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()

    def decide(self, state: GameState) -> Action:
        die_faces = self.config.die_faces
        turns_remaining = state.turns_remaining
        current_value = state.current_value

        if current_value < (die_faces + 1) / 2 * (turns_remaining - 1) / turns_remaining:
            return Action.ROLL
        else:
            return Action.TAKE
