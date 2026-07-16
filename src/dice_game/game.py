"""Game engine — runs a single game with a given strategy."""

import random

from dice_game.strategies.base import Strategy
from dice_game.types import Action, GameConfig, GameResult, GameState, TurnResult


class Game:
    """Runs a single instance of the dice game.

    The game starts with a free initial roll, then proceeds for exactly
    ``config.num_turns`` decision turns. On each turn the strategy chooses
    ROLL (discard current value, roll a new one) or TAKE (bank current value,
    keep the same die face showing). Both consume one turn.
    """

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()

    def play(self, strategy: Strategy) -> GameResult:
        """Run one complete game with *strategy* and return the result."""
        rng = random.Random()  # isolated RNG per game

        state = GameState(
            turns_remaining=self.config.num_turns,
            current_value=rng.randint(1, self.config.die_faces),
            total_score=0,
        )
        history: list[TurnResult] = []

        while state.turns_remaining > 0:
            action = strategy.decide(state)
            turn = self._apply_action(state, action, rng)
            history.append(turn)
            state = turn.state_after

        return GameResult(
            final_score=state.total_score,
            turns_used=self.config.num_turns,
            history=history,
        )

    def _apply_action(
        self, state: GameState, action: Action, rng: random.Random
    ) -> TurnResult:
        """Apply *action* to *state* and return the resulting TurnResult."""
        old_value = state.current_value

        if action == Action.TAKE:
            points = old_value
            new_total = state.total_score + points
            new_value = old_value  # TAKE keeps the same die face showing
        else:
            points = 0
            new_total = state.total_score
            new_value = rng.randint(1, self.config.die_faces)

        new_state = GameState(
            turns_remaining=state.turns_remaining - 1,
            current_value=new_value,
            total_score=new_total,
        )

        return TurnResult(
            action=action,
            old_value=old_value,
            new_value=new_value,
            points_earned=points,
            state_after=new_state,
        )
