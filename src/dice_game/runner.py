"""Bulk experiment runner — plays many games and collects results."""

from dice_game.game import Game
from dice_game.strategies.base import Strategy
from dice_game.types import GameConfig, GameResult


class Runner:
    """Runs batches of games for one or more strategies.

    Typical usage::

        runner = Runner()
        results = runner.run_many([strat_a, strat_b], games=10000)
    """

    def run(
        self,
        strategy: Strategy,
        games: int,
        config: GameConfig | None = None,
    ) -> list[GameResult]:
        """Play *games* rounds with *strategy* and return all results."""
        game = Game(config)
        return [game.play(strategy) for _ in range(games)]

    def run_many(
        self,
        strategies: list[Strategy],
        games: int,
        config: GameConfig | None = None,
    ) -> dict[str, list[GameResult]]:
        """Compare multiple strategies with the same number of games.

        Returns:
            Dict mapping strategy name → list of GameResults.
        """
        return {
            strategy.name: self.run(strategy, games, config)
            for strategy in strategies
        }
