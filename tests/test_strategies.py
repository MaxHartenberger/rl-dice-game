"""Unit tests for the strategy interface and built-in strategies."""

from dice_game import Action, GameConfig, GameState
from dice_game.strategies.base import RandomStrategy, Strategy


class TestStrategyInterface:
    def test_cannot_instantiate_abstract_strategy(self):
        """Strategy is abstract — you can't instantiate it directly."""
        import pytest

        with pytest.raises(TypeError):
            Strategy()  # type: ignore[abstract]

    def test_random_strategy_is_instantiable(self):
        """RandomStrategy is a concrete strategy that can be created."""
        strat = RandomStrategy()
        assert strat.name == "Random"

    def test_random_strategy_returns_valid_action(self):
        """decide() always returns a valid Action (ROLL or TAKE)."""
        strat = RandomStrategy()
        state = GameState(turns_remaining=50, current_value=10, total_score=200)

        # Test multiple times to cover randomness.
        actions = {strat.decide(state) for _ in range(100)}
        assert actions <= {Action.ROLL, Action.TAKE}
        # With 100 trials, both actions should appear at least once.
        assert Action.ROLL in actions
        assert Action.TAKE in actions
