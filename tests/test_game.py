"""Unit tests for the game engine."""

import pytest
from dice_game import Action, Game, GameConfig
from dice_game.strategies.base import RandomStrategy


class TestGame:
    def test_initial_state_has_valid_current_value(self):
        """Game starts with current_value in 1..die_faces (never None)."""
        config = GameConfig(num_turns=10, die_faces=20)
        game = Game(config)

        # We can't inspect the internal state before play(),
        # but we can verify the first turn's old_value is in range.
        result = game.play(RandomStrategy())
        assert len(result.history) == 10
        first_turn = result.history[0]
        assert 1 <= first_turn.old_value <= 20

    def test_game_uses_exactly_num_turns(self):
        """Game consumes exactly config.num_turns."""
        for turns in [1, 5, 100]:
            config = GameConfig(num_turns=turns, die_faces=20)
            game = Game(config)
            result = game.play(RandomStrategy())
            assert result.turns_used == turns
            assert len(result.history) == turns

    def test_take_adds_current_value_to_score(self):
        """TAKE action banks the current_value into total_score."""
        config = GameConfig(num_turns=100, die_faces=20)
        game = Game(config)

        # Play with a strategy that always TAKEs.
        class AlwaysTake(RandomStrategy):
            name = "AlwaysTake"

            def decide(self, state):
                return Action.TAKE

        result = game.play(AlwaysTake())

        # Every turn is a TAKE, so points_earned should equal old_value each turn.
        for turn in result.history:
            assert turn.action == Action.TAKE
            assert turn.points_earned == turn.old_value

        # Total score should equal sum of all old_values across history.
        expected = sum(t.old_value for t in result.history)
        assert result.final_score == expected

    def test_roll_does_not_change_score(self):
        """ROLL action discards current_value without adding to score."""
        config = GameConfig(num_turns=100, die_faces=20)
        game = Game(config)

        class AlwaysRoll(RandomStrategy):
            name = "AlwaysRoll"

            def decide(self, state):
                return Action.ROLL

        result = game.play(AlwaysRoll())

        # Every turn is a ROLL, so points_earned should be 0 each turn.
        for turn in result.history:
            assert turn.action == Action.ROLL
            assert turn.points_earned == 0

        assert result.final_score == 0

    def test_both_actions_produce_new_current_value(self):
        """After any action, the next state has a valid current_value."""
        config = GameConfig(num_turns=100, die_faces=20)
        game = Game(config)
        result = game.play(RandomStrategy())

        for turn in result.history:
            after = turn.state_after
            assert 1 <= after.current_value <= 20

    def test_scoring_with_known_sequence(self):
        """Verify scoring for a deterministic sequence of actions."""
        # We use a strategy that alternates: ROLL, TAKE, ROLL, TAKE, ...
        # The actual values depend on RNG, but we can verify invariants.
        config = GameConfig(num_turns=100, die_faces=20)
        game = Game(config)

        class Alternating(RandomStrategy):
            name = "Alternating"

            def decide(self, state):
                # TAKE on even-numbered remaining turns (counting from end)
                return Action.TAKE if state.turns_remaining % 2 == 0 else Action.ROLL

        result = game.play(Alternating())

        # Half the turns (roughly) are TAKEs, so score should be > 0.
        assert result.final_score > 0

        take_count = sum(1 for t in result.history if t.action == Action.TAKE)
        assert take_count == 50  # exactly half of 100

    def test_random_strategy_completes(self):
        """RandomStrategy finishes without errors and produces a valid result."""
        config = GameConfig(num_turns=100, die_faces=20)
        game = Game(config)
        result = game.play(RandomStrategy())

        assert result.turns_used == 100
        assert result.final_score >= 0
        assert len(result.history) == 100
