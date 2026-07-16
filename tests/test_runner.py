"""Integration tests for the Runner and stats modules."""

from dice_game import GameConfig, Runner
from dice_game.stats import compare_strategies, final_scores, summary_stats
from dice_game.strategies.base import RandomStrategy


class TestRunner:
    def test_run_returns_correct_count(self):
        """Runner.run() returns exactly the requested number of results."""
        runner = Runner()
        config = GameConfig(num_turns=10, die_faces=20)
        results = runner.run(RandomStrategy(), games=50, config=config)

        assert len(results) == 50
        for r in results:
            assert r.turns_used == 10

    def test_run_many_returns_all_strategies(self):
        """Runner.run_many() returns results keyed by strategy name."""
        runner = Runner()
        config = GameConfig(num_turns=10, die_faces=20)

        class StratA(RandomStrategy):
            name = "A"

        class StratB(RandomStrategy):
            name = "B"

        results = runner.run_many([StratA(), StratB()], games=30, config=config)

        assert set(results.keys()) == {"A", "B"}
        assert len(results["A"]) == 30
        assert len(results["B"]) == 30


class TestStats:
    def test_summary_stats_has_expected_keys(self):
        """summary_stats returns all expected keys."""
        runner = Runner()
        config = GameConfig(num_turns=10, die_faces=20)
        results = runner.run(RandomStrategy(), games=100, config=config)

        stats = summary_stats(results)
        expected_keys = {"mean", "median", "std", "min", "max", "p25", "p75", "count"}
        assert set(stats.keys()) == expected_keys
        assert stats["count"] == 100

    def test_compare_strategies_output(self):
        """compare_strategies returns one row per strategy."""
        runner = Runner()
        config = GameConfig(num_turns=10, die_faces=20)

        class StratA(RandomStrategy):
            name = "A"

        class StratB(RandomStrategy):
            name = "B"

        results = runner.run_many([StratA(), StratB()], games=50, config=config)
        comparison = compare_strategies(results)

        assert len(comparison) == 2
        names = {row["strategy"] for row in comparison}
        assert names == {"A", "B"}

    def test_final_scores_extracts_scores(self):
        """final_scores returns a list of ints of correct length."""
        runner = Runner()
        config = GameConfig(num_turns=10, die_faces=20)
        results = runner.run(RandomStrategy(), games=50, config=config)

        scores = final_scores(results)
        assert len(scores) == 50
        assert all(isinstance(s, int) for s in scores)
