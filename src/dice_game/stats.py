"""Statistics helpers for analysing game results."""

from collections import Counter

import numpy as np

from dice_game.types import GameResult


def final_scores(results: list[GameResult]) -> list[int]:
    """Extract the list of final scores from a batch of results."""
    return [r.final_score for r in results]


def mean_score(results: list[GameResult]) -> float:
    """Mean final score across all games."""
    return float(np.mean(final_scores(results)))


def median_score(results: list[GameResult]) -> float:
    """Median final score across all games."""
    return float(np.median(final_scores(results)))


def std_score(results: list[GameResult]) -> float:
    """Standard deviation of final scores."""
    return float(np.std(final_scores(results)))


def summary_stats(results: list[GameResult]) -> dict[str, float]:
    """Return a dict of summary statistics for a batch of results.

    Keys: mean, median, std, min, max, p25, p75, count.
    """
    scores = final_scores(results)
    return {
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "std": float(np.std(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "p25": float(np.percentile(scores, 25)),
        "p75": float(np.percentile(scores, 75)),
        "count": len(scores),
    }


def score_distribution(results: list[GameResult]) -> dict[int, int]:
    """Histogram of final scores: score -> frequency."""
    return dict(Counter(final_scores(results)))


def compare_strategies(
    strategy_results: dict[str, list[GameResult]],
) -> list[dict[str, object]]:
    """Side-by-side comparison of multiple strategies.

    Returns a list of dicts (one per strategy) suitable for printing
    or converting to a pandas DataFrame.
    """
    rows: list[dict[str, object]] = []
    for name, results in strategy_results.items():
        stats = summary_stats(results)
        stats["strategy"] = name
        rows.append(stats)
    return rows
