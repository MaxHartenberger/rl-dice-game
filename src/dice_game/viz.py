"""Matplotlib visualizations for strategy comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dice_game.stats import final_scores
from dice_game.types import GameResult


def plot_score_distributions(
    strategy_results: dict[str, list[GameResult]],
    bins: int = 50,
    alpha: float = 0.6,
    save_path: Path | str | None = None,
) -> None:
    """Overlaid histograms of final scores for each strategy."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for name, results in strategy_results.items():
        scores = final_scores(results)
        ax.hist(scores, bins=bins, alpha=alpha, label=name)

    ax.set_xlabel("Final Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Score Distribution by Strategy")
    ax.legend()
    _finish(fig, save_path)


def plot_comparison_boxplot(
    strategy_results: dict[str, list[GameResult]],
    save_path: Path | str | None = None,
) -> None:
    """Side-by-side box-and-whisker plot of scores per strategy."""
    fig, ax = plt.subplots(figsize=(8, 5))

    names = list(strategy_results.keys())
    data = [final_scores(strategy_results[name]) for name in names]

    ax.boxplot(data, tick_labels=names)
    ax.set_ylabel("Final Score")
    ax.set_title("Strategy Comparison (Box Plot)")
    _finish(fig, save_path)


def plot_cumulative_mean(
    strategy_results: dict[str, list[GameResult]],
    save_path: Path | str | None = None,
) -> None:
    """Line chart of cumulative mean score over games for each strategy."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for name, results in strategy_results.items():
        scores = np.array(final_scores(results))
        cumulative = np.cumsum(scores) / np.arange(1, len(scores) + 1)
        ax.plot(cumulative, label=name, linewidth=1)

    ax.set_xlabel("Games Played")
    ax.set_ylabel("Cumulative Mean Score")
    ax.set_title("Convergence of Mean Score")
    ax.legend()
    _finish(fig, save_path)


def _finish(fig: plt.Figure, save_path: Path | str | None) -> None:
    """Save to file if path given, otherwise show interactively."""
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
