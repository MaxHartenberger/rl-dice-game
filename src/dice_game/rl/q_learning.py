"""Tabular Q-learning trainer for the dice game.

Learns a Q-table :math:`Q(t, x, a)` that estimates the expected total future
reward when taking action *a* in state *(t, x)* and then acting optimally.

The state space is tiny (~2000 non-terminal states), so a plain lookup table
converges quickly — typically 10 000–50 000 episodes.
"""

from __future__ import annotations

import random as random_module
from collections.abc import Callable

import numpy as np

from dice_game.rl.env import DiceGameEnv
from dice_game.types import GameConfig


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_q_learning(
    env: DiceGameEnv,
    episodes: int = 50_000,
    alpha: float = 0.1,
    gamma: float = 1.0,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    eps_decay: float = 0.9999,
    optimistic_init: bool = True,
    seed: int | None = None,
    callback: Callable[[int, float, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Train a Q-table via tabular Q-learning.

    Parameters
    ----------
    env : DiceGameEnv
        The RL environment (created with the desired ``GameConfig`` and seed).
    episodes : int
        Number of complete games (episodes) to train for.
    alpha : float
        Learning rate.  Higher = faster but less stable.
    gamma : float
        Discount factor.  1.0 for undiscounted finite-horizon tasks.
    eps_start : float
        Initial epsilon for ε-greedy exploration (1.0 = purely random).
    eps_end : float
        Minimum epsilon (keeps a small amount of exploration forever).
    eps_decay : float
        Multiplicative decay per episode.
        ``eps = max(eps_end, eps_start * decay^ep)``.
        Default ``0.9999`` keeps ε > 0.01 for ~46 000 episodes — essential
        because ROLL gives zero immediate reward, so the agent needs many
        exploratory steps to discover that rolling into a high value and
        then taking it is better than taking a low value immediately.
    optimistic_init : bool
        If True, initialise Q[t][x][a] = 20·t (the maximum possible score
        from t turns).  This *encourages* exploration: every unvisited
        state looks fantastic, so the agent tries different actions to
        discover their true value.  Without this, Q=0 causes the agent to
        latch onto TAKE (the only action with immediate reward) and
        under-explore ROLL.
    seed : int, optional
        Seed for the RNG used in action selection (separate from env seed).
    callback : callable, optional
        If provided, called after every episode as
        ``callback(episode_number, episode_reward, Q_table)``.
        Useful for live plotting or logging.

    Returns
    -------
    Q : np.ndarray
        Array of shape ``(num_turns+1, die_faces+1, 2)``.
        ``Q[t][x][a]`` = expected return from state *(t, x)* taking action *a*.
        ``Q[0][*][*]`` is always 0 (terminal states).
    """
    T = env.num_turns
    D = env.die_faces

    # Q[t][x][a]  — index 0 for x is unused (die values are 1..D)
    Q = np.zeros((T + 1, D + 1, 2), dtype=np.float64)

    # Optimistic initialisation: set every Q-value to the maximum possible
    # score from that state (20 points × turns remaining).  This prevents
    # the agent from prematurely locking onto TAKE: since every unvisited
    # state looks great, the agent keeps exploring to find the truly best
    # actions.  Terminal states (t=0) stay at 0.
    if optimistic_init:
        for t in range(1, T + 1):
            Q[t, :, :] = D * t  # max possible score = die_faces × turns_left
    rng = random_module.Random(seed)

    for ep in range(episodes):
        state = env.reset()  # (turns_remaining, current_value)
        epsilon = max(eps_end, eps_start * (eps_decay ** ep))
        episode_reward = 0.0

        for _ in range(T):  # at most T steps per episode
            action = _epsilon_greedy(Q, state, epsilon, rng)

            next_state, reward, done, _info = env.step(action)
            episode_reward += reward

            # ---- Q-learning update ----
            t, x = state
            nt, nx = next_state

            if done:
                td_target = reward  # no future value from terminal state
            else:
                td_target = reward + gamma * float(np.max(Q[nt, nx, :]))

            Q[t, x, action] += alpha * (td_target - Q[t, x, action])

            if done:
                break
            state = next_state

        if callback is not None:
            callback(ep, episode_reward, Q)

    return Q


def extract_thresholds(Q: np.ndarray) -> list[int]:
    """Extract the TAKE threshold for each ``turns_remaining`` from a Q-table.

    The threshold at *t* is the smallest die value *x* where
    ``Q[t][x][TAKE] >= Q[t][x][ROLL]``.

    Parameters
    ----------
    Q : np.ndarray
        Trained Q-table of shape ``(T+1, D+1, 2)``.

    Returns
    -------
    list[int]
        ``thresholds[t]`` = smallest *x* ∈ [1, D] where TAKE ≥ ROLL.
        ``thresholds[0]`` is 0 (no decisions at turn 0).
    """
    T = Q.shape[0] - 1
    D = Q.shape[1] - 1
    thresholds: list[int] = [0]  # t=0 (terminal, no decisions)

    for t in range(1, T + 1):
        for x in range(1, D + 1):
            if Q[t, x, DiceGameEnv.TAKE] >= Q[t, x, DiceGameEnv.ROLL]:
                thresholds.append(x)
                break
        else:
            thresholds.append(D + 1)  # should not happen with trained Q

    return thresholds


def train_q_learning_backward(
    env: DiceGameEnv,
    samples_per_state: int = 10_000,
    gamma: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Train a Q-table **backwards** — one turn-level at a time.

    This mirrors how dynamic programming solves the game: start from the
    last turn (t=1, where the optimal action is always TAKE), learn its
    Q-values to convergence, then use those to learn t=2, then t=3, etc.

    Because each level *t* bootstraps from an already-converged level
    *t−1*, there is no chicken-and-egg problem — ROLL's value is
    immediately measurable as the expected Q of the next state.

    **Performance note**: The ROLL Q-value at turn *t* is independent of
    the current die value *x* (you discard it!), so we compute it only
    **once per t** via Monte Carlo sampling rather than once per (t,x).
    This makes the method ~20× faster than the naïve double loop.

    Parameters
    ----------
    env : DiceGameEnv
        The RL environment.
    samples_per_state : int
        Number of Monte Carlo rollouts to estimate the expected value of
        rolling at each turn level *t*.  More samples → higher precision.
        Default 10 000 gives excellent threshold recovery.
    gamma : float
        Discount factor.  1.0 for undiscounted finite-horizon tasks.
    seed : int, optional
        Seed for the RNG.

    Returns
    -------
    Q : np.ndarray
        Converged Q-table of shape ``(T+1, D+1, 2)``.
    """
    T = env.num_turns
    D = env.die_faces
    rng = np.random.default_rng(seed)

    # Pre-generate all random roll outcomes: shape (T, samples_per_state)
    # Values are 0-indexed die faces (0..D-1) for fast numpy indexing.
    roll_samples = rng.integers(0, D, size=(T, samples_per_state), dtype=np.intp)

    # Q[t][x][a] — index 0 unused for x
    Q = np.zeros((T + 1, D + 1, 2), dtype=np.float64)
    # Q[0][*][*] stays 0 (terminal)

    for t in range(1, T + 1):
        # ---- TAKE values (deterministic, computed exactly) ----
        for x in range(1, D + 1):
            Q[t, x, DiceGameEnv.TAKE] = x + gamma * float(np.max(Q[t - 1, x, :]))

        # ---- ROLL value (same for all x!) ----
        # ROLL discards the current value and draws a new one uniformly.
        # Expected value = average over all possible new values of
        # max_a Q[t-1][new_x][a].  Estimated via Monte Carlo.
        best_next = np.max(Q[t - 1, 1:, :], axis=1)  # shape (D,)
        roll_expected = float(np.mean(best_next[roll_samples[t - 1]]))
        Q[t, :, DiceGameEnv.ROLL] = roll_expected

    return Q


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _epsilon_greedy(
    Q: np.ndarray,
    state: tuple[int, int],
    epsilon: float,
    rng: random_module.Random,
) -> int:
    """Return an action with ε-greedy exploration."""
    if rng.random() < epsilon:
        return rng.choice([DiceGameEnv.ROLL, DiceGameEnv.TAKE])

    t, x = state
    q_roll, q_take = Q[t, x, DiceGameEnv.ROLL], Q[t, x, DiceGameEnv.TAKE]

    if q_take > q_roll:
        return DiceGameEnv.TAKE
    if q_roll > q_take:
        return DiceGameEnv.ROLL
    return rng.choice([DiceGameEnv.ROLL, DiceGameEnv.TAKE])  # tie-break randomly
