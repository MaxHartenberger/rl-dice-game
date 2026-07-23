"""Monte Carlo (every-visit) trainer for the dice game.

Unlike Q-learning (which bootstraps from the current Q-table after every step),
Monte Carlo waits until the episode ends, then updates every state-action pair
using the *actual* total return that followed.

    Q(s,a) ← Q(s,a) + α · (G_t − Q(s,a))

where G_t = r_t + r_{t+1} + … + r_T  is the undiscounted sum of rewards from
step t to the end of the episode.

MC is **unbiased** (it uses real returns, not estimated future values) but
**high-variance** (one lucky/unlucky episode can swing updates substantially).
"""

from __future__ import annotations

import random as random_module
from collections.abc import Callable

import numpy as np

from dice_game.rl.env import DiceGameEnv


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_monte_carlo(
    env: DiceGameEnv,
    episodes: int = 100_000,
    alpha: float = 0.05,
    gamma: float = 1.0,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    eps_decay: float = 0.9999,
    optimistic_init: bool = True,
    seed: int | None = None,
    callback: Callable[[int, float, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Train a Q-table via every-visit Monte Carlo control.

    Parameters
    ----------
    env : DiceGameEnv
        The RL environment.
    episodes : int
        Number of complete games to train for.
    alpha : float
        Learning rate.  Lower than Q-learning (0.05 vs 0.1) because MC
        updates are higher-variance — a single lucky episode should not
        completely overwrite the current estimate.
    gamma : float
        Discount factor.  1.0 for undiscounted finite-horizon tasks.
    eps_start : float
        Initial ε for exploration.
    eps_end : float
        Minimum ε.
    eps_decay : float
        Multiplicative decay per episode.
    optimistic_init : bool
        If True, initialise Q[t][x][a] = die_faces × t (max possible score).
        Encourages exploration of ROLL early in training.
    seed : int, optional
        Seed for the action-selection RNG.
    callback : callable, optional
        ``callback(episode_number, episode_reward, Q_table)`` after each episode.

    Returns
    -------
    Q : np.ndarray
        Q-table of shape ``(T+1, D+1, 2)``.
    """
    T = env.num_turns
    D = env.die_faces

    Q = np.zeros((T + 1, D + 1, 2), dtype=np.float64)
    if optimistic_init:
        for t in range(1, T + 1):
            Q[t, :, :] = D * t

    rng = random_module.Random(seed)

    for ep in range(episodes):
        state = env.reset()
        epsilon = max(eps_end, eps_start * (eps_decay ** ep))

        # ---- Play one full episode ----
        trajectory: list[tuple[tuple[int, int], int, int]] = []
        # Each entry: (state, action, reward)

        episode_reward = 0.0
        for _ in range(T):
            action = _epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, done, _info = env.step(action)
            trajectory.append((state, action, reward))
            episode_reward += reward
            if done:
                break
            state = next_state

        # ---- Update Q using actual returns (work backwards) ----
        G = 0.0
        # Process in reverse so we accumulate the return correctly
        for state, action, reward in reversed(trajectory):
            G = reward + gamma * G
            t, x = state
            Q[t, x, action] += alpha * (G - Q[t, x, action])

        if callback is not None:
            callback(ep, episode_reward, Q)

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
    return rng.choice([DiceGameEnv.ROLL, DiceGameEnv.TAKE])
