"""RL environment wrapper for the dice game.

Wraps the existing Game engine into a standard RL interface with:
- Integer-encoded state: (turns_remaining, current_value)
- Integer actions: 0 = ROLL, 1 = TAKE
- Reward = current_value on TAKE, 0 on ROLL
- Episodic: done=True when turns_remaining reaches 0.
"""

import random as random_module

from dice_game.types import Action, GameConfig, GameState


class DiceGameEnv:
    """Gym-like RL environment for the dice game.

    State space
    -----------
    A tuple ``(turns_remaining, current_value)`` where:
    - ``turns_remaining`` : int ∈ [0, N]  (0 = terminal)
    - ``current_value``   : int ∈ [1, D]

    ``total_score`` is omitted from the state because it is additive and
    does not affect optimal decision-making — the optimal action depends
    only on *turns left* and *what's on the die right now*.

    Action space
    ------------
    Discrete(2):
    - ``0`` → ROLL
    - ``1`` → TAKE

    Rewards
    -------
    - TAKE: ``+current_value`` (the value you bank)
    - ROLL: ``0``

    Episode termination
    -------------------
    ``done = True`` when ``turns_remaining == 0`` (after the last turn is
    processed).  The episode always lasts exactly ``num_turns`` steps.

    Parameters
    ----------
    config : GameConfig, optional
        Game configuration (default: 100 turns, d20).
    seed : int, optional
        Seed for reproducibility.

    Examples
    --------
    >>> env = DiceGameEnv()
    >>> state = env.reset()
    >>> state
    (100, 15)   # e.g. 100 turns left, showing a 15
    >>> next_state, reward, done, _ = env.step(1)  # TAKE
    >>> reward
    15
    >>> next_state
    (99, 15)    # 99 turns left, still showing 15
    >>> next_state, reward, done, _ = env.step(0)  # ROLL
    >>> reward
    0
    >>> next_state
    (98, 7)     # 98 turns left, new random value
    """

    # ------------------------------------------------------------------
    # Public constants
    # ------------------------------------------------------------------

    ROLL: int = 0
    TAKE: int = 1

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(
        self,
        config: GameConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.config = config or GameConfig()
        self._rng = random_module.Random(seed)

        # Derived constants
        self.num_turns: int = self.config.num_turns
        self.die_faces: int = self.config.die_faces

        # Internal state (set by reset())
        self._turns_remaining: int = 0
        self._current_value: int = 0
        self._total_score: int = 0  # tracked for info dict, not part of obs

    # ------------------------------------------------------------------
    # Core RL interface
    # ------------------------------------------------------------------

    def reset(self) -> tuple[int, int]:
        """Start a new episode.  Returns the initial state."""
        self._turns_remaining = self.num_turns
        self._current_value = self._rng.randint(1, self.die_faces)
        self._total_score = 0
        return (self._turns_remaining, self._current_value)

    def step(
        self, action: int
    ) -> tuple[tuple[int, int], int, bool, dict]:
        """Apply *action* and return (next_state, reward, done, info).

        Parameters
        ----------
        action : int
            ``0`` (ROLL) or ``1`` (TAKE).

        Returns
        -------
        next_state : tuple[int, int]
            ``(turns_remaining, current_value)`` after the action.
            If ``done``, ``turns_remaining`` will be 0.
        reward : int
            ``current_value`` for TAKE, ``0`` for ROLL.
        done : bool
            ``True`` when ``turns_remaining == 0``.
        info : dict
            Debug dictionary with keys ``total_score`` and ``action_taken``.
        """
        if action == self.TAKE:
            reward = self._current_value
            self._total_score += reward
            # TAKE keeps the same die face showing
            new_value = self._current_value
        else:  # ROLL
            reward = 0
            new_value = self._rng.randint(1, self.die_faces)

        self._turns_remaining -= 1
        self._current_value = new_value
        done = self._turns_remaining == 0

        next_state = (self._turns_remaining, self._current_value)
        info = {"total_score": self._total_score, "action_taken": action}
        return next_state, reward, done, info

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def state(self) -> tuple[int, int]:
        """The current state ``(turns_remaining, current_value)``."""
        return (self._turns_remaining, self._current_value)

    def seed(self, seed: int) -> None:
        """Re-seed the internal RNG."""
        self._rng = random_module.Random(seed)
