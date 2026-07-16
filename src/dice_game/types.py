"""Core type definitions for the dice game."""

from dataclasses import dataclass
from enum import Enum, auto


class Action(Enum):
    """The two possible actions a player can take on each turn."""

    ROLL = auto()  # Discard current_value, roll a new one.
    TAKE = auto()  # Bank current_value into score (value stays on the die).


@dataclass(frozen=True)
class GameConfig:
    """Configuration for a game instance.

    Attributes:
        num_turns: Total number of decision turns in the game.
        die_faces: Number of faces on the die (values are 1..die_faces).
    """

    num_turns: int = 100
    die_faces: int = 20


@dataclass(frozen=True)
class GameState:
    """Immutable snapshot of the game at a decision point.

    Attributes:
        turns_remaining: How many turns are left (including the current one).
        current_value: The current die value (always 1..die_faces, never None).
        total_score: Points banked so far.
    """

    turns_remaining: int
    current_value: int
    total_score: int


@dataclass(frozen=True)
class TurnResult:
    """Record of a single turn — what happened and the resulting state.

    Attributes:
        action: The action the player chose.
        old_value: The die value *before* the action was applied.
        new_value: The die value *after* the action (same as old_value if TAKE).
        points_earned: Points added to score this turn (old_value if TAKE, else 0).
        state_after: The GameState immediately after this turn.
    """

    action: Action
    old_value: int
    new_value: int
    points_earned: int
    state_after: GameState


@dataclass(frozen=True)
class GameResult:
    """The complete result of a single game.

    Attributes:
        final_score: Total points banked across all turns.
        turns_used: Total turns consumed (should equal config.num_turns).
        history: Ordered list of every turn's result.
    """

    final_score: int
    turns_used: int
    history: list[TurnResult]
