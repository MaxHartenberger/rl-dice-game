"""Reinforcement Learning module for the dice game.

Provides an RL-friendly environment wrapper plus implementations of
tabular Q-learning, Monte Carlo, and policy gradient (REINFORCE).
"""

from dice_game.rl.env import DiceGameEnv
from dice_game.rl.monte_carlo import train_monte_carlo
from dice_game.rl.q_learning import extract_thresholds, train_q_learning, train_q_learning_backward
from dice_game.rl.q_strategy import QLearningStrategy

__all__ = [
    "DiceGameEnv",
    "QLearningStrategy",
    "extract_thresholds",
    "train_monte_carlo",
    "train_q_learning",
    "train_q_learning_backward",
]
