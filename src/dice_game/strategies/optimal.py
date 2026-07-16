"""True optimal strategy for the dice game — solved via dynamic programming."""

from dice_game.strategies.base import Strategy
from dice_game.types import Action, GameConfig, GameState


class OptimalStrategy(Strategy):
    """Optimal strategy computed by exact dynamic programming.

    The DP solves the Bellman equation:
        V(t, x) = max( x + V(t-1, x),  E(t-1) )
    where E(t) is the expected value with t turns left and a random roll.

    The optimal policy is a threshold: TAKE when value >= threshold[turns_left].
    Thresholds are precomputed once at initialization.
    """

    name = "Optimal (DP)"

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()
        self._thresholds = self._compute_thresholds()

    def _compute_thresholds(self) -> list[int]:
        """Precompute the optimal TAKE threshold for each turns-remaining count."""
        D = self.config.die_faces
        N = self.config.num_turns

        # V[t][x] = optimal expected additional score with t turns left, value x
        V = [[0.0] * (D + 1) for _ in range(N + 1)]
        E = [0.0] * (N + 1)  # E[t] = avg over random roll with t turns left
        thresholds = [0] * (N + 1)  # thresholds[t] = smallest x where TAKE wins

        for t in range(1, N + 1):
            E_prev = E[t - 1]  # value of ROLL (you get a new random value)

            for x in range(1, D + 1):
                take_val = x + V[t - 1][x]  # TAKE: bank x, still have x showing
                roll_val = E_prev
                V[t][x] = max(take_val, roll_val)

            E[t] = sum(V[t][x] for x in range(1, D + 1)) / D

            # Find the first x where TAKE >= ROLL
            for x in range(1, D + 1):
                if x + V[t - 1][x] >= E_prev:
                    thresholds[t] = x
                    break

        return thresholds

    def decide(self, state: GameState) -> Action:
        """TAKE if current_value meets or exceeds the precomputed threshold."""
        threshold = self._thresholds[state.turns_remaining]
        if state.current_value >= threshold:
            return Action.TAKE
        else:
            return Action.ROLL