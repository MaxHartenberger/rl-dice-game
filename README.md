# Dice Game — Strategy Testing Framework

A Python framework for comparing different strategies in a turn-based optimal-stopping dice game.

## Game Rules

- You have **N turns** (default: 100) and a fair **d20** (values 1–20).
- The game starts with a free initial roll — you always have a current die value.
- Each turn you choose one of:
  - **ROLL** — discard the current value and roll a new one (costs 1 turn).
  - **TAKE** — bank the current value into your score (costs 1 turn). **The die keeps showing the same value**, so you can TAKE it again next turn.
- After N turns the game ends.
- **Goal**: maximize your total score.

## Project Structure

```
rl-dice-game/
├── pyproject.toml
├── src/dice_game/
│   ├── types.py            # Action, GameState, GameConfig, etc.
│   ├── game.py             # Game engine
│   ├── runner.py           # Bulk experiment runner
│   ├── stats.py            # Statistics helpers
│   ├── viz.py              # Matplotlib visualizations
│   └── strategies/
│       ├── base.py          # Strategy ABC + RandomStrategy baseline
│       ├── always_take.py   # AlwaysTakeStrategy (lower bound)
│       ├── my_strategy.py   # MyStrategy — heuristic formula
│       └── optimal.py       # OptimalStrategy — true DP solution
├── tests/
├── notebooks/
│   └── strategy_comparison.ipynb
└── config/
    └── default.toml
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Built-in Strategies

| Strategy | Description |
|---|---|
| `RandomStrategy` | Baseline — picks ROLL/TAKE at random |
| `AlwaysTakeStrategy` | Lower bound — banks every roll immediately |
| `MyStrategy` | Heuristic formula $x \ge 10.5 \cdot \frac{t-1}{t}$ — close approximation |
| `OptimalStrategy` | True optimal — solved via exact dynamic programming |

## Quick Start

```python
from dice_game import (
    Game, GameConfig, Runner,
    AlwaysTakeStrategy, MyStrategy, OptimalStrategy,
    RandomStrategy,
)
from dice_game.stats import compare_strategies
from dice_game.viz import plot_score_distributions

config = GameConfig(num_turns=100, die_faces=20)
runner = Runner()

# Compare all four built-in strategies
results = runner.run_many(
    strategies=[
        RandomStrategy(),
        AlwaysTakeStrategy(),
        MyStrategy(config),
        OptimalStrategy(config),
    ],
    games=10_000,
    config=config,
)

# Print comparison table
for row in compare_strategies(results):
    print(f"\n--- {row['strategy']} ---")
    for key, value in row.items():
        if key != "strategy":
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")

plot_score_distributions(results)
```

## Writing Your Own Strategy

Subclass `Strategy` and implement `decide()`:

```python
from dice_game import Strategy, Action, GameState

class ThresholdStrategy(Strategy):
    name = "Threshold(15)"

    def decide(self, state: GameState) -> Action:
        return Action.TAKE if state.current_value >= 15 else Action.ROLL
```
