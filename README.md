# NBA home-team win prediction (CS 441 final project)

Predicts whether the NBA home team wins using only pre-game information.

## Reproduce
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python collect_players.py     # optional: re-download player box scores (nba_api) -> data/player_game_logs.csv
.venv/bin/python player_features.py     # pre-game availability features -> data/team_player_features.csv
.venv/bin/python nba_pipeline.py        # experiments -> results/*.csv (~15 s)
```

## Files
- `nba_team_game_logs_2018-19_to_2025-26.csv` raw team box scores (one row per team per game)
- `collect_players.py`, `player_features.py` player-level data collection and feature construction
- `nba_pipeline.py` Elo, features, models, window/feature ablations, bootstrap CIs, McNemar tests
- `results/` all tables, test-set predictions, timing

## Setup
Train 2018-19..2023-24, validate 2024-25, test 2025-26 (final models retrained on train+val).
Baselines: always-home, Elo. Models: LogReg, Random Forest, XGBoost, MLP.
