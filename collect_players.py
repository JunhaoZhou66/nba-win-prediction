"""Collect player-level regular-season box scores (one row per player per game) from stats.nba.com
via the nba_api package. This is raw box-score data, not an ML dataset; we derive availability
features from it ourselves.

    .venv/bin/pip install nba_api
    .venv/bin/python collect_players.py
"""
import time
from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import playergamelogs

SEASONS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
KEEP = ["SEASON_YEAR", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE",
        "MIN", "PTS", "REB", "AST", "PLUS_MINUS"]

frames = []
for s in SEASONS:  # 2017-18 is only used as a prior for early 2018-19 games
    for attempt in range(4):
        try:
            df = playergamelogs.PlayerGameLogs(season_nullable=s, season_type_nullable="Regular Season",
                                               timeout=60).get_data_frames()[0]
            break
        except Exception as e:
            print(f"{s}: retry {attempt + 1} ({e})"); time.sleep(5 * (attempt + 1))
    else:
        raise SystemExit(f"failed to download {s}")
    print(f"{s}: {len(df)} player-games")
    frames.append(df[KEEP]); time.sleep(2)

out = pd.concat(frames)
out["GAME_ID"] = out["GAME_ID"].astype(str).str.zfill(10)
out.to_csv(OUT / "player_game_logs.csv", index=False)
print("saved", len(out), "rows ->", OUT / "player_game_logs.csv")
