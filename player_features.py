"""Turn player box scores into PRE-GAME team availability features.

For every team-game:
  * each player's pre-game "value" = shrunk average of (PTS + REB + AST) using only his EARLIER games
    this season, with his previous-season average as the prior (so early-season values are stable);
  * "playing tonight" = he appears in this game's box score (a proxy for the official injury report,
    which is public ~30 minutes before tip-off);
  * the team's normal rotation = players with >= 20 pre-game minutes/game who appeared in any of the
    team's last 10 games.

Features (one row per GAME_ID x TEAM_ID):
  top1_out / top3_out_n   : is the team's best player out / how many of its top 3 are out
  missing_value           : summed value of rotation players who are out tonight
  missing_value_share     : missing_value / value of the full rotation
  avail_top3 / avail_top8 : summed value of the best 3 / 8 players who ARE playing (captures trades too)
"""
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
PRIOR_K = 5          # games of weight given to last season's average
ROT_MIN = 20.0       # minutes/game to count as a rotation player
LOOKBACK = 10        # team games used to define the rotation


def build(path=ROOT / "data" / "player_game_logs.csv"):
    p = pd.read_csv(path, dtype={"GAME_ID": str})
    p["GAME_ID"] = p["GAME_ID"].str.zfill(10)
    p["GAME_DATE"] = pd.to_datetime(p["GAME_DATE"]).dt.normalize()
    p["MIN"] = pd.to_numeric(p["MIN"], errors="coerce").fillna(0)
    p["VAL"] = p[["PTS", "REB", "AST"]].fillna(0).sum(axis=1)
    p = p.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"])

    # Player stats are tracked per PLAYER (not per team), so a player's history follows him when he
    # changes teams in the off-season or is traded mid-season.
    season_tot = defaultdict(lambda: [0, 0.0, 0.0, 0.0])   # (player, season) -> [n, sum_val, sum_min, sum_pm]
    team_min = defaultdict(float)                          # (player, season, team) -> minutes for that team
    team_season_min = defaultdict(float)                   # (team, season) -> total player minutes
    last_team = {}                                         # player -> team he most recently played for
    seasons = sorted(p.SEASON_YEAR.unique())
    prev_of = {s: seasons[i - 1] for i, s in enumerate(seasons) if i}

    def value(pid, season):
        """Pre-game (value, minutes, plus-minus) per game, shrunk toward last season's averages."""
        n, sv, sm, spm = season_tot[(pid, season)]
        pv = season_tot.get((pid, prev_of.get(season)))
        has_prev = bool(pv and pv[0])
        pv_avg = [x / pv[0] for x in pv[1:]] if has_prev else [0.0, 0.0, 0.0]
        k = PRIOR_K  # no history (rookies) -> shrink toward 0 instead of trusting 1-2 games
        if n + k == 0:
            return 0.0, 0.0, 0.0
        return tuple((cur + k * prev) / (n + k) for cur, prev in zip((sv, sm, spm), pv_avg))

    def prev_pm(pid, season):
        pv = season_tot.get((pid, prev_of.get(season)))
        return pv[3] / pv[0] if pv and pv[0] else 0.0

    recent = defaultdict(lambda: deque(maxlen=LOOKBACK))   # (team, season) -> deque of player-id sets
    rows = []
    for (gid, tid), g in p.groupby(["GAME_ID", "TEAM_ID"], sort=False):
        season = g.SEASON_YEAR.iat[0]
        playing = set(g.PLAYER_ID)
        rotation = set().union(*recent[(tid, season)]) if recent[(tid, season)] else set()
        # a player who has since played for ANOTHER team was traded/released: he is gone, not injured
        rotation = {pid for pid in rotation if last_team.get(pid) == tid}
        vals = {pid: value(pid, season) for pid in playing | rotation}
        prev_season = prev_of.get(season)
        prev_total = team_season_min.get((tid, prev_season), 0.0)
        rot = {pid for pid in rotation if vals[pid][1] >= ROT_MIN}
        rot_sorted = sorted(rot, key=lambda x: -vals[x][0])
        top3 = rot_sorted[:3]
        missing = [pid for pid in rot if pid not in playing]
        play_vals = sorted((vals[pid][0] for pid in playing), reverse=True)
        full = sum(vals[pid][0] for pid in rot)
        rows.append(dict(
            GAME_ID=gid, TEAM_ID=tid,
            top1_out=int(bool(top3) and top3[0] not in playing),
            top3_out_n=sum(pid not in playing for pid in top3),
            missing_value=sum(vals[pid][0] for pid in missing),
            missing_value_share=(sum(vals[pid][0] for pid in missing) / full) if full else 0.0,
            avail_top3=sum(play_vals[:3]), avail_top8=sum(play_vals[:8]),
            # Roster-based strength: sum of tonight's players' per-game plus-minus / 5 (5 players on court).
            # Uses each player's OWN history wherever he played, so off-season moves are reflected
            # from opening night, unlike the team's last-season record.
            roster_prior_net=sum(prev_pm(pid, season) for pid in playing) / 5,
            roster_net=sum(vals[pid][2] for pid in playing) / 5,
            # Roster continuity: share of last season's minutes for THIS team that are on the floor tonight
            continuity=(sum(team_min.get((pid, prev_season, tid), 0.0) for pid in playing) / prev_total)
                       if prev_total else np.nan,
        ))
        # update state AFTER computing pre-game features
        recent[(tid, season)].append(playing)
        for r in g.itertuples():
            t = season_tot[(r.PLAYER_ID, season)]
            if r.MIN > 0:
                t[0] += 1; t[1] += r.VAL; t[2] += r.MIN; t[3] += r.PLUS_MINUS if pd.notna(r.PLUS_MINUS) else 0
                team_min[(r.PLAYER_ID, season, tid)] += r.MIN
                team_season_min[(tid, season)] += r.MIN
                last_team[r.PLAYER_ID] = tid
    return pd.DataFrame(rows)


if __name__ == "__main__":
    f = build()
    f.to_csv(ROOT / "data" / "team_player_features.csv", index=False)
    print(f.describe().round(3).to_string())
