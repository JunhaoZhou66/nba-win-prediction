"""CS 441 Final Project - NBA home-team win prediction.

Pipeline:
  1. Load raw team game logs (one row per team per game).
  2. Build PRE-GAME features only (all rolling stats are shifted so a game never sees its own result).
  3. Split by season: train 2018-19..2023-24, validate 2024-25, test 2025-26.
  4. Compare baselines (always-home, Elo) vs Logistic Regression, Random Forest, Gradient Boosting, MLP.
  5. Vary design decisions (rolling window size, feature groups) on the validation season.
  6. Final test: retrain on train+val, evaluate on 2025-26, with bootstrap CIs and McNemar tests.
"""
import time, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
SEED = 0
TIMES = {}

def timed(name):
    def deco(f):
        def wrap(*a, **k):
            t = time.perf_counter(); r = f(*a, **k); TIMES[name] = TIMES.get(name, 0) + time.perf_counter() - t; return r
        return wrap
    return deco

STATS = ["PTS", "PLUS_MINUS", "FG_PCT", "FG3_PCT", "FT_PCT", "REB", "OREB", "AST", "TOV", "STL", "BLK"]

# ---------------------------------------------------------------- data
@timed("load")
def load():
    d = pd.read_csv(ROOT / "nba_team_game_logs_2018-19_to_2025-26.csv", dtype={"GAME_ID": str})
    d["GAME_DATE"] = pd.to_datetime(d["GAME_DATE"])
    d["FT_PCT"] = d["FT_PCT"].fillna(0.0)
    d["WIN"] = (d["WL"] == "W").astype(int)
    d["HOME"] = d["MATCHUP"].str.contains("vs.").astype(int)
    # Neutral-site games (international games, NBA Cup semifinals in Las Vegas) list BOTH teams as away.
    # Keep them for team history, give a nominal home side (lower TEAM_ID), and flag them so they get no
    # home-court bonus and are excluded from the "does the home team win?" prediction set.
    d["NEUTRAL"] = (d.groupby("GAME_ID")["HOME"].transform("sum") != 1).astype(int)
    nominal = d.groupby("GAME_ID")["TEAM_ID"].transform("min")
    d.loc[d.NEUTRAL == 1, "HOME"] = (d.loc[d.NEUTRAL == 1, "TEAM_ID"] == nominal[d.NEUTRAL == 1]).astype(int)
    print(f"neutral-site games: {d.loc[d.NEUTRAL == 1, 'GAME_ID'].nunique()}")
    return d.sort_values(["GAME_DATE", "GAME_ID", "HOME"]).reset_index(drop=True)

def elo_ratings(d, k=20, home_adv=70, carry=0.75):
    """Pre-game Elo for every team-game row. Ratings regress toward 1500 between seasons."""
    h = d[d.HOME == 1][["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "WIN", "PLUS_MINUS", "NEUTRAL"]]
    a = d[d.HOME == 0][["GAME_ID", "TEAM_ID"]].rename(columns={"TEAM_ID": "AWAY_ID"})
    games = h.merge(a, on="GAME_ID").sort_values(["GAME_DATE", "GAME_ID"])
    rating, season, pre = {}, None, {}
    for gid, s, ht, at, hw, pm, neu in games[["GAME_ID", "SEASON", "TEAM_ID", "AWAY_ID", "WIN", "PLUS_MINUS", "NEUTRAL"]].itertuples(index=False):
        if s != season:
            season = s
            rating = {t: 1500 + carry * (r - 1500) for t, r in rating.items()}
        rh, ra = rating.get(ht, 1500), rating.get(at, 1500)
        pre[(gid, ht)] = rh; pre[(gid, at)] = ra
        exp_h = 1 / (1 + 10 ** (-(rh + (0 if neu else home_adv) - ra) / 400))
        winner_diff = (rh - ra) if hw else (ra - rh)
        mult = np.log(abs(pm) + 1) * 2.2 / (winner_diff * 0.001 + 2.2)   # 538-style margin-of-victory multiplier
        delta = k * mult * (hw - exp_h)
        rating[ht] = rh + delta; rating[at] = ra - delta
    return pd.Series([pre[(g, t)] for g, t in zip(d.GAME_ID, d.TEAM_ID)], index=d.index)

@timed("features")
def team_features(d, window):
    """Per team-game pre-game features (shifted -> no leakage)."""
    d = d.copy()
    grp = d.groupby(["SEASON", "TEAM_ID"], group_keys=False)
    feats = {}
    for s in STATS + ["WIN"]:
        feats[f"std_{s}"] = grp[s].apply(lambda x: x.shift().expanding().mean())          # season to date
        feats[f"last_{s}"] = grp[s].apply(lambda x: x.shift().rolling(window, min_periods=1).mean())  # recent form
    f = pd.DataFrame(feats, index=d.index)
    f["games_played"] = grp.cumcount()
    prev = grp["GAME_DATE"].shift()
    f["rest_days"] = (d["GAME_DATE"] - prev).dt.days.clip(upper=7).fillna(7)
    f["b2b"] = (f["rest_days"] == 1).astype(int)
    f["elo"] = d["ELO"]

    # --- Win-rate features done the "basketball" way: early-season records are noisy, so shrink the
    # season-to-date win% / net rating toward last season's final value (K pseudo-games of prior).
    K = 10
    seasons = sorted(d.SEASON.unique())
    final = d.groupby(["SEASON", "TEAM_ID"])[["WIN", "PLUS_MINUS"]].mean()
    prior = {(seasons[i + 1], t): final.loc[(s, t)].values for (s, t) in final.index
             for i in [seasons.index(s)] if i + 1 < len(seasons)}
    pri = np.array([prior.get((s, t), (0.5, 0.0)) for s, t in zip(d.SEASON, d.TEAM_ID)])
    pri[:, 1] *= 0.7                                             # net rating regresses toward 0 over summer
    if "roster_prior_net" in d:
        # Off-season moves: last season's TEAM record is only trustworthy if the roster is the same.
        # Blend it with a roster-based prior (tonight's players' own last-season plus-minus, wherever they
        # played), weighted by roster continuity. Rule of thumb: +1 net rating ~ +3% win probability.
        cont = d["continuity"].fillna(1.0).clip(0, 1).values
        roster_net = d["roster_prior_net"].fillna(0).values
        roster_win = np.clip(0.5 + 0.03 * roster_net, 0.1, 0.9)
        pri[:, 0] = cont * pri[:, 0] + (1 - cont) * roster_win
        pri[:, 1] = cont * pri[:, 1] + (1 - cont) * roster_net
    gp = f["games_played"].values
    wins_before = grp["WIN"].apply(lambda x: x.shift().fillna(0).cumsum()).values
    pm_before = grp["PLUS_MINUS"].apply(lambda x: x.shift().fillna(0).cumsum()).values
    f["prior_win_pct"] = pri[:, 0]
    f["win_pct_shrunk"] = (wins_before + K * pri[:, 0]) / (gp + K)
    f["net_rtg_shrunk"] = (pm_before + K * pri[:, 1]) / (gp + K)
    # home record at home / road record on the road (venue-specific form), shrunk toward overall win%
    venue = d.groupby(["SEASON", "TEAM_ID", "HOME"], group_keys=False)["WIN"]
    v_w = venue.apply(lambda x: x.shift().fillna(0).cumsum()).values
    v_n = d.groupby(["SEASON", "TEAM_ID", "HOME"]).cumcount().values
    f["venue_win_pct"] = (v_w + 5 * f["win_pct_shrunk"]) / (v_n + 5)
    for c in PLAYER_COLS:
        if c in d:
            f[c] = d[c]
    return pd.concat([d[["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "HOME", "NEUTRAL", "WIN"]], f], axis=1)

def game_table(tf):
    """One row per game: home features, away features and home-minus-away differences."""
    h = tf[tf.HOME == 1].set_index("GAME_ID"); a = tf[tf.HOME == 0].set_index("GAME_ID").loc[h.index]
    num = [c for c in tf.columns if c.startswith(("std_", "last_")) or c in ("games_played", "rest_days", "b2b", "elo")
           or c in WINRATE_COLS or c in PLAYER_COLS]
    g = pd.DataFrame({"SEASON": h.SEASON, "GAME_DATE": h.GAME_DATE, "HOME_TEAM": h.TEAM_ABBREVIATION,
                      "AWAY_TEAM": a.TEAM_ABBREVIATION, "y": h.WIN})
    for c in num:
        g[f"diff_{c}"] = h[c] - a[c]
    g["home_rest"] = h.rest_days; g["away_rest"] = a.rest_days; g["home_b2b"] = h.b2b; g["away_b2b"] = a.b2b
    g["min_games"] = np.minimum(h.games_played, a.games_played)
    for c in PLAYER_COLS:                       # raw home/away star-availability too, not only the difference
        if c in h:
            g[f"home_{c}"] = h[c]; g[f"away_{c}"] = a[c]
    return g[h.NEUTRAL.values == 0].reset_index()   # no true home team -> not a prediction target

WINRATE_COLS = ("prior_win_pct", "win_pct_shrunk", "net_rtg_shrunk", "venue_win_pct")
PLAYER_COLS = ("top1_out", "top3_out_n", "missing_value", "missing_value_share", "avail_top3", "avail_top8",
               "roster_prior_net", "roster_net", "continuity")
PLAYER_FILE = ROOT / "data" / "team_player_features.csv"

def add_player_features(d):
    """Merge pre-game star-availability features (built by player_features.py) if they exist."""
    if not PLAYER_FILE.exists():
        print(f"[!] {PLAYER_FILE} not found -> running WITHOUT player availability features "
              "(run collect_players.py then player_features.py)")
        return d, False
    pf = pd.read_csv(PLAYER_FILE, dtype={"GAME_ID": str})
    pf["GAME_ID"] = pf["GAME_ID"].str.zfill(10)
    d = d.merge(pf, on=["GAME_ID", "TEAM_ID"], how="left")
    print(f"player features matched for {d['top1_out'].notna().mean():.1%} of team-games")
    d["continuity"] = d["continuity"].fillna(1.0)       # unknown -> fall back to the team's own record
    d[list(PLAYER_COLS)] = d[list(PLAYER_COLS)].fillna(0)
    return d, True

FEATURE_GROUPS = {
    "win_rate": lambda c: c in tuple(f"diff_{x}" for x in WINRATE_COLS),
    "players": lambda c: any(c.endswith(x) for x in PLAYER_COLS),
    "season_to_date": lambda c: c.startswith("diff_std_"),
    "recent_form": lambda c: c.startswith("diff_last_"),
    "elo": lambda c: c == "diff_elo",
    "rest": lambda c: c in ("home_rest", "away_rest", "home_b2b", "away_b2b", "diff_rest_days", "diff_b2b"),
}
def cols_for(g, groups):
    return [c for c in g.columns if any(FEATURE_GROUPS[k](c) for k in groups)]

# ---------------------------------------------------------------- models
def models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                                 n_jobs=-1, random_state=SEED, eval_metric="logloss"),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                                                             max_iter=500, random_state=SEED)),
    }

def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yhat), f1=f1_score(y, yhat), auc=roc_auc_score(y, p),
                logloss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), brier=brier_score_loss(y, p))

def elo_prob(g, home_adv=70):
    return 1 / (1 + 10 ** (-(g["diff_elo"] + home_adv) / 400))

def fit_predict(name, m, Xtr, ytr, Xte):
    t = time.perf_counter()
    m.fit(Xtr.fillna(0), ytr); p = m.predict_proba(Xte.fillna(0))[:, 1]
    TIMES[f"train:{name}"] = TIMES.get(f"train:{name}", 0) + time.perf_counter() - t
    return p

def bootstrap_ci(y, yhat, n=2000, rng=np.random.default_rng(SEED)):
    idx = rng.integers(0, len(y), (n, len(y)))
    accs = (y[idx] == yhat[idx]).mean(1)
    return np.percentile(accs, [2.5, 97.5])

def mcnemar(y, a, b):
    """Exact McNemar test on correct/incorrect disagreements between two classifiers."""
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0

# ---------------------------------------------------------------- main
def main():
    t0 = time.perf_counter()
    d = load()
    t = time.perf_counter(); d["ELO"] = elo_ratings(d); TIMES["elo"] = time.perf_counter() - t
    d, has_players = add_player_features(d)

    TRAIN = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]; VAL = ["2024-25"]; TEST = ["2025-26"]
    ALL = ["season_to_date", "recent_form", "elo", "rest", "win_rate"] + (["players"] if has_players else [])

    # ---- Experiment 1: rolling window size (validation season, LogReg + XGBoost)
    tables, rows = {}, []
    for w in [3, 5, 10, 20]:
        g = game_table(team_features(d, w)); tables[w] = g
        tr, va = g[g.SEASON.isin(TRAIN)], g[g.SEASON.isin(VAL)]
        X = cols_for(g, ALL)
        for name in ["LogReg", "XGBoost"]:
            p = fit_predict(name, models()[name], tr[X], tr.y, va[X])
            rows.append(dict(exp="window", window=w, model=name, **metrics(va.y.values, p)))
    win_df = pd.DataFrame(rows); print("\n=== Window size (val 2024-25) ===\n", win_df.round(4).to_string(index=False))
    best_w = int(win_df.groupby("window").logloss.mean().idxmin()); print("best window:", best_w)
    g = tables[best_w]; g.to_csv(OUT / "game_features.csv", index=False)

    # ---- Experiment 2: feature-group ablation (validation season)
    tr, va = g[g.SEASON.isin(TRAIN)], g[g.SEASON.isin(VAL)]
    rows = []
    BASE = ["season_to_date", "recent_form", "elo", "rest"]          # the original "generic ML" feature set
    configs = [["elo"], ["win_rate"], ["season_to_date"], ["recent_form"], BASE, BASE + ["win_rate"]]
    if has_players:
        configs += [["players"], ["win_rate", "players"], ["elo", "win_rate", "players"], ALL]
    for groups in configs:
        X = cols_for(g, groups)
        for name in ["LogReg", "XGBoost"]:
            p = fit_predict(name, models()[name], tr[X], tr.y, va[X])
            rows.append(dict(exp="features", groups="+".join(groups), n_feats=len(X), model=name, **metrics(va.y.values, p)))
    abl_df = pd.DataFrame(rows); print("\n=== Feature ablation (val 2024-25) ===\n", abl_df.round(4).to_string(index=False))

    # ---- Experiment 3: all models on validation, then final test
    X = cols_for(g, ALL)
    res, preds = [], {}
    for split_name, fit_seasons, eval_seasons in [("val", TRAIN, VAL), ("test", TRAIN + VAL, TEST)]:
        fit, ev = g[g.SEASON.isin(fit_seasons)], g[g.SEASON.isin(eval_seasons)]
        y = ev.y.values
        P = {"AlwaysHome": np.full(len(ev), fit.y.mean()), "Elo": elo_prob(ev).values}
        Xb = cols_for(g, BASE)
        for name in ["LogReg", "XGBoost"]:                            # same model, generic features only
            P[f"{name}_base"] = fit_predict(name, models()[name], fit[Xb], fit.y, ev[Xb])
        for name, m in models().items():
            P[name] = fit_predict(name, m, fit[X], fit.y, ev[X])
        for name, p in P.items():
            r = dict(split=split_name, model=name, **metrics(y, p))
            if split_name == "test":
                lo, hi = bootstrap_ci(y, (p >= 0.5).astype(int)); r.update(acc_ci_lo=lo, acc_ci_hi=hi)
            res.append(r)
        if split_name == "test":
            preds = {k: (v >= 0.5).astype(int) for k, v in P.items()}; ytest = y
            out = ev[["GAME_ID", "GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "y"]].copy()
            for k, v in P.items(): out[f"p_{k}"] = v
            out.to_csv(OUT / "test_predictions_2025-26.csv", index=False)
    res_df = pd.DataFrame(res); print("\n=== Model comparison ===\n", res_df.round(4).to_string(index=False))

    sig = []
    for a in ["LogReg", "RandomForest", "XGBoost", "MLP"]:
        for b in ["AlwaysHome", "Elo", "LogReg"]:
            if a != b:
                n01, n10, pv = mcnemar(ytest, preds[a], preds[b]); sig.append(dict(model=a, vs=b, a_only_right=n01, b_only_right=n10, p_value=pv))
    for a in ["LogReg", "XGBoost"]:                                   # does domain knowledge help?
        n01, n10, pv = mcnemar(ytest, preds[a], preds[f"{a}_base"])
        sig.append(dict(model=a, vs=f"{a}_base", a_only_right=n01, b_only_right=n10, p_value=pv))
    sig_df = pd.DataFrame(sig); print("\n=== McNemar tests on 2025-26 test set ===\n", sig_df.round(4).to_string(index=False))

    for name, df in [("window", win_df), ("ablation", abl_df), ("models", res_df), ("significance", sig_df)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    TIMES["total"] = time.perf_counter() - t0
    print("\n=== Timing (seconds) ===")
    for k, v in TIMES.items(): print(f"  {k:22s} {v:7.2f}")
    json.dump(TIMES, open(OUT / "timing.json", "w"), indent=2)

if __name__ == "__main__":
    main()
