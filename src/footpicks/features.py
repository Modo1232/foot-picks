"""Pre-match features built ONLY from matches played before the match date.

Anti-leakage rule: every rolling statistic is computed on the team's history shifted by one
match AND restricted to strictly earlier dates. `tests/test_no_leakage.py` changes future
results and checks that past features do not move.

Features (home minus away unless stated):
- elo_diff            : pre-match Elo difference (from elo.py)
- gf5, ga5, gf10, ga10: goals for / against, mean of last 5 and 10 matches
- sot5_for, sot5_ag   : shots on target for / against, last 5 (NaN if the source lacks shots)
- ewm_gf, ewm_ga      : exponentially weighted goals (half-life 5 matches), recency-weighted form
- rest                : days since previous match, capped at 14 (both teams kept separately)
- n_hist_home/away    : matches in history (used for the confidence level, not by the model)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, match), sorted by date."""
    home = pd.DataFrame({"match_id": matches["match_id"], "date": matches["date"],
                         "team": matches["home"], "gf": matches["hg"], "ga": matches["ag"],
                         "sf": matches["hst"], "sa": matches["ast"], "is_home": 1})
    away = pd.DataFrame({"match_id": matches["match_id"], "date": matches["date"],
                         "team": matches["away"], "gf": matches["ag"], "ga": matches["hg"],
                         "sf": matches["ast"], "sa": matches["hst"], "is_home": 0})
    return pd.concat([home, away]).sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def team_form(matches: pd.DataFrame) -> pd.DataFrame:
    """Rolling pre-match form per (team, match)."""
    long = _team_long(matches)
    out = []
    for team, g in long.groupby("team", sort=False):
        g = g.copy()
        played = g["gf"].notna()
        hist = g[played]
        # For each row, use only played matches with a STRICTLY earlier date.
        feats = []
        for _, row in g.iterrows():
            past = hist[hist["date"] < row["date"]]
            last5, last10 = past.tail(5), past.tail(10)
            wts = 0.5 ** (np.arange(len(past))[::-1] / 5.0)
            feats.append({
                "match_id": row["match_id"], "team": team,
                "gf5": last5["gf"].mean(), "ga5": last5["ga"].mean(),
                "gf10": last10["gf"].mean(), "ga10": last10["ga"].mean(),
                "sot5_for": last5["sf"].mean(), "sot5_ag": last5["sa"].mean(),
                "ewm_gf": np.average(past["gf"], weights=wts) if len(past) else np.nan,
                "ewm_ga": np.average(past["ga"], weights=wts) if len(past) else np.nan,
                "rest": min((row["date"] - past["date"].iloc[-1]).days, 14) if len(past) else 14,
                "n_hist": len(past),
            })
        out.append(pd.DataFrame(feats))
    return pd.concat(out, ignore_index=True)


FEATURES = ["elo_diff", "gf5_diff", "ga5_diff", "gf10_diff", "ga10_diff", "sot5_for_diff",
            "sot5_ag_diff", "ewm_gf_diff", "ewm_ga_diff", "rest_home", "rest_away"]


def build_features(matches: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    """Match-level feature table indexed by match_id."""
    form = team_form(matches)
    h = form.rename(columns=lambda c: f"{c}_h" if c not in ("match_id", "team") else c)
    a = form.rename(columns=lambda c: f"{c}_a" if c not in ("match_id", "team") else c)
    f = matches[["match_id", "home", "away"]].copy()
    f = f.merge(h, left_on=["match_id", "home"], right_on=["match_id", "team"]).drop(columns="team")
    f = f.merge(a, left_on=["match_id", "away"], right_on=["match_id", "team"]).drop(columns="team")
    f["elo_diff"] = (elo["elo_home"] - elo["elo_away"]).to_numpy()[
        matches.reset_index(drop=True).set_index("match_id").index.get_indexer(f["match_id"])]
    for c in ("gf5", "ga5", "gf10", "ga10", "sot5_for", "sot5_ag", "ewm_gf", "ewm_ga"):
        f[f"{c}_diff"] = f[f"{c}_h"] - f[f"{c}_a"]
    f["rest_home"], f["rest_away"] = f["rest_h"], f["rest_a"]
    f["n_hist_home"], f["n_hist_away"] = f["n_hist_h"], f["n_hist_a"]
    return f.set_index("match_id")
