"""Walk-forward prediction: the only way predictions are ever produced, in backtest AND live.

Timeline for each calendar week W (Monday 00:00 = `ref_date`):
1. Dixon-Coles is refitted on matches played strictly before ref_date (per league).
2. The Elo-only and ML models are trained on OUT-OF-SAMPLE predictions of previous weeks only.
3. Every match of week W is predicted. Elo and form features use results strictly before the
   match DATE (bets are assumed to be placed on match day, which is realistic).
Using the same function for the backtest and for today's tickets guarantees that the backtest
measures exactly what the live tool does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dixon_coles import DixonColes
from .elo import compute_elo
from .features import build_features
from .markets import probs_from_1x2, probs_from_matrix
from .ml import Calibrated1X2, elo_baseline, outcome, stack_inputs


def walk_forward(matches: pd.DataFrame, cfg: dict, start_date: pd.Timestamp | None = None,
                 verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict every match from `start_date` on, week by week, without future information.

    Returns
    -------
    preds : long table match_id, market, selection, p   (final model, all markets)
    wide  : one row per predicted match: 1X2 probabilities of each model (dc_, elo_, ml_, final)
    feats : feature table (indexed by match_id) used for explanations
    """
    mcfg = cfg["model"]
    matches = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    elo = compute_elo(matches, k=mcfg["elo_k"], home_adv=mcfg["elo_home_adv"])
    feats = build_features(matches, elo)
    week = matches["date"].dt.to_period("W-SUN").dt.start_time
    if start_date is None:  # default: skip the first season (warm-up for ratings)
        start_date = matches["date"].min() + pd.Timedelta(days=330)
    rows_long, rows_wide = [], []
    for ref_date in sorted(week[matches["date"] >= start_date].unique()):
        targets = matches[week == ref_date]
        wide_block = _predict_week(matches, feats, targets, ref_date, rows_wide, mcfg)
        if wide_block is None:
            continue
        rows_wide.extend(wide_block)
        if verbose:
            print(f"  predicted week {ref_date:%Y-%m-%d}: {len(targets)} matches")
    wide = pd.DataFrame(rows_wide)
    for r in wide.itertuples():
        for (mk, sel), p in r.all_markets.items():
            rows_long.append((r.match_id, mk, sel, p))
    preds = pd.DataFrame(rows_long, columns=["match_id", "market", "selection", "p"])
    return preds, wide.drop(columns="all_markets"), feats


def _predict_week(matches, feats, targets, ref_date, past_rows, mcfg) -> list[dict] | None:
    out = []
    played_before = matches[(matches["date"] < ref_date) & matches["hg"].notna()]
    # --- 1. Dixon-Coles per league -------------------------------------------------------
    dc_models = {}
    for lg in targets["league"].unique():
        hist = played_before[played_before["league"] == lg]
        if len(hist) < 200:
            continue  # not enough history in this league yet
        dc_models[lg] = DixonColes(half_life_days=mcfg["dc_half_life_days"],
                                   max_goals=mcfg["dc_max_goals"]).fit(hist, ref_date)
    if not dc_models:
        return None
    # --- 2. models trained on previous OUT-OF-SAMPLE weeks --------------------------------
    past = pd.DataFrame(past_rows)
    if len(past):
        past = past[past["date"] < ref_date].dropna(subset=["hg"])
    elo_model = ml_model = None
    if len(past) >= 100:
        y = outcome(past["hg"], past["ag"])
        elo_model = elo_baseline(past["elo_diff"].to_numpy(), y)
        if mcfg.get("ml_enabled") and len(past) >= mcfg["min_train_matches"]:
            X = stack_inputs(feats.loc[past["match_id"]],
                             past.rename(columns={"dc_H": "pH", "dc_D": "pD", "dc_A": "pA"}).set_index("match_id"))
            ml_model = Calibrated1X2(method=mcfg["calibration"]).fit(X, y)
    # Model selection, also walk-forward: ML is used only if its PAST out-of-sample log loss
    # (last 300 matches where it was available) beats Dixon-Coles on the same matches.
    use_ml = False
    if ml_model is not None and "ml_H" in past:
        recent = past.dropna(subset=["ml_H"]).tail(300)
        if len(recent) >= 100:
            yr = outcome(recent["hg"], recent["ag"])
            ll = lambda c: -np.mean(np.log(recent[c].to_numpy()[np.arange(len(yr)), yr]))  # noqa: E731
            use_ml = ll(["ml_H", "ml_D", "ml_A"]) < ll(["dc_H", "dc_D", "dc_A"])
    # --- 3. predict the week -----------------------------------------------------------
    for r in targets.itertuples():
        dc = dc_models.get(r.league)
        if dc is None:
            continue
        mat = dc.score_matrix(r.home, r.away)
        allm = probs_from_matrix(mat)
        row = {"match_id": r.match_id, "date": r.date, "league": r.league, "home": r.home,
               "away": r.away, "hg": r.hg, "ag": r.ag,
               "elo_diff": feats.at[r.match_id, "elo_diff"],
               "dc_H": allm[("1X2", "H")], "dc_D": allm[("1X2", "D")], "dc_A": allm[("1X2", "A")]}
        if elo_model is not None:
            row["elo_H"], row["elo_D"], row["elo_A"] = elo_model.predict_proba([[row["elo_diff"]]])[0]
        final = (row["dc_H"], row["dc_D"], row["dc_A"])
        if ml_model is not None:
            x = stack_inputs(feats.loc[[r.match_id]],
                             pd.DataFrame({"pH": [row["dc_H"]], "pD": [row["dc_D"]], "pA": [row["dc_A"]]},
                                          index=[r.match_id]))
            ph, pd_, pa = ml_model.predict_proba(x)[0]
            row["ml_H"], row["ml_D"], row["ml_A"] = ph, pd_, pa
            if use_ml:
                final = (ph, pd_, pa)
                allm.update(probs_from_1x2(*final))  # keep 1X2-derived markets consistent with ML
        row["H"], row["D"], row["A"] = final
        row["final_source"] = "ml" if use_ml else "dixon-coles"
        row["calibrated"] = use_ml and mcfg["calibration"] != "none"
        row["all_markets"] = allm
        out.append(row)
    return out
