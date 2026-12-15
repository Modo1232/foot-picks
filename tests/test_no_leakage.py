"""Anti-leakage tests: changing FUTURE results must never change PAST predictions."""
import numpy as np
import pandas as pd

from footpicks.config import load_config
from footpicks.data import make_demo_data
from footpicks.elo import compute_elo
from footpicks.features import build_features
from footpicks.pipeline import walk_forward


def _scramble_after(m: pd.DataFrame, cutoff: pd.Timestamp, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    m2 = m.copy()
    fut = m2["date"] >= cutoff
    for c in ("hg", "ag", "hs", "as_", "hst", "ast"):
        m2.loc[fut, c] = rng.integers(0, 9, fut.sum())
    return m2


def test_features_and_elo_ignore_future():
    m, _ = make_demo_data(seed=3, n_teams=10, seasons=2, hide_last_round=False)
    cutoff = m["date"].sort_values().unique()[30]
    m2 = _scramble_after(m, cutoff)
    past = m["date"] <= cutoff  # matches ON the cutoff date only use strictly earlier results
    e1, e2 = compute_elo(m), compute_elo(m2)
    pd.testing.assert_frame_equal(e1[past], e2[past])
    f1, f2 = build_features(m, e1), build_features(m2, e2)
    ids = m.loc[past, "match_id"]
    pd.testing.assert_frame_equal(f1.loc[ids], f2.loc[ids])


def test_walk_forward_predictions_ignore_future():
    cfg = load_config()
    cfg["model"]["min_train_matches"] = 60  # exercise the ML layer on a small league
    m, _ = make_demo_data(seed=5, n_teams=10, seasons=5, hide_last_round=False)
    cutoff = m["date"].sort_values().unique()[-10]
    p1, w1, _ = walk_forward(m, cfg)
    p2, w2, _ = walk_forward(_scramble_after(m, cutoff), cfg)
    early = set(m.loc[m["date"] < cutoff, "match_id"])
    a = p1[p1["match_id"].isin(early)].reset_index(drop=True)
    b = p2[p2["match_id"].isin(early)].reset_index(drop=True)
    assert len(a) > 0
    pd.testing.assert_frame_equal(a, b)
    # the ML layer (trained on past out-of-sample predictions) must be untouched as well
    cols = ["match_id", "dc_H", "elo_H", "ml_H", "ml_D", "ml_A"]
    wa = w1[w1["match_id"].isin(early)][cols].reset_index(drop=True)
    wb = w2[w2["match_id"].isin(early)][cols].reset_index(drop=True)
    assert wa["ml_H"].notna().sum() > 50
    pd.testing.assert_frame_equal(wa, wb)
