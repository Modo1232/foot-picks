"""Tests des modèles (données synthétiques)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from footpicks.models.blend import BlendModel
from footpicks.models.common import assert_no_holdout, devig, filter_dev, market_probs, outcome_targets
from footpicks.models.dixon_coles import DixonColes, probs_from_rates, walk_forward_dc
from footpicks.models.gbm import GBMConfig, GBMModel, walk_forward_gbm
from footpicks.models.pipeline import build_dataset, predict_walk_forward
from tests.models_synthetic import make_features, make_matches

PARAMS = {
    "dc": {"refit_every_days": 7, "xi": 0.002, "w_xg": 0.0, "l2": 1.0, "new_team_offset": 0.0, "max_history_days": 1100, "min_train_matches": 100},
    "gbm": {"per_league": False, "first_season": "1617", "feature_groups": "all", "config": {"max_rounds": 200, "seed": 0, "num_threads": 2}},
    "blend": {"per_league": False, "C": 1.0, "sources": ["dc_", "gbm_", "pin_"]},
}
SEASONS = ("1516", "1617", "1718", "1819")


@pytest.fixture(scope="module")
def synth() -> pd.DataFrame:
    m, _ = make_matches(leagues=("EPL", "L1"), seasons=SEASONS, n_teams=12, seed=1)
    return m


def test_dc_recovers_known_parameters() -> None:
    seasons = tuple(f"{a:02d}{a + 1:02d}" for a in range(5, 15))
    m, truth = make_matches(leagues=("EPL",), seasons=seasons, n_teams=16, seed=3, home=0.3, rho=-0.1)
    dc = DixonColes(xi=0.0, l2=0.01).fit(m)
    f = dc.fit_
    assert f is not None and f.success
    tr = truth["EPL"]
    idx = [f.teams.index(t) for t in tr["teams"]]
    att = f.attack[idx] - f.attack.mean()
    de = f.defense[idx] - f.defense.mean()
    assert np.corrcoef(att, tr["attack"])[0, 1] > 0.95
    assert np.corrcoef(de, tr["defense"])[0, 1] > 0.95
    assert np.max(np.abs(att - tr["attack"])) < 0.15
    assert abs(f.home - 0.3) < 0.05
    assert abs(f.rho - (-0.1)) < 0.1  # erreur type ~0.03 sur 2400 matchs


def test_dc_fit_is_fast() -> None:
    m, _ = make_matches(leagues=("EPL",), seasons=("1516", "1617", "1718"), n_teams=20, seed=2)
    t = time.perf_counter()
    DixonColes(xi=0.002, w_xg=0.5).fit(m)
    assert time.perf_counter() - t < 2.0


def test_probabilities_sum_to_one(synth: pd.DataFrame) -> None:
    p = probs_from_rates(np.array([0.5, 1.4, 3.0]), np.array([2.5, 1.1, 0.3]), -0.1)
    np.testing.assert_allclose(p[["p_h", "p_d", "p_a"]].sum(axis=1), 1, atol=1e-9)
    np.testing.assert_allclose(p[["p_o25", "p_u25"]].sum(axis=1), 1, atol=1e-9)
    np.testing.assert_allclose(p[["p_btts_y", "p_btts_n"]].sum(axis=1), 1, atol=1e-9)
    wf = walk_forward_dc(synth, min_train_matches=100)
    np.testing.assert_allclose(wf[["dc_p_h", "dc_p_d", "dc_p_a"]].sum(axis=1), 1, atol=1e-9)
    data = build_dataset(synth, PARAMS, make_features(synth), dc=wf)
    tr = data[data["season"].isin(["1617", "1718"])]
    te = data[data["season"] == "1819"]
    b = BlendModel(("dc_", "pin_")).fit(tr).predict_proba(te)
    np.testing.assert_allclose(b[["p_h", "p_d", "p_a"]].sum(axis=1), 1, atol=1e-9)
    np.testing.assert_allclose(b[["p_o25", "p_u25"]].sum(axis=1), 1, atol=1e-9)


def test_devig_and_targets() -> None:
    p = devig(np.array([[2.0, 3.5, 4.0]]))
    assert abs(p.sum() - 1) < 1e-12 and p[0, 0] > p[0, 2]
    df = pd.DataFrame({"fthg": [2, 1, 0], "ftag": [1, 1, 3]})
    t = outcome_targets(df)
    assert t["y_1x2"].tolist() == [0, 1, 2]
    assert t["y_o25"].tolist() == [1, 0, 1]
    assert t["y_btts"].tolist() == [1, 1, 0]


def _perturb_future(m: pd.DataFrame, d0: str, seed: int = 9) -> pd.DataFrame:
    """Modifie scores/xG/cotes de clôture de tous les matchs de date >= d0."""
    rng = np.random.default_rng(seed)
    m2 = m.copy()
    fut = pd.to_datetime(m2["date"]) >= pd.Timestamp(d0)
    n = int(fut.sum())
    m2.loc[fut, "fthg"] = rng.integers(0, 7, n)
    m2.loc[fut, "ftag"] = rng.integers(0, 7, n)
    m2.loc[fut, "home_xg"] = rng.uniform(0, 4, n)
    m2.loc[fut, "psc_h"] = 1.01
    return m2


def test_dc_walk_forward_does_not_use_future(synth: pd.DataFrame) -> None:
    dates = sorted(synth.loc[synth["season"] == "1718", "date"].unique())
    d0 = dates[len(dates) // 2]
    a = walk_forward_dc(synth, xi=0.003, w_xg=0.5, min_train_matches=100)
    b = walk_forward_dc(_perturb_future(synth, d0), xi=0.003, w_xg=0.5, min_train_matches=100)
    ids = synth.loc[synth["date"] == d0, "match_id"]
    assert len(ids) > 0
    pd.testing.assert_frame_equal(a.loc[ids], b.loc[ids])
    # les matchs postérieurs, eux, changent (le test est donc sensible)
    later = synth.loc[synth["date"] > dates[len(dates) // 2 + 3], "match_id"]
    assert not np.allclose(a.loc[later, "dc_p_h"], b.loc[later, "dc_p_h"])


def test_dc_independent_of_future_seasons_and_row_order(synth: pd.DataFrame) -> None:
    """Objection 22 (audit phase 3) : tri stable (date, match_id) -> les probas d'une saison sont
    identiques BIT À BIT, que les saisons futures soient chargées ou non et quel que soit l'ordre des lignes."""
    kw = {"xi": 0.003, "min_train_matches": 100}
    a = walk_forward_dc(synth[synth["season"] <= "1718"], **kw)
    b = walk_forward_dc(synth.sample(frac=1.0, random_state=7), **kw)  # toutes les saisons, lignes mélangées
    ids = [i for i in synth.loc[synth["season"] == "1718", "match_id"] if i in a.index]
    assert len(ids) > 100
    assert float((a.loc[ids] - b.loc[ids]).abs().max().max()) == 0.0


def test_full_pipeline_does_not_use_future(synth: pd.DataFrame) -> None:
    dates = sorted(synth.loc[synth["season"] == "1819", "date"].unique())
    d0 = dates[len(dates) // 2]
    kw = {"build_features": make_features, "feature_groups": None}
    a = predict_walk_forward(synth, ["1819"], PARAMS, **kw)
    b = predict_walk_forward(_perturb_future(synth, d0), ["1819"], PARAMS, **kw)
    ids = synth.loc[synth["date"] == d0, "match_id"]
    pd.testing.assert_frame_equal(a.loc[ids], b.loc[ids])
    assert a.notna().all().all()
    for p in ("dc_", "gbm_", "blend_"):
        np.testing.assert_allclose(a[[p + "p_h", p + "p_d", p + "p_a"]].sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(a[[p + "p_btts_y", p + "p_btts_n"]].sum(axis=1), 1, atol=1e-6)


def test_calibrator_never_fit_on_predicted_data(synth: pd.DataFrame) -> None:
    data = build_dataset(synth, PARAMS, make_features(synth))
    cols = ["noise_a", "noise_b", "mkt_logit", "dc_p_h", "dc_p_a"]
    out, infos = walk_forward_gbm(data, cols, ["1718", "1819"], GBMConfig(max_rounds=100))
    assert infos
    for inf in infos:
        assert inf.train_max_date < inf.calib_min_date <= inf.calib_max_date < inf.pred_min_date
        assert inf.calib_season not in inf.train_seasons and inf.season != inf.calib_season
    # le modèle refuse de prédire les matchs ayant servi à la calibration
    tr = data[data["season"] == "1516"]
    cal = data[data["season"] == "1617"]
    gm = GBMModel(cols, GBMConfig(max_rounds=50)).fit(tr, cal)
    assert gm.calibrators
    with pytest.raises(AssertionError):
        gm.predict_proba(cal)
    with pytest.raises(AssertionError):
        GBMModel(cols, GBMConfig(max_rounds=50)).fit(tr, tr)


def test_holdout_filter() -> None:
    df = pd.DataFrame({"season": ["2425", "2526", "2627"], "x": [1, 2, 3]})
    out = filter_dev(df)
    assert out["season"].tolist() == ["2425"]
    with pytest.raises(AssertionError):
        assert_no_holdout(df)


def test_market_probs_without_margin(synth: pd.DataFrame) -> None:
    p = market_probs(synth.set_index("match_id"))
    np.testing.assert_allclose(p[["p_h", "p_d", "p_a"]].sum(axis=1), 1, atol=1e-9)


def test_market_fallback_to_average_when_pinnacle_missing(synth: pd.DataFrame) -> None:
    """Pinnacle absent (cas 2526 après mi-janvier) : repli sur la moyenne sans marge, 1X2 et O/U."""
    m = synth.copy()
    for k in ("h", "d", "a"):
        m[f"avg_{k}"] = m[f"ps_{k}"] * 0.97
    m["avg_o25"], m["avg_u25"] = 1.9, 1.95
    m["p_o25"], m["p_u25"] = np.nan, np.nan
    late = pd.to_datetime(m["date"]) >= pd.Timestamp(sorted(m.loc[m["season"] == "1819", "date"])[100])
    m.loc[late, ["ps_h", "ps_d", "ps_a"]] = np.nan
    p = market_probs(m.set_index("match_id"), fallback_avg=True)
    assert p[["p_h", "p_o25"]].notna().all().all()
    assert p["src_avg_1x2"].sum() == late.sum() and p["src_avg_ou"].eq(1).all()
    np.testing.assert_allclose(p[["p_h", "p_d", "p_a"]].sum(axis=1), 1, atol=1e-9)
    assert market_probs(m.set_index("match_id"))["p_h"].isna().sum() == late.sum()  # évaluation : pas de repli
    out = predict_walk_forward(m, ["1819"], PARAMS, build_features=make_features, feature_groups=None)
    assert out["blend_p_h"].notna().all() and out["blend_p_o25"].notna().all()


def test_market_fallback_flag_only_for_missing_rows() -> None:
    """Repli 1X2 sur la moyenne (objection 2) : ligne par ligne, Pinnacle prioritaire quand il existe."""
    df = pd.DataFrame({"ps_h": [2.0, np.nan], "ps_d": [3.4, np.nan], "ps_a": [4.0, np.nan],
                       "avg_h": [1.9, 2.5], "avg_d": [3.2, 3.1], "avg_a": [3.8, 2.9],
                       "p_o25": [1.9, np.nan], "p_u25": [1.95, np.nan], "avg_o25": [1.8, 2.1], "avg_u25": [1.9, 1.7]})
    p = market_probs(df, fallback_avg=True)
    np.testing.assert_allclose(p.loc[0, ["p_h", "p_d", "p_a"]].to_numpy(float), devig(df.loc[[0], ["ps_h", "ps_d", "ps_a"]].to_numpy())[0])
    np.testing.assert_allclose(p.loc[1, ["p_h", "p_d", "p_a"]].to_numpy(float), devig(df.loc[[1], ["avg_h", "avg_d", "avg_a"]].to_numpy())[0])
    assert p["src_avg_1x2"].tolist() == [0.0, 1.0] and p["src_avg_ou"].tolist() == [0.0, 1.0]


def test_lightgbm_is_deterministic(synth: pd.DataFrame) -> None:
    """Objection 14 : seed, deterministic, force_col_wise, num_threads (params.yaml) -> bit à bit."""
    from footpicks.models.pipeline import load_params
    from tests.models_synthetic import assert_frames_identical

    cfg = GBMConfig(**{**PARAMS["gbm"]["config"]})
    lp = cfg.lgb_params("multiclass", 3)
    assert lp["deterministic"] and lp["force_col_wise"] and lp["seed"] == 0 and lp["num_threads"] == 2
    prod = load_params()["gbm"]["config"]
    assert isinstance(prod.get("num_threads"), int) and "seed" in prod
    data = build_dataset(synth, PARAMS, make_features(synth))
    cols = ["noise_a", "noise_b", "mkt_logit", "dc_p_h", "dc_p_a"]
    a, _ = walk_forward_gbm(data, cols, ["1819"], cfg)
    b, _ = walk_forward_gbm(data, cols, ["1819"], cfg)
    assert_frames_identical(a, b, "deux entraînements LightGBM identiques")


def test_trials_journal(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from footpicks.models import trials

    path = tmp_path / "essais.jsonl"
    monkeypatch.setenv(trials.ENV_PATH, str(path))
    trials.log_trial("dc_grille", {"xi": 0.002}, {"evaluation": ["1617"]}, {"ll": np.float64(0.98)}, version="v1", reconstitue=True)
    trials.log_trial("variante", {"v": "a"}, {"evaluation": ["2223"]}, {"ll": 0.96})
    trials.log_trial("rapport", {"v": "a"}, {"evaluation": ["2324"]}, {"ll": 0.96})
    assert trials.count_trials() == 3
    assert trials.count_trials(["dc_grille", "variante"]) == 2
    assert trials.count_trials(include_reconstitue=False) == 2 and trials.count_trials(version="v1") == 1
    rows = trials.load_trials()
    assert rows[0]["reconstitue"] and {"horodatage", "etape", "parametres", "saisons", "metriques"} <= set(rows[0])
    with pytest.raises(ValueError):  # 2526 grillée : aucun réglage
        trials.log_trial("variante", {}, {"evaluation": ["2526"]}, {})
    assert trials.count_trials() == 3


def test_versioned_trials_journal_starts_with_v1() -> None:
    from footpicks.models import trials

    rows = trials.load_trials(trials.TRIALS_PATH)
    assert rows and rows[0]["version"] == "v1" and rows[0]["reconstitue"]
    v1 = [r for r in rows if r["version"] == "v1"]
    assert sum(r["etape"] == "dc_grille" for r in v1) == 36  # 16 réglages distincts (+ 20 w_xg sans effet)
    assert sum(r["etape"] == "variante" for r in v1) == 4 and sum(r["etape"] == "ablation" for r in v1) == 8
    first_new = next((i for i, r in enumerate(rows) if not r["reconstitue"]), len(rows))
    assert all(r["reconstitue"] for r in rows[:first_new])  # reconstitués en tête
