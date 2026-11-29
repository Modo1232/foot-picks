"""Tests anti-fuite des features + tests unitaires par groupe (cas calculables à la main)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footpicks.features import FEATURE_GROUPS, LATE_FEATURE_GROUPS, build_features, feature_columns
from footpicks.features import _common, context, form, home_away, league, promoted, rest

from .synthetic import make_matches

RESULT_COLS = ["fthg", "ftag", "hthg", "htag", "hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar"]
CLOSE_COLS = ["psc_h", "psc_d", "psc_a", "b365c_h", "b365c_d", "b365c_a", "avgc_h", "avgc_d", "avgc_a",
              "max_h", "max_d", "max_a", "pc_o25", "pc_u25", "b365c_o25", "b365c_u25", "avgc_o25", "avgc_u25"]


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    return make_matches(seed=1)


@pytest.fixture(scope="module")
def full_features(matches: pd.DataFrame) -> pd.DataFrame:
    return build_features(matches)


def _cut_dates(m: pd.DataFrame) -> list[str]:
    """Dates de coupure : début, milieu et fin de saison, saisons différentes."""
    d = np.sort(m["date"].unique())
    return [d[int(len(d) * f)] for f in (0.05, 0.3, 0.52, 0.77, 0.97)]


def _assert_identical(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert list(a.columns) == list(b.columns)
    assert a.index.equals(b.index)
    x, y = a.to_numpy(), b.to_numpy()
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    if not same.all():
        bad = [a.columns[j] for j in np.where(~same.all(axis=0))[0]]
        raise AssertionError(f"features modifiées : {bad[:10]}")


def _perturb(m: pd.DataFrame, D: str, seed: int, to_nan: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = m.copy()
    fut = p["date"] >= D
    n = int(fut.sum())
    p[RESULT_COLS + ["home_xg", "away_xg"] + CLOSE_COLS] = p[RESULT_COLS + ["home_xg", "away_xg"] + CLOSE_COLS].astype(float)
    if to_nan:
        p.loc[fut, RESULT_COLS + ["home_xg", "away_xg"] + CLOSE_COLS] = np.nan
        p.loc[fut, "ftr"] = None
        return p
    for c in RESULT_COLS:
        p.loc[fut, c] = rng.poisson(3.0, n).astype(float)
    p.loc[fut, "ftr"] = np.where(p.loc[fut, "fthg"] > p.loc[fut, "ftag"], "H",
                                 np.where(p.loc[fut, "fthg"] == p.loc[fut, "ftag"], "D", "A"))
    p.loc[fut, ["home_xg", "away_xg"]] = rng.uniform(0, 5, (n, 2))
    p.loc[fut, CLOSE_COLS] = rng.uniform(1.01, 15, (n, len(CLOSE_COLS)))
    return p


# --------------------------------------------------------------------------- anti-fuite
@pytest.mark.parametrize("k", range(5))
def test_perturbation_from_date_D(matches: pd.DataFrame, full_features: pd.DataFrame, k: int) -> None:
    """Résultats / xG / tirs / cotes de clôture modifiés à partir de D -> features ≤ D inchangées."""
    D = _cut_dates(matches)[k]
    pert = build_features(_perturb(matches, D, seed=k))
    keep = matches.loc[matches["date"] <= D, "match_id"]
    assert (matches["date"] == D).any()
    _assert_identical(full_features.loc[keep], pert.loc[keep])
    # contrôle de sensibilité : la perturbation change bien les features des matchs postérieurs
    later = matches.loc[matches["date"] > D, "match_id"]
    if len(later) > 50:
        assert not np.allclose(full_features.loc[later].fillna(0), pert.loc[later].fillna(0))


@pytest.mark.parametrize("k", range(5))
def test_results_unknown_from_D(matches: pd.DataFrame, full_features: pd.DataFrame, k: int) -> None:
    """Matchs ≥ D « pas encore joués » (résultats NaN) -> features ≤ D inchangées (cas réel de prédiction)."""
    D = _cut_dates(matches)[k]
    pert = build_features(_perturb(matches, D, seed=k, to_nan=True))
    keep = matches.loc[matches["date"] <= D, "match_id"]
    _assert_identical(full_features.loc[keep], pert.loc[keep])


@pytest.mark.parametrize("k", range(5))
def test_opening_odds_of_other_matches_unused(matches: pd.DataFrame, full_features: pd.DataFrame, k: int) -> None:
    """Les cotes d'ouverture des matchs postérieurs à D ne servent pas aux matchs ≤ D."""
    D = _cut_dates(matches)[k]
    p = matches.copy()
    fut = p["date"] > D
    rng = np.random.default_rng(k)
    for c in ["ps_h", "ps_d", "ps_a", "p_o25", "p_u25", "avg_h", "avg_d", "avg_a", "avg_o25", "avg_u25"]:
        p.loc[fut, c] = rng.uniform(1.05, 12, int(fut.sum()))
    keep = matches.loc[~fut, "match_id"]
    _assert_identical(full_features.loc[keep], build_features(p).loc[keep])


@pytest.mark.parametrize("k", range(5))
def test_truncation(matches: pd.DataFrame, full_features: pd.DataFrame, k: int) -> None:
    """build_features(matches[date < D]) == build_features(matches) sur ces matchs."""
    D = _cut_dates(matches)[k]
    sub = matches[matches["date"] < D]
    _assert_identical(build_features(sub), full_features.loc[sub["match_id"]])


def test_same_day_isolation(matches: pd.DataFrame, full_features: pd.DataFrame) -> None:
    """Changer les résultats des AUTRES matchs du même jour ne change rien (fuite intra-journée)."""
    D = _cut_dates(matches)[2]
    day = matches.index[matches["date"] == D]
    assert len(day) >= 2
    p = matches.copy()
    p[["fthg", "ftag", "home_xg", "away_xg"]] = p[["fthg", "ftag", "home_xg", "away_xg"]].astype(float)
    p.loc[day[1:], ["fthg", "ftag"]] = 9.0
    p.loc[day[1:], ["home_xg", "away_xg"]] = 7.0
    ids = matches.loc[matches["date"] <= D, "match_id"]
    _assert_identical(full_features.loc[ids], build_features(p).loc[ids])


def test_groups_and_late_market(matches: pd.DataFrame, full_features: pd.DataFrame) -> None:
    assert list(full_features.columns) == feature_columns()
    for g, cols in {**FEATURE_GROUPS, **LATE_FEATURE_GROUPS}.items():
        assert all(c.startswith(g + "_") for c in cols), g
    assert not any(c.startswith("mktmove_") for c in full_features.columns)
    late = build_features(matches, include_late=True)
    assert set(LATE_FEATURE_GROUPS["mktmove"]) <= set(late.columns)
    assert full_features.index.name == "match_id" and full_features.index.is_unique
    assert all(pd.api.types.is_float_dtype(t) for t in full_features.dtypes)
    only = build_features(matches, groups=["rest", "lg"])
    _assert_identical(only, full_features[FEATURE_GROUPS["rest"] + FEATURE_GROUPS["lg"]])


# --------------------------------------------------------------------------- petits cas à la main
def _mini(rows: list[tuple[str, str, str, int | None, int | None]], league: str = "EPL", season: str = "1920",
          **extra: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "fthg", "ftag"])
    df["league"], df["season"] = league, season
    df["match_id"] = league + "_" + df["date"] + "_" + df["home_team"] + "_" + df["away_team"]
    for k, v in extra.items():
        df[k] = v
    return df


def test_rest_days_and_3in8() -> None:
    m = _mini([("2020-01-01", "A", "B", 1, 0), ("2020-01-04", "C", "A", 0, 0), ("2020-01-08", "A", "D", 2, 1),
               ("2020-01-12", "B", "A", 1, 1), ("2020-01-05", "B", "D", 0, 0)])
    f = build_features(m, groups=["rest"]).loc[m["match_id"]]
    # A : 01-01, 01-04, 01-08 (3e en 8 jours : 8 - 1 = 7), puis 01-12 (01-12 - 01-04 = 8 -> non)
    assert np.isnan(f.iloc[0]["rest_home_days"])
    assert f.iloc[1]["rest_away_days"] == 3
    assert f.iloc[2]["rest_home_days"] == 4 and f.iloc[2]["rest_home_3in8"] == 1
    assert f.iloc[3]["rest_away_days"] == 4 and f.iloc[3]["rest_away_3in8"] == 0
    assert f.iloc[3]["rest_home_days"] == 7  # B : 01-05 -> 01-12
    assert f.iloc[2]["rest_diff"] == 4 - 3  # D : 01-05 -> 01-08
    assert np.isnan(f.iloc[0]["rest_travel_km"])  # clubs inconnus


def test_travel_distance() -> None:
    km = rest.haversine_km(*rest.load_stadiums().loc["Arsenal", ["lat", "lon"]],
                           *rest.load_stadiums().loc["Man United", ["lat", "lon"]])
    assert 240 < km < 280
    m = _mini([("2020-01-01", "Inter", "Milan", 1, 0)], league="SA")
    assert build_features(m, groups=["rest"])["rest_travel_km"].iloc[0] == pytest.approx(0.0)


def test_standings() -> None:
    m = _mini([
        ("2020-01-01", "A", "B", 2, 0), ("2020-01-01", "C", "D", 1, 1),
        ("2020-01-08", "A", "C", 0, 1), ("2020-01-08", "B", "D", 3, 0),
        ("2020-01-15", "D", "A", 0, 0), ("2020-01-15", "B", "C", 1, 1),
    ])
    f = build_features(m, groups=["ctx"]).set_axis(m["match_id"]).loc[m["match_id"]]
    first = f.iloc[0]
    assert first["ctx_home_pts"] == 0 and first["ctx_home_rank"] == 1 and first["ctx_home_remaining"] == 38
    # avant le 01-08 : A 3 (+2), C 1, D 1, B 0 (-2) ; C et D à égalité (0, 1 but) -> rang min
    r = f.iloc[2]  # A - C
    assert r["ctx_home_pts"] == 3 and r["ctx_home_rank"] == 1
    assert r["ctx_away_pts"] == 1 and r["ctx_away_rank"] == 2
    assert r["ctx_away_gap_title"] == 2 and r["ctx_home_gap_title"] == 0
    assert r["ctx_rank_diff"] == -1 and r["ctx_pts_diff"] == 2
    assert np.isnan(r["ctx_home_gap_5"])  # seulement 4 clubs
    assert f.iloc[3]["ctx_home_rank"] == 4  # B dernier
    # avant le 01-15 : A 3 (+1, 2 buts), C 4 (+1), B 3 (+1, 3 buts), D 1 (-3)
    r = f.iloc[4]  # D - A
    assert r["ctx_home_pts"] == 1 and r["ctx_home_rank"] == 4
    assert r["ctx_away_pts"] == 3 and r["ctx_away_rank"] == 3  # B devant A (plus de buts marqués)
    assert f.iloc[5]["ctx_away_rank"] == 1 and f.iloc[5]["ctx_home_rank"] == 2
    assert r["ctx_home_ppg"] == pytest.approx(0.5) and r["ctx_away_remaining"] == 36


def test_race_flags_late_season() -> None:
    """Calcul direct sur un état de fin de saison : 20 clubs, 34 matchs joués (4 restants)."""
    teams = [f"T{i:02d}" for i in range(20)]
    pts = [80, 78, 70, 60, 58, 57, 50, 45, 45, 44, 43, 42, 41, 40, 39, 35, 33, 32, 31, 20]
    rows = []
    for i, t in enumerate(teams):  # ligne factice : 34 « victoires/nuls » encodés via un match fictif par équipe
        rows.append({"team": t, "dt": pd.Timestamp("2020-01-01"), "pts": pts[i], "gd": 0.0, "gf": 0.0, "played": 34.0})
    tm = pd.DataFrame(rows + [{"team": t, "dt": pd.Timestamp("2020-01-08"), "pts": 0, "gd": 0, "gf": 0, "played": 0}
                              for t in teams])
    s = context._standings_one(tm, 20).xs(pd.Timestamp("2020-01-08"), level="dt")
    assert s.loc["T00", "remaining"] == 4
    assert s.loc["T00", "race_title"] == 1 and s.loc["T01", "race_title"] == 1 and s.loc["T02", "race_title"] == 0
    assert s.loc["T05", "race_europe"] == 1 and s.loc["T06", "race_europe"] == 0
    assert s.loc["T16", "race_releg"] == 1 and s.loc["T19", "race_releg"] == 0
    assert s.loc["T08", "nothing"] == 1 and s.loc["T00", "nothing"] == 0
    assert s.loc["T05", "gap_releg"] == 57 - 32


def test_shrinkage_formula() -> None:
    out = _common.shrink(np.array([6.0, 0.0, 6.0]), np.array([3.0, 0.0, 3.0]), np.array([1.0, 1.5, np.nan]), k=3.0)
    np.testing.assert_allclose(out, [(6 + 3) / 6, 1.5, 2.0])


def test_home_away_shrinkage_by_hand() -> None:
    """Championnat de 30 matchs (moyenne connue) puis vérification de ha_home_att_g pour l'équipe H."""
    rows = []
    base = pd.Timestamp("2019-08-01")
    for i in range(30):  # matchs neutres X_i - Y_i : 1-1 -> moyennes championnat 1 / 1
        rows.append(((base + pd.Timedelta(days=i)).strftime("%Y-%m-%d"), f"X{i}", f"Y{i}", 1, 1))
    rows += [("2019-09-10", "H", "Z1", 3, 0), ("2019-09-17", "H", "Z2", 4, 1), ("2019-09-24", "H", "Z3", 0, 0)]
    m = _mini(rows)
    f = build_features(m, groups=["ha", "lg"])
    last = f.loc[m["match_id"].iloc[-1]]
    lg_n = 32  # 30 matchs neutres + 2 matchs de H avant le 09-24
    lg_hg = (30 + 3 + 4) / lg_n
    assert last["lg_goals_mean"] == pytest.approx(lg_hg + (30 + 0 + 1) / lg_n)
    assert last["ha_home_att_g"] == pytest.approx((3 + 4 + home_away.K_GOALS * lg_hg) / (2 + home_away.K_GOALS))
    assert last["ha_home_n"] == 2
    first_h = f.loc[m["match_id"].iloc[30]]
    assert first_h["ha_home_att_g"] == pytest.approx(1.0)  # n = 0 -> a priori du championnat


def test_form_windows_and_ewm() -> None:
    goals = [1, 2, 3, 4, 5, 6]
    rows = [((pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * i)).strftime("%Y-%m-%d"), "A", f"O{i}", g, 0)
            for i, g in enumerate(goals)]
    rows.append(("2020-03-01", "A", "Q", 0, 0))
    m = _mini(rows)
    f = build_features(m, groups=["form"]).loc[m["match_id"].iloc[-1]]
    assert f["form_home_gf_l5"] == pytest.approx(np.mean(goals[-5:]))
    assert f["form_home_gf_l10"] == pytest.approx(np.mean(goals))
    assert f["form_home_pts_l5"] == 3.0
    d = (pd.Timestamp("2020-03-01") - pd.to_datetime(m["date"].iloc[:-1])).dt.days.to_numpy()
    w = 0.5 ** (d / form.FORM_HALF_LIFE_DAYS)
    assert f["form_home_gf_ewm"] == pytest.approx(np.sum(w * goals) / np.sum(w))
    f2 = build_features(m, groups=["form"], form_half_life_days=1e6).loc[m["match_id"].iloc[-1]]
    assert f2["form_home_gf_ewm"] == pytest.approx(np.mean(goals), rel=1e-4)


def test_league_window() -> None:
    rows = [(f"2019-{1 + i // 28:02d}-{1 + i % 28:02d}", f"X{i}", f"Y{i}", i % 2, i % 2 * 0 + (1 if i % 3 == 0 else 0))
            for i in range(40)]
    m = _mini(rows)
    f = build_features(m, groups=["lg"])
    hg, ag = m["fthg"].to_numpy(), m["ftag"].to_numpy()
    i = 35
    np.testing.assert_allclose(f["lg_draw_rate"].iloc[i], np.mean(hg[:i] == ag[:i]))
    np.testing.assert_allclose(f["lg_home_adv"].iloc[i], np.mean(hg[:i] - ag[:i]))
    assert np.isnan(f["lg_goals_mean"].iloc[league.MIN_MATCHES - 1])


def test_promoted_flag_and_prior() -> None:
    m = make_matches(leagues=("EPL",), seasons=("1516", "1617", "1718"), seed=3)
    fl = promoted.promoted_flags(_common.prepare(m))
    s = fl[fl["season"] == "1617"]
    assert s["promoted"].sum() == 3
    assert fl.loc[fl["season"] == "1516", "promoted"].isna().all()
    f = build_features(m, groups=["promo", "lg"]).reset_index()
    f["season"], f["home"] = m["season"].to_numpy(), m["home_team"].to_numpy()
    # 1718 : prior = moyenne de buts marqués par match des promus de 1617 (toutes leurs rencontres)
    tm = _common.team_long(_common.prepare(m))
    prom16 = set(s.loc[s["promoted"] == 1, "team"])
    prior = tm[(tm["season"] == "1617") & tm["team"].isin(prom16)]["gf"].mean()
    first = f[(f["season"] == "1718")].iloc[0]
    promo_teams_18 = set(fl[(fl["season"] == "1718") & (fl["promoted"] == 1)]["team"])
    row = f[(f["season"] == "1718") & f["home"].isin(promo_teams_18)].iloc[0]
    assert row["promo_home_promoted"] == 1
    if row["promo_home_n"] == 0:
        assert row["promo_home_att_g"] == pytest.approx(prior)
    assert first["promo_prior_hist_n"] > 0


def test_market_features_by_hand() -> None:
    m = _mini([("2020-01-01", "A", "B", 1, 0)], ps_h=[2.0], ps_d=[3.5], ps_a=[4.0], p_o25=[1.9], p_u25=[1.95],
              psc_h=[1.8], psc_d=[3.6], psc_a=[4.6], pc_o25=[1.9], pc_u25=[1.95])
    f = build_features(m, groups=["mkt"], include_late=True).iloc[0]
    q = np.array([1 / 2.0, 1 / 3.5, 1 / 4.0])
    assert f["mkt_p_h"] == pytest.approx(q[0] / q.sum())
    assert f["mkt_margin_1x2"] == pytest.approx(q.sum() - 1)
    assert f["mkt_fallback_avg"] == 0
    qc = np.array([1 / 1.8, 1 / 3.6, 1 / 4.6])
    assert f["mktmove_d_h"] == pytest.approx(qc[0] / qc.sum() - q[0] / q.sum())


# --------------------------------------------------------------------------- vraie base (si présente)
def _real_matches() -> pd.DataFrame | None:
    from footpicks.config import path_of

    if not path_of("db").exists():
        return None
    from footpicks.data import load_matches

    m = load_matches()
    return m if len(m) > 1000 else None


@pytest.mark.skipif(_real_matches() is None, reason="data/footpicks.sqlite absente")
def test_real_db_perturbation_and_truncation() -> None:
    m = _real_matches()
    full = build_features(m)
    for D in ("2019-01-26", "2023-05-20"):
        keep = m.loc[m["date"] <= D, "match_id"]
        _assert_identical(full.loc[keep], build_features(_perturb(m, D, seed=7)).loc[keep])
        sub = m[m["date"] < D]
        _assert_identical(build_features(sub), full.loc[sub["match_id"]])
    epl17 = promoted.promoted_flags(_common.prepare(m))
    epl17 = epl17[(epl17["league"] == "EPL") & (epl17["season"] == "1617") & (epl17["promoted"] == 1)]
    assert set(epl17["team"]) == {"Burnley", "Middlesbrough", "Hull"}
