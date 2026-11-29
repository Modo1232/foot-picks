"""Vérifications de l'AUDITEUR (phase 1) sur la vraie base : fuites, données, alignement.

Rapides (< 60 s) sauf ceux marqués `slow`. Les objections ouvertes sont encodées en xfail(strict=True) :
le test passera (et xfail cassera) le jour où le défaut sera corrigé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footpicks.config import path_of

pytestmark = pytest.mark.skipif(not path_of("db").exists(), reason="data/footpicks.sqlite absente")

POST_MATCH = ["fthg", "ftag", "hthg", "htag", "hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar"]
CLOSING_PREFIX = ("psc_", "b365c_", "avgc_", "pc_")
OPENING_PREFIX = ("ps_", "b365_", "avg_", "max_", "p_o", "p_u")


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    from footpicks.data import load_matches

    m = load_matches()
    return m[m["season"].astype(str) <= "2425"].reset_index(drop=True)


def _scramble_from(m: pd.DataFrame, d: str, seed: int = 1) -> pd.DataFrame:
    """Résultats/stats/clôtures/xG aléatoires pour date >= d ; ouvertures aléatoires pour date > d."""
    rng = np.random.default_rng(seed)
    alt = m.copy()
    post, after = alt["date"] >= d, alt["date"] > d
    for c in POST_MATCH:
        alt.loc[post, c] = rng.integers(0, 6, int(post.sum()))
    alt.loc[post, "ftr"] = np.where(alt.loc[post, "fthg"] > alt.loc[post, "ftag"], "H",
                                    np.where(alt.loc[post, "fthg"] == alt.loc[post, "ftag"], "D", "A"))
    for c in [c for c in m.columns if c.startswith(CLOSING_PREFIX)]:
        alt.loc[post, c] = rng.uniform(1.2, 8, int(post.sum()))
    for c in [c for c in m.columns if c.startswith(OPENING_PREFIX)]:
        alt.loc[after, c] = rng.uniform(1.2, 8, int(after.sum()))
    alt.loc[post, ["home_xg", "away_xg"]] = rng.uniform(0, 3, (int(post.sum()), 2))
    return alt


def test_all_feature_groups_no_leak_real_db(matches: pd.DataFrame) -> None:
    """Tous les groupes par défaut (pas seulement mkt) : identiques avant D et le jour D."""
    from footpicks.features import build_features

    d = "2024-02-10"
    a, b = build_features(matches), build_features(_scramble_from(matches, d))
    ids = matches.loc[matches["date"] <= d, "match_id"]
    pd.testing.assert_frame_equal(a.loc[ids], b.loc[ids])
    assert "mktmove_d_h" not in a.columns  # clôture exclue par défaut


def test_pipeline_no_leak_real_db(matches: pd.DataFrame) -> None:
    """predict_walk_forward 2324 (vraies features, params.yaml) : identique avant D et le jour D."""
    from footpicks.models import predict_walk_forward

    m = matches[matches["league"].isin(["EPL", "SA"])]
    d = "2024-02-10"
    a = predict_walk_forward(m, ["2324"])
    b = predict_walk_forward(_scramble_from(m, d), ["2324"])
    ids = m.loc[(m["season"] == "2324") & (m["date"] <= d), "match_id"]
    pd.testing.assert_frame_equal(a.loc[ids], b.loc[ids])
    later = m.loc[(m["season"] == "2324") & (m["date"] > d), "match_id"]
    assert not np.allclose(a.loc[later, "dc_p_h"], b.loc[later, "dc_p_h"])  # test sensible


def test_opening_is_not_closing(matches: pd.DataFrame) -> None:
    """ps_* (ouverture) distinctes de psc_* (clôture) et moins informatives, saison par saison."""
    for s, g in matches.groupby("season"):
        g = g.dropna(subset=["ps_h", "psc_h"])
        same = ((g["ps_h"] == g["psc_h"]) & (g["ps_d"] == g["psc_d"]) & (g["ps_a"] == g["psc_a"])).mean()
        assert same < 0.01, s
        y = np.select([g["fthg"] > g["ftag"], g["fthg"] == g["ftag"]], [0, 1], 2)
        ll = {}
        for k, cols in {"o": ["ps_h", "ps_d", "ps_a"], "c": ["psc_h", "psc_d", "psc_a"]}.items():
            q = 1 / g[cols].to_numpy()
            q /= q.sum(axis=1, keepdims=True)
            ll[k] = -np.log(q[np.arange(len(y)), y]).mean()
        assert ll["c"] < ll["o"], s


def test_mkt_features_aligned_with_own_match(matches: pd.DataFrame) -> None:
    """mkt_p_h d'un match = devig de SES cotes Pinnacle d'ouverture (pas d'un autre match / de la clôture)."""
    from footpicks.features import build_features

    sub = matches[matches["season"] == "2324"]
    f = build_features(sub, groups=["mkt"])
    s = sub.dropna(subset=["ps_h"]).sample(20, random_state=0)
    for _, r in s.iterrows():
        q = np.array([1 / r.ps_h, 1 / r.ps_d, 1 / r.ps_a])
        np.testing.assert_allclose(f.loc[r.match_id, ["mkt_p_h", "mkt_p_d", "mkt_p_a"]], q / q.sum(), rtol=1e-12)


def test_tuning_never_loads_holdout() -> None:
    from footpicks.models.tuning import load_dev_matches

    m = load_dev_matches()
    assert not ({"2526", "2627"} & set(m["season"].astype(str)))
    assert m["date"].max() < "2025-07-01"


def test_data_integrity() -> None:
    from footpicks.data import load_matches

    m = load_matches()
    assert not m["match_id"].duplicated().any()
    side = pd.concat([m[["date", "home_team"]].set_axis(["d", "t"], axis=1), m[["date", "away_team"]].set_axis(["d", "t"], axis=1)])
    assert not side.duplicated().any()  # aucune équipe deux fois le même jour
    ftr = np.where(m["fthg"] > m["ftag"], "H", np.where(m["fthg"] == m["ftag"], "D", "A"))
    assert (m["ftr"] == ftr).all()
    # saisons : dates dans [juillet N, août N+1] (2627 jamais mélangée à 2526)
    y0 = 2000 + m["season"].str[:2].astype(int)
    d = pd.to_datetime(m["date"])
    assert ((d >= pd.to_datetime(y0.astype(str) + "-07-01")) & (d <= pd.to_datetime((y0 + 1).astype(str) + "-08-31"))).all()


@pytest.mark.xfail(strict=True, reason="OBJECTION : le mélange n'a pas de repli marché 1X2 quand Pinnacle manque (2526 dès mi-janv.)")
def test_blend_market_input_has_1x2_fallback(matches: pd.DataFrame) -> None:
    from footpicks.models.pipeline import build_dataset, load_params

    m = matches[(matches["league"] == "EPL") & (matches["season"] == "2425")].copy()
    m[["ps_h", "ps_d", "ps_a"]] = np.nan
    dc = pd.DataFrame(index=m["match_id"])
    data = build_dataset(m, load_params(), dc=dc)
    assert data["pin_p_h"].notna().all()
