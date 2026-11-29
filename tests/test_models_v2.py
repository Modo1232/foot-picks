"""v2 : modèle « sans marché » (aucune cote en entrée), versions de params.yaml, anti-fuite."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footpicks.models.pipeline import load_params, predict_walk_forward
from tests.models_synthetic import FEATURE_GROUPS_SYNTH, assert_frames_identical, make_features, make_matches
from tests.test_models import PARAMS, SEASONS, _perturb_future

PARAMS_V2 = {
    **PARAMS,
    "gbm": {**PARAMS["gbm"], "feature_groups": ["bruit"]},  # pas de feature de marché
    "nomkt": {"per_league": False, "C": 1.0, "sources": ["dc_", "gbm_"]},
}
KW = {"build_features": make_features, "feature_groups": FEATURE_GROUPS_SYNTH}


@pytest.fixture(scope="module")
def synth() -> pd.DataFrame:
    m, _ = make_matches(leagues=("EPL", "L1"), seasons=SEASONS, n_teams=12, seed=1)
    return m


def test_params_versions_v1_intact() -> None:
    v1, v2 = load_params(), load_params(version="v2")
    assert "v2" not in v1 and v1["gbm"]["feature_groups"] == ["mkt"] and v1["blend"]["sources"] == ["dc_", "gbm_", "pin_"]
    assert v2["version"] == "v2" and v2["dc"] == v1["dc"] and v2["gbm"]["config"] == v1["gbm"]["config"]
    assert not {"mkt", "mktmove", "abs", "lineup"} & set(v2["gbm"]["feature_groups"])
    assert "pin_" not in v2["nomkt"]["sources"] and "pin_" in v2["blend"]["sources"]
    with pytest.raises(ValueError):
        load_params(version="v3")


def test_no_market_model_ignores_all_odds(synth: pd.DataFrame) -> None:
    """Toutes les cotes brouillées : dc_, gbm_ et nomkt_ strictement identiques ; blend_ (avec Pinnacle) change."""
    a = predict_walk_forward(synth, ["1819"], PARAMS_V2, **KW)
    rng = np.random.default_rng(4)
    odd = synth.copy()
    for c in [c for c in odd.columns if c.startswith(("ps_", "psc_"))]:
        odd[c] = rng.uniform(1.2, 9.0, len(odd))
    b = predict_walk_forward(odd, ["1819"], PARAMS_V2, **KW)
    cols = [c for c in a.columns if c.startswith(("dc_", "gbm_", "nomkt_"))]
    assert any(c.startswith("nomkt_") for c in cols)
    assert_frames_identical(a[cols], b[cols], "modèle sans marché, cotes brouillées")
    assert not np.allclose(a["blend_p_h"], b["blend_p_h"])
    np.testing.assert_allclose(a[["nomkt_p_h", "nomkt_p_d", "nomkt_p_a"]].sum(axis=1), 1, atol=1e-6)


def test_no_market_model_does_not_use_future(synth: pd.DataFrame) -> None:
    dates = sorted(synth.loc[synth["season"] == "1819", "date"].unique())
    d0 = dates[len(dates) // 2]
    a = predict_walk_forward(synth, ["1819"], PARAMS_V2, **KW)
    b = predict_walk_forward(_perturb_future(synth, d0), ["1819"], PARAMS_V2, **KW)
    ids = synth.loc[synth["date"] == d0, "match_id"]
    pd.testing.assert_frame_equal(a.loc[ids], b.loc[ids])


def test_v2_refuses_market_features(synth: pd.DataFrame) -> None:
    bad = {**PARAMS_V2, "gbm": {**PARAMS_V2["gbm"], "feature_groups": ["mkt"]}}
    with pytest.raises(AssertionError):  # mkt_logit = cote d'ouverture : interdit dans le modèle sans marché
        predict_walk_forward(synth, ["1819"], bad, build_features=make_features, feature_groups={"mkt": ["mkt_logit"]})
