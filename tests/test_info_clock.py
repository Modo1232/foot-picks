"""Horloge de l'information (objection 11) : cutoff au relevé des cotes d'ouverture, anti-fuite.

Un match n'utilise que les résultats des matchs TERMINÉS avant son ``info_cutoff`` : modifier les
résultats des matchs terminés après ce cutoff (dont ceux du samedi pour un match du dimanche) ne
change ni ses features, ni ses probas DC, GBM ou mélange.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footpicks.clock import info_cutoff, info_cutoff_of_dates, result_time
from footpicks.features import build_features
from footpicks.models.dixon_coles import walk_forward_dc
from footpicks.models.pipeline import predict_walk_forward
from tests.models_synthetic import assert_frames_identical
from tests.synthetic import make_matches
from tests.test_models import PARAMS

RESULT_COLS = ["fthg", "ftag", "hthg", "htag", "hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar",
               "home_xg", "away_xg"]
CLOSE_PREFIX = ("psc_", "pc_", "avgc_", "b365c_", "max_")


def test_cutoff_rule_week() -> None:
    # semaine du lundi 2024-02-05 au dimanche 2024-02-11, puis lundi 2024-02-12
    days = pd.date_range("2024-02-05", "2024-02-12").strftime("%Y-%m-%d")
    got = pd.Series(info_cutoff_of_dates(days), index=days).dt.strftime("%Y-%m-%d %H:%M").to_dict()
    assert got == {
        "2024-02-05": "2024-02-02 12:00",  # lundi -> vendredi précédent
        "2024-02-06": "2024-02-06 12:00",  # mardi -> le jour même
        "2024-02-07": "2024-02-06 12:00",  # mercredi -> mardi
        "2024-02-08": "2024-02-06 12:00",  # jeudi -> mardi
        "2024-02-09": "2024-02-09 12:00",  # vendredi -> le jour même
        "2024-02-10": "2024-02-09 12:00",  # samedi -> vendredi
        "2024-02-11": "2024-02-09 12:00",  # dimanche -> vendredi
        "2024-02-12": "2024-02-09 12:00",  # lundi -> vendredi
    }


def test_result_time_and_kickoff_rule() -> None:
    df = pd.DataFrame({
        "date": ["2018-09-01", "2023-09-02", "2023-09-02", "2023-09-08"],
        "season": ["1819", "2324", "2324", "2324"],
        "kickoff": pd.to_datetime(["2018-09-01 15:00", "2023-09-02 20:00", None, "2023-09-08 12:30"]),
    })
    rt = result_time(df).dt.strftime("%Y-%m-%d %H:%M").tolist()
    # avant 1920 : heure forcée -> date seule (lendemain 00:00) ; sans heure : idem ; sinon coup d'envoi + 2 h
    assert rt == ["2018-09-02 00:00", "2023-09-02 22:00", "2023-09-03 00:00", "2023-09-08 14:30"]
    # un match du vendredi 12:30 n'est jamais connu à son propre relevé (vendredi 12:00)
    assert (result_time(df) > info_cutoff(df)).all()
    # dimanche 2023-09-03 : relevé vendredi 01/09 12:00 -> le samedi 02/09 20:00 n'est pas connu
    sunday = info_cutoff_of_dates(["2023-09-03"])[0]
    assert result_time(df).iloc[1] > sunday


# --------------------------------------------------------------------------- synthétique
@pytest.fixture(scope="module")
def synth() -> pd.DataFrame:
    # 1516-1819 (date seule) + 1920-2021 (heure réelle) : les deux branches de result_time
    return make_matches(leagues=("EPL", "L1"), seasons=("1516", "1617", "1718", "1819", "1920", "2021"), seed=7)


def _perturb(m: pd.DataFrame, mask: pd.Series, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = m.copy()
    n = int(mask.sum())
    cols = RESULT_COLS + [c for c in m.columns if c.startswith(CLOSE_PREFIX)]
    p[cols] = p[cols].astype(float)
    for c in cols:
        p.loc[mask, c] = rng.integers(0, 6, n) if c in RESULT_COLS[:-2] else rng.uniform(0.1, 8, n)
    p.loc[mask, "ftr"] = np.where(p.loc[mask, "fthg"] > p.loc[mask, "ftag"], "H",
                                  np.where(p.loc[mask, "fthg"] == p.loc[mask, "ftag"], "D", "A"))
    return p


def _weekends(m: pd.DataFrame, season: str) -> list[pd.Timestamp]:
    """Cutoffs du vendredi d'une saison ayant des matchs le samedi ET le dimanche."""
    g = m[m["season"] == season]
    d = pd.to_datetime(g["date"])
    cut = pd.Series(info_cutoff(g).to_numpy(), index=g.index)
    out = []
    for c, idx in cut.groupby(cut).groups.items():
        wd = set(d.loc[idx].dt.weekday)
        if {5, 6} <= wd:
            out.append(pd.Timestamp(c))
    return out


@pytest.mark.parametrize("season", ["1718", "2021"])
def test_features_ignore_results_after_cutoff(synth: pd.DataFrame, season: str) -> None:
    cuts = _weekends(synth, season)
    c = cuts[len(cuts) // 2]
    target = info_cutoff(synth) == c
    fin_after = result_time(synth) >= c  # résultats non connus au relevé
    a = build_features(synth)
    b = build_features(_perturb(synth, fin_after))
    ids = synth.loc[target, "match_id"]
    assert len(ids) > 5
    assert_frames_identical(a.loc[ids], b.loc[ids], f"features au relevé {c}")
    nxt = synth.loc[info_cutoff(synth) > c + pd.Timedelta(days=6), "match_id"]
    assert not a.loc[nxt].equals(b.loc[nxt]), "test insensible"


def test_sunday_features_do_not_see_saturday(synth: pd.DataFrame) -> None:
    c = _weekends(synth, "2021")[5]
    d = pd.to_datetime(synth["date"])
    sat = (info_cutoff(synth) == c) & (d.dt.weekday == 5)
    sun = (info_cutoff(synth) == c) & (d.dt.weekday.isin([6, 0]))
    alt = _perturb(synth, sat)
    ids = synth.loc[sun, "match_id"]
    assert_frames_identical(build_features(synth).loc[ids], build_features(alt).loc[ids], "dimanche/lundi vs samedi")
    # l'ancienne horloge (v1, par date) voyait le samedi : le test est sensible
    assert not build_features(synth, mode="date").loc[ids].equals(build_features(alt, mode="date").loc[ids])


def test_dc_snapshot_ignores_saturday_and_later(synth: pd.DataFrame) -> None:
    c = _weekends(synth, "1920")[8]
    d = pd.to_datetime(synth["date"])
    target = info_cutoff(synth) == c
    sun = target & d.dt.weekday.isin([6, 0])
    kw = {"xi": 0.002, "l2": 1.0, "min_train_matches": 100}
    a = walk_forward_dc(synth, **kw)
    b = walk_forward_dc(_perturb(synth, result_time(synth) >= c), **kw)
    assert_frames_identical(a.loc[synth.loc[target, "match_id"]], b.loc[synth.loc[target, "match_id"]], "DC au relevé")
    sat = target & (d.dt.weekday == 5)
    b2 = walk_forward_dc(_perturb(synth, sat), **kw)
    assert_frames_identical(a.loc[synth.loc[sun, "match_id"]], b2.loc[synth.loc[sun, "match_id"]], "DC dimanche vs samedi")
    nxt = synth.loc[info_cutoff(synth) == c + pd.Timedelta(days=7), "match_id"]
    assert not np.allclose(a.loc[nxt, "dc_p_h"], b2.loc[nxt, "dc_p_h"]), "test insensible"


def test_full_pipeline_snapshot_real_features(synth: pd.DataFrame) -> None:
    """Chaîne complète (vraies features, DC, GBM, mélange) : un match du dimanche n'est pas affecté par
    les résultats du samedi, ni par ceux terminés après son relevé."""
    m = synth[synth["season"] <= "1920"].reset_index(drop=True)
    c = _weekends(m, "1920")[10]
    d = pd.to_datetime(m["date"])
    target = info_cutoff(m) == c
    sun = target & d.dt.weekday.isin([6, 0])
    a = predict_walk_forward(m, ["1920"], PARAMS)
    b = predict_walk_forward(_perturb(m, result_time(m) >= c), ["1920"], PARAMS)
    assert_frames_identical(a.loc[m.loc[target, "match_id"]], b.loc[m.loc[target, "match_id"]], "chaîne au relevé")
    b2 = predict_walk_forward(_perturb(m, target & (d.dt.weekday == 5)), ["1920"], PARAMS)
    assert_frames_identical(a.loc[m.loc[sun, "match_id"]], b2.loc[m.loc[sun, "match_id"]], "chaîne dimanche vs samedi")
    nxt = m.loc[info_cutoff(m) == c + pd.Timedelta(days=7), "match_id"]
    assert not np.allclose(a.loc[nxt, "blend_p_h"], b2.loc[nxt, "blend_p_h"]), "test insensible"


def test_real_db_sunday_not_affected_by_saturday() -> None:
    """Vraie base (EPL + SA, 2324, params.yaml) : résultats du vendredi 09/02/2024 au soir et du samedi
    10/02 aléatoires -> probas des matchs du dimanche 11 et du lundi 12 inchangées."""
    from footpicks.config import path_of

    if not path_of("db").exists():
        pytest.skip("base absente")
    from footpicks.data import load_matches

    m = load_matches(leagues=["EPL", "SA"], seasons=["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324"])
    m = m.reset_index(drop=True)
    c = pd.Timestamp("2024-02-09 12:00")
    known_after = result_time(m) >= c
    week = m["date"].isin(["2024-02-09", "2024-02-10"])
    target = m["date"].isin(["2024-02-11", "2024-02-12"])
    assert (info_cutoff(m)[target] == c).all() and target.sum() >= 4 and week.sum() >= 8
    a = predict_walk_forward(m, ["2324"])
    b = predict_walk_forward(_perturb(m, week & known_after), ["2324"])
    ids = m.loc[target, "match_id"]
    assert_frames_identical(a.loc[ids], b.loc[ids], "dimanche/lundi 11-12/02/2024 vs vendredi-samedi")
    nxt = m.loc[m["date"].isin(["2024-02-17", "2024-02-18"]), "match_id"]
    assert not np.allclose(a.loc[nxt, "dc_p_h"], b.loc[nxt, "dc_p_h"]), "test insensible"
