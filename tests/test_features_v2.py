"""v2 : groupes abs_ (absences), lineup_ (compo officielle), xg_ — un test anti-fuite par groupe."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footpicks.features import FEATURE_GROUPS, LATE_FEATURE_GROUPS, MARKET_GROUPS, absences, build_features, lineup

from .synthetic import make_matches


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    m = make_matches(seed=3, seasons=("1516", "1617"))
    return m.sort_values(["date", "match_id"]).reset_index(drop=True)


def _ids(m: pd.DataFrame) -> dict[str, int]:
    teams = sorted(set(m["home_team"]) | set(m["away_team"]))
    return {t: i + 1 for i, t in enumerate(teams)}


def fake_af(m: pd.DataFrame, seed: int = 0, covered_frac: float = 0.8) -> absences.AfData:
    """Fixtures API-Football fictives (une par match) + absences aléatoires (joueurs = id équipe × 100 + k)."""
    rng = np.random.default_rng(seed)
    tid = _ids(m)
    fx = pd.DataFrame({"match_id": m["match_id"], "fixture_id": np.arange(len(m)) + 1000,
                       "kickoff_utc": pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%dT15:00:00Z"),
                       "home_id": m["home_team"].map(tid), "away_id": m["away_team"].map(tid),
                       "covered": rng.random(len(m)) < covered_frac})
    rows = []
    for f in fx.itertuples():
        if not f.covered:
            continue
        for team in (f.home_id, f.away_id):
            for k in rng.choice(25, size=rng.integers(0, 6), replace=False):
                typ = "Questionable" if rng.random() < 0.15 else "Missing Fixture"
                reason = "Red Card" if rng.random() < 0.1 else "Knee Injury"
                rows.append((f.fixture_id, team, team * 100 + int(k), typ, reason))
    inj = pd.DataFrame(rows, columns=["fixture_id", "team_id", "player_id", "type", "reason"])
    return absences.AfData(fx, inj)


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    x, y = a.to_numpy(float), b.to_numpy(float)
    return bool(((x == y) | (np.isnan(x) & np.isnan(y))).all())


# --------------------------------------------------------------------------- abs_
def test_abs_is_late_only(matches: pd.DataFrame) -> None:
    """Date de publication inconnue : abs_ hors du scénario du vendredi (jamais par défaut)."""
    assert "abs" in LATE_FEATURE_GROUPS and "abs" not in FEATURE_GROUPS
    assert absences.AVAILABLE_AT == "match_day"
    assert not any(c.startswith("abs_") for c in build_features(matches).columns)
    assert "mkt" in MARKET_GROUPS and "mktmove" in MARKET_GROUPS


def test_abs_counts_and_coverage(matches: pd.DataFrame) -> None:
    af = fake_af(matches)
    f = build_features(matches, groups=["abs"], af=af).reset_index(drop=True)
    fx = af.fixtures.reset_index(drop=True)
    cov = fx["covered"].to_numpy()
    assert (f["abs_covered"].to_numpy() == cov.astype(float)).all()
    assert f.loc[~cov, ["abs_home_missing", "abs_away_quest", "abs_diff_missing"]].isna().all().all()
    i = int(np.where(cov)[0][5])
    inj = af.injuries[(af.injuries["fixture_id"] == fx.loc[i, "fixture_id"]) & (af.injuries["team_id"] == fx.loc[i, "home_id"])]
    assert f.loc[i, "abs_home_missing"] == (inj["type"] == "Missing Fixture").sum()
    assert f.loc[i, "abs_home_susp"] == ((inj["type"] == "Missing Fixture") & (inj["reason"] == "Red Card")).sum()
    assert f.loc[i, "abs_home_quest"] == (inj["type"] == "Questionable").sum()
    assert (f.loc[cov, "abs_home_new"].dropna() <= f.loc[cov, "abs_home_missing"].loc[f.loc[cov, "abs_home_new"].dropna().index]).all()
    # aucune donnée -> rien n'est couvert, tout est NaN (jamais 0 absent par défaut)
    e = build_features(matches, groups=["abs"], af=absences.AfData.empty())
    assert (e["abs_covered"] == 0).all() and e.drop(columns="abs_covered").isna().all().all()


def test_abs_no_leak_from_later_fixtures(matches: pd.DataFrame) -> None:
    """Absences, résultats et couverture des matchs > D modifiés -> abs_ des matchs <= D inchangées."""
    af = fake_af(matches, seed=1)
    base = build_features(matches, groups=["abs"], af=af)
    d = np.sort(matches["date"].unique())[len(matches["date"].unique()) // 2]
    late_fx = set(af.fixtures.loc[matches["date"].to_numpy() > d, "fixture_id"])
    inj = af.injuries.copy()
    later = inj["fixture_id"].isin(late_fx)
    inj.loc[later, "player_id"] = inj.loc[later, "player_id"] + 7  # autres joueurs
    extra = pd.DataFrame({"fixture_id": sorted(late_fx), "team_id": 1, "player_id": 1, "type": "Missing Fixture", "reason": "Red Card"})
    fx = af.fixtures.copy()
    fx.loc[fx["fixture_id"].isin(late_fx), "covered"] = ~fx.loc[fx["fixture_id"].isin(late_fx), "covered"]
    m2 = matches.copy()
    m2.loc[m2["date"] >= d, ["fthg", "ftag"]] = 7
    pert = build_features(m2, groups=["abs"], af=absences.AfData(fx, pd.concat([inj, extra], ignore_index=True)))
    keep = matches.loc[matches["date"] <= d, "match_id"]
    assert _same(base.loc[keep], pert.loc[keep])
    assert not _same(base.drop(keep), pert.drop(keep))  # test sensible


# --------------------------------------------------------------------------- lineup_
def test_lineup_neutral_without_data_and_no_leak(matches: pd.DataFrame) -> None:
    """Aucune compo historique : feature neutre (0 / NaN). Les compos futures n'agissent pas sur le passé."""
    assert "lineup" in LATE_FEATURE_GROUPS and "lineup" not in FEATURE_GROUPS
    empty = pd.DataFrame(columns=["match_id", "team_id", "player_id", "kickoff_utc", "side"])
    f0 = build_features(matches, groups=["lineup"], lineups=empty)
    assert (f0["lineup_known"] == 0).all() and f0[["lineup_home_changes", "lineup_away_changes"]].isna().all().all()
    tid = _ids(matches)
    rows = []
    for r in matches.itertuples():
        for side in ("home", "away"):
            t = tid[getattr(r, f"{side}_team")]
            rows += [(r.match_id, t, t * 100 + k, f"{r.date}T15:00:00Z", side) for k in range(11)]
    lu = pd.DataFrame(rows, columns=["match_id", "team_id", "player_id", "kickoff_utc", "side"])
    f1 = build_features(matches, groups=["lineup"], lineups=lu)
    assert (f1["lineup_known"] == 1).all() and (f1["lineup_home_changes"].dropna() == 0).all()
    d = np.sort(matches["date"].unique())[40]
    lu2 = lu.copy()
    later = lu2["match_id"].isin(matches.loc[matches["date"] > d, "match_id"])
    lu2.loc[later, "player_id"] += 5
    f2 = build_features(matches, groups=["lineup"], lineups=lu2)
    keep = matches.loc[matches["date"] <= d, "match_id"]
    assert _same(f1.loc[keep], f2.loc[keep]) and not _same(f1.drop(keep), f2.drop(keep))


# --------------------------------------------------------------------------- xg_
def test_xg_nan_without_xg_and_no_leak(matches: pd.DataFrame) -> None:
    """Sans xG (situation actuelle) : NaN partout. Avec xG : xG des matchs >= D sans effet sur <= D."""
    assert "xg" in FEATURE_GROUPS
    m0 = matches.copy()
    m0[["home_xg", "away_xg"]] = np.nan
    f0 = build_features(m0, groups=["xg"])
    assert f0.drop(columns=["xg_home_n", "xg_away_n"]).isna().all().all() and (f0[["xg_home_n", "xg_away_n"]] == 0).all().all()
    f = build_features(matches, groups=["xg"])
    assert f["xg_home_for"].notna().mean() > 0.9
    d = np.sort(matches["date"].unique())[60]
    m2 = matches.copy()
    m2.loc[m2["date"] >= d, ["home_xg", "away_xg"]] = 9.0
    f2 = build_features(m2, groups=["xg"])
    keep = matches.loc[matches["date"] <= d, "match_id"]
    assert _same(f.loc[keep], f2.loc[keep]) and not _same(f.drop(keep), f2.drop(keep))
