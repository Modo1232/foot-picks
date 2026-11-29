"""Tests des parseurs (hors réseau, fixtures) et contrôles qualité de la vraie base (skip si absente)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from footpicks.config import path_of
from footpicks.data import load_matches, quality
from footpicks.data.build import team_names_table
from footpicks.data.db import MATCH_COLUMNS, write_db
from footpicks.data.football_data import CANONICAL_COLUMNS, parse_csv, parse_dates
from footpicks.data.leagues import HISTORICAL_SEASONS, LEAGUES, expected_matches
from footpicks.data.team_names import (
    ALIASES_CSV,
    Alias,
    attach_xg,
    normalize,
    propose_aliases,
    read_aliases,
)
from footpicks.data.understat import (
    UnderstatUnavailable,
    extract_dates_from_api,
    extract_dates_from_html,
    parse_dates as us_parse_dates,
)

FX = Path(__file__).parent / "fixtures"


# ----------------------------------------------------------------------------- football-data
@pytest.fixture()
def fd_new() -> pd.DataFrame:
    return parse_csv(FX / "fd_new_2526.csv", "EPL", "2526")


def test_parse_old_format() -> None:
    df = parse_csv(FX / "fd_old_1617.csv", "EPL", "1617")
    assert len(df) == 3  # ligne vide et ligne de virgules ignorées
    assert list(df.columns[: len(CANONICAL_COLUMNS)]) == CANONICAL_COLUMNS
    assert df.loc[0, "date"] == "2016-08-13"  # dd/mm/yy
    assert df.loc[0, "kickoff"] == "2016-08-13T15:00:00"  # pas de colonne Time
    assert df.loc[2, "home_team"] == "Málaga Test"  # cp1252
    assert df.loc[2, "match_id"] == "EPL_2016-08-13_Málaga_Test_Tottenham"
    # BbAv*/BbMx* -> avg_*/max_*, clôtures absentes avant 1920
    assert df["avg_h"].notna().all() and df["max_h"].notna().all() and df["avg_o25"].notna().all()
    assert df["b365c_h"].isna().all() and df["avgc_h"].isna().all() and df["p_o25"].isna().all()
    assert df["psc_h"].notna().all()


def test_parse_new_format(fd_new: pd.DataFrame) -> None:
    df = fd_new
    assert len(df) == 3
    assert df.loc[0, "kickoff"] == "2025-08-15T20:00:00"
    assert df.loc[2, "kickoff"] == "2025-08-16T15:00:00"  # heure vide -> 15:00
    assert (df.loc[0, "fthg"], df.loc[0, "ftag"], df.loc[0, "ftr"]) == (4, 2, "H")
    assert np.isnan(df.loc[1, "psc_h"])  # cote 0 -> NULL
    for c in ("ps_h", "b365c_h", "avgc_h", "p_o25", "pc_o25", "b365c_o25", "avgc_o25", "max_a"):
        assert df[c].notna().any(), c


def test_parse_dates_mixed() -> None:
    s = parse_dates(pd.Series(["01/02/2019", "01/02/19", "31/12/99"]))
    assert list(s.dt.strftime("%Y-%m-%d")) == ["2019-02-01", "2019-02-01", "1999-12-31"]


# ----------------------------------------------------------------------------- Understat
def test_understat_api_and_legacy() -> None:
    api = extract_dates_from_api((FX / "understat_api_EPL_2025.json").read_text(encoding="utf-8"))
    us = us_parse_dates(api, "EPL", "2526")
    assert len(us) == 3  # match non joué exclu
    assert us.loc[0, "home_xg"] == pytest.approx(2.71)
    legacy = extract_dates_from_html((FX / "understat_legacy_page.html").read_text(encoding="utf-8"))
    assert legacy[2]["h"]["title"] == "Atlético Madrid"
    with pytest.raises(UnderstatUnavailable):
        extract_dates_from_html((FX / "understat_maintenance.html").read_text(encoding="utf-8"))
    with pytest.raises(UnderstatUnavailable):
        extract_dates_from_api((FX / "understat_maintenance.html").read_text(encoding="utf-8"))


def test_alias_matching_and_xg(fd_new: pd.DataFrame) -> None:
    api = extract_dates_from_api((FX / "understat_api_EPL_2025.json").read_text(encoding="utf-8"))
    us = us_parse_dates(api, "EPL", "2526")
    aliases, unresolved = propose_aliases(us, fd_new, frozen=[])
    assert not unresolved
    amap = {a.source_name: a.canonical for a in aliases}
    assert amap["Newcastle United"] == "Newcastle"
    m = attach_xg(fd_new, us, aliases)
    assert m["home_xg"].notna().all()  # dont un match décalé d'un jour
    assert m.loc[1, "understat_id"] == "28002"


def test_normalize() -> None:
    assert normalize("Manchester United") == normalize("Man United")
    assert normalize("Borussia M.Gladbach") == normalize("M'gladbach")
    assert normalize("Fortuna Duesseldorf") == normalize("Fortuna Dusseldorf")


def test_frozen_aliases_file() -> None:
    aliases = read_aliases(ALIASES_CSV)
    assert aliases, "team_aliases.csv vide"
    keys = [(a.source, a.league, a.source_name) for a in aliases]
    assert len(keys) == len(set(keys))
    assert all(a.league in LEAGUES for a in aliases)


# ----------------------------------------------------------------------------- qualité (synthétique)
def test_quality_checks_detect_problems(fd_new: pd.DataFrame) -> None:
    df = fd_new.copy()
    df.loc[0, "ftr"] = "A"  # incohérent avec 4-2
    df.loc[1, "ps_h"] = 150.0
    df.loc[2, ["ps_h", "ps_d", "ps_a"]] = [3.0, 3.0, 3.0]  # somme 1.0 -> OK
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)
    df.loc[3, ["ps_h", "ps_d", "ps_a"]] = [2.0, 2.0, 2.0]  # somme 1.5 -> aberrant
    for c in ("home_xg", "away_xg"):
        df[c] = np.nan
    res = quality.run_all(df)
    assert len(res["duplicate_ids"]) == 2
    assert len(res["inconsistent_results"]) == 1
    assert (res["odds_out_of_range"]["column"] == "ps_h").sum() == 1
    assert set(res["pinnacle_overround"]["match_id"]) >= {df.loc[3, "match_id"]}


def test_db_roundtrip(tmp_path: Path, fd_new: pd.DataFrame) -> None:
    df = fd_new.assign(home_xg=np.nan, away_xg=np.nan, understat_id=None)
    tn = team_names_table(df, [Alias("understat", "EPL", "Newcastle United", "Newcastle", "manual", True)])
    db = write_db(df, tn, tmp_path / "t.sqlite")
    write_db(df, tn, db)  # idempotent
    out = load_matches(db)
    assert list(out.columns) == MATCH_COLUMNS
    assert str(out["kickoff"].dtype).startswith("datetime64")
    assert out["kickoff"].is_monotonic_increasing
    assert out["fthg"].dtype == "int64"
    assert len(load_matches(db, leagues=["EPL"], seasons=["2526"])) == 3
    assert load_matches(db, leagues=["L1"]).empty


# ----------------------------------------------------------------------------- vraie base
DB = path_of("db")
real = pytest.mark.skipif(not DB.exists(), reason="data/footpicks.sqlite absente (lancer footpicks.data.build)")


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    return load_matches(DB)


@real
def test_real_no_duplicates(matches: pd.DataFrame) -> None:
    assert quality.duplicate_ids(matches).empty
    assert quality.duplicate_fixtures(matches).empty


@real
def test_real_season_counts(matches: pd.DataFrame) -> None:
    sc = quality.season_counts(matches)
    for lg in LEAGUES:
        for s in HISTORICAL_SEASONS:
            row = sc[(sc["league"] == lg) & (sc["season"] == s)]
            assert len(row) == 1, (lg, s)
            assert int(row["n"].iloc[0]) == expected_matches(lg, s), (lg, s)
    assert quality.missing_fixtures(matches).empty


@real
def test_real_odds_sane(matches: pd.DataFrame) -> None:
    assert quality.odds_out_of_range(matches).empty
    assert quality.pinnacle_overround(matches).empty


@real
def test_real_results_consistent(matches: pd.DataFrame) -> None:
    assert quality.inconsistent_results(matches).empty


@real
def test_real_dates_in_season(matches: pd.DataFrame) -> None:
    start = matches["season"].str[:2].astype(int) + 2000
    y, mth = matches["kickoff"].dt.year, matches["kickoff"].dt.month
    in_first = (y == start) & (mth >= 7)
    in_second = (y == start + 1) & ((mth <= 7) | ((matches["season"] == "1920") & (mth == 8)))  # COVID
    assert (in_first | in_second).all()


@real
def test_real_xg_match_rate(matches: pd.DataFrame) -> None:
    xr = quality.xg_match_rate(matches)
    if xr["matched"].sum() == 0:
        pytest.skip("aucun xG Understat dans la base (Understat indisponible lors de la construction)")
    hist = xr[xr["season"].isin(HISTORICAL_SEASONS)]
    assert (hist["rate"] >= 0.99).all(), hist[hist["rate"] < 0.99]


@real
def test_real_aliases_all_used_names_resolve(matches: pd.DataFrame) -> None:
    fd_names = set(matches["home_team"]) | set(matches["away_team"])
    for a in read_aliases(ALIASES_CSV):
        assert a.canonical in fd_names, a
