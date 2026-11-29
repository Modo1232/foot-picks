"""Contrôles de qualité de la table `matches`.

`python -m footpicks.data.quality` affiche un résumé sur la base construite.
"""
from __future__ import annotations

import argparse
import logging
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from footpicks.data.football_data import ODDS_CANONICAL
from footpicks.data.leagues import expected_matches

log = logging.getLogger("footpicks.data.quality")

ODDS_MIN, ODDS_MAX = 1.01, 100.0
OVERROUND_MIN, OVERROUND_MAX = 1.00, 1.10
ODDS_1X2_GROUPS = {
    "ps": ("ps_h", "ps_d", "ps_a"),
    "psc": ("psc_h", "psc_d", "psc_a"),
}


def duplicate_ids(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["match_id"].duplicated(keep=False)].sort_values("match_id")


def duplicate_fixtures(df: pd.DataFrame) -> pd.DataFrame:
    """Même affiche (domicile, extérieur) jouée deux fois dans une saison."""
    key = ["league", "season", "home_team", "away_team"]
    return df[df.duplicated(key, keep=False)].sort_values(key)


def season_counts(df: pd.DataFrame) -> pd.DataFrame:
    c = df.groupby(["league", "season"]).size().rename("n").reset_index()
    c["expected"] = [expected_matches(lg, s) for lg, s in zip(c["league"], c["season"], strict=True)]
    c["ok"] = c["expected"].isna() | (c["n"] == c["expected"])
    return c


def missing_fixtures(df: pd.DataFrame) -> pd.DataFrame:
    """Affiches manquantes dans les saisons complètes (chaque paire ordonnée doit apparaître une fois).

    Les saisons dont le nombre attendu est inférieur au double round-robin (L1 1920, arrêtée)
    sont exclues.
    """
    rows = []
    for (lg, s), g in df.groupby(["league", "season"]):
        teams = sorted(set(g["home_team"]) | set(g["away_team"]))
        exp = expected_matches(lg, s)
        if exp is None or exp != len(teams) * (len(teams) - 1):
            continue
        played = set(zip(g["home_team"], g["away_team"], strict=True))
        rows += [{"league": lg, "season": s, "home_team": h, "away_team": a}
                 for h, a in permutations(teams, 2) if (h, a) not in played]
    return pd.DataFrame(rows, columns=["league", "season", "home_team", "away_team"])


def odds_out_of_range(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (match, colonne) dont la cote est < 1.01 ou > 100."""
    cols = [c for c in ODDS_CANONICAL if c in df.columns]
    long = df[["match_id", "league", "season", *cols]].melt(
        id_vars=["match_id", "league", "season"], var_name="column", value_name="odds").dropna()
    return long[(long["odds"] < ODDS_MIN) | (long["odds"] > ODDS_MAX)].reset_index(drop=True)


def pinnacle_overround(df: pd.DataFrame) -> pd.DataFrame:
    """Somme des probabilités implicites 1X2 Pinnacle (ouverture et clôture) hors [1.00, 1.10]."""
    out = []
    for name, cols in ODDS_1X2_GROUPS.items():
        sub = df[["match_id", "league", "season", *cols]].dropna()
        s = (1.0 / sub[list(cols)]).sum(axis=1)
        mask = (s < OVERROUND_MIN) | (s > OVERROUND_MAX)
        # NB : ne pas passer `s` entier à assign (sur un cadre vide, pandas adopterait son index).
        bad = sub[mask].assign(book=name, overround=s[mask].to_numpy())
        out.append(bad[["match_id", "league", "season", "book", "overround", *cols]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


MARKET_GROUPS: dict[str, tuple[str, ...]] = {
    "b365": ("b365_h", "b365_d", "b365_a"), "b365c": ("b365c_h", "b365c_d", "b365c_a"),
    "avg": ("avg_h", "avg_d", "avg_a"), "avgc": ("avgc_h", "avgc_d", "avgc_a"),
    "p_ou": ("p_o25", "p_u25"), "pc_ou": ("pc_o25", "pc_u25"),
    "b365_ou": ("b365_o25", "b365_u25"), "b365c_ou": ("b365c_o25", "b365c_u25"),
    "avg_ou": ("avg_o25", "avg_u25"), "avgc_ou": ("avgc_o25", "avgc_u25"),
}


def other_overround(df: pd.DataFrame, lo: float = 1.0, hi: float = 1.15) -> pd.DataFrame:
    """Contrôle informatif : marge hors [lo, hi] pour les autres marchés/bookmakers
    (les moyennes de marché peuvent légitimement descendre un peu sous 1)."""
    out = []
    for name, cols in MARKET_GROUPS.items():
        sub = df[["match_id", "league", "season", *cols]].dropna()
        s = (1.0 / sub[list(cols)]).sum(axis=1)
        mask = (s < lo) | (s > hi)
        out.append(sub.loc[mask, ["match_id", "league", "season"]].assign(book=name,
                                                                          overround=s[mask].to_numpy()))
    return pd.concat(out, ignore_index=True)


def inconsistent_results(df: pd.DataFrame) -> pd.DataFrame:
    """FTR incohérent avec le score final, ou buts à la mi-temps > buts finaux."""
    exp = np.where(df["fthg"] > df["ftag"], "H", np.where(df["fthg"] < df["ftag"], "A", "D"))
    played = df["fthg"].notna() & df["ftag"].notna()
    bad_ftr = played & (df["ftr"].astype(str) != pd.Series(exp, index=df.index))
    ht = df["hthg"].notna() & df["htag"].notna() & played
    bad_ht = ht & ((df["hthg"] > df["fthg"]) | (df["htag"] > df["ftag"]))
    missing = ~played | df["ftr"].isna()
    return df[bad_ftr.fillna(False) | bad_ht.fillna(False) | missing]


def odds_coverage(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    by = by or ["season"]
    return df.groupby(by)[ODDS_CANONICAL].apply(lambda g: g.notna().mean()).round(3)


def xg_match_rate(df: pd.DataFrame) -> pd.DataFrame:
    r = df.assign(m=df["home_xg"].notna()).groupby(["league", "season"])["m"].agg(["sum", "size"])
    r["rate"] = (r["sum"] / r["size"]).round(4)
    return r.reset_index().rename(columns={"sum": "matched", "size": "n"})


def run_all(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "duplicate_ids": duplicate_ids(df),
        "duplicate_fixtures": duplicate_fixtures(df),
        "season_counts": season_counts(df),
        "missing_fixtures": missing_fixtures(df),
        "odds_out_of_range": odds_out_of_range(df),
        "pinnacle_overround": pinnacle_overround(df),
        "inconsistent_results": inconsistent_results(df),
        "other_overround": other_overround(df),
        "xg_match_rate": xg_match_rate(df),
    }


def summarize(results: dict[str, pd.DataFrame]) -> list[str]:
    lines = []
    sc = results["season_counts"]
    lines.append(f"saisons hors effectif attendu : {int((~sc['ok']).sum())}")
    for k in ("duplicate_ids", "duplicate_fixtures", "missing_fixtures", "odds_out_of_range",
              "pinnacle_overround", "inconsistent_results", "other_overround"):
        lines.append(f"{k} : {len(results[k])}")
    xr = results["xg_match_rate"]
    lines.append(f"appariement xG global : {xr['matched'].sum()}/{xr['n'].sum()}")
    return lines


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI
    from footpicks.data.db import load_matches

    ap = argparse.ArgumentParser(description="Contrôles qualité de data/footpicks.sqlite")
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df = load_matches(args.db)
    res = run_all(df)
    for line in summarize(res):
        print(line)
    if args.verbose:
        with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_columns", 40):
            for k, v in res.items():
                if len(v):
                    print(f"\n== {k}\n{v}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
