"""Téléchargement (avec cache disque) et parsing des CSV de football-data.co.uk."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from footpicks.config import path_of
from footpicks.data.http import PoliteClient
from footpicks.data.leagues import ALL_SEASONS, CURRENT_SEASON, FD_CODES, LEAGUES

log = logging.getLogger("footpicks.data.football_data")

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"

# Colonnes de base : nom canonique -> nom football-data
BASE_COLUMNS: dict[str, str] = {
    "fthg": "FTHG", "ftag": "FTAG", "ftr": "FTR", "hthg": "HTHG", "htag": "HTAG",
    "hs": "HS", "as_": "AS", "hst": "HST", "ast": "AST", "hc": "HC", "ac": "AC",
    "hy": "HY", "ay": "AY", "hr": "HR", "ar": "AR",
}
INT_COLUMNS: list[str] = list(BASE_COLUMNS)
INT_COLUMNS.remove("ftr")

# Cotes : nom canonique -> liste de noms football-data, par ordre de préférence
# (les noms Bb* sont ceux de BetBrain, utilisés jusqu'en 1819 inclus).
ODDS_COLUMNS: dict[str, list[str]] = {
    "ps_h": ["PSH"], "ps_d": ["PSD"], "ps_a": ["PSA"],
    "psc_h": ["PSCH"], "psc_d": ["PSCD"], "psc_a": ["PSCA"],
    "b365_h": ["B365H"], "b365_d": ["B365D"], "b365_a": ["B365A"],
    "b365c_h": ["B365CH"], "b365c_d": ["B365CD"], "b365c_a": ["B365CA"],
    "avg_h": ["AvgH", "BbAvH"], "avg_d": ["AvgD", "BbAvD"], "avg_a": ["AvgA", "BbAvA"],
    "avgc_h": ["AvgCH"], "avgc_d": ["AvgCD"], "avgc_a": ["AvgCA"],
    "max_h": ["MaxH", "BbMxH"], "max_d": ["MaxD", "BbMxD"], "max_a": ["MaxA", "BbMxA"],
    "p_o25": ["P>2.5"], "p_u25": ["P<2.5"],
    "pc_o25": ["PC>2.5"], "pc_u25": ["PC<2.5"],
    "b365_o25": ["B365>2.5"], "b365_u25": ["B365<2.5"],
    "b365c_o25": ["B365C>2.5"], "b365c_u25": ["B365C<2.5"],
    "avg_o25": ["Avg>2.5", "BbAv>2.5"], "avg_u25": ["Avg<2.5", "BbAv<2.5"],
    "avgc_o25": ["AvgC>2.5"], "avgc_u25": ["AvgC<2.5"],
}
ODDS_CANONICAL: list[str] = list(ODDS_COLUMNS)

CANONICAL_COLUMNS: list[str] = (
    ["match_id", "league", "season", "date", "kickoff", "home_team", "away_team"]
    + list(BASE_COLUMNS)
    + ODDS_CANONICAL
)
# Colonnes supplémentaires (hors contrat, facultatives) : xG publiés par football-data
# depuis la saison 2627 (source non documentée, distincte d'Understat).
EXTRA_COLUMNS: dict[str, str] = {"fd_hxg": "HxG", "fd_axg": "AxG"}

DEFAULT_KICKOFF = "15:00"
MIN_VALID_ODDS = 1.01


def raw_dir() -> Path:
    return path_of("raw") / "football_data"


def cache_path(league: str, season: str, root: Path | None = None) -> Path:
    return (root or raw_dir()) / season / f"{FD_CODES[league]}.csv"


def download(
    league: str,
    season: str,
    client: PoliteClient,
    root: Path | None = None,
    force: bool = False,
) -> Path:
    """Télécharge un CSV s'il n'est pas en cache (la saison en cours est toujours re-téléchargée)."""
    path = cache_path(league, season, root)
    if path.exists() and path.stat().st_size > 0 and not force and season != CURRENT_SEASON:
        log.debug("cache : %s", path)
        return path
    url = BASE_URL.format(season=season, code=FD_CODES[league])
    resp = client.get(url)
    if resp.status_code != 200 or not resp.content.strip():
        raise RuntimeError(f"téléchargement impossible {url} : HTTP {resp.status_code}")
    if b"<html" in resp.content[:500].lower():
        raise RuntimeError(f"{url} a renvoyé du HTML au lieu d'un CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    log.info("téléchargé %s (%d octets)", url, len(resp.content))
    return path


def download_all(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    client: PoliteClient | None = None,
    root: Path | None = None,
) -> dict[tuple[str, str], Path]:
    client = client or PoliteClient()
    out: dict[tuple[str, str], Path] = {}
    for season in seasons or ALL_SEASONS:
        for league in leagues or LEAGUES:
            try:
                out[(league, season)] = download(league, season, client, root)
            except RuntimeError as exc:
                if season == CURRENT_SEASON:
                    log.warning("saison en cours indisponible : %s", exc)
                    continue
                raise
    return out


# ---------------------------------------------------------------------------- parsing
def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise AssertionError("inaccessible : latin-1 décode tout")


def _read_csv_text(text: str) -> pd.DataFrame:
    """Lit le CSV en tolérant des lignes plus longues que l'en-tête (virgules finales)."""
    lines = [ln for ln in text.splitlines() if ln.strip().strip(",")]
    if not lines:
        return pd.DataFrame()
    header = [h.strip() for h in lines[0].split(",")]
    # Supprime les colonnes d'en-tête vides en fin de ligne.
    while header and header[-1] == "":
        header.pop()
    width = len(header)
    rows = []
    for ln in lines[1:]:
        cells = ln.split(",")
        if len(cells) < width:
            cells += [""] * (width - len(cells))
        rows.append([c.strip() for c in cells[:width]])
    df = pd.DataFrame(rows, columns=header, dtype=object)
    # En-têtes dupliqués éventuels : on garde la première occurrence.
    df = df.loc[:, ~df.columns.duplicated()]
    return df.replace({"": np.nan})


def parse_dates(s: pd.Series) -> pd.Series:
    """Dates `dd/mm/yy` ou `dd/mm/yyyy` (mélangées possibles) -> Timestamp."""
    s = s.astype("string").str.strip()
    long = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return long.fillna(short)


def make_match_id(league: str, date: str, home: str, away: str) -> str:
    return f"{league}_{date}_{home}_{away}".replace(" ", "_")


def parse_csv(source: Path | bytes | str, league: str, season: str) -> pd.DataFrame:
    """Parse un CSV football-data vers le schéma canonique (sans les colonnes xG)."""
    if isinstance(source, Path):
        raw = source.read_bytes()
    elif isinstance(source, str):
        raw = source.encode("utf-8")
    else:
        raw = source
    df = _read_csv_text(_decode(raw))
    if df.empty or "HomeTeam" not in df.columns:
        # Très anciennes saisons : HT/AT ; on gère par sécurité.
        if {"HT", "AT"} <= set(df.columns):
            df = df.rename(columns={"HT": "HomeTeam", "AT": "AwayTeam"})
        else:
            raise ValueError(f"{league} {season} : colonnes HomeTeam/AwayTeam absentes")
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "Date"], how="any").copy()

    out = pd.DataFrame(index=df.index)
    out["league"] = league
    out["season"] = season
    dates = parse_dates(df["Date"])
    bad = dates.isna()
    if bad.any():
        log.warning("%s %s : %d dates illisibles ignorées", league, season, int(bad.sum()))
        df, dates, out = df[~bad], dates[~bad], out[~bad]
    out["date"] = dates.dt.strftime("%Y-%m-%d")
    if "Time" in df.columns:
        t = df["Time"].astype("string").str.strip().str.extract(r"^(\d{1,2}):(\d{2})")
        hhmm = (t[0].str.zfill(2) + ":" + t[1]).fillna(DEFAULT_KICKOFF)
    else:
        hhmm = pd.Series(DEFAULT_KICKOFF, index=df.index)
    out["kickoff"] = out["date"] + "T" + hhmm.astype(str) + ":00"
    out["home_team"] = df["HomeTeam"].astype(str).str.strip()
    out["away_team"] = df["AwayTeam"].astype(str).str.strip()

    for canon, src in BASE_COLUMNS.items():
        if src in df.columns:
            if canon == "ftr":
                out[canon] = df[src].astype("string").str.strip().str.upper()
            else:
                out[canon] = pd.to_numeric(df[src], errors="coerce").astype("Int64")
        else:
            out[canon] = pd.NA if canon == "ftr" else pd.Series(pd.NA, index=df.index, dtype="Int64")

    for canon, candidates in ODDS_COLUMNS.items():
        col = next((c for c in candidates if c in df.columns), None)
        if col is None:
            out[canon] = np.nan
        else:
            out[canon] = pd.to_numeric(df[col], errors="coerce").astype(float)
    # Cote < 1.01 (souvent 0 = valeur manquante côté source) : impossible, mise à NULL.
    odds = out[ODDS_CANONICAL]
    bad = odds < MIN_VALID_ODDS
    if bad.to_numpy().any():
        log.info("%s %s : %d cotes < %.2f mises à NULL", league, season, int(bad.to_numpy().sum()), MIN_VALID_ODDS)
        out[ODDS_CANONICAL] = odds.mask(bad)

    for canon, src in EXTRA_COLUMNS.items():
        out[canon] = pd.to_numeric(df[src], errors="coerce").astype(float) if src in df.columns else np.nan

    out["match_id"] = [
        make_match_id(league, d, h, a)
        for d, h, a in zip(out["date"], out["home_team"], out["away_team"], strict=True)
    ]
    out = out[CANONICAL_COLUMNS + list(EXTRA_COLUMNS)].reset_index(drop=True)
    log.debug("%s %s : %d matchs parsés", league, season, len(out))
    return out


def load_all(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    """Parse tous les CSV présents en cache."""
    frames = []
    for season in seasons or ALL_SEASONS:
        for league in leagues or LEAGUES:
            p = cache_path(league, season, root)
            if p.exists():
                frames.append(parse_csv(p, league, season))
            else:
                log.warning("CSV absent du cache : %s", p)
    if not frames:
        return pd.DataFrame(columns=CANONICAL_COLUMNS + list(EXTRA_COLUMNS))
    return pd.concat(frames, ignore_index=True)
