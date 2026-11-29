"""Constantes : championnats, saisons, correspondances de codes (cf. docs/CONTRAT.md)."""
from __future__ import annotations

# code interne -> code football-data
FD_CODES: dict[str, str] = {"EPL": "E0", "L1": "F1", "LIGA": "SP1", "BUN": "D1", "SA": "I1"}
# code interne -> code Understat
UNDERSTAT_CODES: dict[str, str] = {
    "EPL": "EPL",
    "L1": "Ligue_1",
    "LIGA": "La_liga",
    "BUN": "Bundesliga",
    "SA": "Serie_A",
}
LEAGUES: list[str] = list(FD_CODES)

HISTORICAL_SEASONS: list[str] = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2015, 2026)]
CURRENT_SEASON = "2627"
ALL_SEASONS: list[str] = HISTORICAL_SEASONS + [CURRENT_SEASON]


def season_start_year(season: str) -> int:
    """`"1516"` -> 2015 (année Understat)."""
    return 2000 + int(season[:2])


def season_from_year(year: int) -> str:
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def expected_matches(league: str, season: str) -> int | None:
    """Nombre de matchs attendu pour une saison complète (None si saison en cours)."""
    if season == CURRENT_SEASON:
        return None
    if league == "BUN":
        return 306
    if league == "L1":
        if season == "1920":
            return 279  # saison arrêtée (COVID-19) le 30/04/2020
        if season >= "2324":
            return 306  # passage à 18 clubs
    return 380
