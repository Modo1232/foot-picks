"""Groupe ``ctx_`` : classement pré-match, enjeu, derby.

Classement : calculé dans chaque (championnat, saison) à partir des seuls matchs dont le résultat est
connu au relevé des cotes du match (``footpicks.clock`` ; mode ``date`` : dates strictement antérieures) (points, différence de buts, buts marqués ; départage dans cet ordre).
Le rang est calculé parmi les clubs déjà apparus au calendrier à cette date (évite de dépendre des
matchs futurs en début de saison). Nombre de clubs : table statique ``n_teams_for``.

Enjeu (seulement quand il reste ≤ ``LATE_SEASON_GAMES`` matchs, sinon 0) : une équipe est « dans
la course » pour une frontière de rang P si l'écart de points à cette frontière (au-dessus ou
en dessous) est ≤ ``RACE_PTS_PER_GAME`` × matchs restants. Frontières : titre (P = 1), Europe
(P = 5), maintien (P = n - 3, dernière place sauve). ``ctx_*_nothing`` = aucune des trois.

Derby : liste statique (``DERBIES``) des principaux derbys / rivalités historiques.
Changement d'entraîneur : NON construit (aucune source gratuite fiable dans ces données).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ._common import n_teams_for

log = logging.getLogger("footpicks.features.context")

LATE_SEASON_GAMES = 10
RACE_PTS_PER_GAME = 1.0
EUROPE_RANK = 5

DERBIES: list[tuple[str, str]] = [
    # Angleterre
    ("Arsenal", "Tottenham"), ("Liverpool", "Everton"), ("Man United", "Man City"),
    ("Man United", "Liverpool"), ("Chelsea", "Tottenham"), ("Arsenal", "Chelsea"),
    ("Newcastle", "Sunderland"), ("West Ham", "Tottenham"), ("Crystal Palace", "Brighton"),
    ("West Brom", "Wolves"), ("Aston Villa", "Wolves"), ("Southampton", "Bournemouth"),
    ("Leeds", "Man United"), ("Nott'm Forest", "Leicester"), ("Fulham", "Chelsea"),
    # France
    ("Paris SG", "Marseille"), ("Lyon", "St Etienne"), ("Nice", "Monaco"), ("Lille", "Lens"),
    ("Rennes", "Nantes"), ("Marseille", "Lyon"), ("Bordeaux", "Toulouse"), ("Rennes", "Brest"),
    ("Lorient", "Rennes"), ("Metz", "Nancy"), ("Bastia", "Ajaccio"),
    # Espagne
    ("Real Madrid", "Barcelona"), ("Real Madrid", "Ath Madrid"), ("Barcelona", "Espanol"),
    ("Sevilla", "Betis"), ("Ath Bilbao", "Sociedad"), ("Valencia", "Levante"),
    ("Valencia", "Villarreal"), ("Celta", "La Coruna"), ("Sp Gijon", "Oviedo"),
    ("Getafe", "Leganes"), ("Ath Madrid", "Getafe"), ("Real Madrid", "Vallecano"),
    # Allemagne
    ("Dortmund", "Schalke 04"), ("Bayern Munich", "Dortmund"), ("Hamburg", "Werder Bremen"),
    ("FC Koln", "M'gladbach"), ("Hertha", "Union Berlin"), ("FC Koln", "Leverkusen"),
    ("Bayern Munich", "Nurnberg"), ("Hamburg", "St Pauli"), ("Ein Frankfurt", "Darmstadt"),
    ("Fortuna Dusseldorf", "FC Koln"), ("Schalke 04", "Bochum"),
    # Italie
    ("Inter", "Milan"), ("Roma", "Lazio"), ("Juventus", "Torino"), ("Genoa", "Sampdoria"),
    ("Juventus", "Inter"), ("Verona", "Chievo"), ("Napoli", "Roma"), ("Fiorentina", "Juventus"),
    ("Juventus", "Milan"), ("Bologna", "Fiorentina"),
]
_DERBY_SET = {frozenset(p) for p in DERBIES}

_SIDE_COLS = ["pts", "ppg", "rank", "gd", "gap_title", "gap_4", "gap_5", "gap_releg", "remaining",
              "race_title", "race_europe", "race_releg", "nothing"]
COLUMNS = [f"ctx_{s}_{c}" for s in ("home", "away") for c in _SIDE_COLS] + [
    "ctx_rank_diff", "ctx_pts_diff", "ctx_derby", "ctx_season_progress"]


def _standings_one(tm: pd.DataFrame, n_teams: int, cut_of_date: pd.Series | None = None) -> pd.DataFrame:
    """États pré-match (dates × équipes) pour un (championnat, saison), en format long (dt, team).

    L'état d'une date d agrège les résultats connus (``avail``) STRICTEMENT avant ``cut_of_date[d]``
    (relevé des cotes en mode snapshot ; d lui-même en mode date ou si None). Le calendrier (équipes apparues
    à une date <= d) reste une information pré-match.
    """
    vals = ["pts", "gd", "gf", "played"]
    agg = tm.groupby(["dt", "team"])[vals].sum(min_count=0)
    appear = agg["played"].unstack("team").sort_index().notna()  # (date, équipe) au calendrier
    seen = appear.cumsum(axis=0) > 0  # équipe apparue au calendrier à une date ≤ d
    dates, teams = appear.index, appear.columns
    if "avail" not in tm.columns:
        tm = tm.assign(avail=tm["dt"])
    if cut_of_date is None:
        cut_of_date = pd.Series(dates, index=dates)
    ev = tm.groupby(["avail", "team"])[vals].sum(min_count=0)
    times = np.sort(ev.index.get_level_values("avail").unique().to_numpy())
    k = np.searchsorted(times, cut_of_date.reindex(dates).to_numpy(), side="left")  # résultats connus < cutoff
    st = {}
    for c in vals:
        w = ev[c].unstack("team").reindex(index=times, columns=teams).fillna(0.0).to_numpy()
        cum = np.vstack([np.zeros((1, len(teams))), np.cumsum(w, axis=0)])
        st[c] = pd.DataFrame(cum[k], index=dates, columns=teams).where(seen)  # état AVANT le relevé
    pts = st["pts"].to_numpy()
    score = pts * 1e6 + (st["gd"].to_numpy() + 1000.0) * 1e3 + st["gf"].to_numpy()
    rank = pd.DataFrame(score).rank(axis=1, ascending=False, method="min").to_numpy()
    srt = -np.sort(-np.where(np.isnan(pts), -np.inf, pts), axis=1)  # points décroissants, NaN -> -inf
    srt = np.where(np.isinf(srt), np.nan, srt)
    n_seen = srt.shape[1]

    def at(r: int) -> np.ndarray:
        """Points du club classé r-ième (1 = premier)."""
        if 1 <= r <= n_seen:
            return srt[:, r - 1][:, None]
        return np.full((pts.shape[0], 1), np.nan)

    played = st["played"].to_numpy()
    remaining = np.maximum(2 * (n_teams - 1) - played, 0)
    late = remaining <= LATE_SEASON_GAMES
    reach = RACE_PTS_PER_GAME * remaining

    def race(P: int) -> np.ndarray:
        above = rank <= P
        gap_down = pts - at(P + 1)  # marge sur le premier non qualifié
        gap_up = at(P) - pts        # retard sur la dernière place qualificative
        r = np.where(above, gap_down <= reach, gap_up <= reach)
        return np.where(late & ~np.isnan(pts), r.astype(float), 0.0)

    res = {
        "pts": pts, "ppg": np.where(played > 0, pts / np.where(played > 0, played, 1), np.nan),
        "rank": rank, "gd": st["gd"].to_numpy(),
        "gap_title": at(1) - pts, "gap_4": at(4) - pts, "gap_5": at(5) - pts,
        "gap_releg": pts - at(n_teams - 2), "remaining": np.where(np.isnan(pts), np.nan, remaining),
        "race_title": race(1), "race_europe": race(EUROPE_RANK), "race_releg": race(n_teams - 3),
    }
    res["nothing"] = np.where(late & ~np.isnan(pts),
                              ((res["race_title"] + res["race_europe"] + res["race_releg"]) == 0).astype(float), 0.0)
    idx, cols = st["pts"].index, st["pts"].columns
    long = pd.DataFrame({k: pd.DataFrame(v, index=idx, columns=cols).stack(future_stack=True) for k, v in res.items()})
    long.index.names = ["dt", "team"]
    return long


def compute(df: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    cuts = df[["dt", "cut"]].drop_duplicates()
    assert not cuts["dt"].duplicated().any(), "le cutoff doit ne dépendre que de la date"
    cut_of_date = pd.Series(cuts["cut"].to_numpy(), index=pd.DatetimeIndex(cuts["dt"]))
    parts = []
    for (league, season), g in tm.groupby(["league", "season"], sort=False):
        s = _standings_one(g, n_teams_for(str(league), str(season)), cut_of_date)
        s["league"], s["season"] = league, season
        parts.append(s.reset_index())
    stand = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame(index=df.index)
    for side in ("home", "away"):
        key = pd.DataFrame({"league": df["league"], "season": df["season"], "dt": df["dt"], "team": df[f"{side}_team"]})
        m = key.merge(stand, on=["league", "season", "dt", "team"], how="left")
        for c in _SIDE_COLS:
            out[f"ctx_{side}_{c}"] = m[c].to_numpy(dtype=float)
    out["ctx_rank_diff"] = out["ctx_home_rank"] - out["ctx_away_rank"]
    out["ctx_pts_diff"] = out["ctx_home_pts"] - out["ctx_away_pts"]
    pairs = [frozenset((h, a)) for h, a in zip(df["home_team"], df["away_team"])]
    out["ctx_derby"] = np.array([p in _DERBY_SET for p in pairs], dtype=float)
    n_games = np.array([2 * (n_teams_for(lg, s) - 1) for lg, s in zip(df["league"], df["season"])], dtype=float)
    out["ctx_season_progress"] = (2 * n_games - out["ctx_home_remaining"] - out["ctx_away_remaining"]) / (2 * n_games)
    return out[COLUMNS]
