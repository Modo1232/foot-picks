"""Groupe ``rest_`` : repos, enchaînement de matchs, déplacement.

- ``rest_*_days`` : jours depuis le match précédent de l'équipe DANS LES DONNÉES (championnat
  uniquement : aucune donnée de coupes nationales ni européennes -> la fatigue réelle des clubs
  engagés en Europe est sous-estimée). Plafonné à ``REST_CAP_DAYS`` (au-delà = trêve, pas de fatigue).
- ``rest_*_3in8`` : 1 si ce match est le 3e en 8 jours (match courant - avant-avant-dernier ≤ 7 j).
- ``rest_travel_km`` : distance à vol d'oiseau entre les villes des deux stades
  (``stadiums.csv``, coordonnées approximatives à l'échelle de la ville) ; NaN si club absent.
Le calendrier (dates des matchs précédents) est une information pré-match : on utilise aussi les
matchs non encore joués, mais jamais un match du même jour ni postérieur. Ce groupe garde donc
l'horloge par DATE même en mode ``snapshot`` (aucun résultat n'est lu, seulement des dates).
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import asof_window, side_queries

log = logging.getLogger("footpicks.features.rest")

REST_CAP_DAYS = 30.0
STADIUMS_CSV = Path(__file__).with_name("stadiums.csv")

COLUMNS = ["rest_home_days", "rest_away_days", "rest_diff", "rest_home_3in8", "rest_away_3in8",
           "rest_travel_km"]


@lru_cache(maxsize=1)
def load_stadiums() -> pd.DataFrame:
    return pd.read_csv(STADIUMS_CSV).set_index("team")


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def compute(df: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    ev = tm[["team", "dt"]]
    for side in ("home", "away"):
        q = side_queries(df, side)
        st = asof_window(ev, q, ["team"], [])
        days = (q["dt"] - st["last_dt"]).dt.days.to_numpy(dtype=float)
        days2 = (q["dt"] - st["prev_dt"]).dt.days.to_numpy(dtype=float)
        out[f"rest_{side}_days"] = np.minimum(days, REST_CAP_DAYS)
        out[f"rest_{side}_3in8"] = np.where(np.isnan(days2), np.nan, (days2 <= 7).astype(float))
    out["rest_diff"] = out["rest_home_days"] - out["rest_away_days"]
    st = load_stadiums()
    known_h = df["home_team"].isin(st.index)
    known_a = df["away_team"].isin(st.index)
    unknown = sorted(set(df.loc[~known_h, "home_team"]) | set(df.loc[~known_a, "away_team"]))
    if unknown:
        log.warning("clubs sans coordonnées de stade (distance NaN) : %s", unknown)
    lat_h = df["home_team"].map(st["lat"]).to_numpy(dtype=float)
    lon_h = df["home_team"].map(st["lon"]).to_numpy(dtype=float)
    lat_a = df["away_team"].map(st["lat"]).to_numpy(dtype=float)
    lon_a = df["away_team"].map(st["lon"]).to_numpy(dtype=float)
    out["rest_travel_km"] = haversine_km(lat_h, lon_h, lat_a, lon_a)
    return out[COLUMNS]
