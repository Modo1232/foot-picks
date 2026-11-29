"""Horloge de l'information : quand les cotes d'ouverture sont relevées, quand un résultat est connu.

Règle documentée (objection 11 de l'auditeur, v1.1) — heure de Londres, comme ``kickoff`` :

* ``info_cutoff`` d'un match = heure du relevé de SES cotes « d'ouverture » football-data :
  - match du vendredi, samedi, dimanche ou lundi -> vendredi 12:00 précédent (le jour même s'il
    tombe un vendredi) ;
  - match du mardi, mercredi ou jeudi -> mardi 12:00 précédent (le jour même s'il tombe un mardi).
  Le cutoff ne dépend que de la DATE du match (tous les matchs d'une même date partagent le même
  cutoff ; propriété utilisée par les features de classement).
* ``result_time`` = instant où le résultat d'un match est réputé connu :
  - saisons >= 1920 (heure de coup d'envoi réelle) : ``kickoff`` + 2 h ;
  - saisons < 1920 (heure forcée à 15:00 dans la base) : prudence, on n'utilise que la date ->
    lendemain 00:00 (donc connu au cutoff ssi date du match < date du cutoff).
* Un match A peut informer un match B ssi ``result_time(A) < info_cutoff(B)`` (strict).

Cas limites : dans la base, aucun match du mardi ou du vendredi ne commence avant 12:30, donc un
match joué le jour d'un relevé n'est jamais connu à ce relevé (même avec l'heure forcée 15:00 des ~7 %
de matchs récents sans heure). Un match du dimanche ne connaît donc ni le samedi ni le vendredi soir ;
un match du lundi non plus ; un match du jeudi ne connaît pas le mercredi. Le calendrier (dates des
matchs, non leurs résultats) reste une information pré-match (features ``rest_``).

Le BACKTEST doit utiliser ``info_cutoff`` pour regrouper les décisions (bankroll de décision = paris
réglés avant le cutoff), au lieu de la date calendaire.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("footpicks.clock")

CUTOFF_HOUR = 12
RESULT_DELAY = pd.Timedelta(hours=2)
KICKOFF_RELIABLE_FROM = 19  # saison "1920" : premier exercice avec l'heure réelle du coup d'envoi

__all__ = ["CUTOFF_HOUR", "RESULT_DELAY", "info_cutoff", "info_cutoff_of_dates", "result_time", "known_before"]


def info_cutoff_of_dates(dates: pd.Series | pd.DatetimeIndex | np.ndarray) -> np.ndarray:
    """Cutoff (datetime64[ns]) pour des dates de match (l'heure éventuelle est ignorée)."""
    d = pd.to_datetime(pd.Series(np.asarray(dates)).astype(str).str[:10]).astype("datetime64[ns]")
    wd = d.dt.weekday.to_numpy()  # lundi = 0
    back = np.where((wd >= 1) & (wd <= 3), wd - 1, (wd - 4) % 7)  # mar-jeu -> mardi ; ven-lun -> vendredi
    out = d.to_numpy() - back.astype("timedelta64[D]") + np.timedelta64(CUTOFF_HOUR, "h")
    return out.astype("datetime64[ns]")


def info_cutoff(matches: pd.DataFrame) -> pd.Series:
    """Heure du relevé des cotes d'ouverture de chaque match (alignée sur ``matches.index``)."""
    return pd.Series(info_cutoff_of_dates(matches["date"]), index=matches.index, name="info_cutoff")


def result_time(matches: pd.DataFrame) -> pd.Series:
    """Instant où le résultat de chaque match est réputé connu (alignée sur ``matches.index``)."""
    d = pd.to_datetime(matches["date"].astype(str).str[:10]).astype("datetime64[ns]")
    by_date = d + pd.Timedelta(days=1)
    if "kickoff" not in matches.columns:
        return by_date.rename("result_time")
    ko = pd.to_datetime(matches["kickoff"], errors="coerce").astype("datetime64[ns]")
    reliable = matches["season"].astype(str).str[:2].astype(int).to_numpy() >= KICKOFF_RELIABLE_FROM
    ok = reliable & ko.notna().to_numpy() & (ko.dt.normalize() == d).to_numpy()
    out = pd.Series(np.where(ok, (ko + RESULT_DELAY).to_numpy(), by_date.to_numpy()), index=matches.index)
    return out.astype("datetime64[ns]").rename("result_time")


def known_before(events: pd.DataFrame, cutoff: pd.Timestamp | np.datetime64) -> np.ndarray:
    """Masque des matchs de ``events`` dont le résultat est connu strictement avant ``cutoff``."""
    return (result_time(events) < pd.Timestamp(cutoff)).to_numpy()
