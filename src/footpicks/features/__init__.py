"""Construction des variables du modèle (features), sans fuite d'information.

API (cf. docs/CONTRAT.md) :
    build_features(matches) -> DataFrame indexé par match_id, colonnes numériques uniquement.

RÈGLE ANTI-FUITE (v1.1, ``mode="snapshot"``, défaut) : la ligne d'un match n'utilise que les
résultats des matchs TERMINÉS avant son ``info_cutoff`` (relevé de ses cotes d'ouverture, voir
``footpicks.clock`` : coup d'envoi + 2 h < cutoff ; avant 1920, date < date du cutoff), plus les
informations pré-match du match lui-même (équipes, championnat, date, cotes d'ouverture) et le
calendrier (dates des matchs). ``mode="date"`` : ancienne règle v1 (dates strictement antérieures).

Groupes (préfixe de colonne = nom du groupe, pour l'ablation) : voir ``FEATURE_GROUPS``.
Les groupes ``mktmove`` (clôture), ``abs`` (blessures / suspensions API-Football, date de
publication inconnue) et ``lineup`` (compo officielle, ~1 h avant le match) sont à part, dans
``LATE_FEATURE_GROUPS`` : ils ne sont ajoutés que si ``include_late=True`` ou demandés dans
``groups`` (scénario « relevé tardif », jour du match ; JAMAIS le scénario principal du vendredi).
``xg`` (v2) : prêt, mais NaN tant qu'Understat est indisponible (non testé).
Pas de groupe ``euro_`` (fatigue de coupe d'Europe) : aucune source de matchs de coupe ; non inventé.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterable

import pandas as pd

from . import absences, context, form, home_away, league, lineup, market, promoted, rest, xg
from ._common import prepare, team_long

log = logging.getLogger("footpicks.features")

FEATURE_GROUPS: dict[str, list[str]] = {
    "ha": list(home_away.COLUMNS),
    "form": list(form.COLUMNS),
    "rest": list(rest.COLUMNS),
    "ctx": list(context.COLUMNS),
    "promo": list(promoted.COLUMNS),
    "lg": list(league.COLUMNS),
    "mkt": list(market.COLUMNS),
    "xg": list(xg.COLUMNS),
}
LATE_FEATURE_GROUPS: dict[str, list[str]] = {
    "mktmove": list(market.MOVE_COLUMNS),
    "abs": list(absences.COLUMNS),
    "lineup": list(lineup.COLUMNS),
}
MARKET_GROUPS: frozenset[str] = frozenset({"mkt", "mktmove"})  # exclus du modèle « sans marché » (v2)

__all__ = ["build_features", "FEATURE_GROUPS", "LATE_FEATURE_GROUPS", "MARKET_GROUPS", "feature_columns"]


def feature_columns(groups: Iterable[str] | None = None) -> list[str]:
    """Colonnes des groupes demandés (tous les groupes par défaut, hors ``mktmove``)."""
    allg = {**FEATURE_GROUPS, **LATE_FEATURE_GROUPS}
    names = list(FEATURE_GROUPS) if groups is None else list(groups)
    return [c for g in names for c in allg[g]]


def build_features(
    matches: pd.DataFrame,
    groups: Iterable[str] | None = None,
    include_late: bool = False,
    form_half_life_days: float = form.FORM_HALF_LIFE_DAYS,
    mode: str = "snapshot",
    af: "absences.AfData | None" = None,
    lineups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Features pré-match de chaque match, indexées par ``match_id`` (même ordre que ``matches``).

    groups : sous-ensemble de ``FEATURE_GROUPS`` / ``LATE_FEATURE_GROUPS`` (défaut : tous les groupes
    du vendredi). include_late : ajoute ``mktmove_``, ``abs_`` et ``lineup_`` (jour du match -> à
    n'utiliser QUE pour un relevé tardif). mode : ``"snapshot"`` (horloge du relevé des cotes, défaut)
    ou ``"date"`` (v1). af / lineups : données API-Football (défaut : lues dans la base).
    """
    t0 = time.perf_counter()
    wanted = list(FEATURE_GROUPS) if groups is None else list(groups)
    unknown = set(wanted) - set(FEATURE_GROUPS) - set(LATE_FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"groupes inconnus : {sorted(unknown)}")
    if include_late:
        wanted += [g for g in LATE_FEATURE_GROUPS if g not in wanted]
    df = prepare(matches, mode=mode)
    tm = team_long(df)
    lgm = league.league_means(df) if {"lg", "ha", "promo"} & set(wanted) else None
    builders = {
        "ha": lambda: home_away.compute(df, tm, lgm),
        "form": lambda: form.compute(df, tm, form_half_life_days),
        "rest": lambda: rest.compute(df, tm),
        "ctx": lambda: context.compute(df, tm),
        "promo": lambda: promoted.compute(df, tm, lgm),
        "lg": lambda: league.compute(df, lgm),
        "mkt": lambda: market.compute(df),
        "mktmove": lambda: market.compute_move(df),
        "xg": lambda: xg.compute(df, tm),
        "abs": lambda: absences.compute(df, af),
        "lineup": lambda: lineup.compute(df, lineups),
    }
    parts = []
    for g in wanted:
        tg = time.perf_counter()
        parts.append(builders[g]())
        log.debug("groupe %s : %.2fs", g, time.perf_counter() - tg)
    out = pd.concat(parts, axis=1).astype(float)
    out.index = pd.Index(df["match_id"].to_numpy(), name="match_id")
    log.info("build_features (%s) : %d matchs, %d colonnes, %.1fs", mode, len(out), out.shape[1], time.perf_counter() - t0)
    return out
