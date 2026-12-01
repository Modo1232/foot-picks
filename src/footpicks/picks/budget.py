"""Quotas d'API du mode live : calcul AVANT l'appel, refus en cas de dépassement.

* The Odds API : ``odds_api.monthly_budget`` crédits par mois civil (UTC). Coût d'un appel =
  marchés × régions ; ≤ 10 bookmakers nommés = 1 région. Un relevé ``today`` coûte donc
  1 crédit par marché (``picks.live.markets``, h2h seul) et par championnat qui joue ; ``lineups`` relit 1 marché par
  championnat concerné (1 crédit). ``today`` garde une réserve pour les ``lineups`` des jours
  restants du mois (``picks.live.lineups_reserve_per_day``).
* API-Football : ``api_football.daily_budget`` requêtes par jour UTC (compteur ``api_usage``).

``python -m footpicks budget [--check today|lineups|settle]`` affiche le calcul et sort avec le
code 3 si la commande dépasserait le quota (utilisé par les tâches planifiées Windows et GitHub).
"""
from __future__ import annotations

import calendar
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from footpicks.data import usage
from footpicks.data.odds_api import request_cost
from footpicks.picks.state import live_cfg

EXIT_QUOTA = 3


def days_left_in_month(now: datetime) -> int:
    """Jours restants du mois civil UTC, aujourd'hui compris."""
    last = calendar.monthrange(now.year, now.month)[1]
    return last - now.day + 1


def odds_cost_per_league(config: dict[str, Any], markets: list[str] | None = None) -> int:
    lc = live_cfg(config)
    return request_cost(markets or lc.get("markets", ["h2h", "totals"]), None,
                        lc.get("bookmakers") or config["odds_api"].get("bookmakers"))


@dataclass
class OddsStatus:
    used: int
    budget: int
    days_left: int
    reserve: int

    @property
    def remaining(self) -> int:
        return max(self.budget - self.used, 0)

    @property
    def available_for_today(self) -> int:
        """Crédits utilisables par ``today`` sans entamer la réserve des ``lineups``."""
        return max(self.remaining - self.reserve, 0)


def odds_status(con: sqlite3.Connection, config: dict[str, Any], now: datetime | None = None) -> OddsStatus:
    now = now or datetime.now(UTC)
    used = usage.used_this_month(con, "odds_api", now)
    budget = int(config["odds_api"].get("monthly_budget", 450))
    dl = days_left_in_month(now)
    reserve = int(live_cfg(config).get("lineups_reserve_per_day", 2)) * dl
    return OddsStatus(used, budget, dl, reserve)


def affordable_leagues(st: OddsStatus, n_wanted: int, cost_each: int, max_calls: int) -> int:
    """Nombre de championnats dont ``today`` peut relever les cotes (budget, réserve, plafond d'appels)."""
    if cost_each <= 0:
        return min(n_wanted, max_calls)
    return max(0, min(n_wanted, max_calls, st.available_for_today // cost_each))


def af_status(con: sqlite3.Connection, config: dict[str, Any], now: datetime | None = None) -> tuple[int, int]:
    used = usage.used_today(con, "api_football", now or datetime.now(UTC))
    return used, int(config.get("api_football", {}).get("daily_budget", 90))


def monthly_plan(config: dict[str, Any], days: int = 31) -> dict[str, Any]:
    """Projection du coût mensuel au pire (tous les championnats jouent tous les jours)."""
    lc = live_cfg(config)
    n_leagues = len(config["leagues"])
    per_league = odds_cost_per_league(config)
    today = per_league * n_leagues
    max_picks = int(config["picks"]["max_per_day"])
    lineups = max_picks * odds_cost_per_league(config, ["h2h"])  # 1 marché relu par proposition, au pire
    per_day = today + lineups
    worst = per_day * days
    budget = int(config["odds_api"].get("monthly_budget", 450))
    obs_per_day = odds_cost_per_league(config, ["h2h"]) * n_leagues  # observe : h2h, championnats qui jouent
    obs_days = 31 - 9  # mardis et vendredis : observe réutilise le relevé de today (< 6 h, 0 crédit)
    obs_month = obs_per_day * obs_days
    af_per_day = 2 + max_picks + 1  # fixtures?date (cache 3 h : 2 fois au plus) + 1 compo par proposition + résultats
    return {
        "per_league": per_league, "cadence_month_max": 9 * per_day, "today_max": today, "lineups_max": lineups, "per_day_max": per_day,
        "month_worst": worst, "observe_per_day_max": obs_per_day, "observe_month_max": obs_month,
        "cadence_with_observe": 9 * per_day + obs_month, "fits_with_observe": 9 * per_day + obs_month <= budget, "budget": budget, "fits": worst <= budget,
        "reserve_per_day": int(lc.get("lineups_reserve_per_day", 2)),
        "af_per_day_max": af_per_day, "af_budget": int(config.get("api_football", {}).get("daily_budget", 90)),
        "lines": [
            f"today   : {n_leagues} championnats × {per_league} crédit(s) ({len(lc.get('markets', ['h2h', 'totals']))} marché(s) × 1 région"
            " : ≤ 10 bookmakers)"
            f" = {today} crédits/jour au maximum",
            f"lineups : {max_picks} propositions × 1 crédit (1 marché relu) = {lineups} crédits/jour au maximum",
            "settle / report : 0 crédit (résultats football-data)",
            f"pire cas : ({today} + {lineups}) × {days} jours = {worst} crédits/mois ; budget {budget} -> "
            + ("OK" if worst <= budget else "DÉPASSEMENT : today réduit le nombre de championnats"),
            f"cadence GitHub Actions (today mardi + vendredi, docs/TELEGRAM.md) : ≤ 9 relevés/mois × ({today} + "
            f"{lineups}) = {9 * per_day} crédits/mois au maximum",
            f"observe (12:15 chaque jour, sauf mardi/vendredi où il suit today) : ≤ {obs_per_day} crédits/jour "
            f"(h2h, seulement si aucun relevé < 6 h) × {obs_days} jours = {obs_month} ; total cadence "
            f"{9 * per_day} + {obs_month} = {9 * per_day + obs_month} crédits/mois ≤ {budget} -> "
            + ("OK" if 9 * per_day + obs_month <= budget else "DÉPASSEMENT"),
            f"API-Football : ≤ {af_per_day} requêtes/jour (compos + résultats) pour un budget de "
            f"{int(config.get('api_football', {}).get('daily_budget', 90))}/jour",
        ],
    }


def check(command: str, con: sqlite3.Connection, config: dict[str, Any],
          now: datetime | None = None) -> tuple[bool, str]:
    """Refuse (False) si la commande ne peut pas tenir dans le quota."""
    st = odds_status(con, config, now)
    head = f"The Odds API : {st.used}/{st.budget} crédits utilisés ce mois, {st.remaining} restants"
    if command == "today":
        cost = odds_cost_per_league(config)
        if st.available_for_today < cost:
            return False, (f"{head} ; réserve lineups {st.reserve} ({st.days_left} j) -> today REFUSÉ "
                           f"(un championnat coûte {cost} crédits).")
        n = affordable_leagues(st, len(config["leagues"]), cost, 10)
        return True, f"{head} ; today peut relever {n} championnat(s) à {cost} crédits."
    if command == "lineups":
        cost = odds_cost_per_league(config, ["h2h"])
        if st.remaining < cost:
            return False, f"{head} -> lineups REFUSÉ (relecture = {cost} crédit)."
        return True, f"{head} ; lineups : {cost} crédit par championnat relu."
    if command == "observe":
        # jamais bloquant : sans crédit disponible, observe prend les cotes de fixtures.csv (0 crédit)
        cost = odds_cost_per_league(config, ["h2h"])
        n = affordable_leagues(st, len(config["leagues"]), cost, 10)
        if n == 0:
            return True, (f"{head} ; réserve lineups {st.reserve} -> observe : AUCUN relevé, cotes fixtures.csv "
                          "(0 crédit).")
        return True, (f"{head} ; observe : relevés du jour réutilisés s'ils ont < 6 h, sinon ≤ {n} championnat(s) "
                      f"à {cost} crédit (h2h).")
    if command in ("settle", "report", "confirm"):
        return True, f"{head} ; {command} : 0 crédit."
    raise ValueError(f"commande inconnue : {command}")

