"""Briques communes du mode live : candidats, cote mini acceptable, facteurs, go/no-go, API-Football.

Les règles de proposition sont celles du backtest v2 (``footpicks.backtest.engine`` :
``evaluate_day_options`` / ``propose_day``, ``clv_mask``, ``consensus_fair_probs``), réutilisées sans
changement de signature. L'outil ne place jamais de pari.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.engine import CANDIDATE_COLUMNS
from footpicks.backtest.metrics import bootstrap_roi
from footpicks.clock import RESULT_DELAY, info_cutoff_of_dates
from footpicks.config import path_of
from footpicks.picks.odds import ENGINE_MARKET, MARKET_SELECTIONS, SEL_OUTCOMES, book_label, fair_probs
from footpicks.secrets import get_key

PROB_OF = {"H": "p_h", "D": "p_d", "A": "p_a", "O2.5": "p_o25", "U2.5": "p_u25"}
AF_UNAVAILABLE = "inconnue (API-Football indisponible)"


def selection_label(sel: str, home: str, away: str) -> str:
    return {"H": f"Victoire {home} (1)", "D": "Match nul (N)", "A": f"Victoire {away} (2)",
            "O2.5": "Plus de 2,5 buts", "U2.5": "Moins de 2,5 buts"}.get(sel, sel)


def offered_books(config: dict[str, Any]) -> list[str]:
    return list((config["picks"].get("live") or {}).get("bookmakers_offered", ["winamax_fr", "betclic_fr"]))


def live_candidates(events: pd.DataFrame, probs: pd.DataFrame, odds: dict, config: dict[str, Any],
                    prefix: str = "blend_") -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    """Candidats (colonnes ``CANDIDATE_COLUMNS``) : pour chaque (match, sélection), la MEILLEURE cote
    parmi les bookmakers où l'utilisateur mise (Winamax, Betclic) ; ``p_market`` = consensus sans
    marge des AUTRES bookmakers relevés (bookmaker proposé exclu). Infos annexes par clé."""
    rows, side = [], {}
    offered = offered_books(config)
    for ev in events.itertuples(index=False):
        mid = ev.match_id
        if mid not in probs.index or mid not in odds:
            continue
        for market, sels in MARKET_SELECTIONS.items():
            books = odds[mid].get(market, {})
            cand_books = {b: books[b] for b in offered if b in books}
            if not cand_books:
                continue
            for sel in sels:
                k = SEL_OUTCOMES[sel][1]
                idx = {"H": 0, "D": 1, "A": 2, "Over": 0, "Under": 1}[k]
                best = max(cand_books, key=lambda b: cand_books[b][idx])
                o = float(cand_books[best][idx])
                pc = fair_probs(books, exclude=best, config=config)
                p_market = float(pc[idx]) if len(pc) else np.nan
                p_model = float(probs.at[mid, prefix + PROB_OF[sel]])
                if not np.isfinite(p_model):
                    continue
                rows.append({"match_id": mid, "date": mid.split("_")[1], "league": ev.league,
                             "home_team": ev.home_team, "away_team": ev.away_team, "market": ENGINE_MARKET[market],
                             "selection": sel, "p_model": p_model, "odds": o, "p_market": p_market})
                others = sorted(b for b in books if b != best)
                side[(mid, sel)] = {"bookmaker": best, "api_market": market, "consensus_books": others,
                                    "all_offered": {b: float(v[idx]) for b, v in cand_books.items()},
                                    "commence_utc": ev.commence_utc}
    cols = list(CANDIDATE_COLUMNS)
    return (pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)), side


def min_acceptable_odds(p_model: float, p_market: float, config: dict[str, Any]) -> float:
    """Plus petite cote (au centime) qui respecte encore les règles : cote ≥ min_odds, edge modèle >
    min_edge et, si le filtre CLV est actif, cote > 1/p_marché × (1 + min_market_edge)."""
    pk = config["picks"]
    need = [float(pk["min_odds"])]
    strict = [(1.0 + float(pk.get("min_edge", 0.0))) / p_model]
    f = pk.get("clv_filter") or {}
    if f.get("enabled") and np.isfinite(p_market) and p_market > 0:
        strict.append((1.0 + float(f.get("min_market_edge", 0.0))) / p_market)
    x = max(strict)
    c = math.ceil(x * 100 - 1e-9) / 100
    if c <= x + 1e-12:
        c += 0.01
    return round(max(need[0], c), 2)


# --------------------------------------------------------------------------- relevé (objection 17)
# Le live suit la cadence du backtest v2 (``backtest.group_by: cutoff``) : une décision par RELEVÉ
# ``info_cutoff`` (vendredi 12:00 pour les matchs ven.→lun., mardi 12:00 pour mar.→jeu.), plafonds
# de 2 propositions et 4 € par relevé (et non par jour civil), bankroll = initiale + gains des
# propositions dont le résultat est connu AVANT le relevé (coup d'envoi + 2 h < relevé).
# Heure du relevé : 12:00 à Londres (les dates de match football-data / ``match_id`` sont à Londres).
CUTOFF_TZ = "Europe/London"


def group_of(day: str) -> pd.Timestamp:
    """Relevé (``info_cutoff``, naïf, heure de Londres) d'un match joué le jour ``day``."""
    return pd.Timestamp(info_cutoff_of_dates([str(day)[:10]])[0])


def group_cutoff_utc(group: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(group).tz_localize(CUTOFF_TZ).tz_convert("UTC")


def group_days(group: pd.Timestamp) -> list[str]:
    """Dates (Londres) couvertes par un relevé : ven.→lun. (vendredi) ou mar.→jeu. (mardi)."""
    g = pd.Timestamp(group).normalize()
    n = 4 if g.weekday() == 4 else 3
    return [(g + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]


def picks_of_group(picks: pd.DataFrame, group: pd.Timestamp) -> pd.DataFrame:
    """Propositions déjà ÉMISES pour les matchs du relevé (tous statuts, annulées comprises : une
    proposition annulée par ``lineups`` a déjà consommé sa place, comme dans le backtest qui décide une fois)."""
    if picks.empty:
        return picks
    g = pd.to_datetime(info_cutoff_of_dates(picks["decision_date"].astype(str).str[:10]))
    return picks[np.asarray(g == pd.Timestamp(group))]


def group_bankroll(picks: pd.DataFrame, config: dict[str, Any], group: pd.Timestamp) -> float:
    """Bankroll (fictive : toutes les propositions non annulées) au DÉBUT du relevé : seules comptent les
    propositions réglées dont le résultat est connu avant le relevé (coup d'envoi + 2 h < relevé),
    exactement comme ``simulate_rules`` (``result_time < cutoff``)."""
    initial = float(config["bankroll"]["initial"])
    if picks.empty:
        return initial
    s = picks[(picks["status"] != "annulée") & picks["profit_fictive"].notna()]
    if s.empty:
        return initial
    rt = pd.to_datetime(s["kickoff_utc"], utc=True, errors="coerce") + RESULT_DELAY
    # coup d'envoi inconnu : lendemain 00:00 (Londres), comme ``simulate_rules`` sans result_time
    fb = (pd.to_datetime(s["decision_date"].astype(str).str[:10]) + pd.Timedelta(days=1)).dt.tz_localize(CUTOFF_TZ)
    rt = rt.fillna(fb.dt.tz_convert("UTC"))
    return initial + float(s.loc[np.asarray(rt < group_cutoff_utc(group)), "profit_fictive"].astype(float).sum())


def group_caps(picks: pd.DataFrame, config: dict[str, Any], group: pd.Timestamp) -> tuple[int, float, set[str]]:
    """(propositions restantes, mise restante en €, matchs déjà pris) pour le relevé."""
    em = picks_of_group(picks, group)
    n_left = int(config["picks"]["max_per_day"]) - len(em)
    stake_left = float(config["bankroll"]["max_daily_stake"]) - (float(em["stake"].fillna(0).sum()) if not em.empty else 0.0)
    return n_left, round(stake_left, 6), set(em["match_id"]) if not em.empty else set()


def adjusted_config(config: dict[str, Any], n_left: int, stake_left: float) -> dict[str, Any]:
    """Plafonds restants du RELEVÉ (propositions déjà émises pour ce relevé, jours précédents compris)."""
    c = copy.deepcopy(config)
    c["picks"]["max_per_day"] = int(n_left)
    c["bankroll"]["max_daily_stake"] = float(stake_left)
    return c


def factors(mid: str, sel: str, probs: pd.DataFrame, book: str, odds: float, p_market: float,
            consensus_books: list[str], version: str) -> list[str]:
    """Les 3 entrées RÉELLES du mélange pour cette sélection (aucun facteur inventé)."""
    c = PROB_OF[sel]
    r = probs.loc[mid]
    lam = f" ; buts attendus {r.get('dc_lam_h', np.nan):.2f} – {r.get('dc_lam_a', np.nan):.2f}".replace(".", ",")
    pin_src = "Pinnacle" if "pinnacle" in consensus_books else "moyenne des bookmakers relevés"
    gbm_txt = "recalibrage de Dixon-Coles" if version == "v2" else "Dixon-Coles + cotes d'ouverture"
    return [
        f"Dixon-Coles (forces attaque/défense, buts pondérés dans le temps) : {pct(r['dc_' + c])}{lam}",
        f"GBM ({gbm_txt}) : {pct(r['gbm_' + c])}",
        f"Marché sans marge en entrée du modèle ({pin_src}) : {pct(r['pin_' + c])} ; "
        f"consensus hors {book_label(book)} : {pct(p_market)} -> la cote {num(odds)} paie "
        f"{signed_pct(odds * p_market - 1)} au-dessus du marché",
    ]


def af_available() -> tuple[bool, str]:
    """API-Football utilisable ? (verrou de suspension, clé). Ne contourne jamais le verrou."""
    if (path_of("raw") / "api_football" / "_SUSPENDED.json").exists():
        return False, AF_UNAVAILABLE
    if not get_key("API_FOOTBALL_KEY", required=False):
        return False, AF_UNAVAILABLE
    return True, "pas encore publiée (relancer `lineups` 60-75 min avant le coup d'envoi)"


# --------------------------------------------------------------------------- go / no-go
def settled_bets(picks: pd.DataFrame) -> pd.DataFrame:
    """Propositions réglées (bankroll fictive) au format attendu par backtest.metrics."""
    if picks.empty:
        return pd.DataFrame(columns=["date", "stake", "profit", "won", "odds", "clv", "p"])
    s = picks[(picks["status"] != "annulée") & picks["profit_fictive"].notna()].copy()
    return pd.DataFrame({"date": s["decision_date"], "stake": s["stake"].astype(float),
                         "profit": s["profit_fictive"].astype(float), "won": s["result"] == "gagné",
                         "odds": s["odds_current"].astype(float), "clv": s["clv"].astype(float),
                         "p": s["p_model"].astype(float), "league": s["league"], "market": s["market"]})


def go_no_go(picks: pd.DataFrame, config: dict[str, Any], n_boot: int = 2000) -> dict[str, Any]:
    g = config.get("go_no_go", {})
    need_n, need_clv = int(g.get("min_live_picks", 150)), float(g.get("min_mean_clv", 0.01))
    b = settled_bets(picks)
    n = len(b)
    clv = float(b["clv"].dropna().mean()) if n and b["clv"].notna().any() else float("nan")
    lo, hi, _p, _ = bootstrap_roi(b, n_boot=n_boot) if n else (float("nan"), float("nan"), 1.0, None)
    roi = float(b["profit"].sum() / b["stake"].sum()) if n and b["stake"].sum() > 0 else float("nan")
    ok = n >= need_n and np.isfinite(clv) and clv > need_clv and np.isfinite(lo) and lo > 0
    return {"n": n, "need_n": need_n, "clv": clv, "need_clv": need_clv, "roi": roi, "ci_lo": lo, "ci_hi": hi, "go": bool(ok)}


def banner(gng: dict[str, Any]) -> str:
    clv = "n/d" if not np.isfinite(gng["clv"]) else signed_pct(gng["clv"])
    word = "OUI" if gng["go"] else "NON"
    return f"ARGENT RÉEL : {word} ({gng['n']}/{gng['need_n']} propositions suivies, CLV moyenne {clv})"


# --------------------------------------------------------------------------- format
def num(x: float, d: int = 2) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{x:.{d}f}".replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f} %".replace(".", ",")


def signed_pct(x: float, d: int = 1) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{100 * x:+.{d}f} %".replace(".", ",")


def eur(x: float) -> str:
    return f"{x:.2f} €".replace(".", ",")
