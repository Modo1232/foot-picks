"""Moteur de backtest : candidats, règles de proposition (``propose_day``), simulation de bankroll.

Scénario : la proposition est faite au moment des cotes « d'ouverture » football-data (vendredi /
mardi). ``propose_day`` ne voit QUE des colonnes pré-match (liste blanche ``CANDIDATE_COLUMNS``) ;
les résultats et les cotes de clôture sont dans une table de règlement séparée, utilisée après coup.
L'outil ne place jamais de pari : il simule des PROPOSITIONS.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.staking import StakeRules, floor_stake, stake_for
from footpicks.markets import devig, double_chance_probs

log = logging.getLogger("footpicks.backtest.engine")

SELECTIONS: list[str] = ["H", "D", "A", "1X", "X2", "12", "O2.5", "U2.5"]
MARKET_OF: dict[str, str] = {"H": "1X2", "D": "1X2", "A": "1X2", "1X": "DC", "X2": "DC", "12": "DC", "O2.5": "OU25", "U2.5": "OU25"}
# Seules colonnes autorisées en entrée de propose_day (aucun résultat, aucune clôture).
CANDIDATE_COLUMNS: tuple[str, ...] = ("match_id", "date", "league", "home_team", "away_team", "market", "selection", "p_model", "odds")
FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "fthg", "ftag", "ftr", "hthg", "htag", "won", "result", "profit", "clv", "close", "psc_", "pc_", "b365c_", "avgc_",
)

ODDS_SOURCES = ("fr_sim", "b365", "fr_avg_fallback")
MODEL_PREFIXES = ("blend_", "dc_", "gbm_")


# --------------------------------------------------------------------------- probabilités / cotes
def _devig_cols(m: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not all(c in m.columns for c in cols):
        return np.full((len(m), len(cols)), np.nan)
    return devig(m[cols].to_numpy(dtype=float))


def _sel_probs_1x2_ou(p1x2: np.ndarray, pou: np.ndarray) -> np.ndarray:
    """(n,3) 1X2 + (n,2) O/U -> (n,8) dans l'ordre de SELECTIONS (DC = sommes)."""
    dc = double_chance_probs(p1x2)
    return np.column_stack([p1x2, dc, pou])


def reference_probs(m: pd.DataFrame, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Probas de référence sans marge pour la cote simulée + drapeau « repli moyenne » par sélection.

    fr_sim : Pinnacle ouverture seul (sinon NaN = non pariable).
    fr_avg_fallback : Pinnacle ouverture, sinon moyenne du marché (avg_*) sans marge (holdout 2526).
    """
    p1 = _devig_cols(m, ["ps_h", "ps_d", "ps_a"])
    pou = _devig_cols(m, ["p_o25", "p_u25"])
    fb = np.zeros((len(m), len(SELECTIONS)), dtype=bool)
    if source == "fr_avg_fallback":
        a1 = _devig_cols(m, ["avg_h", "avg_d", "avg_a"])
        aou = _devig_cols(m, ["avg_o25", "avg_u25"])
        miss1 = np.isnan(p1).any(axis=1)
        missou = np.isnan(pou).any(axis=1)
        p1 = np.where(miss1[:, None], a1, p1)
        pou = np.where(missou[:, None], aou, pou)
        fb[:, :6] = miss1[:, None]
        fb[:, 6:] = missou[:, None]
    elif source != "fr_sim":
        raise ValueError(source)
    return _sel_probs_1x2_ou(p1, pou), fb


def offered_odds(m: pd.DataFrame, source: str, fr_margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Cotes proposées au moment de l'ouverture, (n, 8), NaN si indisponible, + drapeau de repli."""
    if source in ("fr_sim", "fr_avg_fallback"):
        p, fb = reference_probs(m, source)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (p * (1.0 + fr_margin)), fb
    if source == "b365":
        o = np.full((len(m), len(SELECTIONS)), np.nan)
        for j, c in enumerate(["b365_h", "b365_d", "b365_a"]):
            o[:, j] = m[c].to_numpy(dtype=float)
        o[:, 6] = m["b365_o25"].to_numpy(dtype=float)
        o[:, 7] = m["b365_u25"].to_numpy(dtype=float)
        o[~np.isfinite(o) | (o <= 1.0)] = np.nan  # pas de double chance : pas de cotes réelles
        return o, np.zeros_like(o, dtype=bool)
    raise ValueError(f"source de cotes inconnue : {source!r}")


def closing_fair_odds(m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Cote équitable de clôture (n, 8) = 1/p Pinnacle clôture sans marge ; repli avgc_* (drapeau)."""
    p1 = _devig_cols(m, ["psc_h", "psc_d", "psc_a"])
    pou = _devig_cols(m, ["pc_o25", "pc_u25"])
    a1 = _devig_cols(m, ["avgc_h", "avgc_d", "avgc_a"])
    aou = _devig_cols(m, ["avgc_o25", "avgc_u25"])
    miss1 = np.isnan(p1).any(axis=1)
    missou = np.isnan(pou).any(axis=1)
    p1 = np.where(miss1[:, None], a1, p1)
    pou = np.where(missou[:, None], aou, pou)
    fb = np.zeros((len(m), len(SELECTIONS)), dtype=bool)
    fb[:, :6] = miss1[:, None]
    fb[:, 6:] = missou[:, None]
    p = _sel_probs_1x2_ou(p1, pou)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / p, fb


def model_sel_probs(probs: pd.DataFrame, prefix: str) -> np.ndarray:
    p1 = probs[[prefix + "p_h", prefix + "p_d", prefix + "p_a"]].to_numpy(dtype=float)
    pou = probs[[prefix + "p_o25", prefix + "p_u25"]].to_numpy(dtype=float)
    return _sel_probs_1x2_ou(p1, pou)


def outcomes(m: pd.DataFrame) -> np.ndarray:
    """Gagné (1.0) / perdu (0.0) / inconnu (NaN) par sélection, (n, 8)."""
    hg = m["fthg"].to_numpy(dtype=float)
    ag = m["ftag"].to_numpy(dtype=float)
    h, d, a = hg > ag, hg == ag, hg < ag
    o = hg + ag > 2.5
    w = np.column_stack([h, d, a, h | d, d | a, h | a, o, ~o]).astype(float)
    w[np.isnan(hg) | np.isnan(ag)] = np.nan
    return w


def build_candidates(
    matches: pd.DataFrame, probs: pd.DataFrame, prefix: str, source: str, fr_margin: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table longue des candidats (pré-match uniquement) et table de règlement séparée.

    Renvoie (candidates[CANDIDATE_COLUMNS + ref_fallback], settle[match_id, selection, won,
    fair_close, close_fallback]). Une ligne par (match, sélection) ayant une cote et une proba.
    """
    m = matches.set_index("match_id", drop=False)
    m = m.loc[m.index.isin(probs.index)]
    pr = probs.reindex(m.index)
    odds, ref_fb = offered_odds(m, source, fr_margin)
    pm = model_sel_probs(pr, prefix)
    fair, close_fb = closing_fair_odds(m)
    won = outcomes(m)
    n, k = odds.shape
    rep = lambda col: np.repeat(m[col].to_numpy(), k)  # noqa: E731
    long = pd.DataFrame(
        {
            "match_id": rep("match_id"),
            "date": rep("date"),
            "league": rep("league"),
            "home_team": rep("home_team"),
            "away_team": rep("away_team"),
            "market": np.tile([MARKET_OF[s] for s in SELECTIONS], n),
            "selection": np.tile(SELECTIONS, n),
            "p_model": pm.ravel(),
            "odds": odds.ravel(),
            "ref_fallback": ref_fb.ravel(),
            "won": won.ravel(),
            "fair_close": fair.ravel(),
            "close_fallback": close_fb.ravel(),
        }
    )
    long = long[np.isfinite(long["odds"]) & np.isfinite(long["p_model"])].reset_index(drop=True)
    long["date"] = long["date"].astype(str)
    cands = long[list(CANDIDATE_COLUMNS) + ["ref_fallback"]].copy()
    settle = long[["match_id", "selection", "won", "fair_close", "close_fallback"]].copy()
    return cands, settle


# --------------------------------------------------------------------------- règles du jour
@dataclass(frozen=True)
class Leg:
    match_id: str
    selection: str
    market: str
    league: str
    odds: float
    p_model: float

    @property
    def edge(self) -> float:
        return self.p_model * self.odds - 1.0


@dataclass(frozen=True)
class Proposal:
    kind: str  # "simple" | "combine"
    legs: tuple[Leg, ...]
    stake: float

    @property
    def odds(self) -> float:
        return float(np.prod([lg.odds for lg in self.legs]))

    @property
    def p(self) -> float:
        """Proba du modèle ; combiné : produit (indépendance supposée entre matchs)."""
        return float(np.prod([lg.p_model for lg in self.legs]))

    @property
    def edge(self) -> float:
        return self.p * self.odds - 1.0

    @property
    def ev(self) -> float:
        """Espérance de gain en € selon le modèle : mise × edge."""
        return self.stake * self.edge

    @property
    def keys(self) -> frozenset[tuple[str, str]]:
        return frozenset((lg.match_id, lg.selection) for lg in self.legs)

    def label(self) -> str:
        return " + ".join(f"{lg.match_id}:{lg.selection}@{lg.odds:.2f}" for lg in self.legs)


@dataclass
class DayDecision:
    chosen: list[Proposal]
    option: str
    options_ev: dict[str, float] = field(default_factory=dict)
    best_single_ev: float = 0.0
    best_combo_ev: float = 0.0
    n_candidates: int = 0
    stopped: bool = False


def _check_columns(candidates: pd.DataFrame) -> None:
    extra = set(candidates.columns) - set(CANDIDATE_COLUMNS) - {"ref_fallback"}
    bad = [c for c in candidates.columns if any(p in c.lower() for p in FORBIDDEN_PATTERNS)]
    if extra or bad:
        raise ValueError(f"propose_day : colonnes interdites ou inconnues {sorted(extra | set(bad))}")


def _rules(config: dict[str, Any]) -> tuple[StakeRules, dict[str, Any]]:
    return StakeRules.from_config(config), config["picks"]


def _apply_daily_cap(props: list[Proposal], rules: StakeRules) -> list[Proposal]:
    """Plafond journalier : les propositions sont prises par EV décroissante ; la dernière est
    tronquée au budget restant (arrondi inférieur à 0,10 €), supprimée si < 0,10 €."""
    out, left = [], rules.max_daily_stake
    for p in sorted(props, key=lambda x: -x.ev):
        s = min(p.stake, floor_stake(left))
        if s > 0:
            out.append(Proposal(p.kind, p.legs, s))
            left -= s
    return out


def evaluate_day_options(candidates: pd.DataFrame, bankroll: float, config: dict[str, Any]) -> DayDecision:
    """Évalue les options du jour et choisit celle d'espérance de gain maximale (en €).

    Options : aucune, 1 simple, 2 simples, 1 combiné, 1 simple + 1 combiné (sans réutiliser une
    sélection). Égalité d'EV -> option de moindre risque (mise totale la plus faible, puis moins de
    propositions).
    """
    _check_columns(candidates)
    rules, picks = _rules(config)
    min_edge, min_odds = float(picks["min_edge"]), float(picks["min_odds"])
    max_per_day, max_legs = int(picks["max_per_day"]), int(picks["max_combo_legs"])
    if bankroll <= rules.stop_loss_level:
        return DayDecision([], "STOP", stopped=True)
    if candidates.empty:
        return DayDecision([], "aucune")
    c = candidates
    edge = c["p_model"].to_numpy(float) * c["odds"].to_numpy(float) - 1.0
    ok = np.isfinite(edge) & (edge > min_edge)
    c = c.loc[ok]
    legs = [Leg(r.match_id, r.selection, r.market, r.league, float(r.odds), float(r.p_model)) for r in c.itertuples(index=False)]

    # Simples : cote ≥ min_odds, au plus une sélection par match (la meilleure EV en €).
    best_by_match: dict[str, Proposal] = {}
    for lg in legs:
        if lg.odds < min_odds:
            continue
        s = stake_for(lg.edge, lg.odds, bankroll, rules)
        if s <= 0:
            continue
        p = Proposal("simple", (lg,), s)
        cur = best_by_match.get(lg.match_id)
        if cur is None or (p.ev, p.edge) > (cur.ev, cur.edge):
            best_by_match[lg.match_id] = p
    singles = sorted(best_by_match.values(), key=lambda x: (-x.ev, x.stake, x.label()))

    # Combinés : exactement max_legs (=2) sélections de matchs différents, chacune d'edge > 0 seule.
    combos: list[Proposal] = []
    if max_legs >= 2:
        for a, b in itertools.combinations(legs, 2):
            if a.match_id == b.match_id:
                continue
            odds = a.odds * b.odds
            if odds < min_odds:
                continue
            tmp = Proposal("combine", (a, b), 0.0)
            s = stake_for(tmp.edge, odds, bankroll, rules, combo=True)
            if s > 0:
                combos.append(Proposal("combine", (a, b), s))
    combos.sort(key=lambda x: (-x.ev, x.stake, x.label()))

    options: dict[str, list[Proposal]] = {"aucune": []}
    if singles and max_per_day >= 1:
        options["1 simple"] = [singles[0]]
    if len(singles) >= 2 and max_per_day >= 2:
        best = None
        for p, q in itertools.combinations(singles, 2):
            cand = _apply_daily_cap([p, q], rules)
            key = (sum(x.ev for x in cand), -sum(x.stake for x in cand))
            if best is None or key > best[0]:
                best = (key, cand)
        options["2 simples"] = best[1]
    if combos and max_per_day >= 1:
        options["1 combiné"] = [combos[0]]
    if singles and combos and max_per_day >= 2:
        best = None
        for p in singles:
            for q in combos:
                if p.keys & q.keys:
                    continue
                cand = _apply_daily_cap([p, q], rules)
                key = (sum(x.ev for x in cand), -sum(x.stake for x in cand))
                if best is None or key > best[0]:
                    best = (key, cand)
                break  # combos triés par EV : le premier compatible est le meilleur pour ce simple
        if best is not None:
            options["1 simple + 1 combiné"] = best[1]
    options = {k: _apply_daily_cap(v, rules) for k, v in options.items()}
    evs = {k: float(sum(p.ev for p in v)) for k, v in options.items()}
    order = list(options)
    choice = max(order, key=lambda k: (round(evs[k], 12), -round(sum(p.stake for p in options[k]), 6), -len(options[k]), -order.index(k)))
    return DayDecision(
        chosen=options[choice],
        option=choice,
        options_ev=evs,
        best_single_ev=singles[0].ev if singles else 0.0,
        best_combo_ev=combos[0].ev if combos else 0.0,
        n_candidates=int(ok.sum()),
    )


def propose_day(candidates: pd.DataFrame, bankroll: float, config: dict[str, Any]) -> list[Proposal]:
    """Fonction pure : propositions du jour (0 à max_per_day) à partir de candidats PRÉ-MATCH.

    ``candidates`` : colonnes de ``CANDIDATE_COLUMNS`` uniquement (ValueError sinon).
    ``bankroll`` : bankroll courante (avant les matchs du jour). ``config`` : config.yaml.
    """
    return evaluate_day_options(candidates, bankroll, config).chosen


# --------------------------------------------------------------------------- simulation
def _settle_lookup(settle: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float, bool]]:
    return {
        (r.match_id, r.selection): (float(r.won), float(r.fair_close), bool(r.close_fallback))
        for r in settle.itertuples(index=False)
    }


def _clv(legs: tuple[Leg, ...], look: dict) -> tuple[float, bool]:
    """CLV = log(cote prise / cote équitable de clôture) ; combiné : somme des légs."""
    v, fb = 0.0, False
    for lg in legs:
        _, fair, f = look[(lg.match_id, lg.selection)]
        if not np.isfinite(fair):
            return float("nan"), True
        v += float(np.log(lg.odds / fair))
        fb |= f
    return v, fb


def simulate_rules(
    candidates: pd.DataFrame, settle: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simulation jour par jour avec les règles complètes (bankroll suivie, STOP).

    Les paris d'une journée (date calendaire) sont réglés ensemble après la décision ; la bankroll
    utilisée pour décider est celle d'avant la journée. Renvoie (paris, journal des jours, équité).
    """
    rules = StakeRules.from_config(config)
    look = _settle_lookup(settle)
    bankroll, stopped = rules.initial, False
    bets, journal, equity = [], [], []
    cols = list(CANDIDATE_COLUMNS)
    for date, day in candidates.groupby("date", sort=True):
        before = bankroll
        if stopped:
            dec = DayDecision([], "STOP", stopped=True)
        else:
            dec = evaluate_day_options(day[cols].reset_index(drop=True), bankroll, config)
        day_profit = 0.0
        for i, p in enumerate(dec.chosen):
            wins = [look[(lg.match_id, lg.selection)][0] for lg in p.legs]
            if any(np.isnan(w) for w in wins):
                raise ValueError(f"résultat manquant pour {p.label()}")
            won = all(w == 1.0 for w in wins)
            profit = p.stake * (p.odds - 1.0) if won else -p.stake
            clv, clv_fb = _clv(p.legs, look)
            day_profit += profit
            bets.append(
                {
                    "date": date,
                    "order": i,
                    "kind": p.kind,
                    "label": p.label(),
                    "league": p.legs[0].league if len({lg.league for lg in p.legs}) == 1 else "multi",
                    "market": p.legs[0].market if p.kind == "simple" else "combine",
                    "n_legs": len(p.legs),
                    "odds": p.odds,
                    "p_model": p.p,
                    "edge": p.edge,
                    "stake": p.stake,
                    "ev": p.ev,
                    "won": won,
                    "profit": profit,
                    "clv": clv,
                    "clv_fallback": clv_fb,
                    "bankroll_before": before,
                }
            )
        bankroll = before + day_profit
        if not stopped and bankroll <= rules.stop_loss_level:
            stopped = True
            log.info("STOP le %s : bankroll %.2f € ≤ %.2f €", date, bankroll, rules.stop_loss_level)
        journal.append(
            {
                "date": date,
                "option": dec.option,
                "n_candidates": dec.n_candidates,
                "n_props": len(dec.chosen),
                "ev_chosen": sum(p.ev for p in dec.chosen),
                "ev_best_single": dec.best_single_ev,
                "ev_best_combo": dec.best_combo_ev,
                "ev_1_simple": dec.options_ev.get("1 simple", np.nan),
                "ev_2_simples": dec.options_ev.get("2 simples", np.nan),
                "ev_1_combine": dec.options_ev.get("1 combiné", np.nan),
                "ev_simple_combine": dec.options_ev.get("1 simple + 1 combiné", np.nan),
                "stake_day": sum(p.stake for p in dec.chosen),
                "profit_day": day_profit,
                "bankroll_after": bankroll,
            }
        )
        equity.append({"date": date, "bankroll": bankroll})
    return _bets_df(bets), pd.DataFrame(journal), pd.DataFrame(equity)


def simulate_flat(candidates: pd.DataFrame, settle: pd.DataFrame, config: dict[str, Any], stake: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratégie « à plat » : 1 € sur CHAQUE candidat d'edge > min_edge et de cote ≥ min_odds,
    simples uniquement, sans plafond journalier ni STOP. Renvoie (paris, équité cumulée)."""
    picks = config["picks"]
    c = candidates[list(CANDIDATE_COLUMNS)].merge(settle, on=["match_id", "selection"], how="left")
    c["edge"] = c["p_model"] * c["odds"] - 1.0
    c = c[(c["edge"] > float(picks["min_edge"])) & (c["odds"] >= float(picks["min_odds"]))].copy()
    if c["won"].isna().any():
        raise ValueError("résultat manquant dans la stratégie à plat")
    c["kind"] = "simple"
    c["stake"] = stake
    c["won"] = c["won"] == 1.0
    c["profit"] = np.where(c["won"], stake * (c["odds"] - 1.0), -stake)
    c["clv"] = np.log(c["odds"] / c["fair_close"])
    c["clv_fallback"] = c["close_fallback"].astype(bool)
    c["label"] = c["match_id"] + ":" + c["selection"] + "@" + c["odds"].round(2).astype(str)
    c["n_legs"] = 1
    c["ev"] = c["stake"] * c["edge"]
    c = c.sort_values(["date", "match_id", "selection"]).reset_index(drop=True)
    init = float(config["bankroll"]["initial"])
    eq = c.groupby("date")["profit"].sum().cumsum().add(init).rename("bankroll").reset_index()
    return _bets_df(c.to_dict("records")), eq


def _bets_df(rows: list[dict]) -> pd.DataFrame:
    cols = ["date", "kind", "label", "league", "market", "n_legs", "odds", "p_model", "edge", "stake", "ev", "won", "profit", "clv", "clv_fallback"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    return df
