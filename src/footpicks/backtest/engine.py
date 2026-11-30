"""Moteur de backtest : candidats, règles de proposition (``propose_day``), simulation de bankroll.

Scénario : la proposition est faite au moment des cotes « d'ouverture » football-data (vendredi /
mardi). ``propose_day`` ne voit QUE des colonnes pré-match (liste blanche ``CANDIDATE_COLUMNS``) ;
les résultats et les cotes de clôture sont dans une table de règlement séparée, utilisée après coup.
L'outil ne place jamais de pari : il simule des PROPOSITIONS.

Règles v2 (config ``picks``) : combinés désactivés par défaut (``combos.enabled``), jamais un simple
et un combiné sur le même MATCH, filtre CLV (``clv_filter`` : la cote doit battre la proba équitable
du marché ``p_market`` de ``min_market_edge``), décisions et bankroll regroupées par relevé
(``info_cutoff``, ``backtest.group_by``) avec règlement de chaque pari après son ``result_time``.
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.metrics import DEFAULT_DEVIG, SENSITIVITY_DEVIG
from footpicks.backtest.staking import StakeRules, floor_stake, stake_for
from footpicks.clock import info_cutoff_of_dates, result_time
from footpicks.markets import devig, double_chance_probs

log = logging.getLogger("footpicks.backtest.engine")

SELECTIONS: list[str] = ["H", "D", "A", "1X", "X2", "12", "O2.5", "U2.5"]
MARKET_OF: dict[str, str] = {"H": "1X2", "D": "1X2", "A": "1X2", "1X": "DC", "X2": "DC", "12": "DC", "O2.5": "OU25", "U2.5": "OU25"}
# Seules colonnes autorisées en entrée de propose_day (aucun résultat, aucune clôture).
# p_market : proba équitable du MARCHÉ à l'ouverture (moyenne sans marge, hors bookmaker proposé si
# possible) ; requise seulement si le filtre CLV est actif.
CANDIDATE_COLUMNS: tuple[str, ...] = ("match_id", "date", "league", "home_team", "away_team", "market", "selection", "p_model", "odds", "p_market")
FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "fthg", "ftag", "ftr", "hthg", "htag", "won", "result", "profit", "clv", "close", "psc_", "pc_", "b365c_", "avgc_",
)

ODDS_SOURCES = ("fr_sim", "b365", "fr_avg")
MODEL_PREFIXES = ("blend_", "dc_", "gbm_")


# --------------------------------------------------------------------------- probabilités / cotes
def _devig_cols(m: pd.DataFrame, cols: list[str], method: str = "proportional") -> np.ndarray:
    if not all(c in m.columns for c in cols):
        return np.full((len(m), len(cols)), np.nan)
    return devig(m[cols].to_numpy(dtype=float), method=method)


def _sel_probs_1x2_ou(p1x2: np.ndarray, pou: np.ndarray) -> np.ndarray:
    """(n,3) 1X2 + (n,2) O/U -> (n,8) dans l'ordre de SELECTIONS (DC = sommes)."""
    dc = double_chance_probs(p1x2)
    return np.column_stack([p1x2, dc, pou])


def reference_probs(m: pd.DataFrame, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Probas de référence sans marge pour la cote simulée + drapeau « référence hors Pinnacle ».

    fr_sim : Pinnacle ouverture seul (sinon NaN = non pariable).
    fr_avg : moyenne du marché (avg_*) sans marge pour TOUS les matchs (variante holdout 2526
    pré-enregistrée par le chef de projet).
    """
    if source == "fr_sim":
        p1 = _devig_cols(m, ["ps_h", "ps_d", "ps_a"])
        pou = _devig_cols(m, ["p_o25", "p_u25"])
        fb = np.zeros((len(m), len(SELECTIONS)), dtype=bool)
    elif source == "fr_avg":
        p1 = _devig_cols(m, ["avg_h", "avg_d", "avg_a"])
        pou = _devig_cols(m, ["avg_o25", "avg_u25"])
        fb = np.ones((len(m), len(SELECTIONS)), dtype=bool)
    else:
        raise ValueError(source)
    return _sel_probs_1x2_ou(p1, pou), fb


def market_fair_probs(m: pd.DataFrame, source: str, method: str = DEFAULT_DEVIG) -> np.ndarray:
    """Proba équitable du MARCHÉ à l'ouverture (n, 8), pour le filtre CLV.

    Référence = moyenne football-data des bookmakers (``avg_*``, ouverture) sans marge ; repli
    Pinnacle ouverture si la moyenne manque. Exclusion du bookmaker proposé : ``fr_sim`` (bookmaker
    simulé) n'est pas dans la moyenne ; Bet365 Y EST et ne peut pas en être retiré (football-data ne
    donne que la moyenne) ; ``fr_avg`` est construite sur cette moyenne : le filtre ne peut alors
    jamais passer. En direct : ``consensus_fair_probs`` (The Odds API, bookmaker proposé exclu).
    Dévigoration : ``method`` (« power » par défaut depuis l'objection 15, comme la CLV).
    """
    avg = _sel_probs_1x2_ou(_devig_cols(m, ["avg_h", "avg_d", "avg_a"], method), _devig_cols(m, ["avg_o25", "avg_u25"], method))
    pin = _sel_probs_1x2_ou(_devig_cols(m, ["ps_h", "ps_d", "ps_a"], method), _devig_cols(m, ["p_o25", "p_u25"], method))
    if source not in ODDS_SOURCES:
        raise ValueError(source)
    return np.where(np.isfinite(avg), avg, pin)


def consensus_fair_probs(odds_by_book: dict[str, list[float]], exclude: str | None = None, method: str = DEFAULT_DEVIG) -> np.ndarray:
    """Usage EN DIRECT : moyenne des probas sans marge de chaque bookmaker d'un marché, en excluant le
    bookmaker proposé (s'il reste au moins un autre bookmaker). Dévigoration « power » par défaut
    (objection 15 : la proportionnelle surestime les outsiders et rendait le filtre trop facile sur
    les cotes longues) ; ``method="proportional"`` pour la sensibilité."""
    books = {k: v for k, v in odds_by_book.items() if v is not None and np.all(np.isfinite(v))}
    others = {k: v for k, v in books.items() if k != exclude} or books
    if not others:
        return np.array([])
    return np.mean([devig(np.asarray(v, dtype=float), method=method) for v in others.values()], axis=0)


def offered_odds(m: pd.DataFrame, source: str, fr_margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Cotes proposées au moment de l'ouverture, (n, 8), NaN si indisponible, + drapeau de repli."""
    if source in ("fr_sim", "fr_avg"):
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


def closing_fair_odds(m: pd.DataFrame, method: str = DEFAULT_DEVIG) -> tuple[np.ndarray, np.ndarray]:
    """Cote équitable de clôture (n, 8) = 1/p Pinnacle clôture sans marge ; repli avgc_* (drapeau).
    Dévigoration « power » par défaut (objection 15) ; « proportional » en sensibilité."""
    p1 = _devig_cols(m, ["psc_h", "psc_d", "psc_a"], method)
    pou = _devig_cols(m, ["pc_o25", "pc_u25"], method)
    a1 = _devig_cols(m, ["avgc_h", "avgc_d", "avgc_a"], method)
    aou = _devig_cols(m, ["avgc_o25", "avgc_u25"], method)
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
    matches: pd.DataFrame, probs: pd.DataFrame, prefix: str, source: str, fr_margin: float, devig_method: str = DEFAULT_DEVIG
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table longue des candidats (pré-match uniquement) et table de règlement séparée.

    Renvoie (candidates[CANDIDATE_COLUMNS + ref_fallback], settle[match_id, selection, won,
    fair_close, fair_close_prop, close_fallback, result_time]). Une ligne par (match, sélection) ayant
    une cote et une proba. ``devig_method`` (« power » par défaut) : dévigoration des MESURES, à savoir
    la proba de marché du filtre CLV (``p_market``) et la cote équitable de clôture (``fair_close``) ;
    ``fair_close_prop`` = même clôture en proportionnelle (sensibilité). La cote FR simulée (Pinnacle
    ouverture proportionnelle + marge) est une règle de simulation, inchangée.
    """
    m = matches.set_index("match_id", drop=False)
    m = m.loc[m.index.isin(probs.index)]
    pr = probs.reindex(m.index)
    odds, ref_fb = offered_odds(m, source, fr_margin)
    pm = model_sel_probs(pr, prefix)
    pmk = market_fair_probs(m, source, devig_method)
    fair, close_fb = closing_fair_odds(m, devig_method)
    fair_prop, _ = closing_fair_odds(m, SENSITIVITY_DEVIG)
    rt = result_time(m) if "season" in m.columns else pd.Series(pd.to_datetime(m["date"].astype(str).str[:10]) + pd.Timedelta(days=1), index=m.index)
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
            "p_market": pmk.ravel(),
            "ref_fallback": ref_fb.ravel(),
            "won": won.ravel(),
            "fair_close": fair.ravel(),
            "fair_close_prop": fair_prop.ravel(),
            "close_fallback": close_fb.ravel(),
            "result_time": np.repeat(rt.to_numpy(), k),
        }
    )
    long = long[np.isfinite(long["odds"]) & np.isfinite(long["p_model"])].reset_index(drop=True)
    long["date"] = long["date"].astype(str)
    cands = long[list(CANDIDATE_COLUMNS) + ["ref_fallback"]].copy()
    settle = long[["match_id", "selection", "won", "fair_close", "fair_close_prop", "close_fallback", "result_time"]].copy()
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
    date: str = ""

    @property
    def edge(self) -> float:
        return self.p_model * self.odds - 1.0


@dataclass(frozen=True)
class Proposal:
    kind: str  # "simple" | "combine"
    legs: tuple[Leg, ...]
    stake: float
    joint_factor: float = 1.0  # combiné : correction de dépendance (≤ 1) issue du test d'indépendance
    warning: str = ""

    @property
    def odds(self) -> float:
        return float(np.prod([lg.odds for lg in self.legs]))

    @property
    def p(self) -> float:
        """Proba du modèle ; combiné : produit (indépendance supposée) × ``joint_factor``."""
        return float(np.prod([lg.p_model for lg in self.legs])) * (self.joint_factor if len(self.legs) > 1 else 1.0)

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

    @property
    def matches(self) -> frozenset[str]:
        return frozenset(lg.match_id for lg in self.legs)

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
    n_clv_rejected: int = 0
    warnings: list[str] = field(default_factory=list)


def _check_columns(candidates: pd.DataFrame) -> None:
    extra = set(candidates.columns) - set(CANDIDATE_COLUMNS) - {"ref_fallback"}
    bad = [c for c in candidates.columns if any(p in c.lower() for p in FORBIDDEN_PATTERNS)]
    if extra or bad:
        raise ValueError(f"propose_day : colonnes interdites ou inconnues {sorted(extra | set(bad))}")


def _rules(config: dict[str, Any]) -> tuple[StakeRules, dict[str, Any]]:
    return StakeRules.from_config(config), config["picks"]


def combos_enabled(config: dict[str, Any]) -> bool:
    """Combinés : désactivés par défaut (v2), activables par ``picks.combos.enabled``."""
    return bool((config["picks"].get("combos") or {}).get("enabled", False))


def combo_joint_factor(config: dict[str, Any]) -> tuple[float, str]:
    """(facteur appliqué au produit des probas, avertissement) d'après le test d'indépendance
    consigné dans ``picks.combos.independence``. Si le test rejette « fréquence observée des deux
    jambes gagnantes = produit des probas du modèle » (``product_rejected``) -> correction
    min(1, joint_ratio) (jamais de hausse) + avertissement ; sinon facteur 1 + avertissement."""
    ind = (config["picks"].get("combos") or {}).get("independence") or {}
    ratio = float(ind.get("joint_ratio", 1.0) or 1.0)
    if ind.get("product_rejected", ind.get("rejected", False)):
        f = min(1.0, ratio)
        return f, f"combiné : produit des probas rejeté sur la validation, proba corrigée × {f:.3f}"
    return 1.0, "combiné : proba = produit des jambes (indépendance non rejetée, non démontrée)"


def clv_mask(candidates: pd.DataFrame, config: dict[str, Any]) -> np.ndarray:
    """Filtre CLV : cote > 1 / p_market × (1 + min_market_edge). Tout vrai si le filtre est inactif ;
    p_market manquante (NaN) -> refus. ValueError si le filtre est actif sans colonne p_market."""
    f = config["picks"].get("clv_filter") or {}
    if not f.get("enabled", False):
        return np.ones(len(candidates), dtype=bool)
    if "p_market" not in candidates.columns:
        raise ValueError("filtre CLV actif : colonne p_market requise")
    pm = candidates["p_market"].to_numpy(float)
    o = candidates["odds"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        need = (1.0 / pm) * (1.0 + float(f.get("min_market_edge", 0.0)))
    return np.isfinite(need) & (pm > 0) & (o > need)


def _apply_daily_cap(props: list[Proposal], rules: StakeRules) -> list[Proposal]:
    """Plafond journalier : les propositions sont prises par EV décroissante ; la dernière est
    tronquée au budget restant (arrondi inférieur à 0,10 €), supprimée si < 0,10 €."""
    out, left = [], rules.max_daily_stake
    for p in sorted(props, key=lambda x: -x.ev):
        s = min(p.stake, floor_stake(left))
        if s > 0:
            out.append(dataclasses.replace(p, stake=s))
            left -= s
    return out


def evaluate_day_options(candidates: pd.DataFrame, bankroll: float, config: dict[str, Any]) -> DayDecision:
    """Évalue les options du jour et choisit celle d'espérance de gain maximale (en €).

    Options : aucune, 1 simple, 2 simples et, si les combinés sont activés, 1 combiné, 1 simple +
    1 combiné (jamais sur le même MATCH). Une jambe doit avoir edge modèle > min_edge ET passer le
    filtre CLV. Égalité d'EV -> option de moindre risque (mise totale la plus faible, puis moins de
    propositions). Plafonds par appel (= par relevé en mode ``cutoff``).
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
    ok_edge = np.isfinite(edge) & (edge > min_edge)
    ok = ok_edge & clv_mask(c, config)
    c = c.loc[ok]
    legs = [Leg(r.match_id, r.selection, r.market, r.league, float(r.odds), float(r.p_model), str(r.date)) for r in c.itertuples(index=False)]
    use_combos = combos_enabled(config)
    jf, jwarn = combo_joint_factor(config)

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
    if use_combos and max_legs >= 2:
        for a, b in itertools.combinations(legs, 2):
            if a.match_id == b.match_id:
                continue
            odds = a.odds * b.odds
            if odds < min_odds:
                continue
            tmp = Proposal("combine", (a, b), 0.0, jf, jwarn)
            s = stake_for(tmp.edge, odds, bankroll, rules, combo=True)
            if s > 0:
                combos.append(Proposal("combine", (a, b), s, jf, jwarn))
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
                if p.matches & q.matches:  # objection 13 : jamais un simple et un combiné sur le même match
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
    chosen = options[choice]
    warns = sorted({p.warning for p in chosen if p.warning})
    for w in warns:
        log.warning(w)
    return DayDecision(
        chosen=chosen,
        option=choice,
        options_ev=evs,
        best_single_ev=singles[0].ev if singles else 0.0,
        best_combo_ev=combos[0].ev if combos else 0.0,
        n_candidates=int(ok.sum()),
        n_clv_rejected=int((ok_edge & ~ok).sum()),
        warnings=warns,
    )


def propose_day(candidates: pd.DataFrame, bankroll: float, config: dict[str, Any]) -> list[Proposal]:
    """Fonction pure : propositions du jour (0 à max_per_day) à partir de candidats PRÉ-MATCH.

    ``candidates`` : colonnes de ``CANDIDATE_COLUMNS`` uniquement (ValueError sinon).
    ``bankroll`` : bankroll courante (avant les matchs du jour). ``config`` : config.yaml.
    """
    return evaluate_day_options(candidates, bankroll, config).chosen


# --------------------------------------------------------------------------- simulation
def _settle_lookup(settle: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float, bool, float]]:
    """(won, cote équitable de clôture [méthode de mesure], repli avgc, cote équitable proportionnelle)."""
    has_prop = "fair_close_prop" in settle.columns
    return {
        (r.match_id, r.selection): (float(r.won), float(r.fair_close), bool(r.close_fallback),
                                    float(r.fair_close_prop) if has_prop else float("nan"))
        for r in settle.itertuples(index=False)
    }


def _result_times(settle: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """result_time par match (colonne ``result_time`` du règlement ; à défaut, lendemain 00:00)."""
    if "result_time" in settle.columns:
        s = settle.drop_duplicates("match_id").set_index("match_id")["result_time"]
        return {k: pd.Timestamp(v) for k, v in s.items()}
    return {}


def _clv(legs: tuple[Leg, ...], look: dict, which: int = 1) -> tuple[float, bool]:
    """CLV = log(cote prise / cote équitable de clôture) ; combiné : somme des jambes.
    ``which`` = 1 : clôture de la méthode de mesure (power) ; 3 : proportionnelle (sensibilité)."""
    v, fb = 0.0, False
    for lg in legs:
        t = look[(lg.match_id, lg.selection)]
        fair, f = t[which], t[2]
        if not np.isfinite(fair):
            return float("nan"), True
        v += float(np.log(lg.odds / fair))
        fb |= f
    return v, fb


def decision_groups(candidates: pd.DataFrame, group_by: str) -> pd.Series:
    """Clé de décision de chaque candidat : ``cutoff`` = horodatage du relevé (info_cutoff, v2) ;
    ``date`` = date calendaire (v1)."""
    if group_by == "cutoff":
        return pd.Series(info_cutoff_of_dates(candidates["date"]), index=candidates.index, name="group")
    if group_by == "date":
        return pd.to_datetime(candidates["date"].astype(str).str[:10]).rename("group")
    raise ValueError(f"group_by inconnu : {group_by!r}")


def simulate_rules(
    candidates: pd.DataFrame, settle: pd.DataFrame, config: dict[str, Any], group_by: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simulation relevé par relevé avec les règles complètes (bankroll suivie, STOP).

    ``group_by`` (défaut ``config.backtest.group_by``, sinon ``cutoff``) :
    * ``cutoff`` (v2) : une décision par relevé (``info_cutoff``) avec tous les matchs de la fenêtre ;
      bankroll de décision = initiale + gains des paris dont le résultat est connu AVANT le relevé
      (``result_time`` < cutoff ; un combiné est réglé au dernier ``result_time`` de ses jambes) ;
    * ``date`` (v1) : une décision par date calendaire, réglée en fin de journée.
    Les plafonds (2 propositions, 4 €) s'appliquent par décision. Renvoie (paris, journal, équité) ;
    ``date`` des paris / du journal / de l'équité = date de la décision (relevé ou jour).
    """
    group_by = group_by or (config.get("backtest") or {}).get("group_by", "cutoff")
    rules = StakeRules.from_config(config)
    look = _settle_lookup(settle)
    rtimes = _result_times(settle)
    stopped = False
    settled_profit = 0.0
    pending: list[tuple[pd.Timestamp, float]] = []  # (instant de règlement, gain)
    bets, journal, equity = [], [], []
    cols = [c for c in CANDIDATE_COLUMNS if c in candidates.columns]
    groups = decision_groups(candidates, group_by)
    for key, day in candidates.groupby(groups, sort=True):
        key = pd.Timestamp(key)
        dlabel = key.strftime("%Y-%m-%d")
        if group_by == "cutoff":
            done = [g for t, g in pending if t < key]
            pending = [(t, g) for t, g in pending if not t < key]
            settled_profit += sum(done)
        else:  # v1 : tout est réglé à la fin de la journée précédente
            settled_profit += sum(g for _, g in pending)
            pending = []
        before = rules.initial + settled_profit
        if not stopped and before <= rules.stop_loss_level:
            stopped = True
            log.info("STOP au relevé %s : bankroll %.2f € ≤ %.2f €", dlabel, before, rules.stop_loss_level)
        if stopped:
            dec = DayDecision([], "STOP", stopped=True)
        else:
            dec = evaluate_day_options(day[cols].reset_index(drop=True), before, config)
        day_profit = 0.0
        for i, p in enumerate(dec.chosen):
            wins = [look[(lg.match_id, lg.selection)][0] for lg in p.legs]
            if any(np.isnan(w) for w in wins):
                raise ValueError(f"résultat manquant pour {p.label()}")
            won = all(w == 1.0 for w in wins)
            profit = p.stake * (p.odds - 1.0) if won else -p.stake
            clv, clv_fb = _clv(p.legs, look)
            clv_prop, _ = _clv(p.legs, look, which=3)
            day_profit += profit
            rt = max(rtimes.get(lg.match_id, pd.Timestamp(lg.date[:10]) + pd.Timedelta(days=1)) for lg in p.legs)
            if group_by == "cutoff" and not rt > key:
                raise ValueError(f"{p.label()} : résultat connu avant le relevé (fuite d'horloge)")
            pending.append((rt, profit))
            bets.append(
                {
                    "date": dlabel,
                    "cutoff": key,
                    "match_date": max(lg.date for lg in p.legs),
                    "result_time": rt,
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
                    "clv_prop": clv_prop,
                    "clv_fallback": clv_fb,
                    "bankroll_before": before,
                }
            )
        after = rules.initial + settled_profit + sum(g for _, g in pending)  # une fois tout réglé
        journal.append(
            {
                "date": dlabel,
                "cutoff": key,
                "option": dec.option,
                "n_candidates": dec.n_candidates,
                "n_clv_rejected": dec.n_clv_rejected,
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
                "bankroll_before": before,
                "bankroll_after": after,
            }
        )
        equity.append({"date": dlabel, "bankroll": after})
    return _bets_df(bets), pd.DataFrame(journal), pd.DataFrame(equity)


def simulate_flat(candidates: pd.DataFrame, settle: pd.DataFrame, config: dict[str, Any], stake: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratégie « à plat » : 1 € sur CHAQUE candidat d'edge > min_edge, de cote ≥ min_odds et
    passant le filtre CLV (s'il est actif), simples uniquement, sans plafond journalier ni STOP.
    Renvoie (paris, équité cumulée)."""
    picks = config["picks"]
    cols = [x for x in CANDIDATE_COLUMNS if x in candidates.columns]
    c = candidates[cols].merge(settle, on=["match_id", "selection"], how="left")
    c["edge"] = c["p_model"] * c["odds"] - 1.0
    c = c[(c["edge"] > float(picks["min_edge"])) & (c["odds"] >= float(picks["min_odds"])) & clv_mask(c, config)].copy()
    if c["won"].isna().any():
        raise ValueError("résultat manquant dans la stratégie à plat")
    c["kind"] = "simple"
    c["stake"] = stake
    c["won"] = c["won"] == 1.0
    c["profit"] = np.where(c["won"], stake * (c["odds"] - 1.0), -stake)
    c["clv"] = np.log(c["odds"] / c["fair_close"])
    c["clv_prop"] = np.log(c["odds"] / c["fair_close_prop"]) if "fair_close_prop" in c.columns else np.nan
    c["clv_fallback"] = c["close_fallback"].astype(bool)
    c["label"] = c["match_id"] + ":" + c["selection"] + "@" + c["odds"].round(2).astype(str)
    c["n_legs"] = 1
    c["ev"] = c["stake"] * c["edge"]
    c = c.sort_values(["date", "match_id", "selection"]).reset_index(drop=True)
    init = float(config["bankroll"]["initial"])
    eq = c.groupby("date")["profit"].sum().cumsum().add(init).rename("bankroll").reset_index()
    return _bets_df(c.to_dict("records")), eq


def _bets_df(rows: list[dict]) -> pd.DataFrame:
    cols = ["date", "kind", "label", "league", "market", "n_legs", "odds", "p_model", "edge", "stake", "ev", "won", "profit", "clv", "clv_prop", "clv_fallback"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    return df
