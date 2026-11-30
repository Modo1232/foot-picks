"""``python -m footpicks today`` : relevé des cotes du jour, prédiction, 0 à 2 propositions.

Étapes : (1) championnats qui jouent ce jour (fixtures.csv football-data, gratuit) ; (2) relevé
horodaté The Odds API de ces seuls championnats, coût calculé avant chaque appel, réserve gardée
pour les ``lineups`` ; (3) probas du modèle figé (v2 par défaut) ; (4) règles v2 du backtest
(``evaluate_day_options``) : combinés désactivés, filtre CLV face au consensus sans marge hors
bookmaker proposé, cote ≥ 1,50, Kelly 1/4, 2 €/4 €, STOP à 50 €. L'outil ne place jamais de pari.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from footpicks.backtest.engine import evaluate_day_options
from footpicks.data.leagues import CURRENT_SEASON
from footpicks.picks import budget, state
from footpicks.picks.core import (
    adjusted_config,
    af_available,
    banner,
    eur,
    factors,
    go_no_go,
    live_candidates,
    min_acceptable_odds,
    num,
    pct,
    selection_label,
    signed_pct,
)
from footpicks.picks.odds import SnapshotReport, book_label, book_odds, events_on, latest_odds, model_market_inputs

log = logging.getLogger("footpicks.picks.today")

PARIS = ZoneInfo("Europe/Paris")
NO_BET = "Aucun pari aujourd'hui, mieux vaut ne pas miser"
PRUDENT_WARNING = "taux de réussite élevé ≠ gain"


@dataclass
class TodayResult:
    day: str
    proposals: pd.DataFrame
    earlier: pd.DataFrame
    prudent: list[dict[str, Any]] = field(default_factory=list)
    stopped: bool = False
    bankrolls: dict[str, float] = field(default_factory=dict)
    banner: str = ""
    messages: list[str] = field(default_factory=list)
    snapshot: SnapshotReport | None = None
    n_matches: int = 0
    n_candidates: int = 0
    n_clv_rejected: int = 0
    credits_left: int | None = None


def paris_time(iso_utc: str | None, fmt: str = "%H:%M") -> str:
    if not iso_utc:
        return "?"
    return pd.Timestamp(iso_utc).tz_convert(PARIS).strftime(fmt) if pd.Timestamp(iso_utc).tzinfo else \
        pd.Timestamp(iso_utc).tz_localize("UTC").tz_convert(PARIS).strftime(fmt)


def run_today(con, config: dict[str, Any], day: str, now: pd.Timestamp, *,
              snapshot_fn: Callable[[list[str], int], SnapshotReport] | None,
              leagues_today: dict[str, int] | None,
              predict_fn: Callable[[pd.DataFrame], pd.DataFrame],
              prudent: bool = False, version: str = "v2") -> TodayResult:
    """Cœur testable sans réseau : ``snapshot_fn(leagues, allowed_credits)`` relève les cotes (ou
    None : pas d'appel), ``predict_fn(upcoming)`` renvoie les probas (dc_/gbm_/pin_/blend_)."""
    lc = state.live_cfg(config)
    bk = state.bankrolls(con, config)
    decision_bk = min(bk["real"], bk["fictive"])
    picks_all = state.picks_df(con)
    gng = go_no_go(picks_all, config)
    res = TodayResult(day=day, proposals=pd.DataFrame(), earlier=pd.DataFrame(), bankrolls=bk, banner=banner(gng))
    earlier = picks_all[(picks_all["decision_date"] == day) & picks_all["status"].isin(state.ACTIVE)] \
        if not picks_all.empty else picks_all
    res.earlier = earlier
    stop = float(config["bankroll"]["stop_loss_level"])
    if decision_bk <= stop:
        res.stopped = True
        res.messages.append(f"STOP : bankroll {eur(decision_bk)} ≤ {eur(stop)}. Plus aucune proposition (arrêt définitif).")
        return res

    # (1)-(2) relevé des cotes des championnats qui jouent
    leagues = list(leagues_today) if leagues_today else list(config["leagues"])
    if leagues_today == {}:
        res.messages.append("fixtures.csv : aucun match des 5 championnats ce jour-là (aucun appel The Odds API).")
        leagues = []
    if snapshot_fn is not None and leagues:
        st = budget.odds_status(con, config, now.to_pydatetime())
        res.snapshot = snapshot_fn(leagues, st.available_for_today)
        for lg, why in (res.snapshot.refused or {}).items():
            res.messages.append(f"cotes {lg} non relevées : {why}")
    st = budget.odds_status(con, config, now.to_pydatetime())
    res.credits_left = st.remaining

    rows = latest_odds(con, leagues=leagues or None)
    events = events_on(rows, day)
    if not events.empty:
        events = events[pd.to_datetime(events["commence_utc"], utc=True) > now]
    res.n_matches = len(events)
    if events.empty:
        res.messages.append("Aucun match à venir avec des cotes Winamax/Betclic relevées pour ce jour.")
        return res
    odds = book_odds(rows)

    # (3) modèle
    up = events.copy()
    up["season"] = CURRENT_SEASON
    up["date"] = day
    mk = pd.DataFrame([model_market_inputs(odds, m) for m in up["match_id"]], index=up.index)
    up = pd.concat([up, mk], axis=1)
    probs = predict_fn(up)
    if probs is None or probs.empty:
        res.messages.append("Modèle : aucune proba calculable (historique insuffisant ou équipes inconnues).")
        return res

    # (4) règles v2 avec les plafonds restants de la journée
    cands, side = live_candidates(events, probs, odds, config)
    taken = set(earlier["match_id"]) if not earlier.empty else set()
    cands = cands[~cands["match_id"].isin(taken)]
    n_left = int(config["picks"]["max_per_day"]) - len(earlier)
    stake_left = float(config["bankroll"]["max_daily_stake"]) - float(earlier["stake"].sum() if not earlier.empty else 0)
    chosen = []
    if n_left > 0 and stake_left >= 0.1 and not cands.empty:
        dec = evaluate_day_options(cands, decision_bk, adjusted_config(config, n_left, stake_left))
        res.n_candidates, res.n_clv_rejected = dec.n_candidates, dec.n_clv_rejected
        chosen = dec.chosen
        if dec.stopped:
            res.stopped = True
    lineup_ok, lineup_txt = af_available()
    out = []
    for p in chosen:
        lg = p.legs[0]
        info = side[(lg.match_id, lg.selection)]
        c = cands[(cands["match_id"] == lg.match_id) & (cands["selection"] == lg.selection)].iloc[0]
        p_mkt = float(c["p_market"])
        row = {
            "decision_date": day, "league": lg.league, "match_id": lg.match_id, "home_team": c["home_team"],
            "away_team": c["away_team"], "kickoff_utc": info["commence_utc"], "market": lg.market,
            "selection": lg.selection, "kind": "simple" if p.kind == "simple" else "combiné",
            "bookmaker": info["bookmaker"], "odds_proposed": lg.odds, "odds_current": lg.odds,
            "snapshot_utc": snapshot_of(rows, lg.match_id, info["bookmaker"], info["api_market"]),
            "min_odds": min_acceptable_odds(lg.p_model, p_mkt, config), "p_model": lg.p_model, "p_market": p_mkt,
            "edge": lg.edge, "edge_market": lg.odds * p_mkt - 1.0, "stake": p.stake, "model_version": version,
            "factors": factors(lg.match_id, lg.selection, probs, info["bookmaker"], lg.odds, p_mkt,
                               info["consensus_books"], version),
            "lineup": lineup_txt, "stage": "avant compo", "status": "proposée",
        }
        pid = state.insert_pick(con, row)
        if pid is not None:
            row["id"] = pid
            out.append(row)
    res.proposals = pd.DataFrame(out)
    if prudent:
        proposed = {(r["match_id"], r["selection"]) for r in out}
        if not earlier.empty:
            proposed |= set(zip(earlier["match_id"], earlier["selection"]))
        allc, allside = live_candidates(events, probs, odds, config)
        res.prudent = prudent_list(allc, allside, config, proposed)
    state.log_run(con, "today", res.snapshot.credits if res.snapshot else 0,
                  f"{day}: {len(out)} proposition(s), {res.n_matches} matchs")
    return res


def snapshot_of(rows: pd.DataFrame, mid: str, book: str, market: str) -> str | None:
    r = rows[(rows["match_id"] == mid) & (rows["bookmaker"] == book) & (rows["market"] == market)]
    return None if r.empty else str(r["snapshot_utc"].max())


def prudent_list(cands: pd.DataFrame, side: dict, config: dict[str, Any], proposed: set) -> list[dict[str, Any]]:
    """Sélections à forte probabilité (≥ ``picks.prudent.min_prob``) avec leur EV : INFORMATIF."""
    thr = float((config["picks"].get("prudent") or {}).get("min_prob", 0.75))
    if cands.empty:
        return []
    c = cands[cands["p_model"] >= thr].sort_values("p_model", ascending=False)
    return [{"match_id": r.match_id, "home_team": r.home_team, "away_team": r.away_team, "selection": r.selection,
             "p_model": r.p_model, "odds": r.odds, "bookmaker": side[(r.match_id, r.selection)]["bookmaker"],
             "ev": r.p_model * r.odds - 1.0, "proposed": (r.match_id, r.selection) in proposed}
            for r in c.itertuples(index=False)]


# --------------------------------------------------------------------------- affichage
def format_pick(r: dict[str, Any] | pd.Series) -> list[str]:
    fac = r["factors"]
    if isinstance(fac, str):
        fac = json.loads(fac)
    day_fmt = paris_time(r["kickoff_utc"], "%d/%m %H:%M")
    lines = [
        f"#{int(r['id'])}  {r['league']}  {r['home_team']} – {r['away_team']}   coup d'envoi {day_fmt} (heure de Paris)",
        f"    Pari : {selection_label(r['selection'], r['home_team'], r['away_team'])} — {r['kind']}",
        f"    Bookmaker : {book_label(r['bookmaker'])} — cote relevée {num(r['odds_current'])} "
        f"(relevé de {paris_time(r['snapshot_utc'])}) ; cote mini acceptable {num(r['min_odds'])}",
        f"    Proba {pct(r['p_model'])} | edge {signed_pct(r['edge'])} | edge face au marché {signed_pct(r['edge_market'])}"
        f" (consensus sans marge hors {book_label(r['bookmaker'])} : {pct(r['p_market'])})",
        f"    Mise : {eur(float(r['stake']))}",
        "    Facteurs principaux :",
        *[f"      {i}) {f}" for i, f in enumerate(fac[:3], 1)],
        f"    Compo : {r['lineup']} — proposition {str(r['stage']).upper()}",
    ]
    return lines


def render(res: TodayResult, prudent: bool) -> str:
    out = [f"=== foot-picks — propositions du {res.day} (outil d'aide à la décision : il ne place aucun pari) ===",
           res.banner,
           f"Bankroll suivie (paris réels) : {eur(res.bankrolls.get('real', 0))} | bankroll fictive (toutes les "
           f"propositions) : {eur(res.bankrolls.get('fictive', 0))}"]
    if res.snapshot is not None:
        s = res.snapshot
        done = ", ".join(f"{k} ({v})" for k, v in s.called.items()) or "aucun"
        out.append(f"Relevé The Odds API : {done} ; {s.credits} crédit(s) dépensé(s)"
                   + (f" ; réutilisé : {', '.join(s.reused)}" if s.reused else ""))
    if res.credits_left is not None:
        out.append(f"Crédits The Odds API restants ce mois (budget config) : {res.credits_left}")
    out += [f"- {m}" for m in res.messages]
    if res.stopped:
        out.append("STOP : bankroll à 50 € ou moins. " + NO_BET + ".")
        return "\n".join(out)
    if not res.earlier.empty:
        out.append(f"Déjà proposées plus tôt aujourd'hui ({len(res.earlier)}) :")
        for _, r in res.earlier.iterrows():
            out += format_pick(r)
    if res.proposals.empty:
        if res.earlier.empty:
            out.append(NO_BET + ".")
        else:
            out.append("Aucune nouvelle proposition.")
        if res.n_matches:
            out.append(f"({res.n_matches} matchs examinés ; {res.n_candidates} sélections passaient edge > 0, cote et "
                       f"filtre CLV ; {res.n_clv_rejected} écartées par le filtre CLV.)")
    else:
        out.append(f"{len(res.proposals)} proposition(s) — à vérifier sur Winamax/Betclic puis `python -m footpicks confirm` :")
        for _, r in res.proposals.iterrows():
            out += format_pick(r)
    if prudent:
        out.append(f"--- Mode prudent (informatif, AUCUNE de ces lignes n'est « à miser » sauf si elle figure "
                   f"ci-dessus) : {PRUDENT_WARNING} ---")
        if not res.prudent:
            out.append("Aucune sélection au-dessus du seuil de probabilité.")
        for p in res.prudent[:10]:
            tag = "déjà proposée ci-dessus" if p["proposed"] else ("EV négative : ne pas miser" if p["ev"] <= 0
                                                                   else "ne passe pas les règles : ne pas miser")
            out.append(f"  {p['home_team']} – {p['away_team']} : {selection_label(p['selection'], p['home_team'], p['away_team'])}"
                       f" — proba {pct(p['p_model'])}, cote {num(p['odds'])} ({book_label(p['bookmaker'])}), "
                       f"EV {signed_pct(p['ev'])} — {tag}")
    out.append(res.banner)
    return "\n".join(out)


def today_cli(day: str | None, prudent: bool, version: str, offline: bool = False, max_calls: int | None = None,
              config: dict[str, Any] | None = None) -> int:  # pragma: no cover - réseau réel
    from footpicks.config import load_config
    from footpicks.data.odds_api import OddsApiClient
    from footpicks.picks import fixtures
    from footpicks.picks.model import load_live_model, predict_live
    from footpicks.picks.odds import take_snapshot

    config = config or load_config()
    now = pd.Timestamp(datetime.now(UTC))
    day = day or now.tz_convert(PARIS).strftime("%Y-%m-%d")
    con = state.connect()
    fx = fixtures.load_fixtures(now.strftime("%Y-%m-%d"), offline=offline)
    playing = fixtures.leagues_playing(fx, day) if not fx.empty else None
    client = OddsApiClient(db_path=state.state_path(config))
    client.con.close()
    client.con = con

    def snap(leagues: list[str], allowed: int) -> SnapshotReport:
        if offline:
            return SnapshotReport(refused={lg: "mode hors ligne" for lg in leagues})
        return take_snapshot(client, leagues, config, now, max_calls=max_calls, allowed_credits=allowed)

    history = fixtures.load_history(offline=offline)
    art = load_live_model(version, history)

    def predict(up: pd.DataFrame) -> pd.DataFrame:
        probs, _ = predict_live(art, history, up, now.tz_convert("Europe/London").tz_localize(None))
        return probs

    res = run_today(con, config, day, now, snapshot_fn=snap, leagues_today=playing, predict_fn=predict,
                    prudent=prudent, version=version)
    print(render(res, prudent))
    return 0
