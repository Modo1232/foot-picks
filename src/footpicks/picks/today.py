"""``python -m footpicks today`` : relevé des cotes, prédiction, 0 à 2 propositions PAR RELEVÉ.

Étapes : (1) championnats qui jouent dans la fenêtre du relevé (fixtures.csv football-data, gratuit) ;
(2) relevé horodaté The Odds API de ces seuls championnats, coût calculé avant chaque appel, réserve
gardée pour les ``lineups`` ; (3) noms appariés sûrs uniquement (alias vérifiés, injectivité, calendrier) ;
(4) probas du modèle figé (v2 par défaut) ; (5) règles v2 du backtest (``evaluate_day_options``) avec
la cadence du backtest (objection 17) : une décision par relevé ``info_cutoff`` (ven. 12:00 : ven.→lun. ;
mar. 12:00 : mar.→jeu.), 2 propositions / 4 € par relevé (jours précédents du relevé compris),
bankroll du début du relevé, filtre CLV face au consensus sans marge hors bookmaker proposé (même
dévigoration que le backtest), cote ≥ 1,50, Kelly 1/4, STOP à 50 €. L'outil ne place jamais de pari.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from footpicks.backtest.engine import DayDecision, evaluate_day_options
from footpicks.data.leagues import CURRENT_SEASON
from footpicks.data.odds_api import safe_events
from footpicks.data.team_names import ALIASES_CSV
from footpicks.picks import budget, state
from footpicks.picks.core import (
    adjusted_config,
    af_available,
    banner,
    eur,
    factors,
    go_no_go,
    group_bankroll,
    group_caps,
    group_days,
    group_of,
    live_candidates,
    min_acceptable_odds,
    num,
    pct,
    picks_of_group,
    selection_label,
    signed_pct,
)
from footpicks.picks.odds import SnapshotReport, book_label, book_odds, events_between, latest_odds, model_market_inputs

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
    group: pd.Timestamp | None = None
    gng: dict[str, Any] = field(default_factory=dict)


def paris_time(iso_utc: str | None, fmt: str = "%H:%M") -> str:
    if not iso_utc:
        return "?"
    return pd.Timestamp(iso_utc).tz_convert(PARIS).strftime(fmt) if pd.Timestamp(iso_utc).tzinfo else \
        pd.Timestamp(iso_utc).tz_localize("UTC").tz_convert(PARIS).strftime(fmt)


def run_today(con, config: dict[str, Any], day: str, now: pd.Timestamp, *,
              snapshot_fn: Callable[[list[str], int], SnapshotReport] | None,
              leagues_today: dict[str, int] | None,
              predict_fn: Callable[[pd.DataFrame], pd.DataFrame],
              prudent: bool = False, version: str = "v2",
              calendar: pd.DataFrame | None = None, aliases_csv: Path = ALIASES_CSV) -> TodayResult:
    """Cœur testable sans réseau : ``snapshot_fn(leagues, allowed_credits)`` relève les cotes (ou
    None : pas d'appel), ``predict_fn(upcoming)`` renvoie les probas (dc_/gbm_/pin_/blend_).

    Mêmes règles que le backtest v2 (objection 17) : la décision porte sur les matchs du RELEVÉ du jour
    ``day`` (``info_cutoff`` : ven. 12:00 pour ven.→lun., mar. 12:00 pour mar.→jeu.) encore à venir ;
    plafonds de 2 propositions / 4 € par relevé, propositions des jours précédents du même relevé
    comprises ; bankroll = celle du début du relevé. ``calendar`` (league, date, home_team, away_team) :
    un match absent du calendrier, ou apparié par un alias non vérifié, est écarté (objection 18)."""
    bk = state.bankrolls(con, config)
    picks_all = state.picks_df(con)
    group = group_of(day)
    days = [d for d in group_days(group) if d >= day]
    group_bk = group_bankroll(picks_all, config, group)
    gng = go_no_go(picks_all, config)
    res = TodayResult(day=day, proposals=pd.DataFrame(), earlier=pd.DataFrame(), bankrolls=bk | {"group": group_bk},
                      banner=banner(gng), gng=gng)
    emitted = picks_of_group(picks_all, group)
    res.earlier = emitted[emitted["status"].isin(state.ACTIVE)] if not emitted.empty else emitted
    res.group = group
    stop = float(config["bankroll"]["stop_loss_level"])
    decision_bk = group_bk
    if group_bk <= stop or bk["real"] <= stop:
        res.stopped = True
        res.messages.append(f"STOP : bankroll {eur(min(group_bk, bk['real']))} ≤ {eur(stop)}. Plus aucune proposition "
                            "(arrêt définitif).")
        return res
    n_left, stake_left, taken = group_caps(picks_all, config, group)
    res.messages.append(f"Relevé du {group.strftime('%d/%m %H:%M')} (Londres) : matchs du {days[0] if days else day} "
                        f"au {group_days(group)[-1]} ; {len(emitted)} proposition(s) déjà émise(s) pour ce relevé, "
                        f"bankroll de décision {eur(decision_bk)}.")
    if n_left <= 0 or stake_left < 0.1:
        res.messages.append("Plafonds du relevé atteints (2 propositions / 4 € par relevé) : aucun relevé de cotes, "
                            "aucune nouvelle proposition.")
        return res

    # (1)-(2) relevé des cotes des championnats qui jouent
    leagues = list(leagues_today) if leagues_today else list(config["leagues"])
    if leagues_today == {}:
        res.messages.append("fixtures.csv : aucun match des 5 championnats dans la fenêtre (aucun appel The Odds API).")
        leagues = []
    if snapshot_fn is not None and leagues:
        st = budget.odds_status(con, config, now.to_pydatetime())
        res.snapshot = snapshot_fn(leagues, st.available_for_today)
        for lg, why in (res.snapshot.refused or {}).items():
            res.messages.append(f"cotes {lg} non relevées : {why}")
    st = budget.odds_status(con, config, now.to_pydatetime())
    res.credits_left = st.remaining

    rows = latest_odds(con, leagues=leagues or None)
    if not rows.empty:
        rows = rows[rows["match_id"].str.split("_").str[1].isin(days)]
    rows, dropped = safe_events(rows, calendar, aliases_csv)
    for d in dropped:
        extra = (f" ({d['source_name']} -> {d['canonical']}, à vérifier : python -m footpicks aliases --review)"
                 if d.get("source_name") else "")
        res.messages.append(f"AVERTISSEMENT : {d['match_id']} écarté : {d['raison']}{extra}")
        log.warning("match écarté %s : %s%s", d["match_id"], d["raison"], extra)
    events = events_between(rows, days)
    if not events.empty:
        events = events[pd.to_datetime(events["commence_utc"], utc=True) > now]
    res.n_matches = len(events)
    if events.empty:
        res.messages.append("Aucun match à venir du relevé avec des cotes Winamax/Betclic relevées et un appariement sûr.")
        return res
    odds = book_odds(rows)

    # (3) modèle
    up = events.copy()
    up["season"] = CURRENT_SEASON
    up["date"] = up["match_id"].str.split("_").str[1]
    mk = pd.DataFrame([model_market_inputs(odds, m) for m in up["match_id"]], index=up.index)
    up = pd.concat([up, mk], axis=1)
    probs = predict_fn(up)
    if probs is None or probs.empty:
        res.messages.append("Modèle : aucune proba calculable (historique insuffisant ou équipes inconnues).")
        return res

    # (4) règles v2 avec les plafonds restants du relevé
    cands, side = live_candidates(events, probs, odds, config)
    out, dec = propose(con, config, cands, side, now, version, probs=probs, rows=rows)
    if dec is not None:
        res.n_candidates, res.n_clv_rejected, res.stopped = dec.n_candidates, dec.n_clv_rejected, dec.stopped
    res.proposals = pd.DataFrame(out)
    if prudent:
        proposed = {(r["match_id"], r["selection"]) for r in out}
        if not res.earlier.empty:
            proposed |= set(zip(res.earlier["match_id"], res.earlier["selection"]))
        res.prudent = prudent_list(cands, side, config, proposed)
    state.log_run(con, "today", res.snapshot.credits if res.snapshot else 0,
                  f"{day}: {len(out)} proposition(s), {res.n_matches} matchs, relevé {group:%Y-%m-%d %H:%M}")
    return res


def propose(con, config: dict[str, Any], cands: pd.DataFrame, side: dict, now: pd.Timestamp, version: str = "v2",
            probs: pd.DataFrame | None = None, rows: pd.DataFrame | None = None) -> tuple[list[dict[str, Any]], Any]:
    """Décision du live pour des candidats (colonnes ``CANDIDATE_COLUMNS``) d'UN relevé : plafonds et
    bankroll du relevé, puis ``evaluate_day_options`` du backtest, puis enregistrement. Fonction partagée
    par ``run_today`` et le test d'équivalence live = ``simulate_rules`` (objection 17)."""
    if cands.empty:
        return [], None
    groups = {group_of(d) for d in cands["date"].astype(str)}
    if len(groups) != 1:
        raise ValueError(f"candidats de plusieurs relevés : {sorted(groups)}")
    group = groups.pop()
    picks_all = state.picks_df(con)
    n_left, stake_left, taken = group_caps(picks_all, config, group)
    bank = group_bankroll(picks_all, config, group)
    bk = state.bankrolls(con, config)
    stop = float(config["bankroll"]["stop_loss_level"])
    if bank <= stop or bk["real"] <= stop:
        return [], DayDecision([], "STOP", stopped=True)
    cands = cands[~cands["match_id"].isin(taken)]
    if n_left <= 0 or stake_left < 0.1 or cands.empty:
        return [], None
    dec = evaluate_day_options(cands.reset_index(drop=True), bank, adjusted_config(config, n_left, stake_left))
    _af_ok, lineup_txt = af_available()
    out = []
    for p in dec.chosen:
        lg = p.legs[0]
        info = side.get((lg.match_id, lg.selection), {})
        c = cands[(cands["match_id"] == lg.match_id) & (cands["selection"] == lg.selection)].iloc[0]
        p_mkt = float(c["p_market"])
        book = info.get("bookmaker", "")
        row = {
            "decision_date": str(lg.date)[:10], "league": lg.league, "match_id": lg.match_id,
            "home_team": c["home_team"], "away_team": c["away_team"], "kickoff_utc": info.get("commence_utc"),
            "market": lg.market, "selection": lg.selection, "kind": "simple" if p.kind == "simple" else "combiné",
            "bookmaker": book, "odds_proposed": lg.odds, "odds_current": lg.odds,
            "snapshot_utc": snapshot_of(rows, lg.match_id, book, info.get("api_market", "h2h")) if rows is not None else None,
            "min_odds": min_acceptable_odds(lg.p_model, p_mkt, config), "p_model": lg.p_model, "p_market": p_mkt,
            "edge": lg.edge, "edge_market": lg.odds * p_mkt - 1.0, "stake": p.stake, "model_version": version,
            "factors": (factors(lg.match_id, lg.selection, probs, book, lg.odds, p_mkt, info.get("consensus_books", []),
                                version) if probs is not None else []),
            "lineup": lineup_txt, "stage": "avant compo", "status": "proposée",
        }
        pid = state.insert_pick(con, row)
        if pid is not None:
            row["id"] = pid
            out.append(row)
    return out, dec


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
        out.append(f"Déjà proposées pour ce relevé ({len(res.earlier)}) :")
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
              config: dict[str, Any] | None = None,
              notify_fn: Callable[[list[str]], bool | None] | None = None) -> int:  # pragma: no cover - réseau réel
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
    days = [d for d in group_days(group_of(day)) if d >= day]
    playing = None
    if not fx.empty:
        playing = {}
        for d in days:
            for lg, n in fixtures.leagues_playing(fx, d).items():
                playing[lg] = playing.get(lg, 0) + n
        playing = dict(sorted(playing.items(), key=lambda kv: -kv[1]))
    calendar = fixtures.calendar(fx, con)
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
                    prudent=prudent, version=version, calendar=calendar)
    print(render(res, prudent))
    state.log_run(con, "today:done", 0, day)  # repère de la garde horaire (scripts/schedule_guard.py)
    if notify_fn is not None:
        from footpicks.notify.messages import today_messages

        if notify_fn(today_messages(res, config, prudent)) is False:
            return 5
    return 0
