"""``python -m footpicks lineups`` : à lancer 60-75 min avant les coups d'envoi.

Relit les cotes des matchs PROPOSÉS (1 crédit par championnat et marché, budget vérifié avant),
récupère les compositions, puis met à jour ou ANNULE chaque proposition (edge ≤ 0, cote < 1,50, filtre
CLV KO, cote disparue). Chaque proposition est marquée « avant compo » ou « après compo ». Sans
proposition en attente : sortie immédiate, aucun appel.

Ordre des sources de la compo (``combined_lineups``) : Sportmonks si la ligue est couverte CE jour-là par
l'offre (``/leagues``, cache 24 h) et le match apparié de façon sûre ; sinon API-Football s'il n'est pas
suspendu (verrou ``_SUSPENDED.json``) ; sinon « compo : inconnue ».

RÈGLE HONNÊTE : la compo ne change PAS les probabilités (les absences n'ont pas amélioré le modèle en
backtest). Elle est affichée (source, titulaires habituels absents) avec l'avertissement
« ⚠️ titulaire(s) clé(s) absent(s) : vérifie avant de miser ». Elle n'annule une proposition que si
``lineups.cancel_if_key_absent`` vaut true (false par défaut). Aucun pari n'est placé.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.engine import clv_mask
from footpicks.backtest.staking import StakeRules, stake_for
from footpicks.picks import budget, state
from footpicks.picks.core import (
    AF_UNAVAILABLE,
    af_available,
    eur,
    group_bankroll,
    group_of,
    min_acceptable_odds,
    num,
    offered_books,
    signed_pct,
)
from footpicks.picks.odds import SEL_OUTCOMES, SnapshotReport, book_odds, fair_probs, latest_odds

log = logging.getLogger("footpicks.picks.lineups")

API_MARKET = {"1X2": "h2h", "OU25": "totals"}
KEY_ABSENT_WARNING = "⚠️ titulaire(s) clé(s) absent(s) : vérifie avant de miser"
NO_SOURCE = "inconnue (Sportmonks : ligue hors offre ou jeton absent ; API-Football indisponible)"
# Valeur d'une source de compo : (connue ?, texte affiché[, titulaires habituels absents])
LineupResult = tuple


def pending(con, config: dict[str, Any], now: pd.Timestamp, all_today: bool = False) -> pd.DataFrame:
    """Propositions actives non réglées dont le coup d'envoi est dans la fenêtre
    ``picks.live.lineups_window_min`` (minutes) et pas encore relues ; ``all_today`` : toutes celles à venir."""
    p = state.picks_df(con, "status IN ('proposée', 'mise à jour') AND result IS NULL")
    if p.empty:
        return p
    mins = (pd.to_datetime(p["kickoff_utc"], utc=True) - now).dt.total_seconds() / 60
    if all_today:
        return p[mins > 0].reset_index(drop=True)
    lo, hi = (state.live_cfg(config).get("lineups_window_min") or [40, 105])
    return p[(mins >= lo) & (mins <= hi) & p["lineup_checked_utc"].isna()].reset_index(drop=True)


def reevaluate(pick: pd.Series, odds: dict, config: dict[str, Any], bankroll: float) -> dict[str, Any]:
    """Nouvel état d'une proposition avec les dernières cotes (mêmes règles que ``today``)."""
    mk = API_MARKET[pick["market"]]
    books = odds.get(pick["match_id"], {}).get(mk, {})
    idx = {"H": 0, "D": 1, "A": 2, "Over": 0, "Under": 1}[SEL_OUTCOMES[pick["selection"]][1]]
    cand = {b: books[b][idx] for b in offered_books(config) if b in books}
    if not cand:
        return {"status": "annulée", "cancel_reason": "cote Winamax/Betclic disparue"}
    best = max(cand, key=cand.get)
    o = float(cand[best])
    pc = fair_probs(books, exclude=best, config=config)
    p_mkt = float(pc[idx]) if len(pc) else np.nan
    p = float(pick["p_model"])
    edge = p * o - 1.0
    upd = {"bookmaker": best, "odds_current": o, "p_market": p_mkt, "edge": edge, "edge_market": o * p_mkt - 1.0,
           "min_odds": min_acceptable_odds(p, p_mkt, config)}
    pk = config["picks"]
    one = pd.DataFrame([{"odds": o, "p_market": p_mkt}])
    if edge <= float(pk.get("min_edge", 0.0)):
        return upd | {"status": "annulée", "cancel_reason": f"edge {signed_pct(edge)} ≤ 0 à la cote {num(o)}"}
    if o < float(pk["min_odds"]):
        return upd | {"status": "annulée", "cancel_reason": f"cote {num(o)} < {num(float(pk['min_odds']))}"}
    if not bool(clv_mask(one, config)[0]):
        return upd | {"status": "annulée", "cancel_reason": f"filtre CLV KO (cote {num(o)} ≤ marché sans marge + "
                                                            f"{100 * float(pk['clv_filter']['min_market_edge']):.0f} %)"}
    s = min(float(pick["stake"]), stake_for(edge, o, bankroll, StakeRules.from_config(config)))
    if s <= 0:
        return upd | {"status": "annulée", "cancel_reason": "mise Kelly < 0,10 €"}
    return upd | {"status": "mise à jour", "stake": s}


def run_lineups(con, config: dict[str, Any], now: pd.Timestamp, *,
                snapshot_fn: Callable[[str, list[str], int], SnapshotReport] | None,
                lineup_fn: Callable[[pd.DataFrame], dict[int, tuple[bool, str]]] | None = None,
                all_today: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Cœur testable sans réseau. Renvoie (propositions après mise à jour, messages)."""
    pend = pending(con, config, now, all_today)
    if pend.empty:
        return pend, ["Aucune proposition en attente dans la fenêtre : rien à faire (aucun appel d'API)."]
    msgs: list[str] = []
    if snapshot_fn is not None:
        for lg, g in pend.groupby("league"):
            mks = sorted({API_MARKET[m] for m in g["market"]})
            st = budget.odds_status(con, config, now.to_pydatetime())
            cost = budget.odds_cost_per_league(config, mks)
            if st.remaining < cost:
                msgs.append(f"{lg} : relecture refusée (budget : {cost} crédit(s), {st.remaining} restant(s)) ; "
                            "dernière cote connue conservée")
                continue
            rep = snapshot_fn(lg, mks, st.remaining)
            for k, why in rep.refused.items():
                msgs.append(f"{k} : cotes non relues ({why})")
    lineups = lineup_fn(pend) if lineup_fn else {}
    rows = latest_odds(con, pend["match_id"].tolist())
    odds = book_odds(rows) if not rows.empty else {}
    allp = state.picks_df(con)
    for _, p in pend.iterrows():
        bank = group_bankroll(allp, config, group_of(str(p["decision_date"])))  # bankroll du relevé (objection 17)
        upd = reevaluate(p, odds, config, bank)
        res = lineups.get(int(p["id"])) or (False, AF_UNAVAILABLE)
        known, txt = bool(res[0]), str(res[1])
        absent = list(res[2]) if len(res) > 2 and res[2] else []
        upd["lineup"] = txt
        upd["stage"] = "après compo" if known else "avant compo"
        if absent:  # information seulement : les probabilités du modèle ne changent pas
            msgs.append(f"#{int(p['id'])} {p['home_team']} – {p['away_team']} : {KEY_ABSENT_WARNING} "
                        f"({', '.join(absent[:6])})")
            if upd.get("status") != "annulée" and bool((config.get("lineups") or {}).get("cancel_if_key_absent")):
                upd |= {"status": "annulée", "cancel_reason": "titulaire(s) clé(s) absent(s) : "
                        f"{', '.join(absent[:4])} (option lineups.cancel_if_key_absent)"}
        upd["lineup_checked_utc"] = state.utc_iso(now)
        sub = rows[(rows["match_id"] == p["match_id"]) & (rows["bookmaker"] == upd.get("bookmaker", p["bookmaker"]))]
        if not sub.empty:
            upd["snapshot_utc"] = str(sub["snapshot_utc"].max())
        state.update_pick(con, int(p["id"]), **upd)
    state.log_run(con, "lineups", 0, f"{len(pend)} proposition(s) relue(s)")
    ids = tuple(int(i) for i in pend["id"])
    out = state.picks_df(con, f"id IN ({', '.join('?' * len(ids))})", ids)
    return out, msgs


def render(out: pd.DataFrame, msgs: list[str]) -> str:
    from footpicks.picks.today import format_pick

    lines = ["=== foot-picks — mise à jour avant les compos (aucun pari n'est placé par l'outil) ==="]
    lines += [f"- {m}" for m in msgs]
    for _, r in out.iterrows():
        if r["status"] == "annulée":
            lines.append(f"#{int(r['id'])} {r['home_team']} – {r['away_team']} : ANNULÉE ({r['cancel_reason']}). "
                         "Ne pas miser.")
        else:
            lines += format_pick(r)
            lines.append(f"    compo : {r.get('lineup') or 'inconnue'}")
            lines.append(f"    -> toujours valable : mise {eur(float(r['stake']))}, à confirmer avec `python -m footpicks confirm`")
    return "\n".join(lines)


def api_football_lineups(picks: pd.DataFrame) -> dict[int, tuple[bool, str]]:  # pragma: no cover - réseau
    """Compos via API-Football (1 requête `fixtures?date=` + 1 par match), sans contourner le verrou."""
    ok, txt = af_available()
    if not ok:
        return {int(i): (False, txt) for i in picks["id"]}
    from footpicks.data import api_football as af

    out: dict[int, tuple[bool, str]] = {}
    try:
        client = af.ApiFootballClient()
        for day in sorted({str(k)[:10] for k in picks["kickoff_utc"]}):
            af.fetch_day(client, day)
        for _, p in picks.iterrows():
            r = client.con.execute("SELECT fixture_id FROM af_fixtures WHERE match_id = ?", (p["match_id"],)).fetchone()
            if not r:
                out[int(p["id"])] = (False, "inconnue (match non trouvé sur API-Football)")
                continue
            af.fetch_lineups(client, [int(r[0])], ttl=600)
            n = client.con.execute("SELECT n_lineup_players FROM af_fixtures WHERE fixture_id = ?", (r[0],)).fetchone()[0]
            out[int(p["id"])] = ((n or 0) > 0, f"connue ({n} joueurs, API-Football)" if n else "pas encore publiée (API-Football)")
    except Exception as exc:  # noqa: BLE001 - suspension, budget, réseau : mode dégradé
        log.warning("API-Football : %s", type(exc).__name__)
        for i in picks["id"]:
            out.setdefault(int(i), (False, AF_UNAVAILABLE))
    return out


def sportmonks_lineups(picks: pd.DataFrame, config: dict[str, Any], client: Any = None,
                       candidates: Callable[[str], list[str]] | None = None) -> dict[int, LineupResult | None]:
    """Compos Sportmonks des propositions dont la ligue est couverte aujourd'hui. Valeur None (ou absente) :
    pas de réponse Sportmonks pour cette proposition -> la source suivante est essayée. Jamais d'exception."""
    from footpicks.data import sportmonks as sm

    out: dict[int, LineupResult | None] = {}
    try:
        client = client or sm.SportmonksClient(db_path=state.state_path(config), config=config)
        if not client.has_token:
            return out
        codes = sm.accessible_codes(client)
        ids = sm.league_ids(config)
        mine = picks[picks["league"].isin(codes)]
        if mine.empty:
            return out
        fixtures: list[dict] = []
        for day in sorted({str(k)[:10] for k in mine["kickoff_utc"]}):  # jour UTC = jour de /fixtures/date
            fixtures += sm.fixtures_for_date(client, day, leagues=[ids[c] for c in sorted(set(mine["league"]))])
        cands = candidates or (lambda lg: _canonical(client.con, lg, picks))
        for _, p in mine.iterrows():
            f, why = sm.safe_fixture_for(dict(p), fixtures, cands(str(p["league"])), client.aliases_csv)
            if f is None:
                log.warning("Sportmonks, #%s : %s", int(p["id"]), why)
                out[int(p["id"])] = None
                continue
            info = sm.lineup_report(client.con, f, dict(p), config)
            out[int(p["id"])] = (info.known, info.text, info.absent)
    except Exception as exc:  # noqa: BLE001 - jeton refusé, quota, réseau : source suivante
        log.warning("Sportmonks indisponible : %s", type(exc).__name__)
    return out


def _canonical(con, league: str, picks: pd.DataFrame) -> list[str]:
    from footpicks.data.odds_api import canonical_names

    names = canonical_names(con, league)
    if names:
        return names
    g = picks[picks["league"] == league]
    return sorted(set(g["home_team"]) | set(g["away_team"]))


def combined_lineups(picks: pd.DataFrame, config: dict[str, Any], *,
                     sportmonks_fn: Callable[[pd.DataFrame], dict[int, Any]] | None,
                     af_fn: Callable[[pd.DataFrame], dict[int, Any]] | None,
                     af_ok: Callable[[], tuple[bool, str]] = af_available) -> dict[int, LineupResult]:
    """Sportmonks (ligue couverte) -> API-Football (non suspendu) -> « inconnue »."""
    out: dict[int, LineupResult] = {}
    if sportmonks_fn is not None and not picks.empty:
        out.update({int(k): v for k, v in (sportmonks_fn(picks) or {}).items() if v is not None})
    rest = picks[~picks["id"].astype(int).isin(out)]
    if not rest.empty and af_fn is not None and af_ok()[0]:
        out.update({int(k): v for k, v in (af_fn(rest) or {}).items() if v is not None})
    for i in picks["id"]:
        out.setdefault(int(i), (False, NO_SOURCE))
    return out


def lineups_cli(all_today: bool = False, offline: bool = False,
                notify_fn: Callable[[list[str]], bool | None] | None = None) -> int:  # pragma: no cover - réseau réel
    from footpicks.config import load_config
    from footpicks.data.odds_api import OddsApiClient
    from footpicks.picks.odds import take_snapshot

    config = load_config()
    now = pd.Timestamp(datetime.now(UTC))
    con = state.connect()
    if pending(con, config, now, all_today).empty:
        print("Aucune proposition en attente dans la fenêtre : rien à faire (aucun appel d'API).")
        return 0
    client = OddsApiClient(db_path=state.state_path(config))
    client.con.close()
    client.con = con

    def snap(lg: str, markets: list[str], allowed: int) -> SnapshotReport:
        if offline:
            return SnapshotReport(refused={lg: "mode hors ligne"})
        return take_snapshot(client, [lg], config, now, markets=markets, reuse_hours=0, max_calls=1,
                             allowed_credits=allowed)

    def lineup_fn(picks: pd.DataFrame) -> dict[int, LineupResult]:
        return combined_lineups(picks, config, sportmonks_fn=lambda p: sportmonks_lineups(p, config),
                                af_fn=api_football_lineups)

    out, msgs = run_lineups(con, config, now, snapshot_fn=snap, lineup_fn=None if offline else lineup_fn,
                            all_today=all_today)
    print(render(out, msgs))
    if notify_fn is not None:
        from footpicks.notify.messages import lineups_message
        from footpicks.picks.core import go_no_go

        txt = lineups_message(out, go_no_go(state.picks_df(con), config, n_boot=500))
        if txt and notify_fn([txt]) is False:
            return 5
    return 0
