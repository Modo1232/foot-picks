"""``python -m footpicks settle`` : règle les propositions et les paris réels.

Résultats : CSV football-data de la saison en cours (gratuit) ; à défaut, API-Football si disponible.
Bankroll fictive = toutes les propositions non annulées (mise proposée, dernière cote proposée) ;
bankroll suivie = paris réellement placés (cote et mise saisies dans ``confirm``).
CLV = log(cote prise / cote équitable de référence), référence = DERNIER relevé avant le coup
d'envoi : Pinnacle sans marge s'il y est, sinon le consensus sans marge (bookmaker proposé exclu) ;
dévigoration ``metrics.devig_method`` (« power »), la même que le backtest (objection 15).
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from footpicks.picks import state
from footpicks.picks.core import eur, num, signed_pct
from footpicks.picks.odds import SEL_OUTCOMES, book_odds, latest_odds, reference_close

log = logging.getLogger("footpicks.picks.settle")

API_MARKET = {"1X2": "h2h", "OU25": "totals"}


def won(selection: str, hg: int, ag: int) -> bool:
    return {"H": hg > ag, "D": hg == ag, "A": hg < ag, "O2.5": hg + ag > 2.5, "U2.5": hg + ag < 2.5}[selection]


def closing_reference(con, pick: pd.Series, config: dict[str, Any] | None = None) -> tuple[float, str]:
    """(cote équitable de référence, source) au dernier relevé AVANT le coup d'envoi."""
    ko = pd.Timestamp(pick["kickoff_utc"])
    ko = ko.tz_convert("UTC") if ko.tzinfo else ko.tz_localize("UTC")
    rows = latest_odds(con, [pick["match_id"]], before_utc=ko.strftime("%Y-%m-%dT%H:%M:%SZ"))
    if rows.empty:
        return float("nan"), ""
    mk = API_MARKET[pick["market"]]
    books = book_odds(rows).get(pick["match_id"], {}).get(mk, {})
    if not books:
        return float("nan"), ""
    p, src = reference_close(books, exclude=pick["bookmaker"], config=config)
    idx = {"H": 0, "D": 1, "A": 2, "Over": 0, "Under": 1}[SEL_OUTCOMES[pick["selection"]][1]]
    if len(p) == 0 or not np.isfinite(p[idx]) or p[idx] <= 0:
        return float("nan"), ""
    return float(1.0 / p[idx]), src


def run_settle(con, config: dict[str, Any], results: pd.DataFrame, now: pd.Timestamp) -> list[str]:
    """``results`` : match_id, fthg, ftag (matchs terminés). Règle tout ce qui peut l'être."""
    res = results.dropna(subset=["fthg", "ftag"]).drop_duplicates("match_id").set_index("match_id")
    todo = state.picks_df(con, "result IS NULL")
    lines: list[str] = []
    for _, p in todo.iterrows():
        ko = pd.to_datetime(p["kickoff_utc"], utc=True)
        if ko + pd.Timedelta(hours=2) > now:
            continue
        if p["match_id"] not in res.index:
            lines.append(f"#{int(p['id'])} {p['home_team']} – {p['away_team']} : résultat pas encore disponible")
            continue
        hg, ag = int(res.at[p["match_id"], "fthg"]), int(res.at[p["match_id"], "ftag"])
        w = won(p["selection"], hg, ag)
        fair, src = closing_reference(con, p, config)
        dec = con.execute("SELECT placed, real_odds, real_stake FROM decisions WHERE pick_id = ?", (int(p["id"]),)).fetchone()
        taken = float(dec[1]) if dec and dec[0] == 1 and dec[1] else float(p["odds_current"])
        clv = float(np.log(taken / fair)) if np.isfinite(fair) else None
        upd: dict[str, Any] = {"result": "gagné" if w else "perdu", "settled_utc": state.utc_iso(now),
                               "clv": clv, "clv_ref": src or None, "fair_close": fair if np.isfinite(fair) else None}
        if p["status"] != "annulée":
            s, o = float(p["stake"]), float(p["odds_current"])
            # non arrondi : même bankroll que le backtest (objection 17)
            upd["profit_fictive"] = s * (o - 1.0) if w else -s
        state.update_pick(con, int(p["id"]), **upd)
        txt = (f"#{int(p['id'])} {p['home_team']} {hg}-{ag} {p['away_team']} : {upd['result']}"
               + (f", fictif {upd['profit_fictive']:+.2f} €".replace(".", ",") if "profit_fictive" in upd else " (annulée)")
               + (f", CLV {signed_pct(clv)} vs {src}" if clv is not None else ", CLV n/d"))
        if dec and dec[0] == 1:
            stake, o = float(dec[2]), float(dec[1])
            pr = round(stake * (o - 1.0) if w else -stake, 2)
            con.execute("UPDATE decisions SET result = ?, profit_real = ?, settled_utc = ? WHERE pick_id = ?",
                        (upd["result"], pr, state.utc_iso(now), int(p["id"])))
            con.commit()
            txt += f", réel {pr:+.2f}".replace(".", ",") + f" € (cote {num(o)})"
        lines.append(txt)
    bk = state.bankrolls(con, config)
    lines.append(f"Bankroll suivie (paris réels) : {eur(bk['real'])} | bankroll fictive : {eur(bk['fictive'])}")
    state.log_run(con, "settle", 0, f"{len(todo)} à régler")
    return lines


def af_results(match_ids: list[str]) -> pd.DataFrame:  # pragma: no cover - réseau
    """Secours API-Football (si disponible) : scores des matchs terminés, 1 requête par date."""
    from footpicks.picks.core import af_available

    ok, _ = af_available()
    if not ok or not match_ids:
        return pd.DataFrame(columns=["match_id", "fthg", "ftag"])
    from footpicks.data import api_football as af

    try:
        client = af.ApiFootballClient()
        for day in sorted({m.split("_")[1] for m in match_ids}):
            af.fetch_day(client, day)
        q = (f"SELECT match_id, home_goals AS fthg, away_goals AS ftag FROM af_fixtures WHERE status IN "
             f"('FT','AET','PEN') AND match_id IN ({', '.join('?' * len(match_ids))})")
        return pd.read_sql_query(q, client.con, params=match_ids)
    except Exception as exc:  # noqa: BLE001
        log.warning("API-Football indisponible pour les résultats : %s", type(exc).__name__)
        return pd.DataFrame(columns=["match_id", "fthg", "ftag"])


def settle_notification(con, config: dict[str, Any], results: pd.DataFrame, now: pd.Timestamp) -> list[str]:
    """Messages Telegram du règlement : propositions réglées À CETTE exécution (+ STOP si atteint)."""
    from footpicks.notify import messages as M
    from footpicks.picks.core import go_no_go

    settled = state.picks_df(con, "settled_utc = ?", (state.utc_iso(now),))
    if settled.empty:
        return []
    dec = {int(r[0]): {"placed": r[1], "profit_real": r[2]}
           for r in con.execute("SELECT pick_id, placed, profit_real FROM decisions").fetchall()}
    res = results.dropna(subset=["fthg", "ftag"]).drop_duplicates("match_id").set_index("match_id")
    scores = {m: f"{int(res.at[m, 'fthg'])}-{int(res.at[m, 'ftag'])}" for m in settled["match_id"] if m in res.index}
    bk = state.bankrolls(con, config)
    gng = go_no_go(state.picks_df(con), config, n_boot=500)
    out = [M.settle_message(settled, dec, bk, gng, scores)]
    stop = float(config["bankroll"]["stop_loss_level"])
    if min(bk["real"], bk["fictive"]) <= stop:
        out.append(M.stop_message(min(bk["real"], bk["fictive"]), stop, gng))
    return [m for m in out if m]


def settle_cli(offline: bool = False,
               notify_fn=None) -> int:  # pragma: no cover - réseau réel
    from datetime import UTC, datetime

    from footpicks.config import load_config
    from footpicks.picks import fixtures

    from footpicks.picks import observe

    config = load_config()
    con = state.connect()
    now = pd.Timestamp(datetime.now(UTC))
    todo = state.picks_df(con, "result IS NULL")
    obs_todo = observe.pending(con, now)
    if todo.empty and obs_todo.empty:
        print("Rien à régler.")
        return 0
    cur = fixtures.refresh_current_season(offline=offline)
    res = cur[["match_id", "fthg", "ftag"]] if not cur.empty else pd.DataFrame(columns=["match_id", "fthg", "ftag"])
    res = res.assign(source="football-data")
    known = set(res.dropna(subset=["fthg", "ftag"])["match_id"])
    missing = list(dict.fromkeys(m for m in [*todo["match_id"], *obs_todo["match_id"]] if m not in known))
    if missing and not offline:
        res = pd.concat([res, af_results(missing).assign(source="API-Football")], ignore_index=True)
    msgs: list[str] = []
    if not todo.empty:
        print("\n".join(run_settle(con, config, res, now)))
        if notify_fn is not None:
            msgs += settle_notification(con, config, res, now)
    # Mode Observation : même source de résultats ; un résultat absent reste en attente (lendemain)
    obs_settled, obs_waiting = observe.settle_observations(con, res, now)
    print(observe.settle_text(obs_settled, obs_waiting, observe.cumulative(con)))
    if notify_fn is not None:
        from footpicks.notify.messages import observation_settle_message
        from footpicks.picks.core import go_no_go

        m = observation_settle_message(obs_settled, obs_waiting, observe.cumulative(con),
                                       go_no_go(state.picks_df(con), config, n_boot=200))
        if m:
            msgs.append(m)
    if msgs and notify_fn is not None and notify_fn(msgs) is False:
        return 5
    return 0
