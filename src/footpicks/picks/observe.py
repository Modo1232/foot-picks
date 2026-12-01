"""``python -m footpicks observe`` : MODE OBSERVATION — ce que le modèle prédit sur les matchs du jour,
puis, le soir, si c'était juste. **Aucune mise** : ce n'est ni une proposition ni un conseil de pari.

* Matchs du jour (heure de Paris), 5 championnats : ``fixtures.csv`` de football-data (gratuit) et
  relevés The Odds API déjà en base (``odds_snapshots``), appariement sûr seulement (``safe_events``).
* Modèle live figé (v2 par défaut) : probas 1/N/2 et favori du modèle.
* Marché : consensus sans marge (``metrics.devig_method``, « power »), cotes Winamax/Betclic comprises si
  relevées ; à défaut, moyenne des cotes de ``fixtures.csv`` (gratuite), même dévigoration.
* Coût The Odds API : les relevés du jour déjà en base sont réutilisés. Un nouveau relevé (h2h, 1 crédit par
  championnat) n'est fait QUE pour les championnats qui jouent aujourd'hui et dont aucun relevé n'a moins de
  ``REUSE_HOURS`` heures, dans la limite du budget (compteur unique, réserve lineups gardée). Si le budget
  l'interdit : cotes de ``fixtures.csv`` (0 crédit).
* Table ``observations`` (clé unique jour + match, sans doublon), réglée par ``settle`` (football-data,
  API-Football en secours) ; un résultat non publié reste en attente jusqu'au lendemain.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from footpicks.backtest.engine import consensus_fair_probs
from footpicks.backtest.metrics import devig_method
from footpicks.data.leagues import CURRENT_SEASON
from footpicks.data.odds_api import safe_events
from footpicks.data.team_names import ALIASES_CSV
from footpicks.markets import devig
from footpicks.picks import budget, state
from footpicks.picks.odds import SnapshotReport, book_odds, last_snapshot_time, latest_odds, model_market_inputs

log = logging.getLogger("footpicks.picks.observe")

PARIS = ZoneInfo("Europe/Paris")
LONDON = ZoneInfo("Europe/London")
REUSE_HOURS = 6.0
MIN_SAMPLE = 100
GIVE_UP_DAYS = 4          # résultat toujours absent après 4 jours (match reporté) : sorti du cumul
OUTCOMES = ("H", "D", "A")
NO_MATCH = "Pas de match aujourd'hui dans les 5 championnats"
DO_NOT_BET = "ne pas miser"
SMALL_SAMPLE = "échantillon trop petit pour conclure"


@dataclass
class ObserveResult:
    day: str
    rows: pd.DataFrame
    messages: list[str] = field(default_factory=list)
    snapshot: SnapshotReport | None = None
    refreshed: list[str] = field(default_factory=list)
    reused: dict[str, str] = field(default_factory=dict)
    fallback_fixtures: bool = False
    picks: dict[str, list[int]] = field(default_factory=dict)
    not_observed: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- outils
def _utc(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")


def paris_day(iso_utc: Any) -> str:
    return _utc(iso_utc).tz_convert(PARIS).strftime("%Y-%m-%d")


def paris_hm(iso_utc: Any) -> str:
    if iso_utc is None or str(iso_utc) in ("", "None", "nan"):
        return "?"
    return _utc(iso_utc).tz_convert(PARIS).strftime("%H:%M")


def favorite_of(p: Any) -> str | None:
    a = np.asarray(p, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        return None
    return OUTCOMES[int(np.argmax(a))]


def outcome_of(hg: int, ag: int) -> str:
    return "H" if hg > ag else ("A" if hg < ag else "D")


def favorite_name(fav: str | None, home: str, away: str) -> str:
    return {"H": home, "D": "Nul", "A": away}.get(fav or "", "n/d")


# --------------------------------------------------------------------------- matchs du jour
def fixtures_on(fx: pd.DataFrame | None, day: str) -> pd.DataFrame:
    """Matchs de ``fixtures.csv`` dont le coup d'envoi (heure de Londres) tombe le jour ``day`` à Paris."""
    cols = ["match_id", "league", "home_team", "away_team", "kickoff_utc"]
    if fx is None or fx.empty:
        return pd.DataFrame(columns=cols)
    f = fx.copy()
    ko = pd.to_datetime(f["kickoff"], errors="coerce")
    ko = ko.fillna(pd.to_datetime(f["date"], errors="coerce") + pd.Timedelta(hours=15))
    utc = ko.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    f["kickoff_utc"] = utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    f = f[utc.dt.tz_convert(PARIS).dt.strftime("%Y-%m-%d") == day]
    return f.reset_index(drop=True)


def latest_fixtures_cache(raw_dir: Path) -> Path | None:
    files = sorted((raw_dir / "football_data" / "fixtures").glob("fixtures_*.csv"))
    return files[-1] if files else None


def snapshot_rows_on(con: sqlite3.Connection, day: str, now: pd.Timestamp, calendar: pd.DataFrame | None,
                     aliases_csv: Path = ALIASES_CSV) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Dernier relevé h2h (avant ``now``) des matchs joués le jour ``day`` à Paris, appariements sûrs."""
    rows = latest_odds(con, before_utc=state.utc_iso(now))
    if rows.empty:
        return rows, []
    rows = rows[rows["market"] == "h2h"]
    rows = rows[rows["commence_utc"].map(lambda s: paris_day(s) if s else "") == day]
    return safe_events(rows, calendar, aliases_csv)


# --------------------------------------------------------------------------- cœur testable
def run_observe(con: sqlite3.Connection, config: dict[str, Any], day: str, now: pd.Timestamp, *,
                fixtures_today: pd.DataFrame | None,
                snapshot_fn: Callable[[list[str], int], SnapshotReport] | None,
                predict_fn: Callable[[pd.DataFrame], pd.DataFrame],
                calendar: pd.DataFrame | None = None, version: str = "v2",
                aliases_csv: Path = ALIASES_CSV, reuse_hours: float = REUSE_HOURS) -> ObserveResult:
    """Sans réseau : ``snapshot_fn(championnats, crédits autorisés)`` (ou None) relève les cotes,
    ``predict_fn(upcoming)`` renvoie les probas (colonnes ``blend_p_h`` …)."""
    res = ObserveResult(day=day, rows=pd.DataFrame())
    fxd = fixtures_on(fixtures_today, day) if fixtures_today is not None else pd.DataFrame()
    rows, dropped = snapshot_rows_on(con, day, now, calendar, aliases_csv)
    leagues = sorted(set(fxd.get("league", pd.Series(dtype=str))) | set(rows.get("league", pd.Series(dtype=str))))

    # (1) relevé The Odds API seulement si nécessaire
    stale = []
    for lg in leagues:
        last = last_snapshot_time(con, lg, ["h2h"])
        if last and (now - _utc(last)) < pd.Timedelta(hours=reuse_hours):
            res.reused[lg] = last
        else:
            stale.append(lg)
    if stale:
        st = budget.odds_status(con, config, now.to_pydatetime())
        cost = budget.odds_cost_per_league(config, ["h2h"])
        if snapshot_fn is None:
            res.fallback_fixtures = True
            res.messages.append(f"aucun relevé de moins de {reuse_hours:g} h pour {', '.join(stale)} : "
                                "dernier relevé en base s'il existe, sinon cotes de fixtures.csv (0 crédit)")
        elif st.available_for_today < cost:
            res.fallback_fixtures = True
            res.messages.append(f"budget The Odds API ({st.used}/{st.budget}, réserve lineups {st.reserve}) : "
                                "aucun nouveau relevé, dernier relevé en base s'il existe, sinon cotes de fixtures.csv (0 crédit)")
        else:
            res.snapshot = snapshot_fn(stale, st.available_for_today)
            res.refreshed = sorted(res.snapshot.called)
            for lg, why in (res.snapshot.refused or {}).items():
                res.fallback_fixtures = True
                res.messages.append(f"cotes {lg} non relevées ({why}) : dernier relevé en base s'il existe, sinon cotes de fixtures.csv (0 crédit)")
            rows, dropped = snapshot_rows_on(con, day, now, calendar, aliases_csv)

    for d in dropped:  # appariement non sûr (objection 18) : relevé ignoré, comme pour today
        res.messages.append(f"relevé écarté pour {d['match_id']} : {d['raison']}")
    # (2) liste des matchs : relevés (heure exacte) puis fixtures.csv
    matches: dict[str, dict[str, Any]] = {}
    if not rows.empty:
        for r in rows.drop_duplicates("match_id").itertuples(index=False):
            matches[r.match_id] = {"match_id": r.match_id, "league": r.league, "home_team": r.home_team,
                                   "away_team": r.away_team, "kickoff_utc": state.utc_iso(r.commence_utc)}
    fx_by_id = {r["match_id"]: r for r in fxd.to_dict("records")} if not fxd.empty else {}
    for m, r in fx_by_id.items():
        matches.setdefault(m, {k: r[k] for k in ("match_id", "league", "home_team", "away_team", "kickoff_utc")})
    if not matches:
        res.messages.append(NO_MATCH)
        _attach_existing(con, res)
        return res
    odds = book_odds(rows) if not rows.empty else {}
    method = devig_method(config)

    # (3) marché + entrées marché du modèle
    recs = []
    for m, info in sorted(matches.items(), key=lambda kv: (kv[1]["kickoff_utc"] or "", kv[0])):
        books = odds.get(m, {}).get("h2h", {})
        rec = dict(info, market_source=None, market_books=None, odds_json=None, snapshot_utc=None,
                   m_h=np.nan, m_d=np.nan, m_a=np.nan)
        mk = {c: np.nan for c in ("ps_h", "ps_d", "ps_a", "p_o25", "p_u25", "avg_h", "avg_d", "avg_a",
                                  "avg_o25", "avg_u25")}
        if books:
            p = consensus_fair_probs(books, exclude=None, method=method)
            rec.update(m_h=p[0], m_d=p[1], m_a=p[2], market_source="The Odds API",
                       market_books=",".join(sorted(books)),
                       odds_json=json.dumps({b: books[b] for b in ("winamax_fr", "betclic_fr") if b in books}),
                       snapshot_utc=str(rows[rows["match_id"] == m]["snapshot_utc"].max()))
            mk = model_market_inputs(odds, m)
        elif m in fx_by_id:
            f = fx_by_id[m]
            avg = np.array([f.get("avg_h"), f.get("avg_d"), f.get("avg_a")], dtype=float)
            if np.all(np.isfinite(avg)) and np.all(avg > 1.0):
                p = devig(avg, method=method)
                rec.update(m_h=p[0], m_d=p[1], m_a=p[2], market_source="fixtures.csv (moyenne)")
            for c in mk:
                v = f.get(c)
                mk[c] = float(v) if v is not None and pd.notna(v) else np.nan
        rec.update(mk)
        recs.append(rec)
    up = pd.DataFrame(recs)
    up["season"] = CURRENT_SEASON
    up["date"] = up["match_id"].str.split("_").str[1]

    # (4) modèle
    probs = predict_fn(up)
    created = state.utc_iso(now)
    for rec in recs:
        m = rec["match_id"]
        if probs is None or probs.empty or m not in probs.index:
            res.not_observed.append(f"{rec['home_team']} – {rec['away_team']}")
            continue
        p = np.array([probs.at[m, "blend_p_h"], probs.at[m, "blend_p_d"], probs.at[m, "blend_p_a"]], dtype=float)
        if not np.all(np.isfinite(p)):
            res.not_observed.append(f"{rec['home_team']} – {rec['away_team']}")
            continue
        mkt = np.array([rec["m_h"], rec["m_d"], rec["m_a"]], dtype=float)
        row = {"obs_date": day, "match_id": m, "created_utc": created, "league": rec["league"],
               "home_team": rec["home_team"], "away_team": rec["away_team"], "kickoff_utc": rec["kickoff_utc"],
               "model_version": version, "p_h": float(p[0]), "p_d": float(p[1]), "p_a": float(p[2]),
               "favorite": favorite_of(p),
               "m_h": _f(mkt[0]), "m_d": _f(mkt[1]), "m_a": _f(mkt[2]), "market_favorite": favorite_of(mkt),
               "market_source": rec["market_source"], "market_books": rec["market_books"],
               "odds_json": rec["odds_json"], "snapshot_utc": rec["snapshot_utc"]}
        insert_observation(con, row)
    if res.not_observed:
        res.messages.append("modèle sans proba (équipe inconnue ou historique insuffisant) : "
                            + ", ".join(res.not_observed))
    _attach_existing(con, res)
    state.log_run(con, "observe", res.snapshot.credits if res.snapshot else 0, f"{day}: {len(res.rows)} observation(s)")
    return res


def _f(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _attach_existing(con: sqlite3.Connection, res: ObserveResult) -> None:
    res.rows = observations_df(con, "obs_date = ?", (res.day,))
    if res.rows.empty:
        return
    ids = list(res.rows["match_id"])
    picks = state.picks_df(con, f"match_id IN ({', '.join('?' * len(ids))})", tuple(ids))
    for r in picks.itertuples(index=False):
        res.picks.setdefault(r.match_id, []).append(int(r.id))


def insert_observation(con: sqlite3.Connection, row: dict[str, Any]) -> bool:
    """INSERT OR IGNORE : clé unique (jour, match). False si l'observation existait déjà (jamais réécrite)."""
    cols = list(row)
    cur = con.execute(f"INSERT OR IGNORE INTO observations ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                      [row[c] for c in cols])
    con.commit()
    return cur.rowcount == 1


def observations_df(con: sqlite3.Connection, where: str = "1=1", params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM observations WHERE {where} ORDER BY kickoff_utc, id", con, params=params)


# --------------------------------------------------------------------------- règlement (settle)
def pending(con: sqlite3.Connection, now: pd.Timestamp | None = None) -> pd.DataFrame:
    df = observations_df(con, "result IS NULL")
    if now is None or df.empty:
        return df
    ko = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df[ko + pd.Timedelta(hours=2) <= now]


def settle_observations(con: sqlite3.Connection, results: pd.DataFrame, now: pd.Timestamp,
                        source: str = "football-data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Règle les observations terminées (coup d'envoi + 2 h). ``results`` : match_id, fthg, ftag
    (+ ``source`` facultative). Renvoie (réglées à cette exécution, encore en attente)."""
    res = results.dropna(subset=["fthg", "ftag"]).drop_duplicates("match_id").set_index("match_id") \
        if results is not None and not results.empty else pd.DataFrame(columns=["fthg", "ftag"])
    todo = pending(con, now)
    stamp = state.utc_iso(now)
    waiting = []
    for _, o in todo.iterrows():
        m = o["match_id"]
        if m not in res.index:
            if _utc(o["kickoff_utc"]) + pd.Timedelta(days=GIVE_UP_DAYS) < now:
                con.execute("UPDATE observations SET result = 'n/d', settled_utc = ? WHERE id = ?", (stamp, int(o["id"])))
            else:
                waiting.append(int(o["id"]))
            continue
        hg, ag = int(res.at[m, "fthg"]), int(res.at[m, "ftag"])
        out = outcome_of(hg, ag)
        k = OUTCOMES.index(out)
        pm = [o["p_h"], o["p_d"], o["p_a"]][k]
        pk = [o["m_h"], o["m_d"], o["m_a"]][k]
        has_mkt = o["market_favorite"] is not None and pd.notna(pk)
        src = str(res.at[m, "source"]) if "source" in res.columns and pd.notna(res.at[m, "source"]) else source
        con.execute("UPDATE observations SET fthg=?, ftag=?, result=?, result_source=?, settled_utc=?, model_ok=?, "
                    "market_ok=?, ll_model=?, ll_market=? WHERE id = ?",
                    (hg, ag, out, src, stamp, int(o["favorite"] == out),
                     int(o["market_favorite"] == out) if has_mkt else None,
                     float(-np.log(max(float(pm), 1e-12))),
                     float(-np.log(max(float(pk), 1e-12))) if has_mkt else None, int(o["id"])))
    con.commit()
    settled = observations_df(con, "settled_utc = ? AND result != 'n/d'", (stamp,))
    still = observations_df(con, f"id IN ({', '.join('?' * len(waiting))})", tuple(waiting)) if waiting \
        else observations_df(con, "0")
    return settled, still


def cumulative(con: sqlite3.Connection) -> dict[str, Any]:
    """Cumul depuis le début : favori juste (modèle, marché) et log loss moyenne sur les mêmes matchs."""
    d = observations_df(con, "result IN ('H', 'D', 'A')")
    n = len(d)
    mk = d[d["market_ok"].notna()] if n else d
    both = d[d["ll_market"].notna()] if n else d
    return {
        "n": n, "model_ok": int(d["model_ok"].sum()) if n else 0,
        "n_market": len(mk), "market_ok": int(mk["market_ok"].sum()) if len(mk) else 0,
        "n_ll": len(both),
        "ll_model": float(both["ll_model"].mean()) if len(both) else float("nan"),
        "ll_market": float(both["ll_market"].mean()) if len(both) else float("nan"),
        "ll_model_all": float(d["ll_model"].mean()) if n else float("nan"),
        "small": n < MIN_SAMPLE,
    }


def cumulative_lines(cum: dict[str, Any]) -> list[str]:
    from footpicks.picks.core import num

    n = cum["n"]
    if n == 0:
        return ["Cumul : aucune observation réglée pour l'instant.", f"{SMALL_SAMPLE.capitalize()} (0 match)."]
    z = round(100 * cum["model_ok"] / n)
    lines = [f"Cumul depuis le début : favori du modèle juste {cum['model_ok']}/{n} ({z} %) — "
             f"favori du marché juste {cum['market_ok']}/{cum['n_market']}"]
    if cum["n_ll"]:
        better = "modèle" if cum["ll_model"] < cum["ll_market"] else "marché"
        lines.append(f"Log loss moyenne sur {cum['n_ll']} match(s) : modèle {num(cum['ll_model'], 3)} · marché "
                     f"{num(cum['ll_market'], 3)} (plus bas = mieux ; avantage {better})")
    else:
        lines.append(f"Log loss moyenne du modèle : {num(cum['ll_model_all'], 3)} (marché n/d)")
    if cum["small"]:
        lines.append(f"{SMALL_SAMPLE.capitalize()} ({n} match(s) < {MIN_SAMPLE}).")
    return lines


def settle_text(settled: pd.DataFrame, waiting: pd.DataFrame, cum: dict[str, Any]) -> str:
    out = ["--- Bilan observation (aucune mise) ---"]
    for _, r in settled.iterrows():
        out.append(f"{'✅' if int(r['model_ok']) == 1 else '❌'} {r['home_team']} {int(r['fthg'])}-{int(r['ftag'])} "
                   f"{r['away_team']} · favori du modèle : {favorite_name(r['favorite'], r['home_team'], r['away_team'])}")
    for _, r in waiting.iterrows():
        out.append(f"⏳ {r['home_team']} – {r['away_team']} : résultat pas encore publié (en attente)")
    return "\n".join(out + cumulative_lines(cum))


# --------------------------------------------------------------------------- affichage console
def match_line(r: Any, pick_ids: list[int] | None = None, html: bool = False) -> str:
    """« Lens – Lyon 21:00 · modèle 1 48 % / N 27 % / 2 25 % · marché 45/28/27 · favori : Lens »."""
    r = dict(r)
    p = [r["p_h"], r["p_d"], r["p_a"]]
    mk = [r.get("m_h"), r.get("m_d"), r.get("m_a")]
    mtxt = "/".join(f"{round(100 * float(x))}" for x in mk) if all(x is not None and pd.notna(x) for x in mk) else "n/d"
    line = (f"{r['home_team']} – {r['away_team']} {paris_hm(r.get('kickoff_utc'))} · modèle 1 {round(100 * p[0])} % / "
            f"N {round(100 * p[1])} % / 2 {round(100 * p[2])} % · marché {mtxt} · favori : "
            f"{favorite_name(r.get('favorite'), r['home_team'], r['away_team'])}")
    fav = r.get("favorite")
    if mtxt != "n/d" and fav in OUTCOMES:
        k = OUTCOMES.index(fav)
        gap = round(100 * (float(p[k]) - float(mk[k])))
        line += f" (écart {gap:+d} pts)"
    if pick_ids:
        line += " " + " ".join(f"(proposition #{i} envoyée séparément)" for i in pick_ids)
    return line


def render(res: ObserveResult) -> str:
    out = [f"=== foot-picks — OBSERVATION du {res.day} : {DO_NOT_BET.upper()} (aucune proposition, aucun pari) ==="]
    if res.snapshot is not None:
        out.append(f"Relevé The Odds API : {', '.join(res.refreshed) or 'aucun'} ; {res.snapshot.credits} crédit(s)")
    if res.reused:
        out.append("Relevés réutilisés (0 crédit) : " + ", ".join(f"{k} ({v})" for k, v in res.reused.items()))
    out += [f"- {m}" for m in res.messages if m != NO_MATCH]
    if res.rows.empty:
        out.append(NO_MATCH + ".")
        return "\n".join(out)
    for _, r in res.rows.iterrows():
        out.append(match_line(r, res.picks.get(r["match_id"])))
        books = json.loads(r["odds_json"]) if r.get("odds_json") else {}
        extra = " ; ".join(f"{k.split('_')[0].capitalize()} {'/'.join(f'{o:.2f}' for o in v)}" for k, v in books.items())
        out.append(f"    marché : {r['market_source'] or 'n/d'}" + (f" ; {extra}" if extra else ""))
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI
def observe_cli(day: str | None, version: str, offline: bool = False, max_calls: int | None = None,
                config: dict[str, Any] | None = None,
                notify_fn: Callable[[list[str]], bool | None] | None = None) -> int:  # pragma: no cover - réseau
    from footpicks.config import load_config, path_of
    from footpicks.data.odds_api import OddsApiClient
    from footpicks.picks import fixtures
    from footpicks.picks.odds import take_snapshot

    config = config or load_config()
    now = pd.Timestamp(datetime.now(UTC))
    day = day or now.tz_convert(PARIS).strftime("%Y-%m-%d")
    con = state.connect()
    fx = fixtures.load_fixtures(now.strftime("%Y-%m-%d"), offline=offline)
    if fx.empty:
        p = latest_fixtures_cache(path_of("raw"))
        if p is not None:
            fx = fixtures.parse_fixtures(p.read_bytes())
    calendar = fixtures.calendar(fx, con)
    client = None

    def snap(leagues: list[str], allowed: int) -> SnapshotReport:
        nonlocal client
        if offline:
            return SnapshotReport(refused={lg: "mode hors ligne" for lg in leagues})
        if client is None:
            client = OddsApiClient(db_path=state.state_path(config))
            client.con.close()
            client.con = con
        return take_snapshot(client, leagues, config, now, markets=["h2h"], max_calls=max_calls,
                             reuse_hours=REUSE_HOURS, allowed_credits=allowed)

    cache: dict[str, Any] = {}

    def predict(up: pd.DataFrame) -> pd.DataFrame:
        from footpicks.picks.model import load_live_model, predict_live

        if "art" not in cache:
            cache["hist"] = fixtures.load_history(offline=offline)
            cache["art"] = load_live_model(version, cache["hist"])
        probs, _ = predict_live(cache["art"], cache["hist"], up, now.tz_convert("Europe/London").tz_localize(None))
        return probs

    res = run_observe(con, config, day, now, fixtures_today=fx, snapshot_fn=snap, predict_fn=predict,
                      calendar=calendar, version=version)
    print(render(res))
    state.log_run(con, "observe:done", 0, day)  # repère de la garde horaire (scripts/schedule_guard.py)
    if notify_fn is not None:
        from footpicks.notify.messages import observation_message
        from footpicks.picks.core import go_no_go

        if notify_fn([observation_message(res, go_no_go(state.picks_df(con), config, n_boot=200))]) is False:
            return 5
    return 0
