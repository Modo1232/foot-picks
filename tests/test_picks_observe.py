"""Mode Observation (``python -m footpicks observe``) : sans réseau. Format des messages, clé unique,
règlement ✅/❌, cumul, mention « ne pas miser », budget respecté, aucun appel si les relevés sont récents."""
from __future__ import annotations

import copy
import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from footpicks.config import ROOT, load_config
from footpicks.data import usage
from footpicks.data.odds_api import SNAPSHOTS_DDL
from footpicks.notify import messages as M
from footpicks.notify import replies
from footpicks.picks import budget, observe, state
from footpicks.picks.odds import SnapshotReport

DAY = "2026-12-05"
NOW = pd.Timestamp("2026-12-05T11:15:00Z")  # 12:15 à Paris
GNG = {"n": 0, "need_n": 150, "clv": float("nan"), "go": False}
BOOKS = {"winamax_fr": (2.10, 3.30, 3.60), "betclic_fr": (2.05, 3.35, 3.70), "pinnacle": (2.15, 3.50, 3.75)}


@pytest.fixture()
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture()
def con(tmp_path: Path):
    c = state.connect(tmp_path / "state.sqlite", main_db=tmp_path / "absent.sqlite")
    c.execute(SNAPSHOTS_DDL)
    c.commit()
    yield c
    c.close()


def mid(home: str, away: str, league: str = "L1", day: str = DAY) -> str:
    return f"{league}_{day}_{home}_{away}"


def add_h2h(con, match_id: str, books=BOOKS, snap: str = "2026-12-05T09:00:00Z",
            commence: str = "2026-12-05T20:00:00Z") -> None:
    lg, _d, home, away = match_id.split("_", 3)
    rows = [(snap, lg, "soccer", f"ev_{match_id}", commence, home, away, home, away, match_id, bk, snap, "h2h", sel, None, o)
            for bk, odds in books.items() for sel, o in zip(("H", "D", "A"), odds)]
    con.executemany("INSERT OR REPLACE INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()


def calendar_of(con) -> pd.DataFrame:
    ev = pd.read_sql_query("SELECT DISTINCT match_id, league, home_team, away_team FROM odds_snapshots", con)
    return ev.assign(date=ev["match_id"].str.split("_").str[1])[["league", "date", "home_team", "away_team"]]


def fake_predict(p: dict[str, tuple[float, float, float]]):
    def f(up: pd.DataFrame) -> pd.DataFrame:
        rows = {m: dict(zip(("blend_p_h", "blend_p_d", "blend_p_a"), p.get(m, (0.48, 0.27, 0.25))))
                for m in up["match_id"]}
        return pd.DataFrame.from_dict(rows, orient="index")
    return f


def fixtures_df(rows: list[tuple[str, str, str, str, tuple[float, float, float]]]) -> pd.DataFrame:
    """(championnat, heure Londres, domicile, extérieur, cotes moyennes) -> format canonique minimal."""
    out = []
    for lg, hm, h, a, avg in rows:
        out.append({"match_id": f"{lg}_{DAY}_{h}_{a}".replace(" ", "_"), "league": lg, "date": DAY,
                    "kickoff": f"{DAY}T{hm}:00", "home_team": h, "away_team": a,
                    "avg_h": avg[0], "avg_d": avg[1], "avg_a": avg[2], "ps_h": np.nan, "ps_d": np.nan, "ps_a": np.nan})
    return pd.DataFrame(out)


class Spy:
    def __init__(self):
        self.calls: list[tuple[list[str], int]] = []

    def __call__(self, leagues, allowed):
        self.calls.append((list(leagues), allowed))
        return SnapshotReport(called={lg: "0 match" for lg in leagues}, credits=len(leagues))


def run(con, cfg, probs=None, fx=None, snapshot_fn=None, now=NOW):
    return observe.run_observe(con, cfg, DAY, now, fixtures_today=fx, snapshot_fn=snapshot_fn,
                               predict_fn=fake_predict(probs or {}), calendar=calendar_of(con))


# --------------------------------------------------------------------------- relevés et budget
def test_no_call_when_snapshot_is_recent(con, cfg):
    m = mid("Lens", "Lyon")
    add_h2h(con, m, snap="2026-12-05T07:30:00Z")  # 3 h 45 avant : < 6 h
    spy = Spy()
    res = run(con, cfg, {m: (0.48, 0.27, 0.25)}, snapshot_fn=spy)
    assert spy.calls == [] and res.snapshot is None and "L1" in res.reused
    assert len(res.rows) == 1 and res.rows.iloc[0]["market_source"] == "The Odds API"


def test_refresh_only_leagues_playing_today_when_stale(con, cfg):
    m = mid("Lens", "Lyon")
    add_h2h(con, m, snap="2026-12-04T11:00:00Z")  # > 6 h
    fx = fixtures_df([("L1", "20:00", "Lens", "Lyon", (2.1, 3.3, 3.6)), ("SA", "19:45", "Napoli", "Lecce", (1.4, 4.8, 8.0))])
    spy = Spy()
    run(con, cfg, fx=fx, snapshot_fn=spy)
    assert len(spy.calls) == 1 and sorted(spy.calls[0][0]) == ["L1", "SA"]  # pas EPL, LIGA, BUN


def test_budget_refused_falls_back_to_fixtures_csv(con, cfg):
    usage.record(con, "odds_api", credits=450, now=datetime(2026, 12, 5, 10, 0))
    fx = fixtures_df([("L1", "20:00", "Lens", "Lyon", (2.1, 3.3, 3.6))])
    spy = Spy()
    res = run(con, cfg, fx=fx, snapshot_fn=spy)
    assert spy.calls == [] and res.fallback_fixtures
    r = res.rows.iloc[0]
    assert r["market_source"] == "fixtures.csv (moyenne)"
    assert abs(r["m_h"] + r["m_d"] + r["m_a"] - 1) < 1e-9 and r["market_favorite"] == "H"
    ok, msg = budget.check("observe", con, cfg, datetime(2026, 12, 5, 10, 0))
    assert ok and "fixtures.csv" in msg  # jamais bloquant, mais aucun crédit dépensé


def test_snapshot_respects_lineups_reserve(con, cfg):
    usage.record(con, "odds_api", credits=400, now=datetime(2026, 12, 5, 10, 0))
    fx = fixtures_df([("L1", "20:00", "Lens", "Lyon", (2.1, 3.3, 3.6))])
    spy = Spy()
    run(con, cfg, fx=fx, snapshot_fn=spy)
    st = budget.odds_status(con, cfg, datetime(2026, 12, 5, 11, 15))
    assert st.reserve == 2 * 27 and st.available_for_today == 0
    assert spy.calls == []  # 450 - 400 = 50 < réserve lineups 54 -> aucun relevé


def test_monthly_plan_with_observe_fits(cfg):
    plan = budget.monthly_plan(cfg)
    assert plan["observe_month_max"] == 5 * 22 and plan["cadence_with_observe"] == 63 + 110 <= 450
    assert plan["fits_with_observe"]


# --------------------------------------------------------------------------- table et messages
def test_unique_key_no_duplicate(con, cfg):
    m = mid("Lens", "Lyon")
    add_h2h(con, m)
    run(con, cfg, {m: (0.48, 0.27, 0.25)})
    run(con, cfg, {m: (0.20, 0.30, 0.50)})  # relance : l'observation n'est jamais réécrite
    df = observe.observations_df(con)
    assert len(df) == 1 and df.iloc[0]["favorite"] == "H" and abs(df.iloc[0]["p_h"] - 0.48) < 1e-9
    assert not observe.insert_observation(con, {"obs_date": DAY, "match_id": m, "created_utc": "x"})


def test_observation_message_format(con, cfg):
    m = mid("Lens", "Lyon")
    add_h2h(con, m, commence="2026-12-05T20:00:00Z")
    res = run(con, cfg, {m: (0.48, 0.27, 0.25)})
    txt = M.observation_message(res, GNG)
    assert txt.startswith("👀 <b>OBSERVATION — ne pas miser</b>")
    line = next(x for x in txt.splitlines() if "Lens – Lyon" in x)
    assert "Lens – Lyon 21:00 · modèle 1 48 % / N 27 % / 2 25 % · marché " in line and "favori : Lens" in line
    mk = res.rows.iloc[0][["m_h", "m_d", "m_a"]].astype(float)
    assert f"marché {round(100 * mk['m_h'])}/{round(100 * mk['m_d'])}/{round(100 * mk['m_a'])}" in line
    assert "écart" in line and "proposition #" not in line
    assert "ARGENT RÉEL : NON" in txt and "aucune mise" in txt
    assert "ne pas miser" in observe.render(res).lower()


def test_observation_mentions_real_proposal(con, cfg):
    m = mid("Lens", "Lyon")
    add_h2h(con, m)
    state.insert_pick(con, {"decision_date": DAY, "match_id": m, "selection": "H", "home_team": "Lens",
                            "away_team": "Lyon", "kickoff_utc": "2026-12-05T20:00:00Z", "stake": 2.0})
    res = run(con, cfg, {m: (0.48, 0.27, 0.25)})
    pid = int(state.picks_df(con).iloc[0]["id"])
    assert f"(proposition #{pid} envoyée séparément)" in M.observation_message(res, GNG)


def test_no_match_today(con, cfg):
    res = run(con, cfg, fx=fixtures_df([]))
    txt = M.observation_message(res, GNG)
    assert "Pas de match aujourd'hui dans les 5 championnats" in txt and "ne pas miser" in txt


def test_fixtures_day_is_paris_time():
    fx = fixtures_df([("L1", "23:30", "Lens", "Lyon", (2.1, 3.3, 3.6))])  # 00:30 le lendemain à Paris
    assert observe.fixtures_on(fx, DAY).empty
    assert len(observe.fixtures_on(fx, "2026-12-06")) == 1


# --------------------------------------------------------------------------- règlement et cumul
def _two_matches(con, cfg):
    a, b = mid("Lens", "Lyon"), mid("Nice", "Brest")
    add_h2h(con, a, commence="2026-12-05T16:00:00Z")
    add_h2h(con, b, books={"pinnacle": (3.6, 3.4, 2.1)}, commence="2026-12-05T18:00:00Z")
    run(con, cfg, {a: (0.48, 0.27, 0.25), b: (0.45, 0.30, 0.25)})
    return a, b


def test_settle_check_and_cross_and_pending(con, cfg):
    a, b = _two_matches(con, cfg)
    later = pd.Timestamp("2026-12-05T22:30:00Z")
    res = pd.DataFrame({"match_id": [a], "fthg": [2], "ftag": [1]})
    settled, waiting = observe.settle_observations(con, res, later)
    assert list(settled["match_id"]) == [a] and list(waiting["match_id"]) == [b]  # b reste en attente
    txt = M.observation_settle_message(settled, waiting, observe.cumulative(con), GNG)
    assert txt.startswith("📋 <b>BILAN OBSERVATION</b>")
    assert "✅ Lens 2-1 Lyon" in txt and "⏳ Nice – Brest" in txt
    # lendemain : Brest gagne, le favori du modèle (Nice) avait tort, celui du marché (Brest) raison
    res2 = pd.DataFrame({"match_id": [b], "fthg": [0], "ftag": [1]})
    settled2, waiting2 = observe.settle_observations(con, res2, pd.Timestamp("2026-12-06T22:30:00Z"))
    assert waiting2.empty
    cum = observe.cumulative(con)
    txt2 = M.observation_settle_message(settled2, waiting2, cum, GNG)
    assert "❌ Nice 0-1 Brest" in txt2
    assert cum["n"] == 2 and cum["model_ok"] == 1 and cum["market_ok"] == 2 and cum["n_market"] == 2
    assert "favori du modèle juste 1/2 (50 %) — favori du marché juste 2/2" in txt2
    assert "Échantillon trop petit pour conclure" in txt2 and "Log loss moyenne sur 2 match(s)" in txt2
    ll = observe.observations_df(con)
    assert abs(ll.iloc[0]["ll_model"] + np.log(0.48)) < 1e-9


def test_not_settled_before_end_and_given_up_after_4_days(con, cfg):
    a, _b = _two_matches(con, cfg)
    s, w = observe.settle_observations(con, pd.DataFrame({"match_id": [a], "fthg": [1], "ftag": [1]}),
                                       pd.Timestamp("2026-12-05T17:00:00Z"))
    assert s.empty and w.empty  # coup d'envoi + 2 h pas encore passé
    s, w = observe.settle_observations(con, pd.DataFrame(columns=["match_id", "fthg", "ftag"]),
                                       pd.Timestamp("2026-12-10T12:00:00Z"))
    assert s.empty and w.empty and observe.cumulative(con)["n"] == 0  # reporté : hors cumul


def test_cumulative_large_sample_has_no_warning(con):
    for i in range(100):
        observe.insert_observation(con, {"obs_date": DAY, "match_id": f"m{i}", "created_utc": "x", "p_h": 0.5,
                                         "p_d": 0.3, "p_a": 0.2, "favorite": "H", "result": "H", "model_ok": 1,
                                         "market_ok": 1, "ll_model": 0.69, "ll_market": 0.7})
    lines = "\n".join(observe.cumulative_lines(observe.cumulative(con)))
    assert "100/100 (100 %)" in lines and "trop petit" not in lines


def test_telegram_observation_command(con, cfg):
    reply, cmd, _pid, outcome = replies.handle(con, cfg, "/observation")
    assert cmd == "observation" and outcome == "observation"
    assert "Observation : cumul" in reply and "échantillon trop petit pour conclure" in reply.lower()
    assert "/observation" in replies.HELP


def test_schedule_guard_observe(tmp_path):
    spec = importlib.util.spec_from_file_location("schedule_guard_obs", ROOT / "scripts" / "schedule_guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    db = str(tmp_path / "s.sqlite")
    # samedi 05/12 (hiver) : 10:15 UTC = 11:15 Paris refusé ; 11:15 UTC = 12:15 Paris accepté, une seule fois
    assert not guard.decide("observe", db, datetime.fromisoformat("2026-12-05T10:15:00+00:00"))[0]
    assert guard.decide("observe", db, datetime.fromisoformat("2026-12-05T11:15:00+00:00"))[0]
    assert not guard.decide("observe", db, datetime.fromisoformat("2026-12-05T11:45:00+00:00"))[0]
    # mardi : lancé avec today
    assert not guard.decide("observe", db, datetime.fromisoformat("2026-12-08T11:15:00+00:00"))[0]
    # été : 10:15 UTC = 12:15 Paris
    assert guard.decide("observe", db, datetime.fromisoformat("2027-06-05T10:15:00+00:00"))[0]
