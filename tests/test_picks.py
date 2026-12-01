"""Mode live (étape 6) : tests SANS réseau (cotes, modèle et résultats simulés).

today (0, 1, 2 propositions, aucun pari, STOP), filtre CLV, lineups qui annule, confirm qui annule,
absence de doublon, settle, report, mode prudent, budgets refusés, aucun contact bookmaker.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from footpicks.config import ROOT, load_config
from footpicks.data.odds_api import SNAPSHOTS_DDL, request_cost
from footpicks.picks import budget, confirm, lineups, report, settle, state
from footpicks.picks.odds import SnapshotReport
from footpicks.picks.today import NO_BET, PRUDENT_WARNING, render, run_today

DAY = "2026-11-30"
NOW = pd.Timestamp("2026-11-30T09:00:00Z")
SNAP = "2026-11-30T08:55:00Z"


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


def mid(home: str, away: str, league: str = "L1") -> str:
    return f"{league}_{DAY}_{home}_{away}"


def add_h2h(con, match_id: str, books: dict[str, tuple[float, float, float]], snap: str = SNAP,
            commence: str = "2026-11-30T16:15:00Z") -> None:
    lg, _d, home, away = match_id.split("_", 3)
    rows = []
    for bk, (h, d, a) in books.items():
        for sel, o in (("H", h), ("D", d), ("A", a)):
            rows.append((snap, lg, "soccer", f"ev_{match_id}", commence, home, away, home, away, match_id, bk, snap,
                         "h2h", sel, None, o))
    con.executemany("INSERT OR REPLACE INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()


GOOD = {"winamax_fr": (2.40, 3.30, 3.00), "betclic_fr": (2.30, 3.30, 3.10), "pinnacle": (2.20, 3.50, 3.60),
        "unibet_fr": (2.15, 3.40, 3.40)}
CLV_KO = {"winamax_fr": (2.40, 3.30, 3.00), "betclic_fr": (2.40, 3.30, 3.00), "pinnacle": (2.48, 3.50, 3.10),
          "unibet_fr": (2.45, 3.40, 3.00)}


def fake_predict(p: dict[str, tuple[float, float, float]]):
    def f(up: pd.DataFrame) -> pd.DataFrame:
        rows = {}
        for m in up["match_id"]:
            ph, pd_, pa = p.get(m, (0.30, 0.30, 0.40))
            r = {}
            for pre in ("dc_", "gbm_", "pin_", "blend_"):
                r.update({pre + "p_h": ph, pre + "p_d": pd_, pre + "p_a": pa, pre + "p_o25": 0.5, pre + "p_u25": 0.5})
            r.update({"dc_lam_h": 1.5, "dc_lam_a": 1.0})
            rows[m] = r
        return pd.DataFrame.from_dict(rows, orient="index")
    return f


def calendar_of(con) -> pd.DataFrame:
    """Calendrier de contrôle (objection 18) : ici, les matchs insérés par les tests eux-mêmes."""
    ev = pd.read_sql_query("SELECT DISTINCT match_id, league, home_team, away_team FROM odds_snapshots", con)
    return ev.assign(date=ev["match_id"].str.split("_").str[1])[["league", "date", "home_team", "away_team"]]


def today(con, cfg, probs, snapshot_fn=None, prudent=False, leagues=None):
    return run_today(con, cfg, DAY, NOW, snapshot_fn=snapshot_fn, leagues_today=leagues or {"L1": 3},
                     predict_fn=fake_predict(probs), prudent=prudent, calendar=calendar_of(con))


# ----------------------------------------------------------------------------- today
def test_today_no_bet_message(con, cfg):
    m = mid("Lens", "Lille")
    add_h2h(con, m, GOOD)
    res = today(con, cfg, {m: (0.40, 0.30, 0.30)})  # edge ≤ 0 partout
    assert res.proposals.empty
    out = render(res, prudent=False)
    assert NO_BET in out
    assert "ARGENT RÉEL : NON (0/150 propositions suivies, CLV moyenne n/d)" in out


def test_today_one_proposal_fields(con, cfg):
    m = mid("Lens", "Lille")
    add_h2h(con, m, GOOD)
    res = today(con, cfg, {m: (0.50, 0.25, 0.25)})
    assert len(res.proposals) == 1
    r = res.proposals.iloc[0]
    assert r["selection"] == "H" and r["bookmaker"] == "winamax_fr" and r["odds_proposed"] == 2.40
    assert r["stake"] == 2.0 and r["kind"] == "simple" and r["stage"] == "avant compo"
    # consensus sans marge HORS bookmaker proposé
    from footpicks.backtest.engine import consensus_fair_probs
    others = {k: v for k, v in GOOD.items() if k != "winamax_fr"}
    assert r["p_market"] == pytest.approx(consensus_fair_probs(others)[0])
    assert r["min_odds"] >= 1.5 and r["min_odds"] <= 2.40
    assert r["min_odds"] * 0.5 > 1 and r["min_odds"] > 1.02 / r["p_market"]
    out = render(res, prudent=False)
    for s in ("Lens – Lille", "Victoire Lens", "Winamax", "cote relevée 2,40", "relevé de 09:55", "cote mini acceptable",
              "Proba 50,0 %", "edge +20,0 %", "edge face au marché", "Mise : 2,00 €", "simple", "Facteurs principaux",
              "Dixon-Coles", "GBM", "Marché sans marge", "Compo :", "AVANT COMPO", "coup d'envoi 30/11 17:15"):
        assert s in out, s


def test_today_two_proposals_max_and_daily_cap(con, cfg):
    ms = [mid("Lens", "Lille"), mid("Nice", "Brest"), mid("Lyon", "Metz")]
    for m in ms:
        add_h2h(con, m, GOOD)
    res = today(con, cfg, {m: (0.50, 0.25, 0.25) for m in ms})
    assert len(res.proposals) == 2
    assert res.proposals["stake"].sum() <= 4.0 + 1e-9
    assert set(res.proposals["kind"]) == {"simple"}  # combinés désactivés


def test_no_duplicate_on_rerun_same_day(con, cfg):
    ms = [mid("Lens", "Lille"), mid("Nice", "Brest"), mid("Lyon", "Metz")]
    for m in ms:
        add_h2h(con, m, GOOD)
    probs = {m: (0.50, 0.25, 0.25) for m in ms}
    first = today(con, cfg, probs)
    second = today(con, cfg, probs)
    assert len(first.proposals) == 2 and second.proposals.empty and len(second.earlier) == 2
    assert len(state.picks_df(con)) == 2
    assert state.insert_pick(con, {"decision_date": DAY, "match_id": ms[0], "selection": "H"}) is None


def test_clv_filter_rejects_when_market_agrees(con, cfg):
    m = mid("Lens", "Lille")
    add_h2h(con, m, CLV_KO)
    res = today(con, cfg, {m: (0.50, 0.25, 0.25)})  # edge modèle +20 % mais cote ≤ marché × 1,02
    assert res.proposals.empty and res.n_clv_rejected >= 1
    cfg2 = copy.deepcopy(cfg)
    cfg2["picks"]["clv_filter"]["enabled"] = False
    assert len(today(con, cfg2, {m: (0.50, 0.25, 0.25)}).proposals) == 1


def test_stop_at_50(con, cfg):
    state.insert_pick(con, {"decision_date": "2026-11-01", "match_id": "L1_2026-11-01_A_B", "selection": "H",
                            "stake": 2.0, "odds_current": 2.0, "status": "proposée", "result": "perdu",
                            "profit_fictive": -50.0})
    called = []
    m = mid("Lens", "Lille")
    add_h2h(con, m, GOOD)
    res = today(con, cfg, {m: (0.50, 0.25, 0.25)}, snapshot_fn=lambda lg, a: called.append(lg) or SnapshotReport())
    assert res.stopped and res.proposals.empty and not called
    assert "STOP" in render(res, prudent=False)


def test_prudent_mode_is_informative_only(con, cfg):
    m = mid("Lens", "Lille")
    add_h2h(con, m, {"winamax_fr": (1.20, 6.0, 12.0), "betclic_fr": (1.22, 6.0, 11.0), "pinnacle": (1.25, 6.5, 13.0)})
    res = today(con, cfg, {m: (0.80, 0.12, 0.08)}, prudent=True)
    assert res.proposals.empty  # cote < 1,50 : jamais « à miser »
    assert res.prudent and res.prudent[0]["selection"] == "H" and res.prudent[0]["ev"] < 0
    out = render(res, prudent=True)
    assert PRUDENT_WARNING in out and "ne pas miser" in out and NO_BET in out


def test_budget_refuses_snapshot(con, cfg):
    from footpicks.data import usage
    usage.record(con, "odds_api", credits=449, now=NOW.to_pydatetime())
    st = budget.odds_status(con, cfg, NOW.to_pydatetime())
    assert st.remaining == 1 and st.available_for_today == 0
    ok, msg = budget.check("today", con, cfg, NOW.to_pydatetime())
    assert not ok and "REFUSÉ" in msg
    ok, _ = budget.check("lineups", con, cfg, NOW.to_pydatetime())
    assert ok  # 1 crédit suffit à une relecture h2h


def test_take_snapshot_refuses_over_budget_without_calling(con, cfg):
    from footpicks.picks.odds import take_snapshot

    class Client:
        has_key, con_, credits_spent = True, None, 0

        def __init__(self, c):
            self.con = c
            self.calls = 0

        def odds(self, *a, **k):
            self.calls += 1
            return []

        def used_this_month(self):
            return 0

        def clock(self):
            return NOW.to_pydatetime()

        aliases_csv = ROOT / "src" / "footpicks" / "data" / "team_aliases.csv"

    cl = Client(con)
    rep = take_snapshot(cl, ["L1", "EPL"], cfg, NOW, allowed_credits=0, reuse_hours=0)
    assert cl.calls == 0 and set(rep.refused) == {"L1", "EPL"}
    rep = take_snapshot(cl, ["L1", "EPL", "SA"], cfg, NOW, allowed_credits=100, reuse_hours=0, max_calls=2)
    assert cl.calls == 2 and "SA" in rep.refused


def test_odds_client_refuses_call_over_monthly_budget(tmp_path):
    from footpicks.data.odds_api import OddsApiClient
    from footpicks.data.usage import BudgetExceeded

    class Sess:
        calls = 0

        def get(self, *a, **k):
            Sess.calls += 1
            raise AssertionError("aucun appel réseau attendu")

    cl = OddsApiClient(db_path=tmp_path / "s.sqlite", cache_dir=tmp_path, session=Sess(), monthly_budget=1, key="dummy")
    with pytest.raises(BudgetExceeded):
        cl.odds("soccer_epl", markets=["h2h", "totals"], bookmakers=["winamax_fr", "pinnacle"])
    assert Sess.calls == 0


def test_monthly_plan_fits_quota(cfg):
    plan = budget.monthly_plan(cfg)
    assert plan["per_league"] == request_cost(cfg["picks"]["live"]["markets"], None, cfg["picks"]["live"]["bookmakers"])
    assert plan["month_worst"] == (5 * plan["per_league"] + 2) * 31 and plan["fits"]
    cfg["picks"]["live"]["markets"] = ["h2h", "totals"]
    assert budget.monthly_plan(cfg)["month_worst"] == (10 + 2) * 31 == 372 <= 450
    assert plan["af_per_day_max"] <= plan["af_budget"]


def test_cli_budget_check_exit_code(tmp_path, monkeypatch, cfg):
    from footpicks import cli
    from footpicks.data import usage

    p = tmp_path / "state.sqlite"
    monkeypatch.setattr(state, "state_path", lambda config=None: p)
    c = state.connect(p, main_db=tmp_path / "absent.sqlite")
    assert cli.main(["budget", "--check", "today"]) == 0
    usage.record(c, "odds_api", credits=450)
    assert cli.main(["budget", "--check", "today"]) == budget.EXIT_QUOTA
    assert cli.main(["budget", "--check", "settle"]) == 0


# ----------------------------------------------------------------------------- lineups
def _one_pick(con, cfg) -> int:
    m = mid("Lens", "Lille")
    add_h2h(con, m, GOOD)
    res = today(con, cfg, {m: (0.50, 0.25, 0.25)})
    return int(res.proposals.iloc[0]["id"])


def test_lineups_nothing_pending_no_api_call(con, cfg):
    called = []
    out, msgs = lineups.run_lineups(con, cfg, NOW, snapshot_fn=lambda *a: called.append(a))
    assert out.empty and not called and "aucun appel" in msgs[0]


def test_lineups_cancels_when_odds_drop(con, cfg):
    pid = _one_pick(con, cfg)
    later = pd.Timestamp("2026-11-30T15:05:00Z")  # 70 min avant 16:15 UTC
    calls = []

    def snap(lg, markets, allowed):
        calls.append((lg, markets))
        add_h2h(con, mid("Lens", "Lille"), {"winamax_fr": (1.95, 3.5, 3.9), "betclic_fr": (1.90, 3.5, 4.0),
                                            "pinnacle": (2.00, 3.6, 4.0)}, snap="2026-11-30T15:05:00Z")
        return SnapshotReport()

    out, _ = lineups.run_lineups(con, cfg, later, snapshot_fn=snap)
    assert calls == [("L1", ["h2h"])]
    r = out.set_index("id").loc[pid]
    assert r["status"] == "annulée" and "edge" in r["cancel_reason"]
    assert r["stage"] == "avant compo" and "API-Football indisponible" in r["lineup"]
    assert "ANNULÉE" in lineups.render(out, [])


def test_lineups_updates_and_marks_after_lineup(con, cfg):
    pid = _one_pick(con, cfg)
    later = pd.Timestamp("2026-11-30T15:05:00Z")
    out, _ = lineups.run_lineups(con, cfg, later, snapshot_fn=None,
                                 lineup_fn=lambda p: {int(i): (True, "connue (22 joueurs)") for i in p["id"]})
    r = out.set_index("id").loc[pid]
    assert r["status"] == "mise à jour" and r["stage"] == "après compo"
    # déjà relue : la tâche horaire suivante ne la relit pas (pas de crédit gaspillé)
    assert lineups.pending(con, cfg, later + pd.Timedelta(minutes=10)).empty


def test_lineups_cancels_on_clv_filter(con, cfg):
    pid = _one_pick(con, cfg)
    add_h2h(con, mid("Lens", "Lille"), CLV_KO, snap="2026-11-30T15:00:00Z")
    out, _ = lineups.run_lineups(con, cfg, pd.Timestamp("2026-11-30T15:05:00Z"), snapshot_fn=None)
    r = out.set_index("id").loc[pid]
    assert r["status"] == "annulée" and "CLV" in r["cancel_reason"]


ABSENT_TXT = "connue (Sportmonks) · titulaires habituels absents : Lens : Openda, Thauvin (remplaçant)"


def test_lineups_key_absent_warns_without_changing_probas(con, cfg):
    pid = _one_pick(con, cfg)
    before = state.picks_df(con).set_index("id").loc[pid]
    later = pd.Timestamp("2026-11-30T15:05:00Z")
    out, msgs = lineups.run_lineups(con, cfg, later, snapshot_fn=None,
                                    lineup_fn=lambda p: {int(i): (True, ABSENT_TXT, ["Openda", "Thauvin (remplaçant)"])
                                                         for i in p["id"]})
    r = out.set_index("id").loc[pid]
    assert r["status"] == "mise à jour" and r["stage"] == "après compo" and r["lineup"] == ABSENT_TXT
    assert r["p_model"] == before["p_model"]  # la compo ne change PAS les probas du modèle
    assert any(lineups.KEY_ABSENT_WARNING in m and "Openda" in m for m in msgs)
    assert "Sportmonks" in lineups.render(out, msgs)


def test_lineups_cancel_if_key_absent_option(con, cfg):
    pid = _one_pick(con, cfg)
    cfg["lineups"]["cancel_if_key_absent"] = True
    out, _ = lineups.run_lineups(con, cfg, pd.Timestamp("2026-11-30T15:05:00Z"), snapshot_fn=None,
                                 lineup_fn=lambda p: {int(i): (True, ABSENT_TXT, ["Openda"]) for i in p["id"]})
    r = out.set_index("id").loc[pid]
    assert r["status"] == "annulée" and "titulaire(s) clé(s) absent(s) : Openda" in r["cancel_reason"]


def test_lineups_no_source_is_unknown(con, cfg):
    pid = _one_pick(con, cfg)
    out, _ = lineups.run_lineups(
        con, cfg, pd.Timestamp("2026-11-30T15:05:00Z"), snapshot_fn=None,
        lineup_fn=lambda p: lineups.combined_lineups(p, cfg, sportmonks_fn=lambda q: {}, af_fn=None))
    r = out.set_index("id").loc[pid]
    assert r["stage"] == "avant compo" and r["lineup"].startswith("inconnue")


# ----------------------------------------------------------------------------- confirm
def test_confirm_cancels_on_low_edge_or_odds(con, cfg):
    pid = _one_pick(con, cfg)
    r = confirm.confirm_pick(con, cfg, pid, odds=1.95, bookmaker="winamax", bet=True)
    assert r.status == "annulé" and not r.placed and "Ne misez pas" in r.message
    d = state.decisions_df(con).iloc[0]
    assert d["placed"] == 0 and d["status"] == "annulé"


def test_confirm_cancels_below_min_odds(con, cfg):
    m = mid("Lens", "Lille")
    add_h2h(con, m, {"winamax_fr": (1.70, 4.0, 6.0), "betclic_fr": (1.55, 4.0, 6.0), "pinnacle": (1.50, 4.4, 7.0)})
    pid = int(today(con, cfg, {m: (0.72, 0.18, 0.10)}).proposals.iloc[0]["id"])
    r = confirm.confirm_pick(con, cfg, pid, odds=1.45, bookmaker="betclic", bet=True)  # edge > 0 mais cote < 1,50
    assert r.status == "annulé" and "1,45 < 1,50" in r.message


def test_confirm_records_once(con, cfg):
    pid = _one_pick(con, cfg)
    r = confirm.confirm_pick(con, cfg, pid, odds=2.35, bookmaker="Betclic", bet=True)
    assert r.placed and r.status == "placé"
    with pytest.raises(state.DuplicateDecision):
        confirm.confirm_pick(con, cfg, pid, odds=2.35, bookmaker="betclic", bet=True)
    d = state.decisions_df(con)
    assert len(d) == 1 and d.iloc[0]["real_bookmaker"] == "betclic_fr" and d.iloc[0]["real_stake"] == 2.0


def test_confirm_interactive(con, cfg):
    pid = _one_pick(con, cfg)
    answers = iter(["2,30", "betclic", "o", ""])
    said = []
    res = confirm.interactive(con, cfg, ask=lambda q: next(answers), say=said.append)
    assert res[0].pick_id == pid and res[0].placed
    assert confirm.open_picks(con).empty


# ----------------------------------------------------------------------------- settle / report
def test_settle_bankrolls_and_clv(con, cfg):
    pid = _one_pick(con, cfg)
    confirm.confirm_pick(con, cfg, pid, odds=2.35, bookmaker="betclic", bet=True)
    # dernier relevé AVANT le coup d'envoi (16:15 UTC) : Pinnacle 2,10 ; un relevé APRÈS ne compte pas
    add_h2h(con, mid("Lens", "Lille"), {"pinnacle": (2.10, 3.5, 3.9), "betclic_fr": (2.2, 3.3, 3.4)},
            snap="2026-11-30T15:30:00Z")
    add_h2h(con, mid("Lens", "Lille"), {"pinnacle": (1.50, 4.5, 6.0)}, snap="2026-11-30T16:30:00Z")
    results = pd.DataFrame({"match_id": [mid("Lens", "Lille")], "fthg": [2], "ftag": [1]})
    settle.run_settle(con, cfg, results, pd.Timestamp("2026-11-30T17:00:00Z"))  # avant coup d'envoi + 2 h
    assert state.picks_df(con).iloc[0]["result"] is None
    lines = settle.run_settle(con, cfg, results, pd.Timestamp("2026-11-30T22:00:00Z"))
    p = state.picks_df(con).iloc[0]
    assert p["result"] == "gagné" and p["profit_fictive"] == pytest.approx(2.0 * 1.40)
    from footpicks.markets import devig
    fair = 1 / devig(np.array([2.10, 3.5, 3.9]), method="power")[0]  # même dévigoration que le backtest
    assert p["clv_ref"] == "pinnacle" and p["clv"] == pytest.approx(np.log(2.35 / fair))
    bk = state.bankrolls(con, cfg)
    assert bk["fictive"] == pytest.approx(102.80) and bk["real"] == pytest.approx(100 + 2.0 * 1.35)
    assert any("Bankroll suivie" in s for s in lines)
    # rejouer settle ne règle pas deux fois
    settle.run_settle(con, cfg, results, pd.Timestamp("2026-11-30T23:00:00Z"))
    assert state.bankrolls(con, cfg)["fictive"] == pytest.approx(102.80)


def test_settle_consensus_fallback_and_loss(con, cfg):
    _one_pick(con, cfg)
    con.execute("DELETE FROM odds_snapshots WHERE bookmaker = 'pinnacle'")
    con.commit()
    settle.run_settle(con, cfg, pd.DataFrame({"match_id": [mid("Lens", "Lille")], "fthg": [0], "ftag": [0]}),
                      pd.Timestamp("2026-12-01T09:00:00Z"))
    p = state.picks_df(con).iloc[0]
    assert p["result"] == "perdu" and p["profit_fictive"] == -2.0 and p["clv_ref"] == "consensus"
    assert state.bankrolls(con, cfg)["real"] == 100.0  # aucun pari réel


def test_report_html(con, cfg, tmp_path):
    _one_pick(con, cfg)
    settle.run_settle(con, cfg, pd.DataFrame({"match_id": [mid("Lens", "Lille")], "fthg": [1], "ftag": [0]}),
                      pd.Timestamp("2026-12-01T09:00:00Z"))
    p = report.write_report(con, cfg, "2026-11", out_dir=tmp_path)
    html = p.read_text(encoding="utf-8")
    assert p.name == "2026-11.html"
    for s in ("ARGENT RÉEL : NON (1/150 propositions suivies", "ROI cumulé", "CLV moyenne", "Calibration",
              "Mois rentables", "Bankroll fictive", "Bankroll suivie", "borne basse IC95"):
        assert s in html, s


# ----------------------------------------------------------------------------- sécurité
PICK_SOURCES = [*sorted((ROOT / "src" / "footpicks" / "picks").glob("*.py")),
                ROOT / "src" / "footpicks" / "cli.py", ROOT / "src" / "footpicks" / "__main__.py"]


def test_no_function_contacts_a_bookmaker():
    """Aucun accès réseau direct dans le mode live : seuls les clients de footpicks.data (The Odds API,
    API-Football, football-data) sont utilisés ; aucun domaine ni compte de bookmaker."""
    bad_net = re.compile(r"\bimport requests\b|requests\.(get|post|Session)|urllib\.request|http\.client|\bsocket\b|selenium|playwright")
    bad_book = re.compile(r"winamax\.fr|betclic\.fr|https?://[^\s\"']*(winamax|betclic|pinnacle|unibet|pmu|netbet)", re.IGNORECASE)
    login = re.compile(r"\b(login|password|mot de passe|place_bet|placer_pari)\b", re.IGNORECASE)
    for f in PICK_SOURCES:
        src = f.read_text(encoding="utf-8")
        assert not bad_net.search(src), f
        assert not bad_book.search(src), f
        assert not login.search(src), f
    urls = set()
    for f in PICK_SOURCES:
        urls |= set(re.findall(r"https?://[^\s\"')]+", f.read_text(encoding="utf-8")))
    assert all(u.startswith("https://www.football-data.co.uk") for u in urls), urls
    from footpicks.data import api_football, odds_api
    assert odds_api.BASE_URL == "https://api.the-odds-api.com/v4"
    assert api_football.BASE_URL == "https://v3.football.api-sports.io"


def test_today_core_makes_no_network_call(con, cfg, monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("appel réseau interdit dans ce test")

    monkeypatch.setattr(requests.Session, "request", boom)
    m = mid("Lens", "Lille")
    add_h2h(con, m, GOOD)
    assert len(today(con, cfg, {m: (0.50, 0.25, 0.25)}).proposals) == 1


def test_af_unavailable_when_suspended(monkeypatch, tmp_path):
    from footpicks.picks import core

    (tmp_path / "api_football").mkdir()
    (tmp_path / "api_football" / "_SUSPENDED.json").write_text("{}")
    monkeypatch.setattr(core, "path_of", lambda k: tmp_path)
    ok, txt = core.af_available()
    assert not ok and txt == "inconnue (API-Football indisponible)"
