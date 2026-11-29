"""Client API-Football, hors réseau : budget, compteur, cache, absence de clé, parsing, appariement."""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

import footpicks.data.api_football as af
from footpicks.data import usage
from footpicks.data.db import write_db
from footpicks.data.team_names import ALIASES_CSV, read_aliases
from footpicks.data.usage import BudgetExceeded
from footpicks.secrets import MissingKeyError

FX = Path(__file__).parent / "fixtures"


def load(name: str) -> dict:
    return json.loads((FX / name).read_text(encoding="utf-8"))


class Resp:
    def __init__(self, payload, status=200, remaining=None):
        self.status_code = status
        self._p = payload
        self.headers = {"x-ratelimit-requests-limit": "100"}
        if remaining is not None:
            self.headers["x-ratelimit-requests-remaining"] = str(remaining)

    def json(self):
        return self._p


class FakeSession:
    """Routeur : (endpoint, paramètres) -> réponse ; enregistre les appels."""

    def __init__(self, routes=None, default=None, remaining=None):
        self.routes = routes or {}
        self.default = default
        self.calls: list[tuple[str, dict]] = []
        self.remaining = remaining

    def get(self, url, headers=None, params=None, timeout=None):
        assert headers and "x-apisports-key" in headers
        ep = url.split("v3.football.api-sports.io/")[1]
        self.calls.append((ep, dict(params or {})))
        for (rep, keys), payload in self.routes.items():
            if rep == ep and keys <= set((params or {}).items()):
                break
        else:
            payload = self.default if self.default is not None else {"errors": [], "response": []}
        rem = None
        if self.remaining is not None:
            self.remaining -= 1
            rem = self.remaining
        return Resp(payload, remaining=rem)


class Clock:
    def __init__(self, t: datetime):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture()
def env(tmp_path):
    db = tmp_path / "db.sqlite"
    csv = tmp_path / "aliases.csv"
    shutil.copy(ALIASES_CSV, csv)
    clock = Clock(datetime(2026, 11, 30, 19, 30, tzinfo=UTC))

    def make(session, **kw):
        c = af.ApiFootballClient(db_path=db, cache_dir=tmp_path / "cache", session=session, min_interval=0,
                                 clock=clock, key=kw.pop("key", "proxy-injected"), **kw)
        c.aliases_csv = csv
        return c
    return {"db": db, "csv": csv, "clock": clock, "make": make, "tmp": tmp_path}


def _matches_db(db: Path) -> None:
    rows = [
        ("EPL_2024-08-16_Man_United_Fulham", "EPL", "2425", "2024-08-16", "2024-08-16T20:00:00", "Man United",
         "Fulham", 1, 0, "H"),
        ("EPL_2024-08-17_Ipswich_Liverpool", "EPL", "2425", "2024-08-17", "2024-08-17T12:30:00", "Ipswich",
         "Liverpool", 0, 2, "A"),
        ("EPL_2026-11-01_Man_United_Leeds", "EPL", "2627", "2026-11-01", "2026-11-01T15:00:00", "Man United",
         "Leeds", 1, 1, "D"),
        ("L1_2026-11-01_Paris_SG_Lens", "L1", "2627", "2026-11-01", "2026-11-01T15:00:00", "Paris SG", "Lens",
         2, 0, "H"),
    ]
    m = pd.DataFrame(rows, columns=["match_id", "league", "season", "date", "kickoff", "home_team", "away_team",
                                    "fthg", "ftag", "ftr"])
    names = sorted(set(m.home_team) | set(m.away_team))
    write_db(m, pd.DataFrame({"source": "football_data", "source_name": names, "canonical": names}), db)


# ----------------------------------------------------------------------------- budget, compteur, cache
def test_budget_refused_before_call(env):
    s = FakeSession()
    c = env["make"](s, daily_budget=2)
    c.get("fixtures", {"date": "2026-11-30"})
    c.get("fixtures", {"date": "2026-12-01"})
    with pytest.raises(BudgetExceeded):
        c.get("fixtures", {"date": "2026-12-02"})
    assert len(s.calls) == 2
    assert c.used_today() == 2


def test_counter_persists_and_resets_next_utc_day(env):
    c = env["make"](FakeSession(), daily_budget=1)
    c.get("fixtures", {"date": "2026-11-30"})
    c2 = env["make"](FakeSession(), daily_budget=1)  # nouvelle exécution : compteur relu en base
    with pytest.raises(BudgetExceeded):
        c2.get("fixtures", {"date": "2026-12-01"})
    env["clock"].t += timedelta(days=1)  # lendemain UTC : reprise
    c2.get("fixtures", {"date": "2026-12-01"})
    assert c2.used_today() == 1


def test_keep_margin_uses_remaining_header(env):
    s = FakeSession(remaining=23)
    c = env["make"](s, daily_budget=90, keep=20)
    for d in ("01", "02", "03"):
        c.get("fixtures", {"date": f"2026-12-{d}"})
    assert c.remaining_header() == 20
    with pytest.raises(BudgetExceeded):
        c.get("fixtures", {"date": "2026-12-04"})
    assert len(s.calls) == 3


def test_header_more_pessimistic_than_local_counter(env):
    c = env["make"](FakeSession(remaining=5), daily_budget=90)
    c.get("fixtures", {"date": "2026-12-01"})
    assert c.used_today() == 100 - 4


def test_status_is_free(env):
    c = env["make"](FakeSession(), daily_budget=0)
    c.get("status", ttl=0)
    assert c.used_today() == 0


def test_cache_hit_and_ttl(env):
    s = FakeSession(routes={("fixtures", frozenset()): load("af_fixtures_date.json")})
    c = env["make"](s)
    a = c.get("fixtures", {"date": "2026-11-30"}, ttl=3600)
    b = c.get("fixtures", {"date": "2026-11-30"}, ttl=3600)
    assert a == b and len(s.calls) == 1
    assert c.cache_path("fixtures", {"date": "2026-11-30"}).exists()
    env["clock"].t += timedelta(hours=2)
    c.get("fixtures", {"date": "2026-11-30"}, ttl=3600)
    assert len(s.calls) == 2
    c.get("fixtures", {"date": "2026-11-30"})  # ttl=None : cache illimité
    assert len(s.calls) == 2


def test_plan_error_cached_for_the_day(env):
    s = FakeSession(default=load("af_plan_error.json"))
    c = env["make"](s)
    for _ in range(2):
        with pytest.raises(af.PlanRestricted, match="2022 to 2024"):
            c.get("fixtures", {"league": 39, "season": 2026})
    assert len(s.calls) == 1
    assert af.allowed_season_range("try from 2022 to 2024.") == (2022, 2024)


def test_missing_key_no_call(env, capsys):
    s = FakeSession()
    c = env["make"](s, key="")
    with pytest.raises(MissingKeyError, match="API_FOOTBALL_KEY"):
        c.get("fixtures", {"date": "2026-11-30"})
    assert s.calls == []


# ----------------------------------------------------------------------------- parsing et appariement
def test_parse_fixtures_utc_and_filter():
    df = af.parse_fixtures(load("af_fixtures_date.json")["response"])
    assert list(df["league"]) == ["EPL", "L1"]  # ligue 999 ignorée
    assert df.loc[0, "kickoff_utc"] == "2026-11-30T20:00:00Z"
    assert df.loc[0, "season"] == "2627" and df.loc[0, "date_london"] == "2026-11-30"


def test_parse_lineups_and_injuries():
    rows = af.parse_lineups(11, load("af_lineups.json")["response"])
    assert len(rows) == 3 and sum(r["starter"] for r in rows) == 2
    inj = af.parse_injuries(load("af_injuries_date.json")["response"])
    assert [r["league"] for r in inj] == ["EPL", None]


def test_history_season_matching_and_lineups(env):
    _matches_db(env["db"])
    routes = {("fixtures", frozenset({("season", 2024)})): load("af_fixtures_season.json"),
              ("fixtures/lineups", frozenset({("fixture", 11)})): load("af_lineups.json")}
    s = FakeSession(routes=routes)
    c = env["make"](s)
    af.fetch_season_lists(c, "EPL", "2425")
    got = dict(c.con.execute("SELECT fixture_id, match_id FROM af_fixtures WHERE in_matches=1").fetchall())
    assert got == {11: "EPL_2024-08-16_Man_United_Fulham", 12: "EPL_2024-08-17_Ipswich_Liverpool"}
    al = {(a.source, a.source_name): a.canonical for a in read_aliases(env["csv"])}
    assert al[("api_football", "Ipswich Town")] == "Ipswich"
    assert al[("api_football", "Manchester United")] == "Man United"
    af.fetch_lineups(c, af.pending_lineups(c, "2425"))
    assert af.pending_lineups(c, "2425") == []
    n = c.con.execute("SELECT COUNT(*) FROM af_lineups WHERE match_id = 'EPL_2024-08-16_Man_United_Fulham'")
    assert n.fetchone()[0] == 3
    cov = af.coverage(c.con, seasons=["2425"])
    assert cov.loc[0, "pct_af"] == 100.0 and cov.loc[0, "pct_lineups"] == 50.0  # 12 : compo vide factice
    # la table team_names reçoit la source api_football
    assert c.con.execute("SELECT canonical FROM team_names WHERE source='api_football' AND "
                         "source_name='Ipswich Town'").fetchone()[0] == "Ipswich"


def test_run_daily_priorities_and_season_refusal(env):
    _matches_db(env["db"])
    routes = {("fixtures", frozenset({("date", "2026-11-30")})): load("af_fixtures_date.json"),
              ("injuries", frozenset({("date", "2026-11-30")})): load("af_injuries_date.json"),
              ("fixtures", frozenset({("league", 39), ("season", 2026)})): load("af_plan_error.json")}
    s = FakeSession(routes=routes)
    c = env["make"](s, daily_budget=12)
    rep = af.run_daily(c)
    eps = [e for e, _ in s.calls]
    assert eps[:4] == ["fixtures", "fixtures", "injuries", "injuries"]  # (a) puis (b)
    assert ("fixtures/lineups", {"fixture": 1}) in s.calls  # coup d'envoi dans l'heure
    mid = c.con.execute("SELECT match_id, in_matches FROM af_fixtures WHERE fixture_id=1").fetchone()
    assert mid == ("EPL_2026-11-30_Man_United_Leeds", 0)  # identifiant du contrat, match pas encore joué
    assert c.con.execute("SELECT COUNT(*) FROM af_injuries").fetchone()[0] == 1  # ligue 999 filtrée
    assert not af.season_allowed(c, "2627") and not af.season_allowed(c, "2526")
    assert not af.season_allowed(c, "2122") and af.season_allowed(c, "2425")
    assert c.used_today() <= 12 and "stopped" in rep  # budget atteint pendant l'historique, sans exception


def test_write_db_keeps_api_tables(env):
    _matches_db(env["db"])
    con = usage.connect(env["db"])
    usage.record(con, "api_football")
    con.close()
    _matches_db(env["db"])  # rebuild
    con = usage.connect(env["db"])
    assert con.execute("SELECT n_requests FROM api_usage").fetchone()[0] == 1


def test_account_suspended_blocks_all_later_calls(env):
    s = FakeSession(default={"errors": {"access": "Your account is suspended"}, "response": []})
    c = env["make"](s)
    with pytest.raises(af.AccountSuspended):
        c.get("fixtures", {"date": "2026-11-30"})
    env["clock"].t += timedelta(days=1)
    with pytest.raises(af.AccountSuspended, match="supprimer"):
        c.get("fixtures", {"date": "2026-12-01"})
    assert len(s.calls) == 1
    rep = af.run_daily(env["make"](s))
    assert "AccountSuspended" in rep["stopped"] and len(s.calls) == 1
