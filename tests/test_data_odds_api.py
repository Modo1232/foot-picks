"""Client The Odds API, hors réseau : coût calculé avant l'appel, budget mensuel, en-têtes, relevés, noms."""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

import footpicks.data.odds_api as oa
from footpicks.data.db import write_db
from footpicks.data.team_names import ALIASES_CSV, read_aliases

FX = Path(__file__).parent / "fixtures"
EVENTS = json.loads((FX / "odds_api_epl.json").read_text(encoding="utf-8"))


class Resp:
    def __init__(self, payload, headers, status=200):
        self._p, self.headers, self.status_code = payload, headers, status

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, payload=EVENTS, used=0, remaining=500, status=200):
        self.payload, self.used, self.remaining, self.status = payload, used, remaining, status
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        cost = len(params["markets"].split(",")) if self.payload else 0
        self.used += cost
        self.remaining -= cost
        h = {"x-requests-used": str(self.used), "x-requests-remaining": str(self.remaining),
             "x-requests-last": str(cost)}
        return Resp(self.payload, h, self.status)


@pytest.fixture()
def env(tmp_path):
    db = tmp_path / "db.sqlite"
    names = ["Man United", "Leeds", "Brighton", "Tottenham", "Arsenal"]
    m = pd.DataFrame({"match_id": [f"EPL_2026-11-0{i}_{h.replace(' ', '_')}_X" for i, h in enumerate(names, 1)],
                      "league": "EPL", "season": "2627", "date": "2026-11-01", "kickoff": "2026-11-01T15:00:00",
                      "home_team": names, "away_team": names[1:] + names[:1], "fthg": 1, "ftag": 0, "ftr": "H"})
    write_db(m, pd.DataFrame({"source": "football_data", "source_name": names, "canonical": names}), db)
    csv = tmp_path / "aliases.csv"
    shutil.copy(ALIASES_CSV, csv)
    # on retire les alias odds_api éventuels pour tester la résolution automatique
    csv.write_text("".join(ln for ln in csv.read_text().splitlines(keepends=True) if not ln.startswith("odds_api")))

    def make(session, **kw):
        c = oa.OddsApiClient(db_path=db, cache_dir=tmp_path / "cache", session=session,
                             clock=lambda: datetime(2026, 11, 30, 10, 0, tzinfo=UTC), key=kw.pop("key", "dummy-key"),
                             **kw)
        c.aliases_csv = csv
        return c
    return {"make": make, "csv": csv}


def test_request_cost_rules():
    assert oa.request_cost(["h2h", "totals"], ["fr"]) == 2
    assert oa.request_cost(["h2h", "totals"], ["fr", "eu"]) == 4
    # bookmakers prioritaire : chaque groupe de 10 = 1 région
    assert oa.request_cost(["h2h", "totals"], ["fr", "eu"], ["winamax_fr", "betclic_fr", "pinnacle"]) == 2
    assert oa.request_cost(["h2h"], None, [f"b{i}" for i in range(11)]) == 2
    with pytest.raises(ValueError):
        oa.request_cost([], ["fr"])


def test_snapshot_stores_odds_with_utc_time_and_match_id(env):
    s = FakeSession()
    c = env["make"](s)
    rep = oa.snapshot(c, ["EPL"])
    assert rep["planned_cost"] == 2 and rep["unresolved"] == {}
    url, params = s.calls[0]
    assert url.endswith("/v4/sports/soccer_epl/odds")
    assert params["bookmakers"] == "winamax_fr,betclic_fr,pinnacle" and "regions" not in params
    assert params["markets"] == "h2h,totals" and params["oddsFormat"] == "decimal"
    df = pd.read_sql_query("SELECT * FROM odds_snapshots", c.con)
    assert set(df["snapshot_utc"]) == {"2026-11-30T10:00:00Z"}
    assert set(df["match_id"]) == {"EPL_2026-11-30_Man_United_Leeds", "EPL_2026-12-01_Brighton_Tottenham"}
    assert set(df["bookmaker"]) == {"winamax_fr", "betclic_fr", "pinnacle"}
    h = df[(df.bookmaker == "winamax_fr") & (df.market == "h2h") & (df.match_id.str.contains("Leeds"))]
    assert dict(zip(h.selection, h.odds, strict=True)) == {"H": 2.1, "D": 3.4, "A": 3.3}
    ou = df[(df.market == "totals") & (df.bookmaker == "pinnacle")]
    assert set(ou.selection) == {"Over", "Under"} and set(ou.point) == {2.5}
    # en-têtes lus et crédits comptés
    assert c.used_this_month() == 2
    al = {(a.source, a.source_name): a.canonical for a in read_aliases(env["csv"])}
    assert al[("odds_api", "Leeds United")] == "Leeds"  # pas « Man United »
    assert al[("odds_api", "Brighton and Hove Albion")] == "Brighton"


def test_monthly_budget_refuses_call(env):
    s = FakeSession(used=449)
    c = env["make"](s, monthly_budget=450)
    oa.usage.record(c.con, oa.PROVIDER, credits=0, header_used=449, now=c.clock())
    rep = oa.snapshot(c, ["EPL"])
    assert s.calls == [] and "refusé" in rep["message"]


def test_budget_counts_previous_credits_of_month(env):
    c = env["make"](FakeSession(), monthly_budget=3)
    oa.snapshot(c, ["EPL"])  # 2 crédits
    s2 = FakeSession()
    c2 = env["make"](s2, monthly_budget=3)
    rep = oa.snapshot(c2, ["EPL", "L1"])
    assert s2.calls == [] and "refusé" in rep["message"]


def test_no_key_clear_message_no_call(env, capsys):
    s = FakeSession()
    c = env["make"](s, key="")
    rep = oa.snapshot(c, ["EPL"])
    assert s.calls == [] and "ODDS_API_KEY" in rep["message"]


def test_cli_without_key_does_not_crash(monkeypatch, env, capsys):
    monkeypatch.setattr(oa, "get_key", lambda name, required=False: None)
    monkeypatch.setattr(oa, "path_of", lambda k: Path(env["csv"]).parent / ("db.sqlite" if k == "db" else "raw"))
    assert oa.main(["--snapshot", "--leagues", "EPL"]) == 0
    assert "ODDS_API_KEY" in capsys.readouterr().out


def test_http_error_never_leaks_key(env):
    c = env["make"](FakeSession(status=401), key="secretkey123456")
    rep = oa.snapshot(c, ["EPL"])
    assert "401" in rep["leagues"]["EPL"] and "secretkey" not in json.dumps(rep)
