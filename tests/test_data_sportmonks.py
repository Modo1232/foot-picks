"""Client Sportmonks, SANS réseau (réponses factices réalistes dans tests/fixtures/sm_*.json) : parsing,
ligues accessibles (cache 24 h), quotas (heure glissante, jour, rate_limit de l'API), erreurs, jeton jamais
journalisé ni dans une exception, appariement sûr, titulaires habituels, ordre des sources."""
from __future__ import annotations

import copy
import json
import logging
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

import footpicks.data.sportmonks as sm
from footpicks.config import load_config
from footpicks.data import usage
from footpicks.data.team_names import ALIASES_CSV, read_aliases, set_verified
from footpicks.data.usage import BudgetExceeded
from footpicks.picks import lineups as LU
from footpicks.secrets import MissingKeyError, redact

FX = Path(__file__).parent / "fixtures"
# Valeur FACTICE évidente (jamais un vrai jeton) ; construite pour ne pas ressembler à une clé dans le fichier.
FAKE_TOKEN = "FAKE" + "sportmonks" + "0" * 20 + "TOKEN"
NOW = datetime(2026, 12, 5, 13, 30, tzinfo=UTC)


def load(name: str) -> dict:
    return json.loads((FX / name).read_text(encoding="utf-8"))


class Resp:
    def __init__(self, payload, status=200, headers=None):
        self.status_code = status
        self._p = payload
        self.headers = headers or {}

    def json(self):
        return self._p


class FakeSession:
    """Routeur : fin du chemin -> (statut, JSON) ; vérifie que le jeton passe UNIQUEMENT par l'en-tête."""

    def __init__(self, routes=None):
        self.routes = routes or {"leagues": (200, load("sm_leagues.json")),
                                 "fixtures/date/2026-12-05": (200, load("sm_fixtures_date.json")),
                                 "fixtures/19427001": (200, load("sm_fixture_lineup.json"))}
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, headers=None, params=None, timeout=None):
        assert url.startswith(sm.BASE_URL + "/")
        assert headers and headers.get("Authorization") == FAKE_TOKEN and not headers["Authorization"].startswith("Bearer")
        assert FAKE_TOKEN not in url and "api_token" not in (params or {})
        path = url[len(sm.BASE_URL) + 1:]
        self.calls.append((path, dict(params or {})))
        st, payload = self.routes.get(path, (200, {"data": [], "pagination": {"has_more": False}}))
        return Resp(copy.deepcopy(payload), st)


class Clock:
    def __init__(self, t=NOW):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture()
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture()
def aliases(tmp_path):
    p = tmp_path / "team_aliases.csv"
    shutil.copy(ALIASES_CSV, p)
    return p


def make(tmp_path, cfg, aliases=None, session=None, token=FAKE_TOKEN, **kw):
    c = sm.SportmonksClient(db_path=tmp_path / "state.sqlite", cache_dir=tmp_path / "raw" / "sportmonks",
                            session=session or FakeSession(), token=token, clock=kw.pop("clock", Clock()),
                            min_interval=0, config=cfg, **kw)
    if aliases is not None:
        c.aliases_csv = aliases
    return c


# ----------------------------------------------------------------------------- parsing
def test_fixtures_for_date_parsing(tmp_path, cfg):
    c = make(tmp_path, cfg)
    fx = sm.fixtures_for_date(c, "2026-12-05", leagues=[82, 8])
    path, params = c.session.calls[0]
    assert path == "fixtures/date/2026-12-05"
    assert params["include"] == "participants;lineups;sidelined;state" and params["filters"] == "fixtureLeagues:8,82"
    by = {f["fixture_id"]: f for f in fx}
    a = by[19427001]
    assert (a["league"], a["home_name"], a["away_name"]) == ("EPL", "Arsenal", "Manchester City")  # meta.location
    assert a["kickoff_utc"] == "2026-12-05T15:00:00Z" and a["date_london"] == "2026-12-05" and a["state"] == "NS"
    assert sum(p["starter"] for p in a["lineup"] if p["team_id"] == 19) == 11
    assert any(p["player_name"] == "Martin Ødegaard" and not p["starter"] for p in a["lineup"])
    assert a["sidelined"] == [{"team_id": 9, "player_id": 299, "player_name": None, "category": None}]
    assert by[19433003]["league"] == "BUN" and by[19440004]["league"] is None  # Superliga : hors de nos 5
    assert by[19427002]["lineup"] == []
    n = c.con.execute("SELECT COUNT(*) FROM sm_lineups WHERE fixture_id = 19427001").fetchone()[0]
    assert n == 26


def test_sides_fallback_on_name_when_meta_missing():
    fx = load("sm_fixtures_date.json")["data"][1]
    for p in fx["participants"]:
        p.pop("meta")
    f = sm.parse_fixture(fx, {8: "EPL"})
    assert (f["home_name"], f["away_name"]) == ("Arsenal", "Manchester City")


def test_lineups_for_fixture(tmp_path, cfg):
    c = make(tmp_path, cfg)
    f = sm.lineups_for_fixture(c, 19427001)
    assert c.session.calls == [("fixtures/19427001", {"include": "participants;lineups;state"})]
    assert f["home_id"] == 19 and len([p for p in f["lineup"] if p["starter"]]) == 22


# ----------------------------------------------------------------------------- ligues accessibles
def test_accessible_leagues_cached_24h(tmp_path, cfg):
    clock = Clock()
    c = make(tmp_path, cfg, clock=clock)
    assert sm.accessible_leagues(c) == {8: "Premier League", 82: "Bundesliga", 271: "Superliga", 501: "Premiership"}
    assert sm.accessible_codes(c) == {"EPL", "BUN"}
    assert len(c.session.calls) == 1  # 2e lecture : cache
    clock.t = NOW + timedelta(hours=23)
    sm.accessible_codes(c)
    assert len(c.session.calls) == 1
    clock.t = NOW + timedelta(hours=25)  # les ligues tournent : relu au plus une fois par 24 h
    sm.accessible_codes(c)
    assert len(c.session.calls) == 2


def test_league_not_accessible_skips_sportmonks(tmp_path, cfg):
    data = load("sm_leagues.json")
    data["data"] = [x for x in data["data"] if x["id"] in (271, 501)]  # EPL et BUN sortis de la rotation
    c = make(tmp_path, cfg, session=FakeSession({"leagues": (200, data)}))
    picks = pd.DataFrame([{"id": 1, "league": "EPL", "home_team": "Arsenal", "away_team": "Man City",
                           "kickoff_utc": "2026-12-05T15:00:00Z", "decision_date": "2026-12-05",
                           "match_id": "EPL_2026-12-05_Arsenal_Man_City"}])
    assert LU.sportmonks_lineups(picks, cfg, client=c) == {}
    assert [p for p, _ in c.session.calls] == ["leagues"]  # aucun appel de matchs pour une ligue hors offre


# ----------------------------------------------------------------------------- jeton absent / erreurs
def test_no_token_no_call_degraded(tmp_path, cfg):
    s = FakeSession()
    c = make(tmp_path, cfg, session=s, token="")
    with pytest.raises(MissingKeyError):
        c.get("leagues")
    assert s.calls == [] and not c.has_token
    assert "absent" in sm.smoke_test(c)[0]
    picks = pd.DataFrame([{"id": 1, "league": "EPL", "home_team": "Arsenal", "away_team": "Man City",
                           "kickoff_utc": "2026-12-05T15:00:00Z"}])
    assert LU.sportmonks_lineups(picks, cfg, client=c) == {}


def test_http_errors_and_403_cached(tmp_path, cfg):
    s = FakeSession({"leagues": (401, load("sm_401.json")), "fixtures/date/2026-12-05": (403, load("sm_403.json")),
                     "fixtures/1": (429, {"message": "Too Many Attempts.", "rate_limit": {"remaining": 0,
                                                                                         "resets_in_seconds": 1200,
                                                                                         "requested_entity": "Fixture"}})})
    c = make(tmp_path, cfg, session=s)
    with pytest.raises(sm.SportmonksAuthError) as e1:
        c.get("leagues")
    assert e1.value.status == 401 and FAKE_TOKEN not in str(e1.value)
    with pytest.raises(sm.PlanRestricted):
        c.get("fixtures/date/2026-12-05", ttl=600)
    with pytest.raises(sm.PlanRestricted):  # refus d'offre : pas redemandé le même jour
        c.get("fixtures/date/2026-12-05", ttl=600)
    assert [p for p, _ in s.calls].count("fixtures/date/2026-12-05") == 1
    with pytest.raises(sm.RateLimited):
        c.get("fixtures/1")
    with pytest.raises(BudgetExceeded):  # rate_limit.remaining = 0 renvoyé par l'API : plus aucun appel
        c.get("fixtures/2")
    assert "fixtures/2" not in [p for p, _ in s.calls]


def test_api_token_url_param_refused(tmp_path, cfg):
    c = make(tmp_path, cfg)
    with pytest.raises(ValueError):
        c.get("leagues", {"api_token": "x"})
    assert c.session.calls == []


# ----------------------------------------------------------------------------- quotas
def test_hourly_and_daily_budget_shared_counter(tmp_path, cfg):
    clock = Clock()
    c = make(tmp_path, cfg, clock=clock, hourly_budget=2, daily_budget=3)
    c.get("a", ttl=0)
    clock.t += timedelta(minutes=10)
    c.get("b", ttl=0)
    clock.t += timedelta(minutes=10)
    with pytest.raises(BudgetExceeded, match="60 dernières minutes"):
        c.get("c", ttl=0)
    assert len(c.session.calls) == 2
    # compteur unique et persistant : une autre instance (autre processus) voit les mêmes appels
    c2 = make(tmp_path, cfg, clock=clock, hourly_budget=2, daily_budget=3)
    assert c2.used_last_hour() == 2 and usage.used_today(c2.ucon, "sportmonks", clock.t) == 2
    with pytest.raises(BudgetExceeded):
        c2.get("c", ttl=0)
    clock.t = NOW + timedelta(minutes=61)  # fenêtre glissante : le 1er appel est sorti de l'heure
    c2.get("c", ttl=0)
    clock.t = NOW + timedelta(minutes=200)
    with pytest.raises(BudgetExceeded):  # budget du jour (3) atteint
        c2.get("d", ttl=0)


def test_rate_limit_from_response_is_stored(tmp_path, cfg):
    c = make(tmp_path, cfg, keep=0)
    sm.accessible_leagues(c, ttl=0)
    assert c.last_rate_limit == {"remaining": 179, "entity": "League", "resets_in_seconds": 3412}
    assert usage.rate_limit_remaining(c.ucon, "sportmonks", NOW) == 179
    assert usage.rate_limit_remaining(c.ucon, "sportmonks", NOW + timedelta(hours=1)) is None  # remis à zéro


def test_config_budget(cfg):
    s = cfg["sportmonks"]
    assert s["hourly_budget"] == 150 and s["hourly_budget"] < 180 and 0 < s["daily_budget"] <= 24 * 150
    assert s["league_ids"]["EPL"] == 8 and s["league_ids"]["BUN"] == 82
    assert cfg["lineups"]["cancel_if_key_absent"] is False


# ----------------------------------------------------------------------------- aucun jeton dans les traces
def test_token_never_in_logs_exceptions_cache_or_repr(tmp_path, cfg, caplog):
    caplog.set_level(logging.DEBUG)
    logging.getLogger("urllib3").setLevel(logging.DEBUG)
    s = FakeSession({"leagues": (200, load("sm_leagues.json")),
                     "fixtures/x": (500, {"message": f"oups api_token={FAKE_TOKEN} Authorization: {FAKE_TOKEN}"})})
    c = make(tmp_path, cfg, session=s)
    sm.accessible_leagues(c, ttl=0)
    with pytest.raises(sm.SportmonksError) as e:
        c.get("fixtures/x")
    logging.getLogger("footpicks.data.sportmonks").info("debug %s", f"GET /v3/football/leagues?api_token={FAKE_TOKEN}")
    logging.getLogger("urllib3.connectionpool").debug("GET /x?api_token=%s", FAKE_TOKEN)
    assert FAKE_TOKEN not in str(e.value) and FAKE_TOKEN not in repr(e.value)
    assert FAKE_TOKEN not in caplog.text and FAKE_TOKEN not in repr(c)
    for f in (tmp_path / "raw").rglob("*"):
        if f.is_file():
            assert FAKE_TOKEN not in f.read_text(encoding="utf-8")
    assert FAKE_TOKEN not in "\n".join(sm.smoke_test(c, "2026-12-05"))
    assert redact(f"?api_token={FAKE_TOKEN}&x=1") == "?api_token=***&x=1"
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def test_smoke_test_output(tmp_path, cfg):
    c = make(tmp_path, cfg)
    out = "\n".join(sm.smoke_test(c, "2026-12-05"))
    for s in ("/leagues : HTTP 200", "Premier League (8)", "Bundesliga (82)", "Couverture foot-picks : BUN, EPL",
              "Matchs du 2026-12-05 (UTC) : HTTP 200 ; 4 match(s) ; compos publiées : oui (2 match(s))"):
        assert s in out, s
    assert len(c.session.calls) == 2  # 1 à 2 appels, pas plus


# ----------------------------------------------------------------------------- appariement sûr
def _pick(home, away, league="EPL", day="2026-12-05", pid=1, ko="2026-12-05T15:00:00Z"):
    return {"id": pid, "league": league, "home_team": home, "away_team": away, "decision_date": day,
            "kickoff_utc": ko, "match_id": f"{league}_{day}_{home}_{away}".replace(" ", "_")}


EPL_NAMES = ["Arsenal", "Man City", "Wolves", "Tottenham", "Chelsea", "Liverpool"]
BUN_NAMES = ["Bayern Munich", "Dortmund", "Leverkusen", "Stuttgart"]


def test_safe_matching_rules(tmp_path, cfg, aliases):
    c = make(tmp_path, cfg, aliases)
    fx = sm.fixtures_for_date(c, "2026-12-05")
    f, why = sm.safe_fixture_for(_pick("Arsenal", "Man City"), fx, EPL_NAMES, aliases)
    assert f is not None and f["fixture_id"] == 19427001, why  # « Manchester City » : alias API-Football vérifié
    f, why = sm.safe_fixture_for(_pick("Wolves", "Tottenham"), fx, EPL_NAMES, aliases)
    assert f is None and "non vérifié" in why  # alias proposés, mais verified=0 -> jamais pour une proposition
    new = {(a.source_name, a.canonical, a.verified) for a in read_aliases(aliases) if a.source == "sportmonks"}
    assert ("Wolverhampton Wanderers", "Wolves", False) in new and ("Tottenham Hotspur", "Tottenham", False) in new
    assert ("Manchester City", "Man City", True) in new  # recopie d'un alias API-Football vérifié
    f, why = sm.safe_fixture_for(_pick("Bayern Munich", "Dortmund", "BUN", ko="2026-12-05T17:30:00Z"), fx,
                                 BUN_NAMES, aliases)
    assert f is None and "FC Bayern München" in why
    set_verified(aliases, "sportmonks", "BUN", "FC Bayern München", "Bayern Munich")  # relecture humaine
    f, _ = sm.safe_fixture_for(_pick("Bayern Munich", "Dortmund", "BUN"), fx, BUN_NAMES, aliases)
    assert f is not None and f["fixture_id"] == 19433003
    # match existant à la date : même affiche un autre jour -> refus
    f, why = sm.safe_fixture_for(_pick("Arsenal", "Man City", day="2026-12-06"), fx, EPL_NAMES, aliases)
    assert f is None and "non trouvé" in why
    # affiche inversée -> refus
    assert sm.safe_fixture_for(_pick("Man City", "Arsenal"), fx, EPL_NAMES, aliases)[0] is None


def test_matching_refuses_team_twice_same_day(tmp_path, cfg, aliases):
    data = load("sm_fixtures_date.json")
    dup = copy.deepcopy(data["data"][1])
    dup["id"], dup["name"], dup["lineups"] = 19427999, "Chelsea vs Arsenal", []
    dup["participants"] = [{"id": 18, "name": "Chelsea", "meta": {"location": "home"}},
                           {"id": 19, "name": "Arsenal", "meta": {"location": "away"}}]
    data["data"].append(dup)  # Arsenal jouerait deux fois le même jour : donnée incohérente -> refus
    c = make(tmp_path, cfg, aliases, session=FakeSession({"fixtures/date/2026-12-05": (200, data)}))
    fx = sm.fixtures_for_date(c, "2026-12-05")
    f, why = sm.safe_fixture_for(_pick("Arsenal", "Man City"), fx, EPL_NAMES, aliases)
    assert f is None and "deux fois" in why


# ----------------------------------------------------------------------------- titulaires habituels
def _past(c, k, starters, team=19, opp=9):
    """Match passé (k jours avant) avec la compo d'Arsenal ``starters`` (ids)."""
    d = NOW - timedelta(days=7 * k)
    sm.store_fixtures(c, [{"fixture_id": 1000 + k, "league_id": 8, "league": "EPL",
                           "kickoff_utc": d.strftime("%Y-%m-%dT%H:%M:%SZ"), "date_london": d.strftime("%Y-%m-%d"),
                           "state": "FT", "home_id": team, "home_name": "Arsenal", "away_id": opp, "away_name": "X",
                           "lineup": [{"team_id": team, "player_id": p, "player_name": f"P{p}", "starter": 1}
                                      for p in starters]}])


def test_usual_starters_and_absent_report(tmp_path, cfg):
    c = make(tmp_path, cfg)
    fx = {f["fixture_id"]: f for f in sm.fixtures_for_date(c, "2026-12-05")}
    f = fx[19427001]
    info = sm.lineup_report(c.con, f, _pick("Arsenal", "Man City"), cfg)
    assert info.known and info.text == "connue (Sportmonks) · compo officielle publiée" and info.absent == []
    base = list(range(100, 111))  # Raya … Martinelli ; 106 = Ødegaard
    for k in range(1, 6):  # 5 derniers matchs ; 106 titulaire 5/5, 111 (Trossard) 1/5, 199 titulaire 3/5
        xi = [p for p in base if p not in (110,)] + ([199] if k <= 3 else [110])
        _past(c, k, xi)
    _past(c, 6, [500, 501])  # 6e match : hors des 5 derniers, ignoré
    usual = dict(sm.usual_starters(c.con, 19, f["kickoff_utc"]))
    assert 106 in usual and 199 in usual and 110 not in usual and 500 not in usual  # 60 % de 5 = 3 matchs
    info = sm.lineup_report(c.con, f, _pick("Arsenal", "Man City"), cfg)
    assert info.known and "titulaires habituels absents" in info.text
    assert "Arsenal : " in info.text and "Martin Ødegaard (remplaçant)" in info.absent and "P199" in info.absent
    assert sm.usual_starters(c.con, 9, f["kickoff_utc"]) is None  # Man City : pas d'historique en cache
    not_yet = fx[19427002]
    assert sm.lineup_report(c.con, not_yet, None, cfg).known is False


# ----------------------------------------------------------------------------- ordre des sources
def test_sources_order():
    picks = pd.DataFrame([{"id": 1, "league": "EPL"}, {"id": 2, "league": "L1"}, {"id": 3, "league": "BUN"}])
    seen = {}

    def smf(p):
        seen["sm"] = list(p["id"])
        return {1: (True, "connue (Sportmonks) · compo officielle publiée", []), 3: None}  # 3 : non apparié

    def aff(p):
        seen["af"] = list(p["id"])
        return {int(i): (False, "pas encore publiée (API-Football)") for i in p["id"]}

    out = LU.combined_lineups(picks, {}, sportmonks_fn=smf, af_fn=aff, af_ok=lambda: (True, ""))
    assert seen == {"sm": [1, 2, 3], "af": [2, 3]}
    assert out[1][1].startswith("connue (Sportmonks)") and "API-Football" in out[2][1]
    seen.clear()
    out = LU.combined_lineups(picks, {}, sportmonks_fn=smf, af_fn=aff, af_ok=lambda: (False, "suspendu"))
    assert "af" not in seen and out[2] == (False, LU.NO_SOURCE) and out[2][1].startswith("inconnue")
    out = LU.combined_lineups(picks, {}, sportmonks_fn=lambda p: {}, af_fn=None)
    assert all(v == (False, LU.NO_SOURCE) for v in out.values())


def test_sportmonks_lineups_end_to_end(tmp_path, cfg, aliases):
    c = make(tmp_path, cfg, aliases)
    picks = pd.DataFrame([_pick("Arsenal", "Man City", pid=7), _pick("Wolves", "Tottenham", pid=8),
                          _pick("Lens", "Lille", "L1", pid=9)])
    out = LU.sportmonks_lineups(picks, cfg, client=c, candidates=lambda lg: EPL_NAMES)
    assert out[7][0] is True and out[7][1].startswith("connue (Sportmonks)")
    assert out[8] is None and 9 not in out  # 8 : alias non vérifié -> source suivante ; 9 : L1 hors offre
    paths = [p for p, _ in c.session.calls]
    assert paths == ["leagues", "fixtures/date/2026-12-05"]
    assert c.session.calls[1][1]["filters"] == "fixtureLeagues:8"
