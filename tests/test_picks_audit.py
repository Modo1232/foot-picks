"""Corrections après l'audit phase 3 (objections 17, 18, 20, 21), SANS réseau.

17 : le live suit la cadence du backtest v2 (plafonds et bankroll par relevé ``info_cutoff``) ;
     test d'équivalence live = ``simulate_rules`` sur la même séquence de candidats.
18 : appariement des noms sûr (alias non vérifiés, toponymes partagés, injectivité, calendrier).
20 : aucune clé dans les journaux, même en DEBUG.
21 : un seul compteur de quota par API, sous verrou.
Toutes les clés utilisées ici sont FACTICES.
"""
from __future__ import annotations

import copy
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from footpicks.backtest.engine import consensus_fair_probs, simulate_rules
from footpicks.config import load_config
from footpicks.data import odds_api, usage
from footpicks.data.odds_api import SNAPSHOTS_DDL, resolve_names, revalidate_snapshots, safe_events
from footpicks.data.team_names import ALIAS_FIELDS
from footpicks.data.usage import BudgetExceeded
from footpicks.picks import budget, settle, state
from footpicks.picks.core import group_bankroll, group_days, group_of, live_candidates
from footpicks.picks.today import propose, run_today

FAKE_KEY = "fake0fake1fake2fake3"  # valeur factice ; check-secrets: ignore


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


def empty_aliases(tmp_path: Path, rows: list[str] | None = None) -> Path:
    p = tmp_path / "aliases.csv"
    p.write_text(",".join(ALIAS_FIELDS) + "\n" + "".join(r + "\n" for r in rows or []), encoding="utf-8")
    return p


# =========================================================================== objection 17
def test_relevé_groups():
    assert group_of("2026-12-04") == pd.Timestamp("2026-12-04 12:00")   # vendredi
    assert group_of("2026-12-07") == pd.Timestamp("2026-12-04 12:00")   # lundi -> vendredi précédent
    assert group_of("2026-12-10") == pd.Timestamp("2026-12-08 12:00")   # jeudi -> mardi
    assert group_days(group_of("2026-12-05")) == ["2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07"]
    assert group_days(group_of("2026-12-09")) == ["2026-12-08", "2026-12-09", "2026-12-10"]


def _synthetic(seed: int = 7, start: str = "2026-11-27", n_days: int = 21, per_day: int = 3):
    """Candidats (colonnes CANDIDATE_COLUMNS), règlement du backtest, scores et infos annexes du live."""
    rng = np.random.default_rng(seed)
    rows, settle_rows, scores, side = [], [], [], {}
    for d in pd.date_range(start, periods=n_days):
        day = d.strftime("%Y-%m-%d")
        for k in range(per_day):
            home, away = f"H{d.day:02d}{k}", f"A{d.day:02d}{k}"
            mid = f"L1_{day}_{home}_{away}"
            hg, ag = int(rng.poisson(1.4)), int(rng.poisson(1.1))
            scores.append({"match_id": mid, "fthg": hg, "ftag": ag})
            p = rng.dirichlet([4, 2.5, 3])
            for j, sel in enumerate(["H", "D", "A"]):
                odds = round(float(1 / p[j] * rng.uniform(0.85, 1.35)), 2)
                p_mkt = float(p[j] * rng.uniform(0.80, 1.02))
                rows.append({"match_id": mid, "date": day, "league": "L1", "home_team": home, "away_team": away,
                             "market": "1X2", "selection": sel, "p_model": float(p[j]), "odds": odds, "p_market": p_mkt})
                won = {"H": hg > ag, "D": hg == ag, "A": hg < ag}[sel]
                settle_rows.append({"match_id": mid, "selection": sel, "won": float(won), "fair_close": odds,
                                    "fair_close_prop": odds, "close_fallback": False,
                                    "result_time": pd.Timestamp(f"{day} 21:00")})  # coup d'envoi 19:00 + 2 h
                side[(mid, sel)] = {"bookmaker": "winamax_fr", "api_market": "h2h", "consensus_books": [],
                                    "commence_utc": f"{day}T19:00:00Z"}
    return pd.DataFrame(rows), pd.DataFrame(settle_rows), pd.DataFrame(scores), side


def _run_live_daily(con, cfg, cands, scores, side, days):
    """Le live tourne chaque matin à 09:00 UTC : settle (résultats connus), puis décision sur les
    matchs encore à venir du relevé du jour (mêmes candidats que le backtest)."""
    for d in days:
        now = pd.Timestamp(f"{d} 09:00", tz="UTC")
        done = scores[scores["match_id"].str.split("_").str[1] < d]
        settle.run_settle(con, cfg, done, now)
        g = group_of(d)
        dd = cands["date"].astype(str)
        sub = cands[(np.array([group_of(x) == g for x in dd])) & (dd >= d).to_numpy()]
        propose(con, cfg, sub, side, now)


@pytest.mark.parametrize("seed", [7, 11, 2024])
def test_live_equals_backtest_simulate_rules(con, cfg, seed):
    """Même séquence de candidats : propositions du live (lancé CHAQUE jour) = paris de simulate_rules
    (cutoff). Plafonds 2 / 4 € par relevé, propositions des jours précédents comptées, bankroll du début
    du relevé (Kelly < plafond : la bankroll compte vraiment)."""
    cands, st, scores, side = _synthetic(seed)
    bets, journal, _eq = simulate_rules(cands, st, cfg, group_by="cutoff")
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-11-27", periods=22)]
    _run_live_daily(con, cfg, cands, scores, side, days)
    live = state.picks_df(con)
    assert len(bets) >= 8
    if seed == 7:
        assert (bets["stake"] < 2.0).any()  # test sensible : Kelly sous le plafond, la bankroll compte
    b = {(lab.split(":")[0], lab.split(":")[1].split("@")[0], round(float(s), 2), round(float(o), 2))
         for lab, s, o in zip(bets["label"], bets["stake"], bets["odds"], strict=True)}
    lv = {(r.match_id, r.selection, round(float(r.stake), 2), round(float(r.odds_proposed), 2))
          for r in live.itertuples(index=False)}
    assert lv == b
    # au plus 2 propositions et 4 € par relevé, jamais par jour civil
    live["group"] = [group_of(x) for x in live["decision_date"]]
    per = live.groupby("group").agg(n=("id", "size"), s=("stake", "sum"))
    assert (per["n"] <= 2).all() and (per["s"] <= 4.0 + 1e-9).all()
    # bankroll fictive finale = celle du backtest
    assert state.bankrolls(con, cfg)["fictive"] == pytest.approx(100 + bets["profit"].sum())


def test_group_caps_span_previous_days_of_window(con, cfg):
    """Vendredi : 2 propositions (4 €) ; samedi, de NOUVEAUX matchs à edge positif : 0 proposition (même
    relevé) ; mardi : nouveau relevé, de nouveau 2 propositions possibles."""
    cands, _st, _sc, side = _synthetic(3, start="2026-12-04", n_days=5, per_day=4)
    cands["p_market"] = cands["p_model"] * 0.8   # filtre CLV passé dès que l'edge modèle est > 0
    cands["odds"] = (1.30 / cands["p_model"]).round(2)  # edge +30 % partout -> mise plafonnée à 2 €
    fri = cands[cands["date"] == "2026-12-04"]
    out, _ = propose(con, cfg, fri, side, pd.Timestamp("2026-12-04 09:00", tz="UTC"))
    assert len(out) == 2 and sum(r["stake"] for r in out) == pytest.approx(4.0)
    sat = cands[cands["date"].isin(["2026-12-05", "2026-12-06", "2026-12-07"])]
    out, _ = propose(con, cfg, sat, side, pd.Timestamp("2026-12-05 09:00", tz="UTC"))
    assert out == []
    tue = cands[cands["date"] == "2026-12-08"]
    out, _ = propose(con, cfg, tue, side, pd.Timestamp("2026-12-08 09:00", tz="UTC"))
    assert len(out) == 2


def test_group_bankroll_counts_only_results_known_before_cutoff(cfg):
    picks = pd.DataFrame([
        # mardi 01/12, réglé avant le relevé du vendredi 04/12 12:00 -> compté
        {"decision_date": "2026-12-01", "kickoff_utc": "2026-12-01T19:00:00Z", "status": "proposée", "profit_fictive": -2.0},
        # vendredi 04/12 soir : résultat APRÈS le relevé du vendredi -> pas compté pour ce relevé
        {"decision_date": "2026-12-04", "kickoff_utc": "2026-12-04T19:45:00Z", "status": "proposée", "profit_fictive": 3.0},
        # annulée : jamais comptée
        {"decision_date": "2026-12-02", "kickoff_utc": "2026-12-02T19:00:00Z", "status": "annulée", "profit_fictive": 9.0},
    ])
    assert group_bankroll(picks, cfg, group_of("2026-12-05")) == pytest.approx(98.0)
    assert group_bankroll(picks, cfg, group_of("2026-12-08")) == pytest.approx(101.0)


def test_market_reference_uses_backtest_devig_without_offered_book(cfg):
    books = {"winamax_fr": [2.40, 3.30, 3.00], "betclic_fr": [2.30, 3.30, 3.10], "pinnacle": [2.20, 3.50, 3.60],
             "unibet_fr": [2.15, 3.40, 3.40]}
    ev = pd.DataFrame([{"match_id": "L1_2026-12-05_A_B", "league": "L1", "home_team": "A", "away_team": "B",
                        "commence_utc": "2026-12-05T19:00:00Z"}])
    probs = pd.DataFrame({"blend_p_h": [0.5], "blend_p_d": [0.25], "blend_p_a": [0.25], "blend_p_o25": [0.5],
                          "blend_p_u25": [0.5]}, index=["L1_2026-12-05_A_B"])
    c, side = live_candidates(ev, probs, {"L1_2026-12-05_A_B": {"h2h": books}}, cfg)
    h = c[c["selection"] == "H"].iloc[0]
    assert side[("L1_2026-12-05_A_B", "H")]["bookmaker"] == "winamax_fr"
    others = {k: v for k, v in books.items() if k != "winamax_fr"}
    from footpicks.backtest.metrics import devig_method
    assert devig_method(cfg) == "power"
    assert h["p_market"] == pytest.approx(consensus_fair_probs(others, method="power")[0])
    assert h["p_market"] != pytest.approx(consensus_fair_probs(others, method="proportional")[0])


# =========================================================================== objection 18
L1 = ["Paris SG", "Paris FC", "Lens", "Lille", "Marseille", "Brest"]


def test_psg_never_paris_fc_and_injective(tmp_path):
    al = empty_aliases(tmp_path)
    out, unres = resolve_names(["Paris Saint-Germain", "Paris Saint Germain", "Paris FC", "RC Lens"], "L1", L1,
                               aliases_csv=al)
    assert out.get("Paris Saint-Germain") in (None, "Paris SG") and out.get("Paris Saint Germain") in (None, "Paris SG")
    assert out["Paris FC"] == "Paris FC" and out["RC Lens"] == "Lens"
    assert len(set(out.values())) == len(out)


def test_shared_city_never_enough(tmp_path):
    al = empty_aliases(tmp_path)
    out, unres = resolve_names(["Sheffield Wednesday"], "EPL", ["Sheffield United", "Leeds", "Hull"], aliases_csv=al)
    assert out == {} and unres == ["Sheffield Wednesday"]
    out, unres = resolve_names(["Inter Milan", "AC Milan"], "SA", ["Milan", "Inter", "Roma"], aliases_csv=al)
    assert "Milan" not in out.values() and out.get("Inter Milan") is None
    out, _ = resolve_names(["Manchester City"], "EPL", ["Man City", "Man United"], aliases_csv=al)
    assert out == {}  # « Manchester » seul ne suffit pas : alias vérifié requis
    out, _ = resolve_names(["Real Madrid", "Atlético Madrid"], "LIGA", ["Real Madrid", "Ath Madrid", "Getafe"],
                           aliases_csv=al)
    assert out == {"Real Madrid": "Real Madrid"}  # nom identique : accepté ; « Madrid » seul : non


def test_injectivity_keeps_only_safe_name(tmp_path):
    al = empty_aliases(tmp_path)
    out, unres = resolve_names(["Leeds United", "Leeds"], "EPL", ["Leeds", "Man United"], aliases_csv=al)
    assert out == {"Leeds": "Leeds"} and unres == ["Leeds United"]
    al2 = empty_aliases(tmp_path, ["odds_api,EPL,Manchester United,Man United,manual,1"])
    out, unres = resolve_names(["Manchester United", "Man United"], "EPL", ["Man United", "Leeds"], aliases_csv=al2)
    assert out == {} and sorted(unres) == ["Man United", "Manchester United"]  # deux noms sûrs : ambigu


def _snap_rows(con, events: list[tuple[str, str, str, str, str]], snap="2026-12-05T08:00:00Z", league="L1"):
    """events : (nom domicile API, canonique, nom extérieur API, canonique, date)."""
    rows = []
    for hn, ht, an, at, day in events:
        mid = f"{league}_{day}_{ht}_{at}".replace(" ", "_")
        for bk, (h, d, a) in {"winamax_fr": (2.4, 3.3, 3.0), "betclic_fr": (2.3, 3.3, 3.1),
                              "pinnacle": (2.2, 3.5, 3.6), "unibet_fr": (2.15, 3.4, 3.4)}.items():
            for sel, o in (("H", h), ("D", d), ("A", a)):
                rows.append((snap, league, "soccer", f"ev_{mid}", f"{day}T19:00:00Z", hn, an, ht, at, mid, bk, snap,
                             "h2h", sel, None, o))
    con.executemany("INSERT OR REPLACE INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()


def _probs(up: pd.DataFrame) -> pd.DataFrame:
    r = {}
    for m in up["match_id"]:
        x = {}
        for pre in ("dc_", "gbm_", "pin_", "blend_"):
            x.update({pre + "p_h": 0.5, pre + "p_d": 0.25, pre + "p_a": 0.25, pre + "p_o25": 0.5, pre + "p_u25": 0.5})
        r[m] = x | {"dc_lam_h": 1.5, "dc_lam_a": 1.0}
    return pd.DataFrame.from_dict(r, orient="index")


def test_today_skips_unverified_alias_not_in_calendar_and_duplicates(con, cfg, tmp_path, caplog):
    al = empty_aliases(tmp_path, ["odds_api,L1,Olympique Lyonnais,Lyon,tokens,0",   # NON vérifié
                                  "odds_api,L1,Stade Rennais,Rennes,manual,1"])      # vérifié
    _snap_rows(con, [("Olympique Lyonnais", "Lyon", "Nantes", "Nantes", "2026-12-05"),
                     ("Stade Rennais", "Rennes", "Lens", "Lens", "2026-12-05"),
                     ("Nice", "Nice", "Brest", "Brest", "2026-12-06"),      # absent du calendrier
                     ("Metz", "Metz", "Lens", "Lens", "2026-12-05")])       # Lens deux fois le 05/12
    cal = pd.DataFrame([("L1", "2026-12-05", "Lyon", "Nantes"), ("L1", "2026-12-05", "Rennes", "Lens"),
                        ("L1", "2026-12-05", "Metz", "Lens"), ("L1", "2026-12-07", "Nice", "Brest")],
                       columns=["league", "date", "home_team", "away_team"])
    with caplog.at_level(logging.WARNING):
        res = run_today(con, cfg, "2026-12-05", pd.Timestamp("2026-12-05T09:00:00Z"), snapshot_fn=None,
                        leagues_today={"L1": 4}, predict_fn=_probs, calendar=cal, aliases_csv=al)
    msgs = "\n".join(res.messages)
    assert "L1_2026-12-05_Lyon_Nantes écarté : alias non vérifié" in msgs and "aliases --review" in msgs
    assert "L1_2026-12-06_Nice_Brest écarté : absent du calendrier" in msgs
    assert "Lens joue deux fois" in msgs
    assert res.n_matches == 0 and res.proposals.empty  # Rennes-Lens : écarté (Lens deux fois le même jour)
    assert any("aliases --review" in r.getMessage() for r in caplog.records)
    # sans le doublon, l'alias VÉRIFIÉ sert : Rennes – Lens est examiné
    con.execute("DELETE FROM odds_snapshots WHERE home_team = 'Metz'")
    con.commit()
    res = run_today(con, cfg, "2026-12-05", pd.Timestamp("2026-12-05T09:00:00Z"), snapshot_fn=None,
                    leagues_today={"L1": 4}, predict_fn=_probs, calendar=cal, aliases_csv=al)
    assert res.n_matches == 1 and list(res.proposals["match_id"]) == ["L1_2026-12-05_Rennes_Lens"]
    # sans calendrier : aucun match n'est apparié pour une proposition
    res = run_today(con, cfg, "2026-12-06", pd.Timestamp("2026-12-06T09:00:00Z"), snapshot_fn=None,
                    leagues_today={"L1": 4}, predict_fn=_probs, calendar=None, aliases_csv=al)
    assert res.proposals.empty and "calendrier indisponible" in "\n".join(res.messages)


def test_safe_events_two_names_same_team_in_one_snapshot(tmp_path):
    al = empty_aliases(tmp_path, ["odds_api,L1,Paris Saint-Germain,Paris SG,manual,1"])
    rows = pd.DataFrame([
        {"snapshot_utc": "s", "league": "L1", "match_id": "L1_2026-12-05_Paris_SG_Lens", "home_name": "Paris Saint-Germain",
         "home_team": "Paris SG", "away_name": "Lens", "away_team": "Lens"},
        {"snapshot_utc": "s", "league": "L1", "match_id": "L1_2026-12-06_Paris_SG_Nice", "home_name": "Paris SG",
         "home_team": "Paris SG", "away_name": "Nice", "away_team": "Nice"},
    ])
    cal = pd.DataFrame([("L1", "2026-12-05", "Paris SG", "Lens"), ("L1", "2026-12-06", "Paris SG", "Nice")],
                       columns=["league", "date", "home_team", "away_team"])
    keep, bad = safe_events(rows, cal, al)
    assert keep.empty and {b["match_id"] for b in bad} == set(rows["match_id"])


def test_revalidate_existing_mismatched_snapshots(con, tmp_path):
    al = empty_aliases(tmp_path, ["odds_api,L1,Paris Saint-Germain,Paris SG,manual,1"])
    _snap_rows(con, [("Paris Saint-Germain", "Paris FC", "Lens", "Lens", "2026-12-05"),   # faux : alias figé PSG
                     ("Lille", "Lille", "Brest", "Brest", "2026-12-05")], snap="2026-11-30T08:00:00Z")
    _snap_rows(con, [("Sheffield Wednesday", "Sheffield United", "Hull City", "Hull", "2026-12-05")],
               snap="2026-11-30T08:00:00Z", league="EPL")
    fixed = revalidate_snapshots(con, aliases_csv=al)
    assert {f["match_id"] for f in fixed} == {"L1_2026-12-05_Paris_FC_Lens", "EPL_2026-12-05_Sheffield_United_Hull"}
    left = {r[0] for r in con.execute("SELECT DISTINCT match_id FROM odds_snapshots WHERE match_id IS NOT NULL")}
    assert left == {"L1_2026-12-05_Lille_Brest"}
    assert revalidate_snapshots(con, aliases_csv=al) == []  # idempotent


def test_frozen_alias_table_has_no_toponym_only_mismatch():
    """Aucun alias figé ne contredit l'appariement sûr (PSG -> Paris FC, Sheffield Wednesday -> Sheffield United…)."""
    from footpicks.data.team_names import ALIASES_CSV, best_match_safe, normalize, read_aliases

    al = [a for a in read_aliases(ALIASES_CSV) if a.source in ("odds_api", "api_football")]
    by_lg: dict[str, set[str]] = {}
    for a in al:
        by_lg.setdefault(a.league, set()).add(a.canonical)
    bad = []
    for a in al:
        got, _m = best_match_safe(a.source_name, {normalize(c): c for c in by_lg[a.league]})
        if got is not None and got != a.canonical:
            bad.append((a.league, a.source_name, a.canonical, got))
    assert bad == []
    traps = {("Paris Saint-Germain", "Paris FC"), ("Paris Saint Germain", "Paris FC"),
             ("Sheffield Wednesday", "Sheffield United"), ("Inter Milan", "Milan")}
    assert not traps & {(a.source_name, a.canonical) for a in al}


def test_cli_aliases_review_lists_unverified(tmp_path, monkeypatch, capsys):
    from footpicks import cli
    from footpicks.data import team_names

    al = empty_aliases(tmp_path, ["odds_api,L1,Olympique Lyonnais,Lyon,tokens,0", "odds_api,L1,Stade Rennais,Rennes,manual,1"])
    monkeypatch.setattr(team_names, "ALIASES_CSV", al)
    assert cli.main(["aliases", "--review"]) == 0
    out = capsys.readouterr().out
    assert "Olympique Lyonnais" in out and "Stade Rennais" not in out and "1 alias à vérifier" in out


# =========================================================================== objection 20
def test_urllib3_debug_never_shows_key(caplog):
    from footpicks.secrets import install_log_redaction

    logging.basicConfig(level=logging.DEBUG)
    install_log_redaction()
    assert logging.getLogger("urllib3").level >= logging.WARNING
    # même si un appelant remet urllib3 en DEBUG, le filtre masque la valeur
    lg = logging.getLogger("urllib3.connectionpool")
    old = lg.level
    lg.setLevel(logging.DEBUG)
    try:
        with caplog.at_level(logging.DEBUG):
            lg.debug('%s://%s:%s "%s %s %s" %s %s', "https", "api.the-odds-api.com", 443, "GET",
                     f"/v4/sports/soccer_epl/odds?markets=h2h&apiKey={FAKE_KEY}", "HTTP/1.1", 200, 2)
            logging.getLogger("footpicks.data.odds_api").debug("url=/v4/odds?apiKey=%s", FAKE_KEY)
    finally:
        lg.setLevel(old)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "apiKey=***" in text and FAKE_KEY not in text


# =========================================================================== objection 21
def test_quota_reserve_is_atomic_under_concurrency(tmp_path):
    """16 processus légers réservent 1 crédit chacun pour un budget de 10 : exactement 10 passent."""
    db = tmp_path / "state.sqlite"
    usage.connect(db).close()
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    ok, ko = [], []
    barrier = threading.Barrier(16)

    def check(c: sqlite3.Connection) -> None:
        used = usage.used_this_month(c, "odds_api", now)
        if used + 1 > 10:
            raise BudgetExceeded(f"{used}")

    def worker() -> None:
        c = usage.connect(db)
        barrier.wait()
        try:
            usage.reserve(c, "odds_api", 1, check, now=now)
            ok.append(1)
        except BudgetExceeded:
            ko.append(1)
        finally:
            c.close()

    th = [threading.Thread(target=worker) for _ in range(16)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    c = usage.connect(db)
    assert len(ok) == 10 and len(ko) == 6 and usage.used_this_month(c, "odds_api", now) == 10


class _Resp:
    def __init__(self, headers):
        self.headers, self.status_code = headers, 200

    def json(self):
        return []


def test_data_cli_and_live_share_one_counter(tmp_path, monkeypatch, cfg):
    """La CLI données (OddsApiClient() sans base) compte dans le compteur unique (state.sqlite) ; le live le
    voit tel quel ; pas de double comptage ; une erreur réseau laisse le coût prévu compté."""
    sp = tmp_path / "state.sqlite"
    monkeypatch.setattr(usage, "counter_path", lambda config=None: sp)
    monkeypatch.setattr(odds_api, "path_of", lambda k: tmp_path / ("footpicks.sqlite" if k == "db" else "raw"))

    class Sess:
        fail = False

        def get(self, url, params=None, timeout=None):
            if Sess.fail:
                raise requests.ConnectionError("boom")
            return _Resp({"x-requests-last": "1", "x-requests-used": "7", "x-requests-remaining": "493"})

    clk = lambda: datetime(2026, 11, 30, 12, tzinfo=UTC)  # noqa: E731
    cl = odds_api.OddsApiClient(session=Sess(), key=FAKE_KEY, clock=clk)
    assert cl.usage_db == sp and cl.db_path == tmp_path / "footpicks.sqlite"
    cl.odds("soccer_epl", markets=["h2h"], bookmakers=["winamax_fr"])
    live = state.connect(sp, main_db=tmp_path / "footpicks.sqlite")
    now = clk()
    assert usage.day_row(live, "odds_api", "2026-11-30")["credits"] == 1      # compté une seule fois
    assert budget.odds_status(live, cfg, now).used == 7                     # en-tête x-requests-used
    main = sqlite3.connect(tmp_path / "footpicks.sqlite")
    assert main.execute("SELECT COUNT(*) FROM api_usage").fetchone()[0] == 0  # plus de second compteur
    Sess.fail = True
    with pytest.raises(odds_api.OddsApiError):
        cl.odds("soccer_epl", markets=["h2h"], bookmakers=["winamax_fr"])
    assert usage.day_row(live, "odds_api", "2026-11-30")["credits"] == 2      # coût prévu gardé


def test_legacy_second_counter_absorbed_once(tmp_path):
    main = tmp_path / "footpicks.sqlite"
    m = usage.connect(main)
    now = datetime(2026, 11, 29, 21, tzinfo=UTC)
    usage.record(m, "odds_api", credits=1, header_used=1, now=now)
    usage.record(m, "api_football", credits=34, now=now)
    m.close()
    sp = tmp_path / "state.sqlite"
    s = usage.connect(sp)
    usage.record(s, "odds_api", credits=1, header_used=1, now=now)  # déjà recopié par l'ancien seed_usage
    s.close()
    for _ in range(2):  # deux connexions : jamais compté deux fois
        c = state.connect(sp, main_db=main)
        c.close()
    c = state.connect(sp, main_db=main)
    assert usage.day_row(c, "odds_api", "2026-11-29")["credits"] == 1
    assert usage.day_row(c, "api_football", "2026-11-29")["credits"] == 34
    assert c.execute("SELECT COUNT(*) FROM fd.api_usage").fetchone()[0] == 0
