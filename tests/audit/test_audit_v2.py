"""Vérifications de l'AUDITEUR (phase 3, v2) : horloge, modèle sans marché, filtre CLV, combinés,
quotas et clés d'API, appariement des noms, journal des essais.

Rapide (< 60 s) sur les résultats figés de data/backtest/v2 et la base.
Mise à jour du 30/11/2026 (agent BACKTEST, après les décisions du chef de projet) : objections 15, 16, 19, 22, 24
corrigées (mesure « power », joint_ratio v2, tri stable DC, Holm sans doublons) ; xfail retirés pour 22 (corrigée
ici), 18 et 20 (corrigées par l'agent PROPOSITIONS) ; les tests 15/16 reconstruisent l'artefact en demandant
explicitement la méthode proportionnelle. Les expériences lourdes
(LightGBM, chaîne complète) sont marquées ``slow`` et ne tournent qu'avec ``FOOTPICKS_SLOW=1``.
Les ``xfail(strict=True)`` encodent des objections : ils passeront à « XPASS » (donc échoueront)
quand le défaut sera corrigé, ce qui obligera à les retirer.
"""
from __future__ import annotations

import http.server
import json
import logging
import os
import pickle
import shutil
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from footpicks.config import ROOT, load_config, path_of

V2 = ROOT / "data" / "backtest" / "v2"
RES_V2 = V2 / "results_v2.pkl"
IND = ROOT / "data" / "backtest" / "independence_validation.json"
TRIALS = ROOT / "docs" / "essais" / "configurations.jsonl"
HAS_DB = path_of("db").exists()
SLOW = pytest.mark.skipif(os.environ.get("FOOTPICKS_SLOW") != "1", reason="lent : FOOTPICKS_SLOW=1 pour lancer")
RESULT_COLS = ["fthg", "ftag", "hthg", "htag", "hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar", "home_xg", "away_xg"]


# --------------------------------------------------------------------------- outils
def _scramble_after(m: pd.DataFrame, cutoff: pd.Timestamp, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Résultats, stats, xG et clôtures aléatoires pour tout match NON terminé au cutoff ; cotes
    d'ouverture aléatoires pour tout match relevé après le cutoff. Renvoie (données, masque des
    matchs dont l'info_cutoff <= cutoff, qui doivent rester identiques)."""
    from footpicks.clock import info_cutoff, result_time

    rng = np.random.default_rng(seed)
    late = (result_time(m) >= cutoff).to_numpy()
    after = (info_cutoff(m) > cutoff).to_numpy()
    x = m.copy()
    for c in RESULT_COLS:
        if c in x.columns:
            x.loc[late, c] = rng.integers(0, 6, late.sum())
    x.loc[late, "ftr"] = np.where(x.loc[late, "fthg"] > x.loc[late, "ftag"], "H",
                                  np.where(x.loc[late, "fthg"] < x.loc[late, "ftag"], "A", "D"))
    for c in [c for c in x.columns if c.startswith(("psc_", "pc_", "b365c_", "avgc_"))]:
        x.loc[late, c] = rng.uniform(1.05, 15, late.sum())
    for c in [c for c in x.columns if c.startswith(("ps_", "b365_", "avg_", "max_")) or c in ("p_o25", "p_u25")]:
        x.loc[after, c] = rng.uniform(1.05, 15, after.sum())
    return x, (info_cutoff(m) <= cutoff).to_numpy()


def _odds_columns(m: pd.DataFrame) -> list[str]:
    return [c for c in m.columns if c.startswith(("ps_", "psc_", "b365", "avg", "max", "p_", "pc_"))]


# --------------------------------------------------------------------------- 1. horloge (cas limites)
def test_clock_edge_cases_synthetic() -> None:
    from footpicks.clock import info_cutoff, result_time

    days = pd.date_range("2024-02-05", "2024-02-11")  # lundi -> dimanche
    m = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "kickoff": days + pd.Timedelta(hours=20), "season": "2324"})
    co = info_cutoff(m)
    expect = ["2024-02-02 12:00", "2024-02-06 12:00", "2024-02-06 12:00", "2024-02-06 12:00",
              "2024-02-09 12:00", "2024-02-09 12:00", "2024-02-09 12:00"]
    assert list(co) == [pd.Timestamp(e) for e in expect]
    rt = result_time(m)
    # vendredi 20:00 -> connu vendredi 22:00 : PAS connu au relevé du vendredi 12:00 (ni pour sam./dim./lun.)
    assert rt.iloc[4] > co.iloc[4]
    # samedi inconnu pour dimanche ; mardi soir inconnu pour jeudi (même relevé du mardi)
    assert rt.iloc[5] > co.iloc[6] and rt.iloc[1] > co.iloc[3]
    # lundi soir connu au relevé du mardi suivant
    assert rt.iloc[0] < co.iloc[1]
    # avant 1920 : heure inconnue -> lendemain 00:00 (un jeudi est connu au relevé du vendredi)
    old = pd.DataFrame({"date": ["2019-02-07", "2019-02-08"], "kickoff": pd.to_datetime(["2019-02-07 15:00", "2019-02-08 15:00"]),
                        "season": "1819"})
    rto = result_time(old)
    assert list(rto) == [pd.Timestamp("2019-02-08"), pd.Timestamp("2019-02-09")]
    assert rto.iloc[0] < pd.Timestamp("2019-02-08 12:00") < rto.iloc[1]


@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_no_tuesday_or_friday_kickoff_before_noon() -> None:
    from footpicks.data import load_matches

    m = load_matches(seasons=["1920", "2021", "2122", "2223", "2324", "2425"])
    ko = pd.to_datetime(m["kickoff"])
    tf = ko[ko.dt.weekday.isin([1, 4])]
    assert tf.dt.hour.min() >= 12 and (tf.dt.hour * 60 + tf.dt.minute).min() > 12 * 60


@pytest.mark.skipif(not HAS_DB, reason="base absente")
@pytest.mark.parametrize("cutoff,leagues", [("2024-02-09 12:00", ["EPL"]), ("2024-01-30 12:00", ["EPL"]),
                                            ("2019-02-08 12:00", ["EPL"])])
def test_scramble_after_cutoff_dc_and_features_identical(cutoff: str, leagues: list[str]) -> None:
    """Vendredi (sam./dim./lun. + vendredi soir), mardi (semaine), saison < 1920 sans heure : DC et
    TOUS les groupes de features du vendredi identiques à 0,0 près pour les matchs relevés <= cutoff."""
    from footpicks.features import build_features
    from footpicks.models.dixon_coles import walk_forward_dc
    from footpicks.models.pipeline import dc_kwargs, load_params

    C = pd.Timestamp(cutoff)
    seasons = [s for s in ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324"] if s <= ("1819" if C.year < 2020 else "2324")]
    m = __import__("footpicks.data", fromlist=["load_matches"]).load_matches(leagues=leagues, seasons=seasons)
    m["season"] = m["season"].astype(str)
    x, keep = _scramble_after(m, C)
    ids = m["match_id"][keep]
    fa, fb = build_features(m), build_features(x)
    assert (fa.loc[ids] - fb.loc[ids]).abs().max().max() == 0.0
    kw = dc_kwargs(load_params(version="v2"))
    da, db = walk_forward_dc(m, **kw), walk_forward_dc(x, **kw)
    ii = [i for i in ids if i in da.index]
    assert float((da.loc[ii] - db.loc[ii]).abs().max().max()) == 0.0
    jj = [i for i in m["match_id"][~keep] if i in da.index]
    assert float((da.loc[jj] - db.loc[jj]).abs().max().max()) > 0.01  # test sensible


@SLOW
@pytest.mark.slow
@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_full_v2_chain_scramble_saturday_for_sunday() -> None:
    """Chaîne complète v2 (DC, GBM, nomkt_, blend_) sur 2324, brouillage au relevé du vendredi
    09/02/2024 12:00 (y compris vendredi soir et samedi) : 1 092 matchs identiques à 0,0 (vérifié : 0,0)."""
    from footpicks.models import predict_walk_forward
    from footpicks.data import load_matches

    m = load_matches(seasons=["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324"])
    m["season"] = m["season"].astype(str)
    x, keep = _scramble_after(m, pd.Timestamp("2024-02-09 12:00"))
    a = predict_walk_forward(m, ["2324"], version="v2")
    b = predict_walk_forward(x, ["2324"], version="v2")
    ids = [i for i in m["match_id"][keep] if i in a.index]
    assert float((a.loc[ids] - b.loc[ids]).abs().max().max()) == 0.0


@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_dc_independent_of_future_rows() -> None:
    """Objection 22 CORRIGÉE (30/11/2026, agent BACKTEST) : tri stable (date, match_id) dans Dixon-Coles ;
    xfail strict retiré. Les probas d'une saison ne dépendent plus des saisons futures chargées."""
    from footpicks.data import load_matches
    from footpicks.models.dixon_coles import walk_forward_dc
    from footpicks.models.pipeline import dc_kwargs, load_params

    m = load_matches(leagues=["EPL"], seasons=["1516", "1617", "1718", "1819", "1920", "2021"])
    m["season"] = m["season"].astype(str)
    kw = dc_kwargs(load_params(version="v2"))
    a = walk_forward_dc(m[m["season"] <= "1920"], **kw)
    b = walk_forward_dc(m, **kw)
    ids = m["match_id"][m["season"] == "1920"]
    ids = [i for i in ids if i in a.index]
    assert float((a.loc[ids] - b.loc[ids]).abs().max().max()) == 0.0


# --------------------------------------------------------------------------- 2. absences
def test_abs_never_in_friday_model() -> None:
    from footpicks.features import FEATURE_GROUPS, LATE_FEATURE_GROUPS
    from footpicks.models.pipeline import load_params

    assert "abs" in LATE_FEATURE_GROUPS and "abs" not in FEATURE_GROUPS
    assert load_params(version="v2")["gbm"]["feature_groups"] == []
    assert load_params(version="v1")["gbm"]["feature_groups"] == ["mkt"]


# --------------------------------------------------------------------------- 3. filtre CLV
def test_consensus_excludes_offered_book() -> None:
    from footpicks.backtest.engine import consensus_fair_probs

    from footpicks.markets import devig

    books = {"winamax_fr": [2.0, 3.4, 4.0], "pinnacle": [2.1, 3.6, 4.2], "betclic_fr": [1.9, 3.3, 4.1]}
    p = consensus_fair_probs(books, exclude="winamax_fr")
    # objection 15 corrigée (30/11/2026) : consensus dévigoré « power » par défaut (proportionnel en sensibilité)
    q = np.mean([devig(np.array(v), "power") for k, v in books.items() if k != "winamax_fr"], axis=0)
    assert np.allclose(p, q)
    qp = np.mean([1 / np.array(v) / (1 / np.array(v)).sum() for k, v in books.items() if k != "winamax_fr"], axis=0)
    assert np.allclose(consensus_fair_probs(books, exclude="winamax_fr", method="proportional"), qp)
    # seul bookmaker relevé : il redevient sa propre référence -> le filtre (cote > 1,02/p) ne peut jamais passer
    alone = consensus_fair_probs({"winamax_fr": [2.0, 3.4, 4.0]}, exclude="winamax_fr")
    assert np.all(np.array([2.0, 3.4, 4.0]) * alone < 1.02)


@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_filter_only_clv_is_a_proportional_devig_artefact() -> None:
    """Objection 15 : la CLV « filtre seul » (+0,4 % pseudo-test) et celle des variantes viennent de la
    méthode proportionnelle appliquée à la CLÔTURE Pinnacle, qui surestime les outsiders (cote
    moyenne des sélections ≈ 8-9). Avec la méthode « power », la CLV devient franchement négative.

    CORRIGÉE le 30/11/2026 (agent BACKTEST) : ``metrics.devig_method: power`` (filtre ET clôture). Le test
    reconstruit l'artefact en demandant explicitement la méthode proportionnelle, puis vérifie que la mesure
    par défaut (power) ne donne plus de CLV positive au filtre seul."""
    from footpicks.backtest import engine
    from footpicks.data import load_matches
    from footpicks.markets import devig

    cfg = load_config()
    m = load_matches(seasons=["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"])
    mi = m.set_index("match_id")
    probs = pd.DataFrame(1 / 3, index=mi.index, columns=[f"x_{c}" for c in ("p_h", "p_d", "p_a", "p_o25", "p_u25")])
    c, s = engine.build_candidates(m, probs, "x_", "b365", 0.065, "proportional")  # la mesure d'avant l'audit
    c = c.merge(s, on=["match_id", "selection"])
    c = c[(c["odds"] >= 1.5) & c["selection"].isin(["H", "D", "A", "O2.5", "U2.5"])].reset_index(drop=True)

    def pw(cols: list[str]) -> np.ndarray:
        x = mi[cols].to_numpy(float)
        out = np.full(x.shape, np.nan)
        g = np.isfinite(x).all(1)
        out[g] = devig(x[g], method="power")
        return out

    P = np.hstack([pw(["psc_h", "psc_d", "psc_a"]), pw(["pc_o25", "pc_u25"])])
    row = mi.index.get_indexer(c["match_id"])
    colj = c["selection"].map({"H": 0, "D": 1, "A": 2, "O2.5": 3, "U2.5": 4}).to_numpy()
    p_pow = P[row, colj]
    clv_prop = np.log(c["odds"] / c["fair_close"]).to_numpy()
    clv_pow = np.log(c["odds"].to_numpy() * p_pow)
    ok = engine.clv_mask(c, cfg)
    assert ok.sum() > 1000
    assert np.nanmean(clv_prop[ok]) > 0                      # ce que rapporte le backtest (+0,75 % sur 9 saisons)
    assert np.nanmean(clv_pow[ok]) < -0.03                   # power : ≈ −4,5 %
    long_ = ok & (c["odds"].to_numpy() > 12)
    assert np.nanmean(clv_prop[long_]) - np.nanmean(clv_pow[long_]) > 0.08   # biais ≈ 12 points au-delà de 12
    # calibration : sur toutes les cotes Bet365 > 6, le proportionnel surestime la fréquence observée, power beaucoup moins
    L = c["odds"].to_numpy() > 6
    obs = c.loc[L, "won"].mean()
    assert (1 / c.loc[L, "fair_close"]).mean() - obs > 0.007
    assert abs(np.nanmean(p_pow[L]) - obs) < (1 / c.loc[L, "fair_close"]).mean() - obs
    # mesure par défaut après correction (filtre ET clôture power) : 205 sélections, CLV ≈ −1,2 %, plus de CLV positive
    d, sd = engine.build_candidates(m, probs, "x_", "b365", 0.065)
    d = d.merge(sd, on=["match_id", "selection"])
    d = d[(d["odds"] >= 1.5)].reset_index(drop=True)
    okd = engine.clv_mask(d, cfg)
    assert 100 < okd.sum() < ok.sum() / 4
    assert np.nanmean(np.log(d["odds"] / d["fair_close"])[okd]) < 0


RES_V2_OLD = V2 / "results_v2_proportionnel_avant_audit.pkl"


@pytest.mark.skipif(not RES_V2.exists(), reason="résultats v2 absents")
def test_v2_results_structure_same_ids_and_holm() -> None:
    """État APRÈS correction (30/11/2026) : mesure « power » (objections 15-16), Holm sans doublons (24)."""
    with open(RES_V2, "rb") as f:
        r = pickle.load(f)
    assert r["devig_method"] == "power"
    # objection 24 corrigée : 42 variantes avant dédoublonnage, Holm sur les variantes DISTINCTES
    assert r["n_holm_raw"] == 42 and r["n_holm"] < 42 and r["n_significant"] == 0
    assert r["n_trials_selection"] == 87
    for pk, p in r["periods"].items():
        if pk == "abs_2425":
            continue
        ids = {tuple(v["match_ids"]) for v in p["variants"].values()}
        assert len(ids) == 1, pk  # v1 et v2 : mêmes match_id, mêmes règles
        for v in p["variants"].values():
            if len(v["bets"]):
                assert "clv_prop" in v["bets"].columns  # sensibilité proportionnelle rapportée
    # objection 16 : avec le filtre « power », la variante FR simulée sans marché n'a plus de proposition en validation
    assert r["periods"]["validation"]["variants"]["v2_nomkt|fr_sim|simples"]["metrics"]["n"] == 0
    # objection 15 : le « filtre seul » n'a plus de CLV positive en pseudo-test
    assert r["periods"]["pseudo"]["filter_only"]["clv_filter"] < 0
    assert r["periods"]["pseudo"]["filter_only"]["clv_filter_prop"] > 0  # l'ancien +0,4 %, artefact


@pytest.mark.skipif(not RES_V2_OLD.exists(), reason="résultats v2 d'avant l'audit absents")
def test_v2_results_before_audit_were_proportional_artefacts() -> None:
    """Résultats d'AVANT l'audit (conservés) : la « CLV +9,6 % » de Sans marché · FR simulée venait de 0 pari gagné
    sur 18 à cote ≈ 15 ; remesurée en « power » elle disparaît (≈ 0 %)."""
    with open(RES_V2_OLD, "rb") as f:
        r = pickle.load(f)
    assert r["n_holm"] == 42 and r["n_significant"] == 0
    assert r["n_trials"] == 110 and r["n_trials_selection"] == 87
    v = r["periods"]["validation"]["variants"]
    assert v["v2_nomkt|b365|simples"]["metrics"]["p_value"] < 0.05 and v["v2_nomkt|b365|simples"]["metrics"]["p_holm"] == 1.0
    fr = v["v2_nomkt|fr_sim|simples"]
    assert fr["metrics"]["n"] == 18 and fr["bets"]["won"].sum() == 0 and fr["metrics"]["clv_lo"] > 0  # « CLV +9,6 % » avec 0/18
    assert fr["bets"]["odds"].mean() > 14
    with open(RES_V2, "rb") as f:
        new = pickle.load(f)
    aa = new["avant_audit"]["validation::v2_nomkt|fr_sim|simples"]
    assert aa["clv_prop"] > 0.09 and abs(aa["clv_power"]) < 0.01


# --------------------------------------------------------------------------- 4. sans marché
@SLOW
@pytest.mark.slow
@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_nomkt_reads_no_odds() -> None:
    """Toutes les cotes (ouverture, clôture, Bet365, moyenne, max) brouillées : dc_, gbm_, nomkt_ identiques ;
    blend_ change (test sensible)."""
    from footpicks.data import load_matches
    from footpicks.models import predict_walk_forward

    m = load_matches(leagues=["EPL", "SA"], seasons=["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223"])
    m["season"] = m["season"].astype(str)
    x = m.copy()
    rng = np.random.default_rng(3)
    for c in _odds_columns(m):
        x[c] = rng.uniform(1.05, 15, len(x))
    a = predict_walk_forward(m, ["2223"], version="v2")
    b = predict_walk_forward(x, ["2223"], version="v2")
    for pre in ("dc_", "gbm_", "nomkt_"):
        cols = [c for c in a.columns if c.startswith(pre)]
        assert float((a[cols] - b[cols]).abs().max().max()) == 0.0, pre
    cols = [c for c in a.columns if c.startswith("blend_")]
    assert float((a[cols] - b[cols]).abs().max().max()) > 0.01


def test_nomkt_configuration_has_no_market_source() -> None:
    from footpicks.features import MARKET_GROUPS
    from footpicks.models.pipeline import load_params

    p = load_params(version="v2")
    assert "pin_" not in p["nomkt"]["sources"]
    assert not set(p["gbm"]["feature_groups"]) & set(MARKET_GROUPS)
    assert p["dc"]["w_xg"] == 0.0


# --------------------------------------------------------------------------- 6. combinés
@pytest.mark.skipif(not IND.exists(), reason="test d'indépendance absent")
def test_joint_ratio_is_pooled_and_dominated_by_dc_gbm() -> None:
    """Objection 19 : 0,775 = moyenne de 6 couples modèle × cotes à poids égal (33 333 paires chacun sauf
    blend), sur les probas v1 (horloge « date »), et appliquée au mélange v2 dont le propre ratio n'est pas rejeté."""
    o = json.loads(IND.read_text(encoding="utf-8"))
    assert abs(o["verdict"]["joint_ratio"] - 0.775) < 1e-3
    pv = o["par_variante"]
    assert pv["blend_|b365"]["ratio_lo"] < 1 < pv["blend_|b365"]["ratio_hi"]
    n_dc_gbm = sum(pv[k]["n"] for k in pv if not k.startswith("blend_"))
    n_blend = sum(pv[k]["n"] for k in pv if k.startswith("blend_"))
    assert n_dc_gbm / (n_dc_gbm + n_blend) > 0.9
    assert o["saisons"] == ["2223", "2324", "2425"]   # jamais 2526
    pv_mtime = (ROOT / "data" / "backtest" / "probs_validation.pkl").stat().st_mtime
    assert pv_mtime < (V2 / "probs_v2_dev.pkl").stat().st_mtime  # probas v1 (avant l'horloge v1.1), pas v2


IND_V2 = ROOT / "data" / "backtest" / "independence_v2.json"


@pytest.mark.skipif(not IND_V2.exists(), reason="test d'indépendance v2 absent")
def test_joint_ratio_reestimated_on_v2_blend() -> None:
    """Objection 19 CORRIGÉE (30/11/2026) : ratio ré-estimé sur le mélange v2, 2223-2425 (jamais 2526), paires du
    même relevé ; config.yaml recopie la valeur ; combinés toujours désactivés par défaut. (L'ancien fichier v1
    reste vérifié par le test précédent : il documente d'où venait 0,775.)"""
    o = json.loads(IND_V2.read_text(encoding="utf-8"))
    assert o["saisons"] == ["2223", "2324", "2425"] and "mélange v2" in o["modele"] and "relevé" in o["paires"]
    ind = load_config()["picks"]["combos"]
    assert ind["enabled"] is False
    assert abs(ind["independence"]["joint_ratio"] - o["verdict"]["joint_ratio"]) < 1e-3
    assert ind["independence"]["product_rejected"] == o["verdict"]["product_rejected"]


# --------------------------------------------------------------------------- 7. quotas et clés
class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = b"[]"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("x-requests-last", "0")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a: object) -> None:
        pass


def test_odds_api_key_never_logged_at_debug(tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """Objection 20 CORRIGÉE par l'agent PROPOSITIONS (30/11/2026) : xfail strict retiré (le test passait en XPASS)."""
    from footpicks.data import odds_api

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setattr(odds_api, "BASE_URL", f"http://127.0.0.1:{srv.server_port}/v4")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        fake = "AUDITFAKEKEY0123456789abcdef0000"
        cl = odds_api.OddsApiClient(db_path=tmp_path / "u.sqlite", cache_dir=tmp_path / "raw", key=fake, monthly_budget=450)
        cl.session.trust_env = False
        with caplog.at_level(logging.DEBUG):
            cl.odds("soccer_epl", markets=["h2h"], bookmakers=["pinnacle"])
        assert not any(fake in r.getMessage() for r in caplog.records)
    finally:
        srv.shutdown()


def test_odds_api_key_not_in_disk_caches() -> None:
    from footpicks.secrets import get_key

    key = get_key("ODDS_API_KEY", required=False)
    if not key or len(key) < 8:
        pytest.skip("clé absente")
    hits = []
    for root in (ROOT / "data", ROOT / "docs", ROOT / "logs"):
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.stat().st_size < 200_000_000:
                try:
                    if key.encode() in p.read_bytes():
                        hits.append(str(p.relative_to(ROOT)))
                except OSError:
                    pass
    assert hits == [], f"clé {key[:4]}… trouvée dans {hits}"


def test_two_usage_counters_do_not_see_each_other(tmp_path: Path) -> None:
    """Objection 21 : la CLI données (footpicks.sqlite) et le mode live (state.sqlite) tiennent deux
    compteurs The Odds API distincts ; chacun ignore les crédits de l'autre tant qu'il n'a pas relu
    l'en-tête x-requests-used (dépassement borné par un appel, plus si les deux tournent ensemble)."""
    from datetime import UTC, datetime

    from footpicks.data import usage

    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    a, b = usage.connect(tmp_path / "footpicks.sqlite"), usage.connect(tmp_path / "state.sqlite")
    usage.record(a, "odds_api", credits=2, header_used=2, now=now)
    usage.record(b, "odds_api", credits=440, header_used=442, now=now)
    assert usage.used_this_month(a, "odds_api", now) == 2       # alors que 442 sont consommés
    assert usage.used_this_month(b, "odds_api", now) == 442


def test_check_secrets_detects_url_query_key() -> None:
    """Objection 25 CORRIGÉE par l'agent PROPOSITIONS (30/11/2026) : assertion inversée (avant : check_secrets ne
    voyait que NOM_MAJUSCULE=valeur et une URL avec apiKey=… passait ; maintenant elle est détectée)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_secrets", ROOT / "scripts" / "check_secrets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.scan_text("ODDS_API_KEY=fake0fake1fake2fake3\n")  # check-secrets: ignore
    assert mod.scan_text('url = "https://api.the-odds-api.com/v4/sports?apiKey=fake0fake1fake2fake3"\n')  # check-secrets: ignore


# --------------------------------------------------------------------------- 8. 2526 et journal
def test_2526_never_in_selection_trials() -> None:
    rows = [json.loads(l) for l in TRIALS.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = [r for r in rows if "2526" in json.dumps(r.get("saisons")) and r["etape"] != "holdout"]
    assert bad == []
    sel = [r for r in rows if r["etape"] in ("dc_grille", "variante", "ablation", "ablation_couverte")]
    assert len(sel) == 87
    for r in sel:
        assert "2526" not in json.dumps(r)
    # les lectures de 2526 en v2 sont postérieures à la dernière sélection v2 (aucun choix après lecture)
    t_sel = max(r["horodatage"] for r in sel if r["version"] == "v2")
    t_26 = min(r["horodatage"] for r in rows if r["etape"] == "holdout" and r["version"] == "v2")
    assert t_26 > t_sel


def test_tuning_and_combos_refuse_2526() -> None:
    src = (ROOT / "src" / "footpicks" / "models" / "tuning_v2.py").read_text(encoding="utf-8")
    assert "assert_no_holdout(data" in src
    src = (ROOT / "src" / "footpicks" / "backtest" / "combos.py").read_text(encoding="utf-8")
    assert '"2526 interdite"' in src


# --------------------------------------------------------------------------- (a) appariement des noms
@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_resolver_never_maps_psg_to_paris_fc(tmp_path: Path) -> None:
    """Objection 18 CORRIGÉE par l'agent PROPOSITIONS (30/11/2026) : xfail strict retiré (le test passait en XPASS)."""
    from footpicks.data.odds_api import ALIASES_CSV, canonical_names, resolve_names

    tmp = tmp_path / "aliases.csv"
    shutil.copy(ALIASES_CSV, tmp)
    with sqlite3.connect(path_of("db")) as con:
        cands = canonical_names(con, "L1")
    out, _ = resolve_names(["Paris Saint-Germain", "Paris FC"], "L1", cands, aliases_csv=tmp)
    assert out.get("Paris Saint-Germain") in (None, "Paris SG")
    assert len(set(out.values())) == len(out)  # injectif


@pytest.mark.skipif(not HAS_DB, reason="base absente")
def test_frozen_aliases_point_to_known_teams_of_league() -> None:
    al = pd.read_csv(ROOT / "src" / "footpicks" / "data" / "team_aliases.csv")
    al = al[al["source"].isin(["api_football", "odds_api"])]
    with sqlite3.connect(path_of("db")) as con:
        t = pd.read_sql("SELECT league, home_team AS t FROM matches UNION SELECT league, away_team FROM matches", con)
    known = set(zip(t["league"], t["t"]))
    assert all((r.league, r.canonical) for r in al.itertuples()) and \
        [r for r in al.itertuples() if (r.league, r.canonical) not in known] == []
    inter = al[(al["source"] == "odds_api") & (al["source_name"] == "Inter Milan")]
    assert list(inter["canonical"]) == ["Inter"]
