"""Tests des règles v2 : combinés désactivés par défaut, test d'indépendance, filtre CLV, simple et
combiné interdits sur le même match, regroupement par relevé (info_cutoff), plafonds."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from footpicks.backtest import combos, engine
from footpicks.backtest.engine import CANDIDATE_COLUMNS, clv_mask, evaluate_day_options, propose_day, simulate_rules
from footpicks.clock import info_cutoff_of_dates
from footpicks.config import load_config

CFG = load_config()


def cand(rows: list[tuple], p_market: float | None = None) -> pd.DataFrame:
    """rows : (match_id, selection, p_model, odds[, date[, p_market]]). p_market par défaut : très
    favorable (le filtre CLV passe), sauf valeur donnée."""
    out = []
    for r in rows:
        mid, sel, p, o = r[:4]
        pm = r[5] if len(r) > 5 else (p_market if p_market is not None else 1.0)
        out.append({"match_id": mid, "date": r[4] if len(r) > 4 else "2023-01-07", "league": "EPL", "home_team": mid + "h",
                    "away_team": mid + "a", "market": engine.MARKET_OF[sel], "selection": sel, "p_model": p, "odds": o, "p_market": pm})
    return pd.DataFrame(out, columns=list(CANDIDATE_COLUMNS))


def with_combos(cfg: dict, enabled: bool = True, product_rejected: bool = False, ratio: float = 1.0) -> dict:
    c = copy.deepcopy(cfg)
    c["picks"]["combos"] = {"enabled": enabled, "independence": {"product_rejected": product_rejected, "joint_ratio": ratio}}
    return c


# --------------------------------------------------------------------------- config / plafonds
def test_v2_config_defaults_and_kept_rules() -> None:
    p, b = CFG["picks"], CFG["bankroll"]
    assert p["combos"]["enabled"] is False
    assert p["clv_filter"]["enabled"] is True and p["clv_filter"]["min_market_edge"] == 0.02
    assert (p["min_odds"], p["max_per_day"], p["min_edge"]) == (1.5, 2, 0.0)
    assert (b["initial"], b["kelly_fraction"], b["max_stake_pct"] * b["initial"], b["max_daily_stake"], b["stop_loss_level"]) == (100.0, 0.25, 2.0, 4.0, 50.0)
    assert CFG["backtest"]["group_by"] == "cutoff"


def test_combos_disabled_by_default() -> None:
    rows = [("m1", "H", 0.9, 1.3), ("m2", "A", 0.9, 1.3)]  # simples < 1,50 ; combiné 1,69 possible
    assert not engine.combos_enabled(CFG)
    assert propose_day(cand(rows), 100.0, CFG) == []
    dec = evaluate_day_options(cand(rows), 100.0, CFG)
    assert "1 combiné" not in dec.options_ev and dec.best_combo_ev == 0.0
    props = propose_day(cand(rows), 100.0, with_combos(CFG))
    assert len(props) == 1 and props[0].kind == "combine"  # activables par option
    assert "indépendance" in props[0].warning


def test_combo_correction_when_product_rejected() -> None:
    rows = [("m1", "H", 0.9, 1.3), ("m2", "A", 0.9, 1.3)]
    p_ok = propose_day(cand(rows), 100.0, with_combos(CFG))[0]
    assert p_ok.p == pytest.approx(0.81) and p_ok.joint_factor == 1.0
    p_c = propose_day(cand(rows), 100.0, with_combos(CFG, product_rejected=True, ratio=0.95))
    assert len(p_c) == 1 and p_c[0].p == pytest.approx(0.81 * 0.95) and "corrigée" in p_c[0].warning
    # correction forte : edge du combiné ≤ 0 -> plus de combiné
    assert propose_day(cand(rows), 100.0, with_combos(CFG, product_rejected=True, ratio=0.7)) == []
    # jamais de hausse
    p_up = propose_day(cand(rows), 100.0, with_combos(CFG, product_rejected=True, ratio=1.3))[0]
    assert p_up.p == pytest.approx(0.81)


def test_no_simple_and_combo_on_same_match() -> None:
    cfg = with_combos(CFG)
    # simple H sur m1 ; combiné possible m1:O2.5 + m2:A (sélection différente, MÊME match m1)
    rows = [("m1", "H", 0.6, 2.2), ("m1", "O2.5", 0.95, 1.3), ("m2", "A", 0.95, 1.3)]
    dec = evaluate_day_options(cand(rows), 100.0, cfg)
    assert "1 simple + 1 combiné" not in dec.options_ev
    ms = [p.matches for p in dec.chosen]
    assert all(not (a & b) for i, a in enumerate(ms) for b in ms[i + 1:])
    # avec un 3e match, la combinaison simple + combiné redevient possible sans chevauchement
    rows.append(("m3", "H", 0.95, 1.3))
    dec = evaluate_day_options(cand(rows), 100.0, cfg)
    assert "1 simple + 1 combiné" in dec.options_ev
    if dec.option == "1 simple + 1 combiné":
        s, c = dec.chosen if dec.chosen[0].kind == "simple" else dec.chosen[::-1]
        assert not (s.matches & c.matches)


def test_caps_hold_with_v2_rules() -> None:
    rows = [(f"m{i}", "H", 0.8, 2.0) for i in range(6)] + [(f"m{i}", "O2.5", 0.8, 1.9) for i in range(6)]
    for cfg in (CFG, with_combos(CFG)):
        dec = evaluate_day_options(cand(rows), 100.0, cfg)
        assert 1 <= len(dec.chosen) <= 2
        assert all(p.stake <= 2.0 + 1e-9 for p in dec.chosen) and sum(p.stake for p in dec.chosen) <= 4.0 + 1e-9
        assert all(p.stake <= 1.0 + 1e-9 for p in dec.chosen if p.kind == "combine")
        assert all(p.odds >= 1.5 for p in dec.chosen)
    assert propose_day(cand(rows), 50.0, CFG) == []  # STOP à 50 €


# --------------------------------------------------------------------------- filtre CLV
def test_clv_filter_threshold() -> None:
    e = CFG["picks"]["clv_filter"]["min_market_edge"]
    pm = 0.5  # cote équitable du marché 2,00 ; seuil = 2,00 × 1,02 = 2,04
    assert propose_day(cand([("m1", "H", 0.6, 2.04 - 1e-6)], p_market=pm), 100.0, CFG) == []
    assert propose_day(cand([("m1", "H", 0.6, 2.04)], p_market=pm), 100.0, CFG) == []  # strictement supérieure
    assert len(propose_day(cand([("m1", "H", 0.6, 2.05)], p_market=pm), 100.0, CFG)) == 1
    # ET edge du modèle > min_edge : cote qui bat le marché mais modèle pessimiste -> rien
    assert propose_day(cand([("m1", "H", 0.45, 2.10)], p_market=pm), 100.0, CFG) == []
    # p_market manquante -> refus ; colonne absente avec filtre actif -> erreur
    assert propose_day(cand([("m1", "H", 0.6, 2.5)], p_market=float("nan")), 100.0, CFG) == []
    with pytest.raises(ValueError):
        propose_day(cand([("m1", "H", 0.6, 2.5)]).drop(columns="p_market"), 100.0, CFG)
    off = copy.deepcopy(CFG)
    off["picks"]["clv_filter"]["enabled"] = False
    assert len(propose_day(cand([("m1", "H", 0.6, 2.0)], p_market=pm), 100.0, off)) == 1
    dec = evaluate_day_options(cand([("m1", "H", 0.6, 2.0)], p_market=pm), 100.0, CFG)
    assert dec.n_clv_rejected == 1 and e == 0.02


def test_clv_filter_combo_legs_must_pass() -> None:
    cfg = with_combos(CFG)
    rows = [("m1", "H", 0.9, 1.3, "2023-01-07", 1 / 1.2), ("m2", "A", 0.9, 1.3, "2023-01-07", 1 / 1.4)]  # m2 : cote < marché
    assert propose_day(cand(rows), 100.0, cfg) == []


def test_clv_filter_almost_never_passes_with_simulated_fr_odds() -> None:
    """Cote FR simulée = 1 / (p_Pinnacle × 1,065) : elle ne bat la moyenne du marché de 2 % que si
    p_moyenne / p_Pinnacle > 1,065 × 1,02 ≈ 1,086 ; fr_avg (construite sur la moyenne) : jamais."""
    from tests.test_backtest import synth_matches, synth_probs

    m = synth_matches(10, 4)
    c, _ = engine.build_candidates(m, synth_probs(m), "blend_", "fr_sim", 0.065)
    assert clv_mask(c, CFG).sum() == 0  # synthétique : moyenne et Pinnacle de même forme
    ca, _ = engine.build_candidates(m, synth_probs(m), "blend_", "fr_avg", 0.065)
    assert clv_mask(ca, CFG).sum() == 0
    m2 = m.copy()
    m2["avg_h"] = 1 / (1 / m2["ps_h"] * 1.25)  # moyenne bien plus « courte » que Pinnacle sur H
    c2, _ = engine.build_candidates(m2, synth_probs(m2), "blend_", "fr_sim", 0.065)
    assert clv_mask(c2, CFG)[c2["selection"].eq("H").to_numpy()].any()


def test_consensus_excludes_proposed_bookmaker() -> None:
    """Consensus du filtre CLV en direct : bookmaker proposé exclu ; dévigoration « power » par défaut
    (objection 15), proportionnelle sur demande."""
    books = {"winamax_fr": [1.9, 3.4, 4.0], "pinnacle": [2.0, 3.6, 4.2], "betclic_fr": [1.95, 3.3, 4.1]}
    p = engine.consensus_fair_probs(books, exclude="winamax_fr")
    from footpicks.markets import devig

    exp = (devig(np.array(books["pinnacle"]), "power") + devig(np.array(books["betclic_fr"]), "power")) / 2
    assert p == pytest.approx(exp) and p.sum() == pytest.approx(1.0)
    pp = engine.consensus_fair_probs(books, exclude="winamax_fr", method="proportional")
    assert pp == pytest.approx((devig(np.array(books["pinnacle"])) + devig(np.array(books["betclic_fr"]))) / 2)
    assert p[2] < pp[2] and p[0] > pp[0]  # power : l'outsider moins probable, le favori plus probable
    assert engine.consensus_fair_probs({"winamax_fr": [1.9, 3.4, 4.0]}, exclude="winamax_fr") == pytest.approx(devig(np.array([1.9, 3.4, 4.0]), "power"))


def test_measure_devig_is_power_by_default_and_clv_helpers() -> None:
    """Objections 15-16 : CLV, clôture équitable, filtre et go/no-go mesurés en « power » (config
    ``metrics.devig_method``) ; fonctions exportées pour le direct (picks/settle)."""
    from footpicks.backtest import metrics
    from footpicks.markets import devig

    assert CFG["metrics"]["devig_method"] == "power" and metrics.devig_method(CFG) == "power"
    assert metrics.devig_method({}) == "power"
    with pytest.raises(ValueError):
        metrics.devig_method({"metrics": {"devig_method": "autre"}})
    close = [1.30, 5.5, 11.0]
    pw = devig(np.array(close), "power")
    assert metrics.fair_probs(close) == pytest.approx(pw)
    assert metrics.clv_from_close(12.0, close, 2) == pytest.approx(np.log(12.0 * pw[2]))
    # l'outsider : la CLV proportionnelle est plus flatteuse que la power
    assert metrics.clv_from_close(12.0, close, 2, "proportional") > metrics.clv_from_close(12.0, close, 2)
    assert metrics.clv_log(2.2, 2.0) == pytest.approx(np.log(1.1))
    assert np.isnan(metrics.clv_from_close(2.0, [np.nan, 3.0, 4.0], 0))


def test_bootstrap_pvalue_sign_floor() -> None:
    """Un seul relevé gagnant ne peut pas être « significatif » : plancher 0,5^D (test du signe)."""
    from footpicks.backtest import metrics

    one = pd.DataFrame({"date": ["2024-01-05"], "stake": [1.0], "profit": [4.5]})
    assert metrics.bootstrap_roi(one, n_boot=500)[2] == pytest.approx(0.5)
    five = pd.DataFrame({"date": [f"2024-01-0{i}" for i in range(1, 6)], "stake": 1.0, "profit": 2.0})
    assert metrics.bootstrap_roi(five, n_boot=500)[2] == pytest.approx(0.5 ** 5)


# --------------------------------------------------------------------------- test d'indépendance
def _pairs(n_days: int, per_day: int, rho: float, seed: int = 0) -> pd.DataFrame:
    """Paires synthétiques de jambes (p = 0,5) : indépendantes (rho = 0) ou corrélées par un
    facteur commun du jour (gaussienne latente partagée)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        z = rng.normal()
        e = rng.normal(size=(per_day, 2))
        lat = np.sqrt(rho) * z + np.sqrt(1 - rho) * e
        w = (lat > 0).astype(float)
        for k in range(per_day):
            rows.append({"cluster": f"d{d}", "w1": w[k, 0], "w2": w[k, 1], "p1": 0.5, "p2": 0.5})
    return pd.DataFrame(rows)


def test_independence_test_on_independent_data() -> None:
    r = combos.independence_test(_pairs(400, 10, 0.0), n_boot=500)
    assert r["ratio_lo"] < 1 < r["ratio_hi"] and not r["rejected"]
    assert r["corr_lo"] < 0 < r["corr_hi"] and r["n"] == 4000
    assert r["exp_both"] == pytest.approx(0.25)


def test_independence_test_detects_correlation() -> None:
    r = combos.independence_test(_pairs(400, 10, 0.5), n_boot=500)
    assert r["rejected"] and r["ratio_lo"] > 1 and r["obs_both"] > 0.3 and r["corr_lo"] > 0
    # modèle trop optimiste (p surestimées) sur des issues indépendantes : produit rejeté, ratio < 1
    pr = _pairs(400, 10, 0.0).assign(p1=0.6, p2=0.6)
    r2 = combos.independence_test(pr, n_boot=500)
    assert r2["rejected"] and r2["ratio_hi"] < 1


def test_candidate_pairs_same_date_different_matches() -> None:
    legs = pd.DataFrame({"match_id": ["a", "a", "b", "c"], "date": ["d1", "d1", "d1", "d2"], "league": ["E", "E", "F", "E"],
                         "market": ["1X2", "OU25", "1X2", "1X2"], "selection": ["H", "O2.5", "A", "H"],
                         "p_model": [0.5, 0.5, 0.3, 0.4], "p_ref": [0.5, 0.5, 0.3, 0.4], "won": [1.0, 0.0, 1.0, 0.0]})
    p = combos.candidate_pairs(legs)
    assert len(p) == 2 and set(p["cluster"]) == {"d1"}  # (a:H, b:A) et (a:O2.5, b:A) ; jamais a-a ni d1-d2
    assert p["same_league"].tolist() == [False, False] and p["same_market"].tolist() == [True, False]
    assert len(combos.candidate_pairs(legs, same_match=True)) == 1


# --------------------------------------------------------------------------- horloge : relevés
def _window_rows() -> list[tuple]:
    # Fenêtre du vendredi 2023-01-06 12:00 : matchs ven. 6, sam. 7, dim. 8 ; relevé suivant mar. 10 : mer. 11
    return [("f1", "H", 0.8, 2.0, "2023-01-06"), ("s1", "H", 0.8, 2.0, "2023-01-07"), ("s2", "H", 0.8, 2.0, "2023-01-07"),
            ("u1", "H", 0.8, 2.0, "2023-01-08"), ("w1", "H", 0.8, 2.0, "2023-01-11")]


def test_decisions_grouped_by_cutoff() -> None:
    c = cand(_window_rows())
    ko = {"f1": "2023-01-06 20:00", "s1": "2023-01-07 15:00", "s2": "2023-01-07 17:30", "u1": "2023-01-08 16:00", "w1": "2023-01-11 20:00"}
    settle = pd.DataFrame({"match_id": c["match_id"], "selection": c["selection"], "won": 0.0, "fair_close": 2.0, "close_fallback": False,
                           "result_time": [pd.Timestamp(ko[x]) + pd.Timedelta(hours=2) for x in c["match_id"]]})
    bets, journal, _ = simulate_rules(c, settle, CFG)
    assert journal["date"].tolist() == ["2023-01-06", "2023-01-10"]  # 2 relevés (ven., mar.), pas 5 dates
    assert list(journal["cutoff"]) == [pd.Timestamp("2023-01-06 12:00"), pd.Timestamp("2023-01-10 12:00")]
    assert (journal["n_props"] <= 2).all() and (journal["stake_day"] <= 4.0 + 1e-9).all()  # plafonds PAR RELEVÉ
    first = bets[bets["date"] == "2023-01-06"]
    assert len(first) == 2 and (first["bankroll_before"] == 100.0).all()  # même bankroll pour ven. et dim.
    # le relevé du mardi connaît les pertes du week-end (résultats < mardi 12:00)
    assert journal.loc[1, "bankroll_before"] == pytest.approx(100.0 - first["stake"].sum())
    assert (bets["result_time"] > bets["cutoff"]).all()
    # mode v1 : une décision par date
    _, j1, _ = simulate_rules(c, settle, CFG, group_by="date")
    assert len(j1) == 4


def test_settlement_waits_for_result_time() -> None:
    c = cand(_window_rows())
    # résultat de f1 connu très tard (après le relevé du mardi) : pas compté dans la bankroll du mardi
    rt = {"f1": "2023-01-12 00:00", "s1": "2023-01-07 17:00", "s2": "2023-01-07 19:30", "u1": "2023-01-08 18:00", "w1": "2023-01-11 22:00"}
    settle = pd.DataFrame({"match_id": c["match_id"], "selection": c["selection"], "won": 0.0, "fair_close": 2.0, "close_fallback": False,
                           "result_time": [pd.Timestamp(rt[x]) for x in c["match_id"]]})
    bets, journal, _ = simulate_rules(c, settle, CFG)
    first = bets[bets["date"] == "2023-01-06"]
    pending = first.loc[first["label"].str.startswith("f1"), "stake"].sum()
    assert journal.loc[1, "bankroll_before"] == pytest.approx(100.0 - first["stake"].sum() + pending)
    assert journal["bankroll_after"].iloc[-1] == pytest.approx(100.0 + bets["profit"].sum())


def test_cutoff_grouping_matches_clock() -> None:
    d = pd.Series(["2023-01-06", "2023-01-07", "2023-01-09", "2023-01-10", "2023-01-12"])
    cut = engine.decision_groups(pd.DataFrame({"date": d}), "cutoff")
    assert (cut.to_numpy() == info_cutoff_of_dates(d)).all()
    assert cut.dt.strftime("%Y-%m-%d").tolist() == ["2023-01-06", "2023-01-06", "2023-01-06", "2023-01-10", "2023-01-10"]


def test_build_candidates_provides_p_market_and_result_time() -> None:
    from tests.test_backtest import synth_matches, synth_probs

    m = synth_matches(3, 2)
    c, s = engine.build_candidates(m, synth_probs(m), "blend_", "b365", 0.065)
    assert "p_market" in c.columns and "result_time" in s.columns and "result_time" not in c.columns
    r0 = m.iloc[0]
    q = 1 / r0[["avg_h", "avg_d", "avg_a"]].to_numpy(float)
    got = c.set_index(["match_id", "selection"]).loc[(r0["match_id"], "H"), "p_market"]
    from footpicks.markets import devig

    # objection 15 : moyenne du marché dévigorée « power » (proportionnelle sur demande)
    assert got == pytest.approx(devig(r0[["avg_h", "avg_d", "avg_a"]].to_numpy(float), "power")[0])
    cp, _ = engine.build_candidates(m, synth_probs(m), "blend_", "b365", 0.065, "proportional")
    assert cp.set_index(["match_id", "selection"]).loc[(r0["match_id"], "H"), "p_market"] == pytest.approx(q[0] / q.sum())
    assert (s["result_time"] > pd.to_datetime(s["match_id"].str.split("_").str[1])).all()
