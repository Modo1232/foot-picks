"""Tests du backtest : règles de proposition, Kelly, CLV, anti-fuite, garde-fou holdout."""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from footpicks.backtest import engine, metrics, run
from footpicks.backtest.engine import CANDIDATE_COLUMNS, build_candidates, evaluate_day_options, propose_day, simulate_flat, simulate_rules
from footpicks.backtest.staking import StakeRules, kelly_fraction, round_stake, stake_for
from footpicks.config import load_config
from footpicks.markets import devig

CFG = load_config()  # configuration v2 réelle (combinés désactivés, filtre CLV, regroupement par relevé)
RULES = StakeRules.from_config(CFG)
# Règles v1 (combinés actifs, sans filtre CLV, journée = date) pour les tests historiques des règles.
CFG_V1 = copy.deepcopy(CFG)
CFG_V1["picks"]["combos"] = {"enabled": True}
CFG_V1["picks"]["clv_filter"] = {"enabled": False}
CFG_V1["backtest"]["group_by"] = "date"


def cand(rows: list[tuple]) -> pd.DataFrame:
    """rows : (match_id, selection, p_model, odds[, date])."""
    out = []
    for r in rows:
        mid, sel, p, o = r[:4]
        out.append({"match_id": mid, "date": r[4] if len(r) > 4 else "2023-01-07", "league": "EPL", "home_team": mid + "h", "away_team": mid + "a",
                    "market": engine.MARKET_OF[sel], "selection": sel, "p_model": p, "odds": o})
    return pd.DataFrame(out, columns=list(CANDIDATE_COLUMNS))


# --------------------------------------------------------------------------- Kelly / mises
def test_config_values_are_the_frozen_ones() -> None:
    assert (RULES.initial, RULES.kelly_fraction, RULES.max_stake, RULES.max_daily_stake, RULES.combo_stake_factor, RULES.stop_loss_level) == (100.0, 0.25, 2.0, 4.0, 0.5, 50.0)
    assert CFG["picks"]["min_odds"] == 1.5 and CFG["picks"]["max_per_day"] == 2 and CFG["backtest"]["fr_margin"] == 0.065


def test_kelly_fraction() -> None:
    assert kelly_fraction(0.1, 3.0, 0.25) == pytest.approx(0.0125)
    assert kelly_fraction(0.1, 3.0) == pytest.approx(0.05)
    assert kelly_fraction(-0.05, 3.0, 0.25) == 0.0
    assert kelly_fraction(0.1, 1.0, 0.25) == 0.0


def test_stake_rounding_caps_and_minimum() -> None:
    assert stake_for(0.1, 3.0, 100.0, RULES) == pytest.approx(1.3)  # 1,25 € -> 1,30 €
    assert stake_for(0.1, 3.0, 80.0, RULES) == pytest.approx(1.0)  # Kelly × bankroll COURANTE
    assert stake_for(0.5, 2.0, 100.0, RULES) == pytest.approx(2.0)  # plafond 2 % de la bankroll initiale
    assert stake_for(0.5, 2.0, 1000.0, RULES) == pytest.approx(2.0)  # plafond indépendant de la bankroll courante
    assert stake_for(0.5, 2.0, 100.0, RULES, combo=True) == pytest.approx(1.0)  # combiné : moitié
    assert stake_for(0.1, 3.0, 100.0, RULES, combo=True) == pytest.approx(0.6)
    assert stake_for(0.001, 3.0, 100.0, RULES) == 0.0  # < 0,10 € -> pas de proposition
    assert round_stake(0.049) == 0.0 and round_stake(0.05) == pytest.approx(0.1) and round_stake(1.24) == pytest.approx(1.2)


# --------------------------------------------------------------------------- règles du jour
def test_min_odds_for_singles_and_nothing_if_nothing_passes() -> None:
    assert propose_day(cand([("m1", "H", 0.9, 1.40)]), 100.0, CFG_V1) == []  # cote < 1,50, un seul match : rien
    assert propose_day(cand([("m1", "H", 0.30, 3.0), ("m2", "A", 0.2, 4.0)]), 100.0, CFG_V1) == []  # aucun edge > 0
    assert propose_day(cand([]), 100.0, CFG_V1) == []
    props = propose_day(cand([("m1", "H", 0.75, 1.50)]), 100.0, CFG_V1)
    assert len(props) == 1 and props[0].kind == "simple"  # 1,50 incluse


def test_max_two_per_day_and_caps() -> None:
    rows = [(f"m{i}", "H", 0.8, 2.0) for i in range(6)] + [(f"m{i}", "O2.5", 0.8, 1.9) for i in range(6)]
    dec = evaluate_day_options(cand(rows), 100.0, CFG_V1)
    assert 1 <= len(dec.chosen) <= 2
    assert all(p.stake <= 2.0 + 1e-9 for p in dec.chosen)
    assert sum(p.stake for p in dec.chosen) <= 4.0 + 1e-9
    for p in dec.chosen:
        if p.kind == "combine":
            assert p.stake <= 1.0 + 1e-9
    assert len({p.legs[0].match_id for p in dec.chosen if p.kind == "simple"}) == sum(p.kind == "simple" for p in dec.chosen)


def test_daily_cap_applied_when_binding() -> None:
    cfg = copy.deepcopy(CFG_V1)
    cfg["bankroll"]["max_daily_stake"] = 3.0
    dec = evaluate_day_options(cand([("m1", "H", 0.8, 2.0), ("m2", "H", 0.8, 2.0)]), 100.0, cfg)
    assert sum(p.stake for p in dec.chosen) == pytest.approx(3.0)


def test_one_selection_per_match_for_singles() -> None:
    # un seul match avec deux sélections d'edge > 0 : au plus un simple sur ce match
    dec = evaluate_day_options(cand([("m1", "H", 0.6, 2.0), ("m1", "1X", 0.9, 1.6)]), 100.0, CFG_V1)
    assert [p.kind for p in dec.chosen] == ["simple"]


def test_combo_legs_from_different_matches_and_half_stake() -> None:
    # même match : pas de combiné
    assert propose_day(cand([("m1", "H", 0.9, 1.3), ("m1", "O2.5", 0.9, 1.3)]), 100.0, CFG_V1) == []
    # deux matchs, cotes < 1,50 seules (pas de simple) mais 1,69 ensemble -> 1 combiné
    props = propose_day(cand([("m1", "H", 0.9, 1.3), ("m2", "A", 0.9, 1.3)]), 100.0, CFG_V1)
    assert len(props) == 1 and props[0].kind == "combine"
    p = props[0]
    assert {lg.match_id for lg in p.legs} == {"m1", "m2"}
    assert p.odds == pytest.approx(1.69) and p.p == pytest.approx(0.81)
    full = min(kelly_fraction(p.edge, p.odds, 0.25) * 100, 2.0)
    assert p.stake == pytest.approx(round_stake(full * 0.5))
    # combiné dont la cote totale < 1,50 : refusé
    assert propose_day(cand([("m1", "H", 0.95, 1.1), ("m2", "A", 0.95, 1.2)]), 100.0, CFG_V1) == []
    # une jambe d'edge ≤ 0 : refusé
    assert propose_day(cand([("m1", "H", 0.9, 1.3), ("m2", "A", 0.7, 1.4)]), 100.0, CFG_V1) == []


def test_simple_plus_combo_never_reuses_a_selection() -> None:
    rows = [("m1", "H", 0.6, 2.2), ("m2", "H", 0.9, 1.3), ("m3", "A", 0.9, 1.3), ("m1", "1X", 0.95, 1.2)]
    dec = evaluate_day_options(cand(rows), 100.0, CFG_V1)
    keys = [k for p in dec.chosen for k in p.keys]
    assert len(keys) == len(set(keys))
    assert "1 simple + 1 combiné" in dec.options_ev


def test_option_maximises_expected_value() -> None:
    rows = [("m1", "H", 0.6, 2.2), ("m2", "D", 0.35, 3.4), ("m3", "H", 0.9, 1.3), ("m4", "A", 0.9, 1.3)]
    dec = evaluate_day_options(cand(rows), 100.0, CFG_V1)
    assert dec.options_ev[dec.option] == pytest.approx(max(dec.options_ev.values()))
    assert sum(p.ev for p in dec.chosen) == pytest.approx(dec.options_ev[dec.option])


def test_stop_at_50() -> None:
    rows = [("m1", "H", 0.8, 2.0)]
    assert propose_day(cand(rows), 50.0, CFG_V1) == []
    assert propose_day(cand(rows), 49.0, CFG_V1) == []
    assert len(propose_day(cand(rows), 50.1, CFG_V1)) == 1


def test_propose_day_rejects_result_and_closing_columns() -> None:
    c = cand([("m1", "H", 0.8, 2.0)])
    for col in ("ftr", "fthg", "psc_h", "won", "fair_close", "avgc_h", "b365c_h"):
        with pytest.raises(ValueError):
            propose_day(c.assign(**{col: 1.0}), 100.0, CFG_V1)


# --------------------------------------------------------------------------- données synthétiques
def synth_matches(n_days: int = 40, per_day: int = 4, seed: int = 0, season: str = "2223", start: str = "2022-08-06") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        date = (pd.Timestamp(start) + pd.Timedelta(days=3 * d + 7 * (d // 30))).strftime("%Y-%m-%d")
        for k in range(per_day):
            ph, pd_ = rng.uniform(0.3, 0.55), rng.uniform(0.22, 0.3)
            pa = 1 - ph - pd_
            po = rng.uniform(0.4, 0.65)
            hg, ag = rng.poisson(1.5), rng.poisson(1.1)
            r = {"league": "EPL" if k % 2 else "L1", "season": season, "date": date, "kickoff": pd.Timestamp(date) + pd.Timedelta(hours=15),
                 "home_team": f"H{d}_{k}", "away_team": f"A{d}_{k}", "fthg": hg, "ftag": ag, "ftr": "H" if hg > ag else ("D" if hg == ag else "A")}
            for pre, marg in (("ps", 1.03), ("psc", 1.025), ("b365", 1.06), ("b365c", 1.05), ("avg", 1.06), ("avgc", 1.055)):
                r[f"{pre}_h"], r[f"{pre}_d"], r[f"{pre}_a"] = 1 / (ph * marg), 1 / (pd_ * marg), 1 / (pa * marg)
            for pre, marg in (("p", 1.03), ("pc", 1.025), ("b365", 1.06), ("b365c", 1.05), ("avg", 1.06), ("avgc", 1.055)):
                r[f"{pre}_o25"], r[f"{pre}_u25"] = 1 / (po * marg), 1 / ((1 - po) * marg)
            rows.append(r)
    m = pd.DataFrame(rows)
    m["match_id"] = m["league"] + "_" + m["date"] + "_" + m["home_team"] + "_" + m["away_team"]
    return m


def synth_probs(m: pd.DataFrame, seed: int = 1, noise: float = 0.25) -> pd.DataFrame:
    """Probas « modèle » bruitées autour du marché (pour créer des edges)."""
    rng = np.random.default_rng(seed)
    q = 1 / m[["ps_h", "ps_d", "ps_a"]].to_numpy()
    q = q / q.sum(axis=1, keepdims=True) * np.exp(rng.normal(0, noise, q.shape))
    q = q / q.sum(axis=1, keepdims=True)
    qo = 1 / m[["p_o25", "p_u25"]].to_numpy()
    po = np.clip(qo[:, 0] / qo.sum(axis=1) + rng.normal(0, 0.06, len(m)), 0.05, 0.95)
    out = {}
    for pre in ("blend_", "dc_", "gbm_"):
        out.update({pre + "p_h": q[:, 0], pre + "p_d": q[:, 1], pre + "p_a": q[:, 2], pre + "p_o25": po, pre + "p_u25": 1 - po,
                    pre + "p_btts_y": np.full(len(m), 0.5), pre + "p_btts_n": np.full(len(m), 0.5)})
    return pd.DataFrame(out, index=m["match_id"].to_numpy())


# --------------------------------------------------------------------------- cotes, CLV
def test_fr_simulated_odds_and_closing_fair_odds() -> None:
    m = synth_matches(2, 2)
    pr = synth_probs(m)
    m.loc[1, ["ps_h", "ps_d", "ps_a"]] = np.nan  # Pinnacle ouverture absent : non pariable (1X2/DC) en FR simulée
    m.loc[2, ["psc_h", "psc_d", "psc_a"]] = np.nan  # Pinnacle clôture absente : repli avgc signalé
    c, s = build_candidates(m, pr, "blend_", "fr_sim", 0.065)
    r0 = m.iloc[0]
    q = 1 / r0[["ps_h", "ps_d", "ps_a"]].to_numpy(float)
    p = q / q.sum()
    got = c[c["match_id"] == r0["match_id"]].set_index("selection")["odds"]
    assert got["H"] == pytest.approx(1 / (p[0] * 1.065))
    assert got["X2"] == pytest.approx(1 / ((p[1] + p[2]) * 1.065))
    assert set(c.loc[c["match_id"] == m.loc[1, "match_id"], "selection"]) == {"O2.5", "U2.5"}
    qc = 1 / r0[["psc_h", "psc_d", "psc_a"]].to_numpy(float)
    pc = qc / qc.sum()
    s0 = s[s["match_id"] == r0["match_id"]].set_index("selection")
    # objection 15 (audit phase 3) : clôture équitable « power » par défaut, proportionnelle en sensibilité
    assert s0.loc["1X", "fair_close_prop"] == pytest.approx(1 / (pc[0] + pc[1]))
    pw = devig(r0[["psc_h", "psc_d", "psc_a"]].to_numpy(float), method="power")
    assert s0.loc["1X", "fair_close"] == pytest.approx(1 / (pw[0] + pw[1]))
    assert s0.loc["A", "fair_close"] > s0.loc["A", "fair_close_prop"] or s0.loc["H", "fair_close"] > s0.loc["H", "fair_close_prop"]
    assert not s0["close_fallback"].any()
    s2 = s[s["match_id"] == m.loc[2, "match_id"]].set_index("selection")
    assert s2.loc[["H", "D", "A", "1X"], "close_fallback"].all() and not s2.loc[["O2.5", "U2.5"], "close_fallback"].any()
    qa = 1 / m.loc[2, ["avgc_h", "avgc_d", "avgc_a"]].to_numpy(float)
    assert s2.loc["H", "fair_close_prop"] == pytest.approx(qa.sum() / qa[0])
    assert s2.loc["H", "fair_close"] == pytest.approx(1 / devig(m.loc[2, ["avgc_h", "avgc_d", "avgc_a"]].to_numpy(float), method="power")[0])
    # Bet365 : cotes réelles, pas de double chance ; fr_avg : moyenne du marché partout
    cb, _ = build_candidates(m, pr, "blend_", "b365", 0.065)
    assert not cb["selection"].isin(["1X", "X2", "12"]).any()
    assert cb.set_index(["match_id", "selection"]).loc[(r0["match_id"], "H"), "odds"] == pytest.approx(r0["b365_h"])
    ca, _ = build_candidates(m, pr, "blend_", "fr_avg", 0.065)
    qa1 = 1 / m.loc[1, ["avg_h", "avg_d", "avg_a"]].to_numpy(float)
    assert ca.set_index(["match_id", "selection"]).loc[(m.loc[1, "match_id"], "A"), "odds"] == pytest.approx(1 / (qa1[2] / qa1.sum() * 1.065))


def test_clv_sign_and_combo() -> None:
    look = {("a", "H"): (1.0, 2.0, False), ("b", "A"): (0.0, 3.0, True)}
    la = engine.Leg("a", "H", "1X2", "EPL", 2.2, 0.5)
    lb = engine.Leg("b", "A", "1X2", "EPL", 2.7, 0.4)
    v, fb = engine._clv((la,), look)
    assert v == pytest.approx(math.log(1.1)) and v > 0 and not fb  # cote prise > clôture équitable : CLV > 0
    v, fb = engine._clv((la, lb), look)
    assert v == pytest.approx(math.log(2.2 * 2.7 / 6.0)) and fb


# --------------------------------------------------------------------------- simulation
def test_simulation_stop_is_permanent() -> None:
    days = 40
    rows = []
    for d in range(days):
        date = (pd.Timestamp("2023-01-01") + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for k in range(2):
            rows.append((f"m{d}_{k}", "H", 0.9, 2.0, date))
    c = cand(rows)
    settle = pd.DataFrame({"match_id": c["match_id"], "selection": c["selection"], "won": 0.0, "fair_close": 2.0, "close_fallback": False})
    bets, journal, eq = simulate_rules(c, settle, CFG_V1)
    stop_day = journal.index[journal["bankroll_after"] <= 50].min()
    assert stop_day < days - 1
    assert (journal.loc[stop_day + 1:, "option"] == "STOP").all()
    assert (journal.loc[stop_day + 1:, "n_props"] == 0).all()
    assert bets["date"].max() == journal.loc[stop_day, "date"]
    assert (journal["stake_day"] <= 4.0 + 1e-9).all()


def test_same_day_results_do_not_change_same_day_decisions() -> None:
    m = synth_matches(30, 4)
    pr = synth_probs(m)
    c, s = build_candidates(m, pr, "blend_", "fr_sim", 0.065)
    b1, j1, _ = simulate_rules(c, s, CFG_V1)
    dates = sorted(c["date"].unique())
    d = dates[15]
    s2 = s.copy()
    s2.loc[s2["match_id"].isin(c.loc[c["date"] >= d, "match_id"]), "won"] = np.random.default_rng(5).integers(0, 2, (s2["match_id"].isin(c.loc[c["date"] >= d, "match_id"])).sum())
    s2.loc[s2["match_id"].isin(c.loc[c["date"] >= d, "match_id"]), "fair_close"] = 1.01
    b2, j2, _ = simulate_rules(c, s2, CFG_V1)
    k = ["date", "label", "stake", "odds"]
    pd.testing.assert_frame_equal(b1[b1["date"] <= d][k].reset_index(drop=True), b2[b2["date"] <= d][k].reset_index(drop=True))
    assert len(b1) > 0


def test_propose_day_only_sees_pre_match_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    real = engine.evaluate_day_options

    def spy(candidates, bankroll, config):
        seen.append(list(candidates.columns))
        return real(candidates, bankroll, config)

    monkeypatch.setattr(engine, "evaluate_day_options", spy)
    m = synth_matches(10, 4)
    c, s = build_candidates(m, synth_probs(m), "blend_", "fr_sim", 0.065)
    simulate_rules(c, s, CFG_V1)
    assert seen
    for cols in seen:
        assert set(cols) <= set(CANDIDATE_COLUMNS)
        assert not any(p in col for col in cols for p in engine.FORBIDDEN_PATTERNS)


def test_flat_strategy() -> None:
    m = synth_matches(20, 4)
    c, s = build_candidates(m, synth_probs(m), "blend_", "fr_sim", 0.065)
    bets, eq = simulate_flat(c, s, CFG_V1)
    assert len(bets) > 0
    assert (bets["stake"] == 1.0).all() and (bets["odds"] >= 1.5).all() and (bets["edge"] > 0).all()
    assert eq["bankroll"].iloc[-1] == pytest.approx(100 + bets["profit"].sum())


# --------------------------------------------------------------------------- métriques
def test_holm_and_bootstrap() -> None:
    adj = metrics.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    b = pd.DataFrame({"date": [f"d{i}" for i in range(200)], "stake": 1.0, "profit": np.r_[np.full(100, 1.0), np.full(100, -0.5)]})
    lo, hi, p, _ = metrics.bootstrap_roi(b, n_boot=2000)
    assert lo < 0.25 < hi and p < 0.01
    st = metrics.losing_streaks(pd.DataFrame({"won": [True, False, False, True, False, False, False], "profit": [1, -1, -3, 1, -1, -1, -1]}))
    assert st == {"streak_n": 3, "streak_n_eur": 3.0, "streak_max_eur": 4.0}
    assert metrics.drawdown(pd.Series([110.0, 99.0, 120.0]), 100.0)[0] == pytest.approx(11.0)


# --------------------------------------------------------------------------- walk-forward (anti-fuite)
def _perturb_results(m: pd.DataFrame, d0: str, seed: int = 3) -> pd.DataFrame:
    m2 = m.copy()
    fut = m2["date"] >= d0
    rng = np.random.default_rng(seed)
    n = int(fut.sum())
    for c in ("fthg", "ftag", "hthg", "htag"):
        if c in m2:
            m2[c] = m2[c].astype(float)
            m2.loc[fut, c] = rng.integers(0, 6, n)
    m2.loc[fut, "ftr"] = np.where(m2.loc[fut, "fthg"] > m2.loc[fut, "ftag"], "H", np.where(m2.loc[fut, "fthg"] == m2.loc[fut, "ftag"], "D", "A"))
    for c in [c for c in m2.columns if c.startswith(("psc_", "pc_", "avgc_", "b365c_")) or c in ("hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar")]:
        m2[c] = m2[c].astype(float)
        m2.loc[fut, c] = rng.uniform(1.05, 9.0, n)
    return m2


def test_walk_forward_probs_ignore_future_synthetic() -> None:
    from tests.models_synthetic import make_features, make_matches
    from tests.test_models import PARAMS

    from footpicks.models import predict_walk_forward

    from tests.models_synthetic import assert_frames_identical

    # graines fixes (données seed=4, perturbation seed=3, LightGBM seed=0) ; LightGBM déterministe
    # (deterministic, force_col_wise, num_threads fixé) : l'échec ponctuel sous charge (objection 14
    # de l'auditeur) venait du choix col/row-wise automatique de LightGBM, fondé sur une mesure de temps.
    m, _ = make_matches(leagues=("EPL", "L1"), seasons=("1516", "1617", "1718", "1819"), n_teams=12, seed=4)
    kw = {"build_features": make_features, "feature_groups": None}
    base = predict_walk_forward(m, ["1819"], PARAMS, **kw)
    dates = sorted(m.loc[m["season"] == "1819", "date"].unique())
    for d0 in (dates[3], dates[len(dates) // 2]):
        alt = predict_walk_forward(_perturb_results(m, d0), ["1819"], PARAMS, **kw)
        ids = m.loc[(m["season"] == "1819") & (m["date"] <= d0), "match_id"]
        assert len(ids) > 0
        assert_frames_identical(base.loc[ids], alt.loc[ids], f"probas des matchs <= {d0}")
        later = m.loc[m["date"] > dates[min(len(dates) - 1, dates.index(d0) + 3)], "match_id"]
        assert not np.allclose(base.loc[later, "dc_p_h"], alt.loc[later, "dc_p_h"]), "test insensible"


def test_walk_forward_probs_ignore_future_real_db() -> None:
    """Vraie base, sous-échantillon EPL, saison 2425 : altérer résultats et clôtures des matchs de
    date ≥ D ne change aucune proba des matchs de date ≤ D (2526 jamais chargée)."""
    from footpicks.config import path_of

    db = path_of("db")
    if not db.exists():
        pytest.skip("base absente")
    from footpicks.data import load_matches
    from footpicks.models import predict_walk_forward

    seasons = CFG["seasons"]["warmup"] + CFG["seasons"]["tuning"] + CFG["seasons"]["validation"]
    m = load_matches(db, leagues=["EPL"], seasons=seasons)
    assert "2526" not in set(m["season"]) and "2627" not in set(m["season"])
    base = predict_walk_forward(m, ["2425"])
    dates = sorted(m.loc[m["season"] == "2425", "date"].unique())
    for d0 in (dates[len(dates) // 2],):  # une date (coût) ; plusieurs dates : test synthétique
        alt = predict_walk_forward(_perturb_results(m, d0), ["2425"])
        ids = m.loc[(m["season"] == "2425") & (m["date"] <= d0), "match_id"]
        assert len(ids) > 0
        pd.testing.assert_frame_equal(base.loc[ids], alt.loc[ids])
        later = m.loc[m["date"] > dates[min(len(dates) - 1, dates.index(d0) + 3)], "match_id"]
        assert not np.allclose(base.loc[later, "blend_p_h"], alt.loc[later, "blend_p_h"])


# --------------------------------------------------------------------------- CLI, garde-fou holdout
def test_cli_holdout_runs_once_and_logs(tmp_path) -> None:
    cfg = copy.deepcopy(CFG)
    cfg["seasons"] = {"warmup": ["1516"], "tuning": ["1617"], "validation": ["2223"], "holdout": ["2526"]}
    m = pd.concat([synth_matches(40, 4, season="2223", start="2022-08-06"), synth_matches(40, 4, seed=2, season="2526", start="2025-08-09")], ignore_index=True)
    m.loc[m["date"] >= "2026-01-15", [c for c in m.columns if c.startswith(("ps_", "psc_", "p_o25", "p_u25", "pc_"))]] = np.nan

    def fake_predict(matches, seasons):
        sub = matches[matches["season"].isin(seasons)]
        q = sub.copy()
        for c in ("ps_h", "ps_d", "ps_a", "p_o25", "p_u25"):
            alt = c.replace("ps_", "avg_").replace("p_o25", "avg_o25").replace("p_u25", "avg_u25")
            q[c] = q[c].fillna(q[alt])
        return synth_probs(q)

    log_path = tmp_path / "holdout_run.log"
    kw = dict(predict=fake_predict, out_dir=tmp_path / "bt", log_path=log_path, report_path=tmp_path / "r.html", config=cfg, n_boot=200)
    assert run.main(["--phase", "validation"], matches=m[m["season"] == "2223"], **kw) == 0
    assert not log_path.exists()
    assert run.main(["--phase", "holdout"], matches=m, **kw) == 0
    txt = log_path.read_text(encoding="utf-8")
    assert txt.startswith("LANCEMENT") and "sha256" in txt and "FIN" in txt
    assert run.main(["--phase", "holdout"], matches=m, **kw) == 2  # 2e lancement refusé
    assert "REFUS" in log_path.read_text(encoding="utf-8")
    assert run.main(["--phase", "holdout", "--force"], matches=m, **kw) == 0
    assert "forcé : OUI" in log_path.read_text(encoding="utf-8")
    res = pd.read_pickle(tmp_path / "bt" / "results_holdout.pkl")
    assert res["n_variants"] == 18 and len(res["periods"]) == 2
    assert "blend_|fr_avg|regles" in res["variants"]
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "ARGENT RÉEL : NON" in html and "OPTIMISTE" in html and "janv-mai 2026" in html
    summary = (tmp_path / "bt" / "summary_holdout.txt").read_text(encoding="utf-8")
    assert len(summary.strip().splitlines()) < 30
