"""Unit tests: maths of value betting, markets, risk rules, combos and data loading."""
import numpy as np
import pandas as pd
import pytest

from footpicks.config import load_config
from footpicks.data import load_football_data_csv, make_demo_data, validate_matches
from footpicks.dixon_coles import DixonColes
from footpicks.markets import MARKETS, probs_from_matrix, settle
from footpicks.risk import RiskManager
from footpicks.tickets import build_combos, pick_singles
from footpicks.value import devig, expected_value, kelly_fraction, overround

CFG = load_config()


# ---------------- value maths ----------------
def test_devig_sums_to_one_and_removes_margin():
    odds = [1.80, 3.60, 4.50]
    assert overround(odds) > 0
    for method in ("proportional", "power"):
        p = devig(odds, method)
        assert p.sum() == pytest.approx(1.0)
        assert (p < 1 / np.array(odds)).all()


def test_power_devig_takes_more_margin_from_long_shots():
    odds = [1.30, 5.50, 11.0]
    prop, power = devig(odds, "proportional"), devig(odds, "power")
    assert power[0] > prop[0] and power[2] < prop[2]


def test_double_chance_devig_sums_to_two():
    assert devig([1.25, 1.30, 1.90], "power", total=2.0).sum() == pytest.approx(2.0)


def test_ev_and_kelly():
    assert expected_value(0.5, 2.2) == pytest.approx(0.1)
    assert kelly_fraction(0.5, 2.2) == pytest.approx(0.1 / 1.2)
    assert kelly_fraction(0.4, 2.0) == 0.0  # negative EV -> no bet, never a negative stake


# ---------------- markets ----------------
def test_market_probabilities_consistent():
    m, _ = make_demo_data(seed=1, n_teams=10, seasons=1)
    dc = DixonColes().fit(m, m["date"].max() + pd.Timedelta(days=1))
    p = probs_from_matrix(dc.score_matrix("Team A", "Team B"))
    assert p[("1X2", "H")] + p[("1X2", "D")] + p[("1X2", "A")] == pytest.approx(1.0)
    assert p[("DC", "1X")] == pytest.approx(p[("1X2", "H")] + p[("1X2", "D")])
    assert p[("AH-0.5", "H")] == pytest.approx(p[("1X2", "H")])
    assert p[("OU2.5", "O")] < p[("OU1.5", "O")]
    assert set(k[0] for k in p) == set(MARKETS)


@pytest.mark.parametrize("market,sel,hg,ag,expected", [
    ("1X2", "D", 1, 1, True), ("DC", "X2", 0, 2, True), ("OU2.5", "O", 2, 1, True),
    ("OU2.5", "U", 2, 1, False), ("BTTS", "Y", 1, 0, False), ("AH-1.5", "H", 2, 0, True),
    ("AH-1.5", "H", 1, 0, False), ("AH+0.5", "A", 0, 1, True), ("AH+0.5", "H", 1, 1, True),
])
def test_settlement(market, sel, hg, ag, expected):
    assert settle(market, sel, hg, ag) is expected


# ---------------- risk management ----------------
def test_combo_stake_never_above_caps():
    r = RiskManager(CFG["risk"], bankroll=100.0)
    s = r.stake_combo(0.6, 3.0)  # absurd edge -> Kelly wants a lot
    assert s <= 10.0 and s <= 0.10 * 100
    r = RiskManager(CFG["risk"], bankroll=60.0)
    assert r.stake_combo(0.6, 3.0) <= 6.0


def test_single_stake_capped_at_2_percent():
    assert RiskManager(CFG["risk"], bankroll=100.0).stake_single(0.7, 2.0) <= 2.0


def test_no_stake_without_edge():
    r = RiskManager(CFG["risk"], bankroll=100.0)
    assert r.stake_single(0.45, 2.0) == 0.0 and r.stake_combo(0.2, 4.0) == 0.0


def test_stop_loss_and_weekly_pause():
    assert RiskManager(CFG["risk"], bankroll=50.0).blocked().startswith("STOP")
    r = RiskManager(CFG["risk"], bankroll=90.0, weekly_pnl=-30.0)
    assert r.blocked().startswith("PAUSE")


def test_stakes_cannot_breach_stop_loss():
    r = RiskManager(CFG["risk"], bankroll=53.0)
    total = 0.0
    for _ in range(5):
        s = r.stake_combo(0.6, 3.0)
        r.commit(s)
        total += s
    assert 53.0 - total >= 50.0 - 1e-9


def test_stake_shrinks_after_losses_no_martingale():
    r = RiskManager(CFG["risk"], bankroll=100.0)
    s1 = r.stake_single(0.55, 2.0)
    r.settle(s1, 2.0, won=False)
    r.new_day()
    assert r.stake_single(0.55, 2.0) <= s1


# ---------------- combos ----------------
def _sel(rows):
    df = pd.DataFrame(rows, columns=["match_id", "p", "odds"])
    df["edge"] = 0.05
    df["ev"] = df["p"] * df["odds"] - 1
    for c in ("date", "home", "away", "market", "selection", "label", "implied_fair", "confidence", "reason"):
        df[c] = "x"
    return df


def test_combos_use_distinct_matches_and_leg_limits():
    sel = _sel([("m1", 0.60, 1.9), ("m1", 0.55, 2.0), ("m2", 0.58, 1.9),
                ("m3", 0.57, 1.95), ("m4", 0.6, 1.85), ("m5", 0.56, 2.0), ("m6", 0.6, 1.9)])
    risk = RiskManager(CFG["risk"], bankroll=100.0)
    combos = build_combos(sel, risk, CFG["value"], CFG["combos"])
    assert combos
    for c in combos:
        ids = [l["match_id"] for l in c["legs"]]
        assert len(ids) == len(set(ids))
        assert 2 <= len(ids) <= 5
        assert c["ev"] > CFG["value"]["min_ev_combo"]
        assert c["p_loss"] == pytest.approx(1 - c["p_win"])


def test_nothing_proposed_when_no_value():
    sel = _sel([("m1", 0.40, 2.0), ("m2", 0.30, 3.0)])
    risk = RiskManager(CFG["risk"], bankroll=100.0)
    assert pick_singles(sel, risk, CFG["value"]) == []
    assert build_combos(sel, risk, CFG["value"], CFG["combos"]) == []


# ---------------- data ----------------
def test_football_data_loader(tmp_path):
    csv = tmp_path / "E0.csv"
    csv.write_text(
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,B365H,B365D,B365A,B365>2.5,B365<2.5,AHh,B365AHH,B365AHA\n"
        "E0,16/08/2024,Man United,Fulham,1,0,14,10,5,2,1.60,4.20,5.25,1.80,2.00,-0.5,1.66,2.25\n"
        "E0,17/08/2024,Ipswich,Liverpool,0,2,7,18,2,5,8.00,5.25,1.36,1.50,2.60,1.5,1.95,1.95\n")
    m, o = load_football_data_csv(csv)
    assert len(m) == 2 and m["season"].iloc[0] == "2425"
    assert set(o["market"]) == {"1X2", "OU2.5", "AH-0.5", "AH+1.5"}
    assert validate_matches(m) == []
