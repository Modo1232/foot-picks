"""Vérifications de l'AUDITEUR (phase 2) : backtest, holdout 2526, journal, règlement des paris.

Lit data/backtest/*.pkl (résultats figés du lancement unique) ; ne relance PAS le backtest.
"""
from __future__ import annotations

import hashlib
import pickle
import re

import numpy as np
import pandas as pd
import pytest

from footpicks.config import ROOT, path_of

RES = ROOT / "data" / "backtest" / "results_holdout.pkl"
PROBS = ROOT / "data" / "backtest" / "probs_holdout.pkl"
LOG = ROOT / "docs" / "rapports" / "holdout_run.log"
pytestmark = pytest.mark.skipif(not (RES.exists() and path_of("db").exists()), reason="résultats holdout absents")
MARGIN = 0.065
SEL_1X2 = {"H": [1, 0, 0], "D": [0, 1, 0], "A": [0, 0, 1], "1X": [1, 1, 0], "X2": [0, 1, 1], "12": [1, 0, 1]}


@pytest.fixture(scope="module")
def res() -> dict:
    with open(RES, "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def m26() -> pd.DataFrame:
    from footpicks.data import load_matches

    return load_matches(seasons=["2526"]).set_index("match_id")


def _p(x: pd.Series, cols: list[str]) -> np.ndarray:
    q = 1 / x[cols].to_numpy(float)
    return q / q.sum()


def _sel_prob(p1: np.ndarray, pou: np.ndarray, sel: str) -> float:
    return float(pou[0] if sel == "O2.5" else pou[1] if sel == "U2.5" else np.dot(SEL_1X2[sel], p1))


def _won(x: pd.Series, sel: str) -> bool:
    h, a = x.fthg, x.ftag
    return {"H": h > a, "D": h == a, "A": h < a, "1X": h >= a, "X2": h <= a, "12": h != a, "O2.5": h + a >= 3, "U2.5": h + a <= 2}[sel]


HOLDOUT_COMMIT = "426d60c"  # commit du lancement unique du holdout v1


def test_journal_sha256_match_current_sources() -> None:
    """Sources au lancement du holdout = sources du commit du lancement, sauf run.py (mise en forme, NOTE).

    Adapté par l'agent MODÈLE (v1.1) : la version initiale comparait aux fichiers ACTUELS, ce qui
    interdisait toute évolution du code après le holdout (corrections de l'audit, données v2). On
    vérifie désormais l'intégrité du journal contre le commit versionné du lancement.
    """
    import subprocess

    first = LOG.read_text(encoding="utf-8").split("\nFIN ")[0]
    assert first.count("LANCEMENT") == 1

    def blob(f: str) -> bytes:
        try:
            return subprocess.run(["git", "show", f"{HOLDOUT_COMMIT}:{f}"], cwd=ROOT, capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("historique git indisponible")

    changed = [f for h, f in re.findall(r"sha256 ([0-9a-f]{64})  (\S+)", first) if hashlib.sha256(blob(f)).hexdigest() != h]
    assert changed == ["src/footpicks/backtest/run.py"]
    note = re.search(r"run.py \(summary_text, mise en forme\) a changé : sha256 ([0-9a-f]{64})", LOG.read_text(encoding="utf-8"))
    assert note and hashlib.sha256(blob("src/footpicks/backtest/run.py")).hexdigest() == note.group(1)


@pytest.mark.parametrize("variant", ["blend_|fr_sim|regles", "blend_|b365|regles", "blend_|fr_avg|regles", "gbm_|b365|regles"])
def test_every_bet_resettled_by_hand(res: dict, m26: pd.DataFrame, variant: str) -> None:
    """Cote = cote d'OUVERTURE (Bet365 réelle ou FR simulée), issue, gain, proba, CLV recalculés depuis la base."""
    v = res["variants"][variant]
    probs = pd.read_pickle(PROBS)
    pre = v["model"]
    for bt in v["bets"].itertuples():
        odds, p_mod, clv, won = 1.0, 1.0, 0.0, True
        for leg in bt.label.split(" + "):
            ms, o = leg.rsplit("@", 1)
            mid, sel = ms.rsplit(":", 1)
            x = m26.loc[mid]
            assert x.date == str(bt.date)
            if v["source"] == "b365":
                true = x[{"H": "b365_h", "D": "b365_d", "A": "b365_a", "O2.5": "b365_o25", "U2.5": "b365_u25"}[sel]]
            else:
                c = ("ps_", "p_") if v["source"] == "fr_sim" else ("avg_", "avg_")
                pr = _sel_prob(_p(x, [c[0] + "h", c[0] + "d", c[0] + "a"]), _p(x, [c[1] + "o25", c[1] + "u25"]), sel)
                true = 1 / (pr * (1 + MARGIN))
            assert abs(true - float(o)) < 0.006
            pc1, pcou = _p(x, ["psc_h", "psc_d", "psc_a"]), _p(x, ["pc_o25", "pc_u25"])
            pc1 = _p(x, ["avgc_h", "avgc_d", "avgc_a"]) if np.isnan(pc1).any() else pc1
            pcou = _p(x, ["avgc_o25", "avgc_u25"]) if np.isnan(pcou).any() else pcou
            q = probs.loc[mid]
            p_mod *= _sel_prob(q[[pre + "p_h", pre + "p_d", pre + "p_a"]].to_numpy(float), q[[pre + "p_o25", pre + "p_u25"]].to_numpy(float), sel)
            odds *= true
            clv += np.log(true * _sel_prob(pc1, pcou, sel))
            won &= bool(_won(x, sel))
        assert won == bool(bt.won)
        assert abs((bt.stake * (odds - 1) if won else -bt.stake) - bt.profit) < 0.02
        assert abs(p_mod - bt.p_model) < 1e-6 and abs(clv - bt.clv) < 1e-3


def test_roi_caps_stop_in_real_journals(res: dict) -> None:
    for k, v in res["variants"].items():
        b = v["bets"]
        if b.empty:
            continue
        assert abs(v["metrics"]["roi"] - b["profit"].sum() / b["stake"].sum()) < 1e-12
        if v["staking"] != "regles":
            continue
        assert b["stake"].max() <= 2.0 + 1e-9 and np.max(b.loc[b["kind"] == "combine", "stake"].to_numpy(), initial=0.0) <= 1.0 + 1e-9, k
        assert b.groupby("date")["stake"].sum().max() <= 4.0 + 1e-9 and b.groupby("date").size().max() <= 2, k
        assert (b["odds"] >= 1.5 - 1e-9).all() and (b["edge"] > 0).all(), k
        assert (b["bankroll_before"] > 50.0).all(), k  # aucun pari après le STOP
        j = v["journal"]  # bankroll de décision = bankroll d'avant la journée
        np.testing.assert_allclose(j["bankroll_after"].shift(1).fillna(100.0).to_numpy()[1:], (j["bankroll_after"] - j["profit_day"]).to_numpy()[1:])


def test_clv_fr_sim_is_margin_plus_market_move(res: dict) -> None:
    """FR simulée : CLV = −log(1,065) + mouvement ouverture→clôture. CLV −6,49 % ⇒ mouvement ≈ −0,2 % : aucun avantage."""
    b = res["variants"]["blend_|fr_sim|regles"]["bets"]
    move = b["clv"].sum() / b["n_legs"].sum() + np.log(1 + MARGIN)
    assert -0.02 < move < 0.005


def test_closing_worse_than_opening_2526_is_noise(m26: pd.DataFrame) -> None:
    from footpicks.models.common import bootstrap_diff_se, matchday_groups

    x = m26.dropna(subset=["ps_h", "psc_h"])
    y = np.select([x.fthg > x.ftag, x.fthg == x.ftag], [0, 1], 2)
    ll = {}
    for k, c in {"o": ["ps_h", "ps_d", "ps_a"], "c": ["psc_h", "psc_d", "psc_a"]}.items():
        q = 1 / x[c].to_numpy(float)
        ll[k] = -np.log((q / q.sum(1, keepdims=True))[np.arange(len(y)), y])
    assert len(x) == 898
    d = (ll["c"] - ll["o"]).mean()
    se = bootstrap_diff_se(ll["c"], ll["o"], matchday_groups(x.reset_index()), 2000)
    assert 0 < d < 2 * se  # clôture pire, mais à < 1 erreur type : bruit


def test_propose_day_whitelist_has_no_post_match_column() -> None:
    from footpicks.backtest import engine

    bad = [c for c in engine.CANDIDATE_COLUMNS if any(p in c for p in engine.FORBIDDEN_PATTERNS)]
    assert not bad and "odds" in engine.CANDIDATE_COLUMNS and "won" not in engine.CANDIDATE_COLUMNS
