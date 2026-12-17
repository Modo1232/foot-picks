"""Daily automatic run: offline end-to-end, paper tracking, settlement, CLV, Telegram splitting."""
import json

import numpy as np
import pandas as pd

from footpicks import cli, paper
from footpicks.config import load_config
from footpicks.data import make_demo_data
from footpicks.notify import split_message
from footpicks.sources import download, recent_seasons, season_code


def _fd(m: pd.DataFrame, o: pd.DataFrame, league: str = "E0", closing: bool = False) -> pd.DataFrame:
    w = o[o["market"].isin(["1X2", "OU2.5"])].assign(k=lambda d: d["market"] + d["selection"])
    w = w.pivot_table(index="match_id", columns="k", values="odds")
    fd = m.join(w, on="match_id")
    df = pd.DataFrame({"Div": league, "Date": fd["date"].dt.strftime("%d/%m/%Y"), "HomeTeam": fd["home"],
                       "AwayTeam": fd["away"], "FTHG": fd["hg"], "FTAG": fd["ag"], "HS": fd["hs"],
                       "AS": fd["as_"], "HST": fd["hst"], "AST": fd["ast"], "B365H": fd["1X2H"],
                       "B365D": fd["1X2D"], "B365A": fd["1X2A"], "B365>2.5": fd["OU2.5O"], "B365<2.5": fd["OU2.5U"]})
    if closing:
        for c in ("H", "D", "A"):
            df[f"B365C{c}"] = df[f"B365{c}"]
    return df


def test_auto_offline_end_to_end(tmp_path, monkeypatch, capsys):
    m, o = make_demo_data(seed=21, n_teams=10, seasons=4, hide_last_round=True)
    played, upcoming = m[m["hg"].notna()], m[m["hg"].isna()]
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "fixtures").mkdir()
    _fd(played, o, closing=True).to_csv(tmp_path / "data" / "raw" / "2425_E0.csv", index=False)
    fx = _fd(upcoming, o).drop(columns=["FTHG", "FTAG", "HS", "AS", "HST", "AST"])
    fx.to_csv(tmp_path / "data" / "fixtures" / "fixtures.csv", index=False)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("auto:\n  leagues: [E0]\n  replay_days: 400\nmodel:\n  min_train_matches: 100\n")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    day = upcoming["date"].min()
    cli.main(["--config", str(cfg_path), "auto", "--offline", "--no-telegram", "--date", f"{day:%Y-%m-%d}"])
    out = capsys.readouterr().out
    assert "Probabilités par match" in out
    report = (tmp_path / "reports" / "daily" / "latest.md").read_text()
    assert report.count(" - Team ") >= len(upcoming)  # every match listed
    led = paper.load(tmp_path / "data" / "paper_ledger.csv")
    assert len(led) > 0 and set(led["result"]) == {"pending"}
    # running twice the same day records nothing new
    cli.main(["--config", str(cfg_path), "auto", "--offline", "--no-telegram", "--date", f"{day:%Y-%m-%d}"])
    assert len(paper.load(tmp_path / "data" / "paper_ledger.csv")) == len(led)


def test_paper_settlement_and_clv():
    cfg = load_config()
    legs = [{"match_id": "m1", "date": pd.Timestamp("2026-12-01"), "market": "1X2", "selection": "H",
             "label": "A win", "odds": 2.2, "p": 0.5}]
    t = {"kind": "single", "legs": legs, "odds": 2.2, "p_win": 0.5, "ev": 0.1, "stake": 2.0}
    led, n = paper.record(paper.load("/nonexistent.csv"), [t], pd.Timestamp("2026-12-01"))
    assert n == 1
    led, n = paper.record(led, [t], pd.Timestamp("2026-12-01"))
    assert n == 0  # dedupe
    results = pd.DataFrame({"hg": [2], "ag": [0]}, index=["m1"])
    close = pd.DataFrame({"match_id": "m1", "market": "1X2", "selection": ["H", "D", "A"],
                          "close_odds": [2.0, 3.5, 4.0]})
    led, n = paper.settle_pending(led, results, close, pd.Timestamp("2026-12-03"))
    assert n == 1 and led.at[0, "result"] == "won" and led.at[0, "profit"] == 2.4
    assert led.at[0, "clv"] > 0  # took 2.20 when the fair closing price was above 2.0 -> positive
    risk = paper.risk_state(led, cfg, pd.Timestamp("2026-12-03"))
    assert risk.bankroll == 100 + 2.4


def test_postponed_match_is_voided():
    legs = [{"match_id": "mx", "date": pd.Timestamp("2026-11-01"), "market": "1X2", "selection": "H",
             "label": "x", "odds": 2.0, "p": 0.55}]
    led, _ = paper.record(paper.load("/nonexistent.csv"), [{"kind": "single", "legs": legs, "odds": 2.0,
                                                            "p_win": 0.55, "ev": 0.1, "stake": 1.0}],
                          pd.Timestamp("2026-11-01"))
    led, _ = paper.settle_pending(led, pd.DataFrame(columns=["hg", "ag"]), None, pd.Timestamp("2026-11-20"))
    assert led.at[0, "result"] == "void" and json.loads(led.at[0, "legs"])[0]["match_id"] == "mx"


def test_season_codes():
    assert season_code(pd.Timestamp("2026-12-17")) == "2627"
    assert season_code(pd.Timestamp("2027-03-01")) == "2627"
    assert recent_seasons(pd.Timestamp("2026-12-17"), 3) == ["2425", "2526", "2627"]


def test_download_failure_keeps_running(tmp_path):
    assert download("http://127.0.0.1:9/none.csv", tmp_path / "x.csv", min_interval=0, timeout=2) is False


def test_telegram_split():
    text = "\n\n".join("x" * 1000 for _ in range(10))
    chunks = split_message(text)
    assert all(len(c) <= 3900 for c in chunks) and "".join(chunks).count("x") == 10000
