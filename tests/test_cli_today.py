"""End-to-end: the `today` command on football-data-formatted history + hand-typed odds."""
import pandas as pd

from footpicks import cli
from footpicks.data import make_demo_data


def _to_football_data(m: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
    w = o[o["market"] == "1X2"].pivot_table(index="match_id", columns="selection", values="odds")
    fd = m.join(w, on="match_id")
    return pd.DataFrame({
        "Div": "E0", "Date": fd["date"].dt.strftime("%d/%m/%Y"), "HomeTeam": fd["home"],
        "AwayTeam": fd["away"], "FTHG": fd["hg"], "FTAG": fd["ag"], "HS": fd["hs"], "AS": fd["as_"],
        "HST": fd["hst"], "AST": fd["ast"], "B365H": fd["H"], "B365D": fd["D"], "B365A": fd["A"]})


def test_today_end_to_end(tmp_path, monkeypatch, capsys):
    m, o = make_demo_data(seed=11, n_teams=10, seasons=3, hide_last_round=True)
    played, upcoming = m[m["hg"].notna()], m[m["hg"].isna()]
    raw = tmp_path / "raw"
    raw.mkdir()
    _to_football_data(played, o).to_csv(raw / "E0.csv", index=False)
    fx = upcoming.assign(league="E0")[["date", "league", "home", "away"]]
    fx.to_csv(tmp_path / "fixtures.csv", index=False)
    od = o[o["match_id"].isin(upcoming["match_id"])].merge(upcoming[["match_id", "date", "home", "away"]])
    od.assign(league="E0")[["date", "league", "home", "away", "market", "selection", "odds"]].to_csv(
        tmp_path / "odds.csv", index=False)
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "LEDGER", tmp_path / "ledger.csv")
    cli.main(["today", "--fixtures", str(tmp_path / "fixtures.csv"), "--odds", str(tmp_path / "odds.csv"),
              "--data-dir", str(raw)])
    out = capsys.readouterr().out
    assert "Best value selections" in out
    assert "LOSING" in out or "No ticket today" in out
    assert list((tmp_path / "reports").glob("tickets_*.md"))
