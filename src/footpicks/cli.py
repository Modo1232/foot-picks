"""Command-line interface.

python -m footpicks demo                      synthetic league: backtest + tickets of the last round
python -m footpicks backtest [--data-dir D]   honest backtest on your football-data CSVs
python -m footpicks today --fixtures F --odds O [--data-dir D]
                                              tickets for upcoming matches (odds typed by you)
python -m footpicks status                    bankroll and limits from data/ledger.csv

The tool NEVER places a bet. It prints analyses; you decide, on a licensed site, or not at all.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import DISCLAIMER
from .backtest import run_backtest
from .config import ROOT, load_config
from .data import load_folder, make_demo_data, make_match_id, validate_matches
from .pipeline import walk_forward
from .report import render_backtest, render_day, save_charts
from .risk import RiskManager
from .tickets import build_combos, evaluate_selections, pick_singles

LEDGER = ROOT / "data" / "ledger.csv"
LEDGER_COLS = ["date", "kind", "description", "stake", "odds", "result"]  # result: won/lost/pending


def risk_from_ledger(cfg: dict, today: pd.Timestamp) -> RiskManager:
    """Rebuild the risk state from the bets YOU recorded in data/ledger.csv."""
    r = cfg["risk"]
    if not LEDGER.exists():
        return RiskManager(r, bankroll=r["bankroll"])
    led = pd.read_csv(LEDGER, parse_dates=["date"])
    led["profit"] = 0.0
    led.loc[led["result"] == "won", "profit"] = led["stake"] * (led["odds"] - 1)
    led.loc[led["result"] == "lost", "profit"] = -led["stake"]
    pending = led["result"] == "pending"
    week = led["date"].dt.to_period("W-SUN") == today.to_period("W-SUN")
    # Pending stakes may all be lost: they count as "at risk" (staked_today) for every limit.
    risk = RiskManager(r, bankroll=r["bankroll"] + led["profit"].sum(),
                       staked_today=led.loc[pending | (led["date"] == today), "stake"].sum(),
                       weekly_pnl=led.loc[week, "profit"].sum())
    return risk


def _tickets_for(matches, odds, cfg, target_ids, risk, title) -> str:
    preds, wide, feats = walk_forward(matches, cfg)
    wide = wide[wide["match_id"].isin(target_ids)]
    if wide.empty:
        return "No prediction possible for these matches (not enough history for their league).\n"
    info = wide.set_index("match_id")[["date", "home", "away", "elo_diff"]].join(
        feats[["gf5_h", "gf5_a", "n_hist_home", "n_hist_away"]])
    sel = evaluate_selections(preds[preds["match_id"].isin(target_ids)],
                              odds[odds["match_id"].isin(target_ids)], info,
                              cfg["value"]["devig_method"], bool(wide["calibrated"].any()))
    tickets = pick_singles(sel, risk, cfg["value"]) + build_combos(sel, risk, cfg["value"], cfg["combos"])
    source = wide["final_source"].iloc[0]
    return render_day(sel, tickets, risk, f"{title} (1X2 model used: {source})", cfg["value"]["max_edge"])


def cmd_demo(args, cfg) -> None:
    print("DEMO on a SYNTHETIC league (fake teams, fake results, fake odds). Nothing here is real.\n")
    matches, odds = make_demo_data(seed=cfg["data"]["demo_seed"])
    out = ROOT / "data" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    matches.to_csv(out / "matches.csv", index=False)
    odds.to_csv(out / "odds.csv", index=False)
    print(f"Synthetic data written to {out} ({len(matches)} matches, {len(odds)} odds).")
    res = run_backtest(matches.dropna(subset=["hg"]), odds, cfg)
    md = render_backtest(res, "Backtest on the synthetic demo league")
    reports = ROOT / "reports"
    (reports / "demo_backtest.md").write_text(md, encoding="utf-8")
    save_charts(res, reports, "demo")
    print(md)
    upcoming = matches[matches["hg"].isna()]
    risk = RiskManager(cfg["risk"], bankroll=cfg["risk"]["bankroll"])
    day = _tickets_for(matches, odds, cfg, set(upcoming["match_id"]), risk,
                       f"Tickets for the last (unplayed) demo round, {upcoming['date'].iloc[0]:%Y-%m-%d}")
    (reports / "demo_tickets.md").write_text(day, encoding="utf-8")
    print(day)
    print(f"Reports saved in {reports}/demo_backtest.md, demo_tickets.md and charts.")


def cmd_backtest(args, cfg) -> None:
    matches, odds = load_folder(args.data_dir or ROOT / cfg["data"]["raw_dir"])
    if args.league:
        matches = matches[matches["league"].isin(args.league)]
    for p in validate_matches(matches):
        print("DATA WARNING:", p)
    res = run_backtest(matches.dropna(subset=["hg"]), odds, cfg)
    md = render_backtest(res, f"Backtest on football-data.co.uk ({', '.join(sorted(matches['league'].unique()))})")
    (ROOT / "reports" / "backtest.md").write_text(md, encoding="utf-8")
    save_charts(res, ROOT / "reports", "backtest")
    print(md)


def cmd_today(args, cfg) -> None:
    matches, hist_odds = load_folder(args.data_dir or ROOT / cfg["data"]["raw_dir"])
    fx = pd.read_csv(args.fixtures, parse_dates=["date"])  # date, league, home, away
    fx["match_id"] = [make_match_id(lg, d, h, a) for lg, d, h, a in zip(fx["league"], fx["date"], fx["home"], fx["away"])]
    for c in ("hg", "ag", "hs", "as_", "hst", "ast"):
        fx[c] = float("nan")
    fx["season"] = ""
    unknown = (set(fx["home"]) | set(fx["away"])) - (set(matches["home"]) | set(matches["away"]))
    if unknown:
        print("WARNING: teams never seen in the history (check spelling vs football-data):", sorted(unknown))
    od = pd.read_csv(args.odds)  # date, league, home, away, market, selection, odds
    od["date"] = pd.to_datetime(od["date"])
    od["match_id"] = [make_match_id(lg, d, h, a) for lg, d, h, a in zip(od["league"], od["date"], od["home"], od["away"])]
    od["bookmaker"] = od.get("bookmaker", "manual")
    allm = pd.concat([matches, fx[matches.columns]]).sort_values("date").reset_index(drop=True)
    risk = risk_from_ledger(cfg, pd.Timestamp.today().normalize())
    # The whole history is replayed walk-forward so that the ML layer is trained on genuine
    # out-of-sample predictions, exactly as in the backtest (slow on many seasons, but honest).
    text = _tickets_for(allm, od[["match_id", "market", "selection", "odds", "bookmaker"]], cfg,
                        set(fx["match_id"]), risk, f"Tickets for {fx['date'].min():%Y-%m-%d}")
    out = ROOT / "reports" / f"tickets_{fx['date'].min():%Y%m%d}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved to {out}. Record what YOU actually bet in {LEDGER} (columns: {', '.join(LEDGER_COLS)}).")


def cmd_status(args, cfg) -> None:
    risk = risk_from_ledger(cfg, pd.Timestamp.today().normalize())
    print(f"Bankroll (settled bets): {risk.bankroll:.2f} EUR")
    print(f"Weekly loss: {risk.weekly_loss:.2f} / {cfg['risk']['max_weekly_loss_eur']:.2f} EUR")
    print(f"At risk (pending + today): {risk.staked_today:.2f} / {cfg['risk']['max_daily_stake_eur']:.2f} EUR")
    print(risk.blocked() or "Limits OK.")
    print(DISCLAIMER)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="footpicks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to a config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    b = sub.add_parser("backtest")
    b.add_argument("--data-dir")
    b.add_argument("--league", nargs="*", help="e.g. E0 F1")
    t = sub.add_parser("today")
    t.add_argument("--fixtures", required=True)
    t.add_argument("--odds", required=True)
    t.add_argument("--data-dir")
    sub.add_parser("status")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    print(DISCLAIMER, "\n")
    {"demo": cmd_demo, "backtest": cmd_backtest, "today": cmd_today, "status": cmd_status}[args.cmd](args, cfg)
