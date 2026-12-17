"""Paper trading: every proposal of the automatic run is recorded, then settled with the real
results, without any money. This is the honest live test the README asks for before real money.

Ledger columns (data/paper_ledger.csv):
ticket_id, created, kind (single | combo | info_pick | info_combo), legs (JSON), odds, p_win, ev,
stake (0 for info), result (pending | won | lost | void), profit, clv (mean over legs, NaN if no
closing odds).

- Value tickets (single, combo) are staked with the risk rules on a paper bankroll of 100 EUR.
- Info picks/combos are tracked at 1 EUR flat to show what "always proposing" would earn.
- A match with no result 10 days after its date is voided (postponed).
- CLV of a leg = odds taken / closing fair odds - 1 (closing margin removed). Positive average CLV
  over many tickets is the best early sign of real skill; negative CLV means the market was right.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .markets import MARKETS, settle
from .risk import RiskManager
from .value import devig

COLS = ["ticket_id", "created", "kind", "legs", "odds", "p_win", "ev", "stake", "result", "profit", "clv"]
VALUE_KINDS = ("single", "combo")


def load(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(path, parse_dates=["created"])


def save(led: pd.DataFrame, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    led[COLS].to_csv(path, index=False)


def _legs(t: dict) -> list[dict]:
    return [{"match_id": l["match_id"], "date": str(pd.Timestamp(l["date"]).date()), "market": l["market"],
             "selection": l["selection"], "label": l["label"], "odds": float(l["odds"]), "p": float(l["p"])}
            for l in t["legs"]]


def ticket_id(kind: str, legs: list[dict]) -> str:
    key = kind + "|" + "|".join(sorted(f"{l['match_id']}:{l['market']}:{l['selection']}" for l in legs))
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def record(led: pd.DataFrame, tickets: list[dict], today: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Append new tickets (same legs already recorded -> ignored). Returns (ledger, n_added)."""
    known = set(led["ticket_id"]) if len(led) else set()
    rows = []
    for t in tickets:
        legs = _legs(t)
        tid = ticket_id(t["kind"], legs)
        if tid in known:
            continue
        known.add(tid)
        rows.append({"ticket_id": tid, "created": today, "kind": t["kind"], "legs": json.dumps(legs),
                     "odds": round(t["odds"], 3), "p_win": round(t["p_win"], 4), "ev": round(t["ev"], 4),
                     "stake": t["stake"] if t["kind"] in VALUE_KINDS else 1.0, "result": "pending",
                     "profit": 0.0, "clv": np.nan})
    if rows:
        led = pd.concat([led, pd.DataFrame(rows)], ignore_index=True) if len(led) else pd.DataFrame(rows)
    return led, len(rows)


def _closing_fair(close: pd.DataFrame) -> dict:
    """(match_id, market, selection) -> closing fair probability (margin removed, power)."""
    out = {}
    for (mid, mk), g in close.groupby(["match_id", "market"]):
        sels = MARKETS[mk]
        if set(g["selection"]) != set(sels):
            continue
        g = g.set_index("selection").loc[list(sels)]
        for s, pf in zip(sels, devig(g["close_odds"].tolist(), "power")):
            out[(mid, mk, s)] = pf
    return out


def settle_pending(led: pd.DataFrame, results: pd.DataFrame, close: pd.DataFrame | None,
                   today: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Settle pending tickets whose matches all have a result. results: indexed by match_id, hg, ag."""
    if not len(led):
        return led, 0
    fair = _closing_fair(close) if close is not None and len(close) else {}
    n = 0
    for i in led.index[led["result"] == "pending"]:
        legs = json.loads(led.at[i, "legs"])
        clvs = [l["odds"] * fair[(l["match_id"], l["market"], l["selection"])] - 1
                for l in legs if (l["match_id"], l["market"], l["selection"]) in fair]
        if all(l["match_id"] in results.index for l in legs):
            won = all(settle(l["market"], l["selection"], *results.loc[l["match_id"], ["hg", "ag"]].astype(int))
                      for l in legs)
            stake = float(led.at[i, "stake"])
            led.at[i, "result"] = "won" if won else "lost"
            led.at[i, "profit"] = round(stake * (float(led.at[i, "odds"]) - 1) if won else -stake, 2)
            led.at[i, "clv"] = round(float(np.mean(clvs)), 4) if clvs else np.nan
            n += 1
        elif max(pd.Timestamp(l["date"]) for l in legs) < today - pd.Timedelta(days=10):
            led.at[i, "result"], led.at[i, "profit"] = "void", 0.0
            n += 1
    return led, n


def risk_state(led: pd.DataFrame, cfg: dict, today: pd.Timestamp) -> RiskManager:
    """Paper bankroll and limits, from value tickets only (info tickets are notional)."""
    r = cfg["risk"]
    v = led[led["kind"].isin(VALUE_KINDS)] if len(led) else led
    if not len(v):
        return RiskManager(r, bankroll=r["bankroll"])
    week = v["created"].dt.to_period("W-SUN") == today.to_period("W-SUN")
    pending = v["result"] == "pending"
    return RiskManager(r, bankroll=r["bankroll"] + v["profit"].sum(),
                       staked_today=v.loc[pending | (v["created"] == today), "stake"].sum(),
                       weekly_pnl=v.loc[week, "profit"].sum())


def summary(led: pd.DataFrame, cfg: dict) -> str:
    """Markdown summary per kind + go/no-go progress (French)."""
    done = led[led["result"].isin(["won", "lost"])] if len(led) else led
    if not len(done):
        return "Aucun ticket réglé pour l'instant."
    L = ["| Type | Tickets réglés | Gagnés | Taux réel | Taux promis | Misé | Profit | ROI | CLV moyenne |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kind, name in (("single", "Simples (mise)"), ("combo", "Combinés (mise)"),
                       ("info_pick", "Propositions info (1 EUR)"), ("info_combo", "Combiné le + probable (1 EUR)")):
        d = done[done["kind"] == kind]
        if not len(d):
            continue
        won = (d["result"] == "won").sum()
        clv = d["clv"].mean()
        L.append(f"| {name} | {len(d)} | {won} | {won / len(d):.0%} | {d['p_win'].mean():.0%} | "
                 f"{d['stake'].sum():.2f} | {d['profit'].sum():+.2f} | {d['profit'].sum() / d['stake'].sum():+.1%} | "
                 f"{'-' if np.isnan(clv) else f'{clv:+.1%}'} |")
    v = done[done["kind"].isin(VALUE_KINDS)]
    target = cfg["auto"]["go_no_go_tickets"]
    L += ["", f"Progression vers la décision argent réel : **{len(v)}/{target}** tickets avec mise réglés. "
          "Condition : CLV moyenne > +1 % ET ROI positif sur au moins ce nombre de tickets."]
    return "\n".join(L)


def info_tickets(out: dict) -> list[dict]:
    """Turn the day's per-match proposals with odds and the most-likely combo into info tickets."""
    tickets = []
    for m in out["matches"]:
        pk = m["pick"]
        if pk["status"] == "NO ODDS" or pd.isna(pk["odds"]) or not len(m["priced"]):
            continue
        row = m["priced"][m["priced"]["label"] == pk["label"]].iloc[0]
        tickets.append({"kind": "info_pick", "legs": [row], "odds": pk["odds"], "p_win": pk["p"],
                        "ev": pk["ev"], "stake": 1.0})
    if out.get("info_combo"):
        tickets.append(out["info_combo"])
    return tickets
