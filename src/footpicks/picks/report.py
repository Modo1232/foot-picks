"""``python -m footpicks report [--month AAAA-MM]`` : rapport HTML mensuel (docs/rapports_mensuels/).

ROI (IC95 bootstrap par journée, ``backtest.metrics.bootstrap_roi``), CLV, calibration des
propositions, mois rentables, bankrolls (suivie et fictive), drawdown, propositions sur 150 et
go/no-go (≥ 150 propositions en direct ET CLV moyenne > +1 % ET borne basse de l'IC95 du ROI > 0).
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.metrics import drawdown, losing_streaks, monthly
from footpicks.config import ROOT
from footpicks.picks import state
from footpicks.picks.core import banner, eur, go_no_go, num, pct, settled_bets, signed_pct

OUT_DIR = ROOT / "docs" / "rapports_mensuels"


def _svg_curve(values: list[float], width: int = 560, height: int = 140, ref: float | None = None) -> str:
    if len(values) < 2:
        return "<p>Pas assez de points pour une courbe.</p>"
    v = np.asarray(values, float)
    lo, hi = float(min(v.min(), ref or v.min())), float(max(v.max(), ref or v.max()))
    span = (hi - lo) or 1.0
    xs = np.linspace(8, width - 8, len(v))
    ys = height - 8 - (v - lo) / span * (height - 16)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    refl = ""
    if ref is not None:
        yr = height - 8 - (ref - lo) / span * (height - 16)
        refl = f'<line x1="0" x2="{width}" y1="{yr:.1f}" y2="{yr:.1f}" class="ref"/>'
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="courbe de bankroll">'
            f'{refl}<polyline points="{pts}" class="curve"/></svg>')


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p>—</p>"
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def calibration_table(bets: pd.DataFrame, bins: tuple[float, ...] = (0.0, 0.3, 0.45, 0.6, 0.75, 1.0)) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(columns=["tranche de proba", "n", "proba moyenne", "réussite"])
    cut = pd.cut(bets["p"], bins=list(bins), include_lowest=True)
    g = bets.assign(won=bets["won"].astype(float)).groupby(cut, observed=True).agg(
        n=("p", "size"), pm=("p", "mean"), hit=("won", "mean"))
    return pd.DataFrame({"tranche de proba": [str(i) for i in g.index], "n": g["n"].to_numpy(),
                         "proba moyenne": g["pm"].map(pct).to_numpy(), "réussite": g["hit"].map(pct).to_numpy()})


def build_report(con, config: dict[str, Any], month: str | None = None) -> tuple[str, dict[str, Any]]:
    picks = state.picks_df(con)
    allb = settled_bets(picks)
    gng = go_no_go(picks, config)
    bets = allb[allb["date"].astype(str).str[:7] == month] if month else allb
    dec = state.decisions_df(con)
    real = dec[(dec["placed"] == 1) & dec["profit_real"].notna()] if not dec.empty else dec
    initial = float(config["bankroll"]["initial"])
    eq_f = initial + allb.sort_values("date")["profit"].cumsum() if not allb.empty else pd.Series(dtype=float)
    eq_r = initial + real.sort_values("decision_date")["profit_real"].cumsum() if not real.empty else pd.Series(dtype=float)
    dd_eur, dd_pct = drawdown(eq_f, initial) if len(eq_f) else (0.0, 0.0)
    staked = float(bets["stake"].sum()) if not bets.empty else 0.0
    profit = float(bets["profit"].sum()) if not bets.empty else 0.0
    mon = monthly(allb)
    n_pos = int((mon["profit"] > 0).sum()) if not mon.empty else 0
    streak = losing_streaks(allb.sort_values("date")) if not allb.empty else {"streak_n": 0, "streak_n_eur": 0.0}
    n_cancel = int((picks["status"] == "annulée").sum()) if not picks.empty else 0
    title = f"foot-picks — rapport {'du mois ' + month if month else 'cumulé'}"
    stats = {
        "Propositions réglées (période)": len(bets), "Mises (période)": eur(staked), "Gain (période)": eur(profit),
        "ROI (période)": signed_pct(profit / staked) if staked else "n/d",
        "ROI cumulé [IC95 bootstrap par journée]": f"{signed_pct(gng['roi'])} [{signed_pct(gng['ci_lo'])} ; {signed_pct(gng['ci_hi'])}]",
        "CLV moyenne cumulée": signed_pct(gng["clv"]),
        "Part de CLV > 0": pct(float((allb["clv"] > 0).mean())) if allb["clv"].notna().any() else "n/d",
        "Mois rentables": f"{n_pos}/{len(mon)}",
        "Propositions annulées (lineups/confirm)": n_cancel,
        "Paris réellement placés et réglés": len(real),
        "Bankroll fictive": eur(float(eq_f.iloc[-1]) if len(eq_f) else initial),
        "Bankroll suivie (paris réels)": eur(float(eq_r.iloc[-1]) if len(eq_r) else initial),
        "Drawdown max (fictive)": f"{eur(dd_eur)} ({pct(dd_pct)})",
        "Pire série de pertes": f"{streak['streak_n']} ({eur(streak['streak_n_eur'])})",
    }
    crit = pd.DataFrame([
        {"critère": f"≥ {gng['need_n']} propositions en direct", "valeur": f"{gng['n']}/{gng['need_n']}",
         "OK": "oui" if gng["n"] >= gng["need_n"] else "non"},
        {"critère": f"CLV moyenne > {pct(gng['need_clv'])}", "valeur": signed_pct(gng["clv"]),
         "OK": "oui" if np.isfinite(gng["clv"]) and gng["clv"] > gng["need_clv"] else "non"},
        {"critère": "borne basse IC95 du ROI > 0", "valeur": signed_pct(gng["ci_lo"]),
         "OK": "oui" if np.isfinite(gng["ci_lo"]) and gng["ci_lo"] > 0 else "non"},
    ])
    mon_t = pd.DataFrame({"mois": mon["month"], "mises": mon["staked"].map(eur), "gain": mon["profit"].map(eur)}) if not mon.empty else mon
    by_lg = pd.DataFrame()
    if not bets.empty:
        g = bets.groupby("league").agg(n=("stake", "size"), mises=("stake", "sum"), gain=("profit", "sum"), clv=("clv", "mean"))
        by_lg = pd.DataFrame({"championnat": g.index, "n": g["n"], "mises": g["mises"].map(eur), "gain": g["gain"].map(eur),
                              "ROI": (g["gain"] / g["mises"]).map(signed_pct), "CLV": g["clv"].map(signed_pct)})
    rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in stats.items())
    doc = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#666;--line:#ddd;--accent:#1f6feb;--warn:#b42318}}
@media (prefers-color-scheme: dark){{:root{{--bg:#151515;--fg:#eee;--muted:#aaa;--line:#333;--accent:#6ea8fe;--warn:#ff8a80}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px}}
table{{border-collapse:collapse;width:100%;margin:8px 0 16px}} th,td{{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left}}
.banner{{font-weight:700;color:var(--warn);border:2px solid var(--warn);padding:8px;border-radius:6px}}
.curve{{fill:none;stroke:var(--accent);stroke-width:2}} .ref{{stroke:var(--muted);stroke-dasharray:4 4}}
small{{color:var(--muted)}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="banner">{html.escape(banner(gng))}</p>
<p><small>Outil d'aide à la décision : il ne place aucun pari. Bankroll fictive = toutes les propositions non annulées à la
cote proposée ; bankroll suivie = paris saisis dans <code>confirm</code>. CLV = log(cote prise / cote équitable du dernier relevé
avant le coup d'envoi : Pinnacle sans marge, sinon consensus sans marge).</small></p>
<h2>Go / no-go</h2>{_table(crit)}
<h2>Résumé</h2><table>{rows}</table>
<h2>Bankroll fictive</h2>{_svg_curve([initial] + list(eq_f), ref=float(config['bankroll']['stop_loss_level']))}
<h2>Bankroll suivie (paris réels)</h2>{_svg_curve([initial] + list(eq_r), ref=float(config['bankroll']['stop_loss_level']))}
<h2>Mois</h2>{_table(mon_t)}
<h2>Calibration des propositions (période)</h2>{_table(calibration_table(bets))}
<p><small>Peu de propositions : la calibration n'est lisible qu'après plusieurs centaines de paris.</small></p>
<h2>Par championnat (période)</h2>{_table(by_lg)}
</body></html>"""
    return doc, {"gng": gng, "n_period": len(bets)}


def write_report(con, config: dict[str, Any], month: str | None = None, out_dir: Path | None = None) -> Path:
    doc, _ = build_report(con, config, month)
    d = Path(out_dir or OUT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{month or 'cumul'}.html"
    p.write_text(doc, encoding="utf-8")
    return p


__all__ = ["build_report", "write_report", "num"]
