"""Text / Markdown rendering of tickets and backtest results, plus two charts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import DISCLAIMER


def _pct(x: float) -> str:
    return f"{x:.1%}"


def render_selections(sel: pd.DataFrame, top: int = 12, max_edge: float = 0.10) -> str:
    """Table of the best-EV selections (all markets) for the day."""
    if sel.empty:
        return "No priced selection.\n"
    t = sel.sort_values("ev", ascending=False).head(top)
    lines = ["| Match | Selection | p model | Odds | 1/odds | p fair | Edge | EV | Conf. |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        conf = "SUSPICIOUS (edge too large, excluded)" if r.edge > max_edge else r.confidence
        lines.append(f"| {r.home} - {r.away} | {r.label} | {_pct(r.p)} | {r.odds:.2f} | "
                     f"{_pct(r.implied_raw)} | {_pct(r.implied_fair)} | {r.edge:+.1%} | {r.ev:+.1%} | {conf} |")
    return "\n".join(lines) + "\n"


def render_ticket(t: dict, n: int) -> str:
    kind = "SINGLE" if t["kind"] == "single" else f"COMBO ({len(t['legs'])} legs)"
    out = [f"### Ticket {n}: {kind}"]
    for i, l in enumerate(t["legs"], 1):
        out.append(f"{i}. **{l['home']} - {l['away']}**: {l['label']} @ {l['odds']:.2f} "
                   f"(model {_pct(l['p'])}, edge {l['edge']:+.1%}, EV {l['ev']:+.1%}, confidence {l['confidence']})")
        out.append(f"   - Why: {l['reason']}")
    out += [
        f"- Total odds: **{t['odds']:.2f}**",
        f"- Estimated probability of winning: **{_pct(t['p_win'])}**, of LOSING: **{_pct(t['p_loss'])}**",
        f"- Expected value (model): {t['ev']:+.1%}. Risk level: **{t['risk']}**",
        f"- Suggested stake: **{t['stake']:.2f} EUR** (potential return {t['potential_return']:.2f} EUR, "
        f"expected profit per the model {t['expected_profit']:+.2f} EUR)",
    ]
    out += [f"- Warning: {w}" for w in t["warnings"]]
    return "\n".join(out) + "\n"


def render_day(sel: pd.DataFrame, tickets: list[dict], risk, title: str, max_edge: float = 0.10) -> str:
    parts = [f"## {title}", "",
             f"Bankroll: {risk.bankroll:.2f} EUR | staked today: {risk.staked_today:.2f} EUR | "
             f"weekly loss: {risk.weekly_loss:.2f} EUR", ""]
    blocked = risk.blocked()
    parts += ["### Best value selections (model vs bookmaker)", "", render_selections(sel, max_edge=max_edge)]
    if not tickets:
        parts.append(f"**No ticket today.** {blocked or 'Nothing passes the EV and risk thresholds: better not to bet.'}\n")
    for i, t in enumerate(tickets, 1):
        parts.append(render_ticket(t, i))
    total = sum(t["stake"] for t in tickets)
    if tickets:
        parts.append(f"**Total stake: {total:.2f} EUR.** Worst case today: -{total:.2f} EUR.\n")
    parts.append(f"> {DISCLAIMER}\n")
    return "\n".join(parts)


def render_backtest(res: dict, title: str) -> str:
    m = res["metrics"].copy()
    parts = [f"# {title}", "",
             f"Matches predicted out-of-sample: {res['n_matches']}; matches where all models and the "
             f"bookmaker are compared: {res['n_eval']}.", "",
             "## 1X2 probability quality (lower log loss / Brier = better)", "",
             m.to_markdown(index=False, floatfmt=".4f"), "",
             "## Calibration of the final model (pooled H/D/A)", "",
             res["calibration"].to_markdown(floatfmt=".3f") if res["calibration"] is not None else "n/a", "",
             "## Simulated betting (same rules as the live tool)", "",
             res["betting"].to_markdown(index=False, floatfmt=".3f"), "",
             f"Final bankroll: **{res['final_bankroll']:.2f} EUR** (start {res['start_bankroll']:.2f}). "
             f"Max drawdown: **{res['max_drawdown']:.1%}**.", "",
             "## Research run: same rules, no stop-loss, 1 EUR flat per ticket, whole period", "",
             "The real run above can stop early (stop-loss). This run measures the selection rules "
             "themselves over every match. `expected_hit_rate` is what the model promised; "
             "`hit_rate` is what happened. The gap is model overconfidence (winner's curse).", "",
             res["research"].to_markdown(index=False, floatfmt=".3f"), "",
             "## Naive baselines (no model): the cost of the bookmaker margin", "",
             res["baselines"].to_markdown(index=False, floatfmt=".3f"), "",
             f"> {DISCLAIMER}", ""]
    return "\n".join(parts)


def save_charts(res: dict, out_dir: str | Path, prefix: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    c = res["curve"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(c["date"], c["bankroll"], color="#1f77b4")
    ax.axhline(res["start_bankroll"], color="grey", lw=0.8, ls="--", label="start")
    ax.set_title("Simulated bankroll (walk-forward)")
    ax.set_ylabel("EUR")
    ax.legend()
    fig.tight_layout()
    p = out_dir / f"{prefix}_bankroll.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    if res["calibration"] is not None:
        t = res["calibration"]
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=0.8, label="perfect")
        ax.scatter(t["predicted"], t["observed"], s=t["n"] / t["n"].max() * 200 + 10, color="#d62728")
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed frequency")
        ax.set_title("Calibration (1X2, final model)")
        ax.legend()
        fig.tight_layout()
        p = out_dir / f"{prefix}_calibration.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths
