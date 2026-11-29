"""Rapport HTML autonome ``docs/backtest_v1.html`` (CSS inline, graphiques PNG base64 en version
claire ET sombre via <picture>, mise en page responsive). Lit ``data/backtest/results_*.pkl``."""
from __future__ import annotations

import base64
import html
import io
import logging
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("footpicks.backtest.report")

PRINCIPAL = "blend_|fr_sim|regles"
MODEL_FR = {"blend_": "Mélange", "dc_": "Dixon-Coles", "gbm_": "GBM"}
SOURCE_FR = {"fr_sim": "FR simulée (Pinnacle ouv. + 6,5 %)", "b365": "Bet365 réelle (ouverture)", "fr_avg": "FR simulée sur moyenne marché (avg_*)"}
STAKE_FR = {"regles": "règles complètes", "plat": "à plat 1 €"}
THEMES = {
    "light": {"fg": "#1f2328", "muted": "#59636e", "grid": "#d0d7de", "c": ["#0969da", "#cf222e", "#1a7f37", "#8250df", "#bc4c00", "#57606a"]},
    "dark": {"fg": "#e6edf3", "muted": "#9198a1", "grid": "#3d444d", "c": ["#4493f8", "#f85149", "#3fb950", "#ab7df8", "#db6d28", "#9198a1"]},
}


# --------------------------------------------------------------------------- utilitaires
def esc(x: Any) -> str:
    return html.escape(str(x))


def pct(x: Any, d: int = 1, sign: bool = True) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{100 * v:{'+' if sign else ''}.{d}f} %".replace(".", ",")


def num(x: Any, d: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def vlabel(name: str) -> str:
    m, s, k = name.split("|")
    return f"{MODEL_FR.get(m, m)} · {SOURCE_FR.get(s, s)} · {STAKE_FR.get(k, k)}"


def _style_ax(ax: Any, t: dict) -> None:
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=8)
    ax.xaxis.label.set_color(t["fg"])
    ax.yaxis.label.set_color(t["fg"])
    ax.title.set_color(t["fg"])
    ax.grid(True, color=t["grid"], lw=0.5, alpha=0.7)


def _png(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def picture(draw, alt: str) -> str:
    """Graphique en deux versions (clair / sombre) choisies par le navigateur."""
    imgs = {}
    for name, t in THEMES.items():
        fig = draw(t)
        imgs[name] = _png(fig)
    return (f'<figure><picture><source media="(prefers-color-scheme: dark)" srcset="data:image/png;base64,{imgs["dark"]}">'
            f'<img alt="{esc(alt)}" src="data:image/png;base64,{imgs["light"]}"></picture><figcaption>{esc(alt)}</figcaption></figure>')


# --------------------------------------------------------------------------- graphiques
def chart_bankroll(res: dict, staking: str, title: str) -> str:
    names = [k for k, v in res["variants"].items() if v["staking"] == staking]

    def draw(t: dict) -> Any:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for i, k in enumerate(names):
            eq = res["variants"][k]["equity"]
            if eq is None or eq.empty:
                continue
            x = pd.to_datetime(eq["date"])
            lw, z = (2.4, 5) if k == PRINCIPAL or (staking == "plat" and k == "blend_|fr_sim|plat") else (1.0, 2)
            ls = "-" if "fr_" in k else "--"
            ax.plot(x, eq["bankroll"], lw=lw, ls=ls, color=t["c"][i // 2 % 6 if staking == "regles" else i % 6], label=vlabel(k).replace(" · " + STAKE_FR[staking], ""), zorder=z)
        ax.axhline(100, color=t["muted"], lw=0.8)
        if staking == "regles":
            ax.axhline(50, color=t["c"][1], lw=0.8, ls=":")
            ax.text(ax.get_xlim()[0], 51, " STOP 50 €", color=t["c"][1], fontsize=7, va="bottom")
        ax.set_ylabel("bankroll (€)" if staking == "regles" else "100 € + gains cumulés (€)")
        ax.set_title(title, fontsize=10)
        _style_ax(ax, t)
        leg = ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="best")
        for tx in leg.get_texts():
            tx.set_color(t["fg"])
        return fig

    return picture(draw, title)


def chart_calibration(res: dict, title: str) -> str:
    cal = res["calibration"]

    def draw(t: dict) -> Any:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        for ax, (mk, lab) in zip(axes, (("1x2", "1X2 (3 issues empilées)"), ("ou25", "Plus de 2,5 buts"))):
            df = cal.get(mk, pd.DataFrame())
            for i, (src, g) in enumerate(df.groupby("source", sort=False) if not df.empty else []):
                ax.plot(g["p_mean"], g["freq"], marker="o", ms=3, lw=1.3, color=t["c"][i], label=src)
            ax.plot([0, 1], [0, 1], color=t["muted"], lw=0.8, ls=":")
            lim = (0.0, 0.85) if mk == "1x2" else (0.25, 0.8)
            ax.set_xlim(*lim)
            ax.set_ylim(*lim)
            ax.set_xlabel("proba prévue (moyenne du décile)")
            ax.set_ylabel("fréquence observée")
            ax.set_title(lab, fontsize=9)
            _style_ax(ax, t)
            leg = ax.legend(fontsize=7, frameon=False)
            for tx in leg.get_texts():
                tx.set_color(t["fg"])
        fig.suptitle(title, fontsize=10, color=t["fg"])
        return fig

    return picture(draw, title)


def chart_monthly(res: dict, name: str, title: str) -> str:
    mo = res["variants"][name]["monthly"]

    def draw(t: dict) -> Any:
        fig, ax = plt.subplots(figsize=(8, 2.8))
        if not mo.empty:
            x = np.arange(len(mo))
            ax.bar(x, mo["profit"], color=[t["c"][2] if v > 0 else t["c"][1] for v in mo["profit"]])
            step = max(1, len(mo) // 12)
            ax.set_xticks(x[::step])
            ax.set_xticklabels(mo["month"].iloc[::step], rotation=45, ha="right")
        ax.axhline(0, color=t["muted"], lw=0.8)
        ax.set_ylabel("gain du mois (€)")
        ax.set_title(title, fontsize=10)
        _style_ax(ax, t)
        return fig

    return picture(draw, title)


# --------------------------------------------------------------------------- tableaux
def table(df: pd.DataFrame, cls: str = "") -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{v if isinstance(v, str) and v.startswith('<') else esc(v)}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f'<div class="tw"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def prob_table_html(res: dict) -> str:
    pm = res["prob_metrics"].copy()
    rows = []
    for (mk, sample), g in pm.groupby(["market", "sample"], sort=False):
        best = g["logloss"].min()
        for r in g.itertuples():
            ll = num(r.logloss, 4)
            rows.append({"marché": {"1x2": "1X2", "ou25": "Plus/moins 2,5", "btts": "Les 2 marquent"}[mk],
                         "échantillon": f"{sample} (n={r.n})", "source": r.source,
                         "log loss": f"<b>{ll}</b>" if r.logloss == best else ll, "Brier": num(r.brier, 4)})
    return table(pd.DataFrame(rows))


def metrics_row(name: str, v: dict) -> dict:
    m = v["metrics"]
    return {
        "variante": ("★ " if name == PRINCIPAL else "") + vlabel(name),
        "props": m["n"], "simples / comb.": f"{m.get('n_simple', 0)} / {m.get('n_combine', 0)}",
        "ROI": pct(m["roi"]), "IC95 ROI": f"[{pct(m['ci_lo'])} ; {pct(m['ci_hi'])}]",
        "p (ROI>0)": num(m["p_value"], 3), "p Holm": num(m.get("p_holm"), 3),
        "réussite": pct(m["hit"], 1, False), "cote moy.": num(m["mean_odds"]),
        "CLV moy.": pct(m["clv_mean"], 2), "CLV>0": pct(m["clv_pos"], 0, False),
        "bankroll fin": num(m["final_bankroll"]) + " €",
    }


def variants_table(res: dict) -> str:
    return table(pd.DataFrame([metrics_row(k, v) for k, v in res["variants"].items()]), "small")


def detail_table(m: dict) -> str:
    rows = [
        ("Propositions (simples / combinés)", f"{m['n']} ({m.get('n_simple', 0)} / {m.get('n_combine', 0)}) sur {m.get('n_days', 0)} jours"),
        ("Mises totales / gain net", f"{num(m['staked'])} € / {num(m['profit'])} €"),
        ("ROI [IC 95 % bootstrap par journée, 10 000 tirages]", f"{pct(m['roi'])} [{pct(m['ci_lo'])} ; {pct(m['ci_hi'])}]"),
        ("p-valeur unilatérale ROI > 0 (brute / Holm)", f"{num(m['p_value'], 3)} / {num(m.get('p_holm'), 3)}"),
        ("Réussite / cote moyenne", f"{pct(m['hit'], 1, False)} / {num(m['mean_odds'])}"),
        ("Mois rentables", f"{pct(m['months_pos'], 0, False)} de {m['n_months']} mois"),
        ("Pire série de pertes", f"{m['streak_n']} paris d'affilée ({num(m['streak_n_eur'])} €) ; série la plus coûteuse {num(m['streak_max_eur'])} €"),
        ("Bankroll finale / drawdown max", f"{num(m['final_bankroll'])} € / {num(m['dd_eur'])} € ({pct(m['dd_pct'], 1, False)})"),
        ("CLV moyenne / part CLV > 0", f"{pct(m['clv_mean'], 2)} / {pct(m['clv_pos'], 0, False)} (repli clôture moyenne : {m['clv_fallback']} paris)"),
        ("Matchs pariables / candidats edge > 0", f"{m.get('n_bettable_matches', '—')} / {m.get('n_candidates_pos', '—')}"),
    ]
    return table(pd.DataFrame(rows, columns=["métrique", "valeur"]))


def breakdown_html(df: pd.DataFrame, by: str, title: str) -> str:
    if df is None or df.empty:
        return f"<p class='muted'>{esc(title)} : aucun pari.</p>"
    d = pd.DataFrame({title: df[by], "n": df["n"], "mises (€)": df["staked"].map(num), "gain (€)": df["profit"].map(num),
                      "ROI": df["roi"].map(pct), "réussite": df["hit"].astype(float).map(lambda x: pct(x, 0, False)),
                      "cote moy.": df["mean_odds"].map(num), "CLV moy.": df["clv_mean"].map(lambda x: pct(x, 2))})
    return table(d, "small")


def journal_html(res: dict, name: str) -> str:
    j = res["variants"][name].get("journal")
    if j is None or j.empty:
        return ""
    jj = j[j["n_candidates"] > 0]
    counts = j["option"].value_counts()
    stats = ", ".join(f"{esc(k)} : {v} j" for k, v in counts.items())
    cmp_ = jj[(jj["ev_best_combo"] > 0)]
    s = (f"<p>Jours avec au moins un candidat d'edge &gt; 0 : {len(jj)} sur {len(j)}. Option retenue : {stats}. "
         f"Jours où un combiné éligible existait : {len(cmp_)} ; son EV dépassait celle du meilleur simple : "
         f"{int((cmp_['ev_best_combo'] > cmp_['ev_best_single']).sum())} fois (mise du combiné divisée par 2).</p>")
    bets = res["variants"][name]["bets"]
    ex = jj.tail(15)
    rows = []
    for r in ex.itertuples():
        b = bets[bets["date"] == r.date] if not bets.empty else bets
        rows.append({"date": r.date, "candidats": r.n_candidates, "option": r.option,
                     "EV 1 simple": num(r.ev_1_simple, 3), "EV 2 simples": num(r.ev_2_simples, 3), "EV combiné": num(r.ev_1_combine, 3),
                     "EV simple+comb.": num(r.ev_simple_combine, 3),
                     "propositions": "<br>".join(f"{esc(x.label)} — {num(x.stake, 2)} € {'✔' if x.won else '✘'}" for x in b.itertuples()) or "—",
                     "bankroll après": num(r.bankroll_after)})
    return s + "<p class='muted'>15 dernières journées avec candidats (EV en € selon le modèle) :</p>" + table(pd.DataFrame(rows), "small")


# --------------------------------------------------------------------------- verdict
def verdict(val: dict | None, hold: dict | None) -> tuple[str, list[str]]:
    lines = []
    for res, lab in ((hold, "Holdout 2526 (résultat principal, lancé une fois)"), (val, "Validation 2223-2425 (optimiste : a servi aux choix)")):
        if res is None:
            lines.append(f"{lab} : non lancé.")
            continue
        m = res["variants"][PRINCIPAL]["metrics"]
        nsig = sum(1 for v in res["variants"].values() if v["metrics"]["p_holm"] < 0.05)
        if m["n"] == 0:
            lines.append(f"{lab} : la variante principale ne propose aucun pari.")
            continue
        lines.append(
            f"{lab} : {m['n']} propositions, ROI {pct(m['roi'])} (IC95 {pct(m['ci_lo'])} ; {pct(m['ci_hi'])}), "
            f"CLV moyenne {pct(m['clv_mean'], 2)}, bankroll 100 € → {num(m['final_bankroll'])} €. "
            f"Variantes significatives après Holm : {nsig}/{res['n_variants']}."
        )
    ref = hold if hold else val
    pv = ref["variants"][PRINCIPAL]["metrics"] if ref else None
    where = "le holdout 2526 (résultat principal)" if hold else "la validation (optimiste ; holdout pas encore lancé)"
    edge = bool(pv and pv["n"] and pv["ci_lo"] > 0 and pv["clv_mean"] > 0)
    if edge:
        head = f"Signal positif sur {where}, à confirmer EN DIRECT avant toute autre décision."
    else:
        head = f"Aucune preuve d'un avantage sur {where}."
        if pv and pv["n"]:
            if pv["roi"] < 0:
                head += " La variante principale perd de l'argent."
            if pv["clv_mean"] < 0:
                head += " Sa CLV moyenne est négative : les cotes prises sont moins bonnes que la clôture équitable."
    return head, lines


# --------------------------------------------------------------------------- page
CSS = """
:root{--bg:#ffffff;--fg:#1f2328;--muted:#59636e;--card:#f6f8fa;--line:#d0d7de;--accent:#0969da;--bad:#cf222e;--badbg:#ffebe9;--good:#1a7f37}
@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--card:#151b23;--line:#3d444d;--accent:#4493f8;--bad:#f85149;--badbg:#2d1214;--good:#3fb950}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.6rem;margin:.2em 0}h2{font-size:1.3rem;margin-top:2.2em;border-bottom:1px solid var(--line);padding-bottom:.3em}
h3{font-size:1.05rem;margin-top:1.6em}.muted{color:var(--muted)}a{color:var(--accent)}
.verdict{border:2px solid var(--bad);background:var(--badbg);border-radius:12px;padding:18px 20px;margin:18px 0}
.verdict .big{font-size:clamp(1.8rem,6vw,3rem);font-weight:800;color:var(--bad);letter-spacing:.02em;line-height:1.1}
.verdict .head{font-size:1.15rem;font-weight:600;margin:.5em 0}.verdict li{margin:.25em 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:12px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.tile .v{font-size:1.35rem;font-weight:700}.tile .k{font-size:.8rem;color:var(--muted)}
.tw{overflow-x:auto;margin:10px 0;border:1px solid var(--line);border-radius:8px}table{border-collapse:collapse;width:100%;font-size:.88rem}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:var(--card);font-weight:600;white-space:nowrap}
table.small{font-size:.8rem}tbody tr:last-child td{border-bottom:none}
figure{margin:14px 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px}figure img{width:100%;height:auto;display:block}
figcaption{font-size:.8rem;color:var(--muted);padding:4px 6px 0}code{background:var(--card);padding:1px 4px;border-radius:4px}
ul.lim li{margin:.35em 0}
"""


def tiles(m: dict) -> str:
    items = [("propositions", str(m["n"])), ("ROI", pct(m["roi"])), ("IC95 ROI", f"{pct(m['ci_lo'], 0)} ; {pct(m['ci_hi'], 0)}"),
             ("CLV moyenne", pct(m["clv_mean"], 2)), ("bankroll finale", num(m["final_bankroll"]) + " €"), ("drawdown max", num(m["dd_eur"]) + " €")]
    return '<div class="tiles">' + "".join(f'<div class="tile"><div class="v">{esc(v)}</div><div class="k">{esc(k)}</div></div>' for k, v in items) + "</div>"


def phase_section(res: dict, title: str, intro: str) -> str:
    p = res["variants"][PRINCIPAL]
    flat = res["variants"]["blend_|fr_sim|plat"]
    cov = res["coverage"]
    out = [f"<h2>{esc(title)}</h2><p>{intro}</p>",
           f"<p class='muted'>{res['n_matches']} matchs ; cotes Pinnacle ouverture 1X2 : {cov['pinnacle_open_1x2']}, clôture 1X2 : {cov['pinnacle_close_1x2']}, "
           f"Pinnacle O/U ouverture : {cov['pinnacle_open_ou']}, Bet365 1X2 : {cov['b365_1x2']}.</p>",
           "<h3>Qualité des probabilités (log loss, Brier ; plus bas = mieux)</h3>",
           "<p class='muted'>« commun » : mêmes matchs pour toutes les sources du marché (Pinnacle requis) ; « tous » : modèles seuls sur tous les matchs. Pas de cote BTTS : modèles seulement.</p>",
           prob_table_html(res), chart_calibration(res, f"Calibration par déciles — {title}"),
           "<h3>Variante principale : mélange + cotes FR simulées + règles complètes</h3>", tiles(p["metrics"]), detail_table(p["metrics"]),
           chart_bankroll(res, "regles", f"Bankroll 100 € — règles complètes — {title}"),
           chart_monthly(res, PRINCIPAL, f"Gain par mois — variante principale — {title}"),
           "<h3>Ventilation de la variante principale</h3>",
           breakdown_html(p["by_league"], "league", "championnat"), breakdown_html(p["by_market"], "market", "marché"), breakdown_html(p["by_kind"], "kind", "type"),
           "<h3>Journal des propositions (EV du combiné vs simples)</h3>", journal_html(res, PRINCIPAL),
           "<h3>Stratégie « à plat » (1 € sur chaque candidat edge &gt; 0 et cote ≥ 1,50, sans plafond)</h3>",
           "<p class='muted'>Plus de paris, donc test plus puissant ; pas de bankroll suivie ni de STOP.</p>",
           detail_table(flat["metrics"]), chart_bankroll(res, "plat", f"Stratégie à plat — {title}"),
           breakdown_html(flat["by_league"], "league", "championnat"), breakdown_html(flat["by_market"], "market", "marché"),
           f"<h3>Toutes les variantes ({res['n_variants']} pré-enregistrées, p-valeurs corrigées par Holm)</h3>", variants_table(res)]
    if res["phase"] == "holdout":
        fb = {k: v for k, v in res["variants"].items() if v["source"] == "fr_avg"}
        out.append("<h3>Variante holdout « repli moyenne » (pré-enregistrée, rapportée séparément)</h3><p>Pinnacle disparaît de football-data "
                   "mi-janvier 2026. Cette variante calcule la cote FR simulée à partir de la moyenne du marché (avg_*) sans marge, pour TOUS les matchs de 2526.</p>")
        out.append(table(pd.DataFrame([metrics_row(k, v) for k, v in fb.items()]), "small"))
        out.append(detail_table(res["variants"]["blend_|fr_avg|regles"]["metrics"]))
        out.append(periods_html(res))
    return "\n".join(out)


def periods_html(res: dict) -> str:
    """Holdout découpé : août-déc 2025 (Pinnacle présent) / janv-mai 2026 (Pinnacle absent)."""
    out = ["<h3>Holdout par période</h3><p class='muted'>Métriques recalculées sur les paris de chaque période "
           "(pour les règles complètes, la bankroll reste celle du chemin complet de la saison).</p>"]
    for lab, per in res.get("periods", {}).items():
        out.append(f"<h3>{esc(lab)} — {per['n_matches']} matchs, Pinnacle ouverture 1X2 : {per['pinnacle_open_1x2']}</h3>")
        pm = per.get("prob_metrics")
        if pm is not None and len(pm):
            out.append(prob_table_html({"prob_metrics": pm}))
        rows = []
        for k, m in per["variants"].items():
            rows.append({"variante": ("★ " if k == PRINCIPAL else "") + vlabel(k), "props": m["n"], "ROI": pct(m["roi"]),
                         "IC95 ROI": f"[{pct(m['ci_lo'])} ; {pct(m['ci_hi'])}]", "p (ROI>0)": num(m["p_value"], 3),
                         "réussite": pct(m["hit"], 1, False), "cote moy.": num(m["mean_odds"]), "CLV moy.": pct(m["clv_mean"], 2),
                         "CLV>0": pct(m["clv_pos"], 0, False), "CLV repli avgc": m["clv_fallback"]})
        out.append(table(pd.DataFrame(rows), "small"))
    return "\n".join(out)


LIMITS = """<ul class="lim">
<li><b>Pas de xG</b> (Understat hors service) : le modèle n'a ni xG ni features avancées ; il s'appuie surtout sur Dixon-Coles et les cotes Pinnacle d'ouverture.</li>
<li><b>Pas de blessures, suspensions ni compositions</b> ; pas de matchs de coupe (fatigue non observée).</li>
<li><b>Cotes FR simulées</b> : 1/(p Pinnacle sans marge × 1,065), marge supposée identique sur toutes les issues et tous les marchés. Les vrais bookmakers FR margent plus les outsiders et ont leurs propres erreurs de prix : le résultat réel peut être meilleur ou pire. Double chance : cotes dérivées, aucune cote réelle.</li>
<li><b>Structure du test</b> : le mélange utilise Pinnacle ouverture en entrée et la cote simulée est Pinnacle ouverture + 6,5 % : un edge exige que le modèle s'écarte de plus de 6,5 % de Pinnacle, ce qui arrive surtout sur des outsiders où il est le moins fiable.</li>
<li><b>Pinnacle manquant en 2526</b> : 898 matchs sur 1 752 ; la variante principale ne peut pas parier après mi-janvier 2026 ; la variante « repli moyenne » (avg_* sans marge sur toute la saison) et le découpage août-déc / janv-mai sont rapportés à part. La CLV se replie alors sur la clôture moyenne (avgc), moins bonne référence (signalé).</li>
<li><b>Combinés</b> : proba = produit des probas (indépendance supposée entre deux matchs différents) ; règle « simple + combiné » : seule la même sélection est interdite, une autre issue du même match reste possible (règle prise à la lettre).</li>
<li><b>Horaire des cotes</b> : les cotes « d'ouverture » de football-data sont relevées vendredi après-midi / mardi, à une heure approximative ; les vraies cotes disponibles à ce moment chez un bookmaker FR peuvent différer. Les modèles walk-forward utilisent les matchs de date strictement antérieure : pour un match du dimanche, le samedi est connu du modèle alors que la proposition serait faite le vendredi (léger optimisme).</li>
<li><b>Journée</b> = date calendaire : décisions et règlements par date (l'heure de coup d'envoi n'est jamais utilisée : forcée à 15:00 de 1516 à 1819) ; la bankroll d'un dimanche intègre les résultats du samedi.</li>
<li><b>Biais de sélection</b> : la validation 2223-2425 a servi à choisir la variante de modèle et l'ablation ; elle est donc optimiste. Le résultat principal est le holdout 2526.</li>
<li><b>Bootstrap</b> par journée (dates rééchantillonnées) : ignore la dépendance de chemin du Kelly (mises dépendant de la bankroll) ; p-valeur = part des tirages où ROI ≤ 0. Les variantes sont fortement corrélées entre elles ; Holm est conservateur.</li>
<li><b>Échantillon</b> : quelques centaines de propositions au mieux ; un ROI de ±10 % reste compatible avec le hasard. Un backtest, même positif, ne suffit jamais : seule une phase de suivi EN DIRECT (≥ 150 propositions, CLV moyenne &gt; +1 %, borne basse IC95 ROI &gt; 0) peut ouvrir la question de l'argent réel.</li>
</ul>"""


def build_report(out_dir: Path, report_path: Path, config: dict[str, Any]) -> Path:
    def load(phase: str) -> dict | None:
        p = Path(out_dir) / f"results_{phase}.pkl"
        if not p.exists():
            return None
        with open(p, "rb") as f:
            return pickle.load(f)

    val, hold = load("validation"), load("holdout")
    head, lines = verdict(val, hold)
    parts = [
        "<!doctype html><html lang='fr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<meta name='color-scheme' content='light dark'><title>Backtest foot-picks v1</title>", f"<style>{CSS}</style></head><body><main>",
        "<p class='muted'>foot-picks — outil d'aide à la décision ; il ne place jamais de pari. Rapport de backtest v1.</p>",
        "<h1>Backtest v1 : verdict</h1>",
        f"<div class='verdict'><div class='big'>ARGENT RÉEL : NON</div><div class='head'>{esc(head)}</div><ul>"
        + "".join(f"<li>{esc(x)}</li>" for x in lines)
        + "<li>Repère : un parieur aléatoire face à 6,5 % de marge perd ≈ −6 % en moyenne.</li>"
        + f"<li>Règle go/no-go : ≥ {config['go_no_go']['min_live_picks']} propositions suivies EN DIRECT avec CLV moyenne &gt; +{100*config['go_no_go']['min_mean_clv']:.0f} % ET borne basse IC95 du ROI &gt; 0. Le backtest seul ne suffit jamais.</li></ul></div>",
        "<h2>Méthode</h2><ul>"
        "<li>Proposition au moment des cotes d'ouverture football-data (vendredi/mardi). Probas walk-forward <code>predict_walk_forward</code> (paramètres figés <code>params.yaml</code>).</li>"
        "<li>Sélections : 1, N, 2, 1N, N2, 12, +2,5, −2,5. Edge = p_modèle × cote − 1 ; candidat si edge &gt; 0. Simple : cote ≥ 1,50, une sélection par match (meilleure EV). "
        "Combiné : 2 sélections de matchs différents, chacune d'edge &gt; 0, cote totale ≥ 1,50, proba = produit, mise ÷ 2.</li>"
        "<li>Mise : Kelly 1/4 × bankroll courante, plafond 2 € (2 % de 100 €) par proposition, 4 € par jour, arrondi 0,10 €. 0 à 2 propositions par jour, option d'espérance maximale "
        "parmi {aucune, 1 simple, 2 simples, 1 combiné, 1 simple + 1 combiné}. STOP définitif si bankroll ≤ 50 €.</li>"
        "<li>CLV = log(cote prise / cote équitable de clôture Pinnacle sans marge), repli clôture moyenne si absente.</li>"
        "<li>Variantes pré-enregistrées : modèle {mélange, Dixon-Coles, GBM} × cotes {FR simulée, Bet365 réelle} × mises {règles, à plat} = 12 (+ 6 « repli moyenne » en holdout). "
        "Variante principale pré-désignée : mélange + FR simulée + règles complètes ; résultat principal = holdout 2526.</li></ul>",
    ]
    if val:
    if hold:
        parts.append(phase_section(hold, "Holdout 2526 (résultat principal, lancé une seule fois)", "Saison gardée de côté, lancée une seule fois après écriture et test du code, paramètres figés ; voir <code>docs/rapports/holdout_run.log</code>."))
    else:
        parts.append("<h2>Holdout 2526 (résultat principal)</h2><p><b>Pas encore lancé</b> : en attente du feu vert du chef de projet (repli de l'entrée marché 1X2 du modèle à figer avant l'ouverture de 2526).</p>")
    if val:
        parts.append(phase_section(val, "Validation 2223-2425 — OPTIMISTE (données ayant servi aux choix)",
                                   "Ces saisons ont servi à choisir la variante de modèle et les groupes de features (ablation) : les résultats sont biaisés en faveur du modèle et ne permettent pas de conclure à un avantage. Aucun paramètre du backtest (seuils, marge, mises) n'a été réglé dessus."))
    parts.append("<h2>Limites</h2>" + LIMITS)
    parts.append(f"<p class='muted'>Généré le {esc(pd.Timestamp.now().strftime('%d/%m/%Y %H:%M'))} par <code>python -m footpicks.backtest.run</code>.</p></main></body></html>")
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(parts), encoding="utf-8")
    log.info("rapport écrit : %s (%.0f Ko)", report_path, report_path.stat().st_size / 1024)
    return report_path
