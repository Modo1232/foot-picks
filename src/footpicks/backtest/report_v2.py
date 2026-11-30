"""Rapport HTML autonome ``docs/backtest_v2.html`` (CSS inline, clair/sombre, responsive, SVG inline).

Lit le dictionnaire produit par ``footpicks.backtest.v2.run_all``. Aucun calcul de modèle ici."""
from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.report import CSS as CSS_V1
from footpicks.backtest.v2 import GRILLEE, MODEL_FR, SOURCE_FR, SOURCES, verdict, vname

log = logging.getLogger("footpicks.backtest.report_v2")

CSS = CSS_V1 + """
:root{--c1:#0969da;--c2:#cf222e;--c3:#1a7f37;--warnbg:#fff8c5;--warn:#9a6700}
@media (prefers-color-scheme: dark){:root{--c1:#4493f8;--c2:#f85149;--c3:#3fb950;--warnbg:#272115;--warn:#d29922}}
.burnt{border:2px dashed var(--warn);background:var(--warnbg);border-radius:10px;padding:10px 14px;margin:10px 0;font-weight:600;color:var(--warn)}
.focus{border:2px solid var(--accent);border-radius:12px;padding:6px 16px 12px;margin:18px 0}
td.n,th.n{text-align:right;white-space:nowrap}.neg{color:var(--bad)}.pos{color:var(--good)}
svg.eq{width:100%;height:auto;display:block}.legend span{display:inline-block;margin-right:14px;font-size:.85rem}
.legend i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:5px}
"""
SRC_LABEL = {"Pinnacle ouverture": "Pinnacle ouverture", "Pinnacle clôture": "Pinnacle clôture", "v1blend_": "Mélange v1", "v2blend_": "Mélange v2",
             "v2nomkt_": "Sans marché v2", "sansabs_": "Surcouche sans abs_", "avecabs_": "Surcouche avec abs_"}


def esc(x: Any) -> str:
    return html.escape(str(x))


def pct(x: Any, d: int = 1) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{100 * v:+.{d}f} %".replace(".", ",").replace("-", "−")


def num(x: Any, d: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def cls(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n"
    return "n" if not np.isfinite(v) or v == 0 else ("n pos" if v > 0 else "n neg")


def table(head: list[str], rows: list[list[tuple[str, str]]], small: bool = False) -> str:
    """rows : listes de (texte déjà échappé, classe css)."""
    th = "".join(f"<th class='{'n' if i else ''}'>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td class='{c}'>{t}</td>" for t, c in r) + "</tr>" for r in rows)
    return f"<div class='tw'><table class='{'small' if small else ''}'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


# --------------------------------------------------------------------------- blocs
def prob_table(pr: pd.DataFrame) -> str:
    if pr is None or pr.empty:
        return "<p class='muted'>Pas d'échantillon commun.</p>"
    rows = []
    for src in pr["source"].unique():
        r1 = pr[(pr["source"] == src) & (pr["market"] == "1x2")]
        ro = pr[(pr["source"] == src) & (pr["market"] == "ou25")]
        g = lambda d, c: num(d[c].iloc[0], 4) if len(d) else "—"
        rows.append([(esc(SRC_LABEL.get(src, src)), ""), (g(r1, "logloss"), "n"), (g(r1, "brier"), "n"), (g(ro, "logloss"), "n"), (g(ro, "brier"), "n")])
    n1 = int(pr[pr["market"] == "1x2"]["n"].iloc[0]) if (pr["market"] == "1x2").any() else 0
    no = int(pr[pr["market"] == "ou25"]["n"].iloc[0]) if (pr["market"] == "ou25").any() else 0
    return table(["Source", f"1X2 log loss (n={n1})", "1X2 Brier", f"O/U 2,5 log loss (n={no})", "O/U Brier"], rows)


def bet_row(label: str, m: dict[str, Any], holm: bool = True) -> list[tuple[str, str]]:
    n = m["n"]
    if n and "FR simulée" in label and float(m.get("mean_odds", 0)) > 6:  # objection 16
        label += " — ARTEFACT DE SIMULATION (cotes longues recopiées de Pinnacle)"
    ci = f"{pct(m['ci_lo'], 0)} ; {pct(m['ci_hi'], 0)}" if n else "—"
    p = f"{num(m['p_value'])} / {num(m.get('p_holm', np.nan))}" if (n and holm) else (num(m["p_value"]) if n else "—")
    return [(esc(label), ""), (str(n), "n"), (pct(m["roi"]) if n else "—", cls(m["roi"]) if n else "n"), (ci, "n"), (p, "n"),
            (f"{pct(m['clv_mean'], 2)} [{pct(m.get('clv_lo'), 1)} ; {pct(m.get('clv_hi'), 1)}]" if n else "—", cls(m["clv_mean"]) if n else "n"),
            (pct(m.get("clv_prop_mean"), 2) if n else "—", "n muted"),
            (f"{100 * m['clv_pos']:.0f} %" if n else "—", "n"), (num(m["mean_odds"], 1) if n else "—", "n"),
            (pct(m.get("implied_ev"), 1) if n else "—", cls(m.get("implied_ev")) if n else "n"), (num(m["final_bankroll"]) + " €", "n"),
            (f"{m['streak_n']} ({num(m['streak_n_eur'])} €)" if n else "—", "n"),
            (f"{100 * m['months_pos']:.0f} % de {m['n_months']}" if n else "—", "n"), (str(m.get("n_clv_rejected", "")), "n")]


BET_HEAD = ["Variante", "propositions", "ROI", "IC95 ROI (bootstrap par relevé)", "p brute / Holm", "CLV power [IC95]", "CLV prop. (sensibilité)", "CLV &gt; 0", "cote moy.", "espérance implicite",
            "bankroll 100 € →", "pire série", "mois rentables", "rejets filtre CLV"]


def period_bets(r: dict[str, Any], combos: bool = False) -> str:
    rows = []
    for source in SOURCES:
        for model in ("v1_blend", "v2_blend", "v2_nomkt"):
            v = r["variants"].get(vname(model, source, combos))
            if v is None:
                continue
            rows.append(bet_row(f"{MODEL_FR[model]} · {SOURCE_FR[source]}", v["metrics"], holm=r["tested"] and model != "v1_blend"))
    return table(BET_HEAD, rows, small=True)


def equity_svg(r: dict[str, Any], source: str = "b365") -> str:
    series = []
    for i, model in enumerate(("v1_blend", "v2_blend", "v2_nomkt")):
        eq = r["variants"][vname(model, source, False)]["equity"]
        y = [100.0] + (eq["bankroll"].astype(float).tolist() if len(eq) else [])
        series.append((model, y, f"var(--c{i + 1})"))
    n = max(len(s[1]) for s in series)
    if n < 2:
        return ""
    lo = min(min(s[1]) for s in series + [("", [95.0], "")])
    hi = max(max(s[1]) for s in series + [("", [105.0], "")])
    W, H, P = 800, 220, 30
    sx = lambda i: P + (W - 2 * P) * i / max(1, n - 1)
    sy = lambda v: H - P - (H - 2 * P) * (v - lo) / max(1e-9, hi - lo)
    out = [f"<figure><svg class='eq' viewBox='0 0 {W} {H}' role='img' aria-label='Bankroll suivie, cotes {esc(SOURCE_FR[source])}'>",
           f"<line x1='{P}' x2='{W - P}' y1='{sy(100):.1f}' y2='{sy(100):.1f}' style='stroke:var(--line)' stroke-dasharray='4 4'/>",
           f"<text x='2' y='{sy(100) - 3:.1f}' font-size='11' style='fill:var(--muted)'>100 €</text>",
           f"<text x='2' y='{sy(lo) - 3:.1f}' font-size='11' style='fill:var(--muted)'>{num(lo, 0)} €</text>",
           f"<text x='2' y='{sy(hi) + 12:.1f}' font-size='11' style='fill:var(--muted)'>{num(hi, 0)} €</text>"]
    for _, y, col in series:
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(y))
        out.append(f"<polyline fill='none' stroke-width='2' points='{pts}' style='stroke:{col}'/>")
    out.append("</svg><figcaption><span class='legend'>" + "".join(f"<span><i style='background:{c}'></i>{esc(MODEL_FR[m])}</span>" for m, _, c in series)
               + f"</span> — bankroll suivie relevé par relevé, cotes {esc(SOURCE_FR[source])}, simples (abscisse : relevés avec au moins un candidat).</figcaption></figure>")
    return "".join(out)


def breakdown_table(r: dict[str, Any], by: str, source: str = "b365") -> str:
    rows = []
    for model in ("v1_blend", "v2_blend", "v2_nomkt"):
        for combos in (False, True):
            v = r["variants"][vname(model, source, combos)]
            d = v[f"by_{by}"]
            for row in d.itertuples(index=False):
                key = getattr(row, by)
                rows.append([(esc(f"{MODEL_FR[model]}{' · combinés activés' if combos else ''}"), ""), (esc(key), ""), (str(int(row.n)), "n"),
                             (num(row.staked) + " €", "n"), (pct(row.roi), cls(row.roi)), (pct(row.clv_mean, 2), cls(row.clv_mean))])
    if not rows:
        return "<p class='muted'>Aucune proposition.</p>"
    return table(["Modèle", {"league": "Championnat", "market": "Marché", "kind": "Type"}[by], "n", "misé", "ROI", "CLV moy."], rows, small=True)


def filter_ref(r: dict[str, Any]) -> str:
    fo = r.get("filter_only")
    if not fo:
        return ""
    txt = (f"<p class='muted'>Référence <b>sans modèle</b> (Bet365, cote ≥ 1,50), mesure « power » : les {fo['n_filter']} sélections qui passent le filtre CLV seul "
           f"ont une CLV moyenne de {pct(fo['clv_filter'], 2)} ; toutes les {fo['n_all']} sélections Bet365 : {pct(fo['clv_all'], 2)} (≈ la marge).")
    if "clv_filter_prop" in fo:
        txt += (f" Avant l'audit (filtre et clôture proportionnels) : {fo['n_filter_prop']} sélections, CLV {pct(fo['clv_filter_prop'], 2)}, cote moyenne "
                f"{num(fo.get('mean_odds_filter_prop'), 1)} — <b>artefact de la méthode proportionnelle</b> : ces mêmes sélections mesurées en power donnent "
                f"{pct(fo.get('clv_filter_propfilter_power'), 2)}.")
    return txt + "</p>"


AUDIT_BOX = [
    ("15", "MAJEUR", "CLV du « filtre seul » et des variantes gonflée par la dévigoration proportionnelle sur cotes longues",
     "<b>Corrigée.</b> Mesure « power » par défaut (<code>metrics.devig_method: power</code>) pour la CLV, la proba équitable de clôture, la référence du filtre CLV "
     "(moyenne <code>avg_*</code> en backtest, <code>consensus_fair_probs</code> en direct) et la CLV du go/no-go (fonctions <code>metrics.clv_from_close</code> / "
     "<code>metrics.fair_probs</code>, à brancher dans <code>picks/settle</code> par l'agent PROPOSITIONS). Correction de MESURE, pas un réglage ; proportionnelle affichée "
     "en sensibilité ; résultats v2 recalculés (aucun autre paramètre ni règle modifié) ; consignée dans <code>docs/essais/configurations.jsonl</code> (<code>correction_mesure</code>)."),
    ("16", "MAJEUR", "« Sans marché · FR simulée » : CLV +9,6 % avec 0 pari gagné sur 18 (cote 15)",
     "<b>Corrigée / documentée.</b> Artefact : la cote FR simulée recopie Pinnacle ouverture ; le filtre gardait les lignes aberrantes (Pinnacle ≫ moyenne) et la "
     "clôture proportionnelle faisait le reste (power : ≈ 0 %). Avec la mesure power, la variante n'a plus aucune proposition en validation ; toute ligne FR simulée à cote "
     "moyenne &gt; 6 est marquée « artefact de simulation »."),
    ("17", "MAJEUR", "Le direct n'applique pas la cadence du backtest (par jour au lieu de par relevé)", "Traitée par l'agent PROPOSITIONS (<code>picks/</code>)."),
    ("18", "MAJEUR", "Appariement des noms (PSG → Paris FC)", "Traitée par l'agent PROPOSITIONS ; le test d'audit passe, xfail retiré."),
    ("19", "MINEUR", "<code>joint_ratio = 0,775</code> estimé sur DC et GBM v1, pas sur le modèle utilisé",
     "<b>Corrigée.</b> Documenté (0,775 = DC et GBM v1, paires « même date ») ; ré-estimé sur le mélange v2, validation 2223 + pseudo-test, paires du même relevé : "
     "<b>0,996 [0,881 ; 1,118]</b>, produit non rejeté ; config mise à jour ; combinés toujours désactivés par défaut. Avec 0,996 comme avec 0,775 : 0 combiné proposé."),
    ("20", "MINEUR", "Clé The Odds API en clair dans un journal DEBUG", "Traitée par l'agent PROPOSITIONS ; le test d'audit passe, xfail retiré."),
    ("21", "MINEUR", "Quotas : deux compteurs", "Traitée par l'agent PROPOSITIONS (<code>data/</code>)."),
    ("22", "MINEUR", "Dixon-Coles dépend des lignes futures chargées (tri non stable)",
     "<b>Corrigée.</b> Tri stable (date, match_id) ; tests : saison identique bit à bit avec ou sans saisons futures (synthétique et base réelle), xfail retiré. "
     "Les probas en cache (calculées avant) n'ont pas été recalculées : écart ≤ 1,5·10⁻⁴ (mélange), sans effet attendu sur les décisions."),
    ("23", "MINEUR", "Absences : décision prise sur le pseudo-test", "<b>Documentée</b> (ici, <code>modele.md</code>, <code>backtest.md</code>) : la décision « abs_ rejeté » a regardé 2324-2425."),
    ("24", "MINEUR", "Holm sur 42 compte des doublons", "<b>Corrigée.</b> Doublons (même suite de paris dans la même période) retirés avant Holm ; nombre de variantes distinctes rapporté."),
    ("25", "MINEUR", "Garde-fous (check_secrets, workflow, quota de settle)", "Traitée par l'agent PROPOSITIONS (<code>scripts/</code>)."),
]


def audit_box(res: dict[str, Any]) -> str:
    rows = "".join(f"<tr><td class='n'>{k}</td><td>{g}</td><td>{t}</td><td>{d}</td></tr>" for k, g, t, d in AUDIT_BOX)
    return ("<div class='focus'><h2>Corrections après audit (objections 15–25)</h2>"
            "<p>L'audit de la phase 3 (<code>docs/rapports/auditeur.md</code>) a montré que les CLV positives du rapport v2 précédent venaient de la "
            "<b>méthode de dévigoration proportionnelle</b> appliquée à la clôture, qui surestime les outsiders. Tous les chiffres ci-dessous sont recalculés "
            f"avec la méthode « power » ({res.get('n_holm', '?')} variantes v2 distinctes pour Holm, {res.get('n_holm_raw', '?')} avant dédoublonnage). "
            "Le verdict ne change pas : <b>ARGENT RÉEL : NON</b>.</p>"
            "<div class='tw'><table class='small'><thead><tr><th class='n'>n°</th><th>gravité</th><th>objection</th><th>traitement</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></div>")


def before_after(res: dict[str, Any]) -> str:
    aa = res.get("avant_audit") or {}
    if not aa:
        return ""
    rows = []
    for pk in ("validation", "pseudo", "2526"):
        r = res["periods"][pk]
        for source in ("b365", "fr_sim"):
            for model in ("v1_blend", "v2_blend", "v2_nomkt"):
                o = aa.get(f"{pk}::{vname(model, source, False)}")
                nv = r["variants"][vname(model, source, False)]["metrics"]
                if o is None or (o["n"] == 0 and nv["n"] == 0):
                    continue
                lab = f"{r['label'].split(' ')[0]} · {MODEL_FR[model]} · {SOURCE_FR[source]}"
                rows.append([(esc(lab), ""), (str(o["n"]), "n"), (f"{o['won']} / {num(o['mean_odds'], 1)}" if o["n"] else "—", "n"),
                             (pct(o["clv_prop"], 2) if o["n"] else "—", cls(o["clv_prop"])), (pct(o["clv_power"], 2) if o["n"] else "—", cls(o["clv_power"])),
                             (str(nv["n"]), "n"), (pct(nv["clv_mean"], 2) if nv["n"] else "—", cls(nv["clv_mean"]) if nv["n"] else "n"),
                             (pct(nv.get("clv_prop_mean"), 2) if nv["n"] else "—", "n")])
    fr = aa.get("validation::v2_nomkt|fr_sim|simples", {})
    expl = ""
    if fr.get("n"):
        expl = (f"<p><b>« Sans marché v2 · FR simulée » (validation) : CLV {pct(fr['clv_prop'], 1)} avant l'audit est un artefact.</b> "
                f"{fr['won']} pari gagné sur {fr['n']}, cote moyenne {num(fr['mean_odds'], 1)} : la cote FR simulée recopie la cote Pinnacle d'ouverture, le filtre "
                "ne gardait que des lignes où Pinnacle ouverture était bien plus longue que la moyenne (lignes aberrantes), et la clôture proportionnelle sous-estimait "
                f"la cote équitable de ces outsiders. Remesurée en power : {pct(fr['clv_power'], 2)}. Aucun bookmaker français n'offrirait ces cotes.</p>")
    return ("<h2>Avant / après la correction de mesure</h2>"
            "<p>Gauche : paris du rapport précédent (filtre et clôture proportionnels), remesurés en power sans refaire la simulation (chiffres de l'objection 15). "
            "Droite : nouvelle simulation, filtre et clôture power (règles et paramètres inchangés). Le filtre power est bien plus sévère sur les cotes longues : "
            "il reste quelques propositions par période, à cote moyenne ≈ 5.</p>"
            + table(["Période · modèle · cotes", "avant : n", "gagnés / cote moy.", "CLV prop. (publiée)", "mêmes paris, CLV power", "après : n", "CLV power",
                     "CLV prop. (sensibilité)"], rows, small=True) + expl)


def burnt(r: dict[str, Any]) -> str:
    return f"<div class='burnt'>{esc(GRILLEE)}</div>" if "GRILL" in r["tag"] else f"<p class='muted'>{esc(r['tag'])}</p>"


def abs_section(a: dict[str, Any]) -> str:
    cov = ", ".join(f"{s} : {100 * c:.0f} %" for s, c in a["coverage"].items())
    nb = sum(v["metrics"]["n"] for v in a["variants"].values())
    return ("<div class='focus'><h2>Diagnostic absences (<code>abs_</code>) — matchs couverts de 2425, relevé tardif</h2>"
            f"<p><b>Le modèle v2 ne garde pas <code>abs_</code></b> (ablation négative). Comparaison diagnostique sur les <b>mêmes {a['n_matches']} matchs</b> couverts de 2425 "
            f"(couverture : {esc(cov)}) : surcouche logistique sur les logits 1X2 du mélange v2, ajustée sur les matchs couverts de 2324, avec ou sans les 6 colonnes <code>abs_</code>. "
            "Les absences n'étant connues qu'<b>au jour du match</b>, les paris sont simulés au relevé tardif avec les <b>cotes de clôture</b> (une décision par jour), "
            "donc la CLV hors marge est nulle par construction.</p>"
            f"<p><b>Petit échantillon</b> : une seule saison de test, {nb} propositions au total sur les 6 variantes ; aucune conclusion de rentabilité n'est possible. "
            "Le seul chiffre lisible est la log loss, et il est défavorable à <code>abs_</code>.</p>"
            "<h3>Probabilités (Pinnacle ouverture et clôture réelles)</h3>" + prob_table(a["prob"]) +
            "<h3>Paris au relevé tardif</h3>" + table(BET_HEAD, [bet_row(f"{MODEL_FR[v['model']]} · {SOURCE_FR[v['source']]} (clôture)", v["metrics"])
                                                                for v in a["variants"].values()], small=True) + "</div>")


LIMITS = """<ul class='lim'>
<li><b>Pas de xG</b> : Understat en maintenance, colonnes xG vides ; le groupe <code>xg_</code> n'a jamais été testé.</li>
<li><b>Pas de compositions</b> : aucune compo historique ; le groupe <code>lineup_</code> est neutre (0 partout), non testable.</li>
<li><b>Absences sans date de publication</b> : listes API-Football finales téléchargées en 2026 ; traitées comme connues le jour du match seulement
(relevé tardif, cotes de clôture) ; 0 % de couverture en 2223, donc aucune sélection possible, et l'ablation est négative.</li>
<li><b>2526 GRILLÉE</b> : déjà ouverte en v1, ce n'est plus un test indépendant. Pinnacle disparaît de football-data mi-janvier 2026 (FR simulée quasi impossible en janv-mai).</li>
<li><b>Cotes FR simulées</b> : 1 / (p Pinnacle × 1,065), marge uniforme. Avec le filtre CLV v2 (cote &gt; marché + 2 %), elles ne passent presque jamais ;
le repli moyenne (construit sur la même moyenne que la référence du filtre) ne peut <i>jamais</i> passer. Seule Bet365 réelle produit des propositions, et Bet365 fait
elle-même partie de la moyenne de référence (non retirable dans football-data).</li>
<li><b>API-Football suspendu</b> : aucun appel d'API ; aucune donnée en direct ; aucune proposition suivie en direct, donc la règle go/no-go ne peut pas être remplie.</li>
<li><b>Absences : la décision a regardé le pseudo-test</b> (objection 23) : 2223 n'ayant aucune couverture, <code>abs_</code> a été jugé sur 2324 → 2425 ; décision prudente (rejet), mais ces saisons ne sont plus vierges pour <code>abs_</code>.</li>
<li>Probas en cache calculées avant le tri stable de Dixon-Coles (objection 22) : écart ≤ 1,5·10⁻⁴ sur le mélange, non recalculées.</li>
<li>Heure de relevé des cotes d'ouverture approximative (ven./mar. 12:00) ; pas de matchs de coupe ; indépendance des combinés non démontrée (produit des probas du modèle rejeté).</li>
</ul>"""


def build_report(res: dict[str, Any], report_path: str | Path, config: dict[str, Any]) -> Path:
    P = res["periods"]
    pseudo = P["pseudo"]
    main_v = pseudo["variants"][vname("v2_blend", "b365", False)]["metrics"]
    gng = config["go_no_go"]
    parts = [
        "<!doctype html><html lang='fr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<meta name='color-scheme' content='light dark'><title>Backtest foot-picks v2</title>", f"<style>{CSS}</style></head><body><main>",
        "<p class='muted'>foot-picks — outil d'aide à la décision ; il ne place jamais de pari. Backtest v2 : v1 contre v2 sur les mêmes matchs, mêmes règles.</p>",
        "<h1>Backtest v2 : verdict</h1>",
        audit_box(res),
        (f"<div class='verdict'><div class='big'>ARGENT RÉEL : NON</div><div class='head'>{esc(verdict(res))}</div><ul>"
        f"<li>Règle go/no-go (en direct) : ≥ {gng['min_live_picks']} propositions suivies EN DIRECT, CLV moyenne &gt; +{100 * gng['min_mean_clv']:.0f} % et borne basse IC95 du ROI &gt; 0. "
        "Propositions en direct à ce jour : 0 (API-Football suspendu). Elle ne peut pas être remplie par un backtest.</li>"
        f"<li>Tests multiples : {res['n_holm']} variantes v2 distinctes corrigées par Holm ({res.get('n_holm_raw', res['n_holm'])} avant retrait des doublons), {res['n_significant']} significative(s) ; "
        f"{res['n_trials']} essais journalisés au total dans <code>docs/essais/configurations.jsonl</code> (dont {res['n_trials_selection']} de sélection de modèle).</li>"
        "<li>Estimateur principal : CLV « power » et espérance implicite (cote prise contre la clôture équitable). Le ROI, sur quelques mises de 2 €, est du bruit.</li></ul></div>"),
        "<div class='tiles'>" + "".join(
            f"<div class='tile'><div class='v'>{esc(v)}</div><div class='k'>{esc(k)}</div></div>"
            for k, v in [("propositions · mélange v2 · Bet365 · pseudo-test", str(main_v["n"])), ("ROI", pct(main_v["roi"])),
                         ("IC95 ROI", f"{pct(main_v['ci_lo'], 0)} ; {pct(main_v['ci_hi'], 0)}"), ("CLV moyenne (power)", pct(main_v["clv_mean"], 2)), ("CLV (proportionnelle)", pct(main_v.get("clv_prop_mean"), 2)),
                         ("espérance implicite", pct(main_v["implied_ev"])), ("bankroll 100 € →", num(main_v["final_bankroll"]) + " €")]) + "</div>",
        ("<h2>Méthode</h2><ul>"
        "<li>Probas walk-forward <code>predict_walk_forward(version=\"v1\")</code> (mélange v1.1) et <code>version=\"v2\"</code> (mélange v2 <code>blend_</code> et modèle sans marché <code>nomkt_</code>), "
        "paramètres figés <code>params.yaml</code>. Les trois modèles sont évalués sur <b>exactement les mêmes match_id</b> (contrôlé dans les tests).</li>"
        "<li>Règles v2 de <code>config.yaml</code>, identiques pour tous, rien n'est réglé : combinés désactivés ; filtre CLV (cote &gt; 1 / p_marché × 1,02 et edge modèle &gt; 0) ; "
        "une décision par relevé (<code>info_cutoff</code>, ven./mar. 12:00), bankroll = paris réglés avant le relevé ; cote ≥ 1,50 ; 0 à 2 propositions par relevé ; Kelly 1/4 ; 2 € par proposition, 4 € par relevé ; STOP à 50 €.</li>"
        "<li>Cotes : FR simulée (Pinnacle ouverture sans marge + 6,5 %), Bet365 réelle (ouverture), repli moyenne (moyenne du marché sans marge + 6,5 %). "
        "CLV = log(cote prise / cote équitable de clôture Pinnacle, repli moyenne de clôture), clôture dévigorée par la méthode <b>« power »</b> "
        "(p<sub>i</sub> = (1/cote<sub>i</sub>)<sup>c</sup>, somme = 1), qui retire plus de marge sur les outsiders ; la référence du filtre CLV (moyenne du marché) aussi. "
        "La méthode proportionnelle est donnée en sensibilité. La cote FR simulée (règle de simulation) reste construite en proportionnelle. "
        "Espérance implicite = Σ mise × (e<sup>CLV</sup> − 1) / Σ mise.</li>"
        "<li>p-valeur : bootstrap des relevés, avec un plancher 0,5<sup>D</sup> (test du signe, D = nombre de relevés) : un seul relevé gagnant ne peut pas être significatif.</li>"
        "<li>Chaque période part de 100 €. IC95 et p-valeur unilatérale (part des ROI bootstrap ≤ 0) par bootstrap des relevés (10 000 tirages).</li></ul>"),
        "<h2>Qualité des probabilités (échantillon commun avec Pinnacle ouverture et clôture)</h2>",
    ]
    for key in ("validation", "pseudo", "2526", "2526_ad", "2526_jm"):
        r = P[key]
        parts.append(f"<h3>{esc(r['label'])} — {r['n_matches']} matchs</h3>{burnt(r)}{prob_table(r['prob'])}")
    parts.append("<p>Lecture : le modèle sans marché est nettement moins bon que Pinnacle (ouverture et clôture) sur chaque période, d'environ 20·10⁻³ de log loss 1X2. "
                 "Les mélanges v1 et v2 sont quasi identiques et collent à Pinnacle ouverture parce qu'ils l'utilisent en entrée (moins bons en 2223, un peu meilleurs en 2324-2425) ; "
                 "ils restent derrière la clôture, sauf en 2526 où la clôture est anormalement faible (bruit selon l'audit, objection 9).</p>")
    parts.append("<p><b>Profil des propositions</b> : avec le filtre CLV mesuré en power, il ne passe plus que quelques cotes Bet365 par période (1 à 6 propositions, cote moyenne ≈ 4 à 5). "
                 "Avec si peu de paris, le ROI et même la CLV moyenne sont du bruit : les IC95 le montrent. "
                 "La FR simulée ne passait que sur des anomalies où Pinnacle ouverture est bien plus longue que la moyenne (artefact, objection 16) ; le repli moyenne ne peut jamais passer (0 proposition, attendu).</p>")
    parts.append(before_after(res))
    parts.append("<h2>Paris : v1 contre v2, simples (règles par défaut)</h2>")
    for key in ("validation", "pseudo", "2526", "2526_ad", "2526_jm"):
        r = P[key]
        parts.append(f"<h3>{esc(r['label'])}</h3>{burnt(r)}{period_bets(r)}{filter_ref(r)}")
        if key in ("pseudo", "2526"):
            parts.append(equity_svg(r))
    parts.append("<p class='muted'>Holm : seulement pour les variantes v2 des périodes testées (validation, pseudo-test, 2526 complète, diagnostic absences). "
                 "Les sous-périodes de 2526 sont descriptives. « Rejets filtre CLV » = candidats d'edge modèle positif écartés par le filtre.</p>")
    nc = sum(v["metrics"]["n_combine"] for r in P.values() for v in r["variants"].values() if v["combos"])
    parts.append("<h2>Variante pré-enregistrée « combinés activés + correction joint_ratio »</h2>"
                 f"<p><b>{nc} combiné proposé au total</b> : avec le filtre CLV, presque aucune paire de jambes n'est éligible dans un même relevé ; "
                 "la variante donne donc exactement les mêmes propositions que les simples (doublons retirés du Holm). La comparaison simples / combinés n'a pas d'objet en v2 "
                 "(v1 holdout : 6 combinés, −71 %, du bruit selon le test d'indépendance).</p>"
                 f"<p>Combinés activés, proba = produit × {num(res['config_picks']['combos']['independence']['joint_ratio'], 3)} (valeur du test d'indépendance au moment du calcul, non réglée), "
                 "jamais un simple et un combiné sur le même match. Rapportée à part, désactivée par défaut. "
                 f"<b>Objection 19</b> : 0,775 avait été estimé sur DC et GBM v1 ; ré-estimé sur le mélange v2 (2223-2425, paires du même relevé) : "
                 f"{num(config['picks']['combos']['independence']['joint_ratio'], 3)} [0,881 ; 1,118], produit non rejeté (valeur désormais dans config.yaml). "
                 "Contrôle sans journalisation : avec ce ratio aussi, 0 combiné proposé.</p>")
    for key in ("validation", "pseudo", "2526"):
        r = P[key]
        parts.append(f"<h3>{esc(r['label'])}</h3>{burnt(r)}{period_bets(r, combos=True)}")
    parts.append("<h2>Ventilation (cotes Bet365 réelles, seule source qui produit des propositions)</h2>")
    for key in ("pseudo", "2526"):
        r = P[key]
        parts.append(f"<h3>{esc(r['label'])} : par championnat</h3>{burnt(r)}{breakdown_table(r, 'league')}")
        parts.append(f"<h3>{esc(r['label'])} : par marché (1X2, DC = double chance, OU25) et type</h3>{breakdown_table(r, 'market')}")
    a = P.get("abs_2425")
    if a is not None:
        parts.append(abs_section(a))
    parts.append("<h2>Tests multiples</h2>"
                 f"<p><code>count_trials()</code> = {res['n_trials']} essais journalisés (toutes étapes, v1 reconstituée comprise) ; sélection de modèle "
                 f"(<code>dc_grille</code>, <code>variante</code>, <code>ablation</code>, <code>ablation_couverte</code>) : {res['n_trials_selection']}. "
                 f"Correction de Holm sur les {res['n_holm']} variantes v2 <b>distinctes</b> du backtest (objection 24 : {res.get('n_holm_raw', res['n_holm'])} variantes, "
                 "dont les doublons — même suite de paris dans la même période, p. ex. « combinés activés » sans combiné ou deux variantes sans pari — retirés avant correction) : "
                 f"{res['n_significant']} significative(s) à 5 %.</p>")
    parts.append("<h2>Limites</h2>" + LIMITS)
    parts.append(f"<p class='muted'>Généré le {esc(pd.Timestamp.now().strftime('%d/%m/%Y %H:%M'))} par <code>python -m footpicks.backtest.v2 run</code>.</p></main></body></html>")
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(parts), encoding="utf-8")
    log.info("rapport écrit : %s (%.0f Ko)", report_path, report_path.stat().st_size / 1024)
    return report_path
