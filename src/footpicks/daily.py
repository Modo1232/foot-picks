"""Daily automatic analysis: probabilities for EVERY match and EVERY market, one proposal per
match, value tickets (with stakes) and an always-present "most likely combo" (information only).

Rule kept from the start: a stake in EUR is suggested ONLY when the model sees positive expected
value within the risk limits. Everything else is shown with "mise : 0 EUR (info)". Showing a
proposal is not the same as recommending to bet it.

User-facing texts (report, Telegram) are in French, the code and the README in English.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import DISCLAIMER
from .markets import label
from .pipeline import walk_forward
from .risk import RiskManager
from .tickets import build_combos, evaluate_selections, pick_singles, risk_level

DISPLAY = [("1X2", "H"), ("1X2", "D"), ("1X2", "A"), ("DC", "1X"), ("DC", "X2"), ("OU1.5", "O"),
           ("OU2.5", "O"), ("OU3.5", "O"), ("BTTS", "Y")]
SHORT = {("1X2", "H"): "1", ("1X2", "D"): "N", ("1X2", "A"): "2", ("DC", "1X"): "1N",
         ("DC", "X2"): "N2", ("OU1.5", "O"): "+1.5", ("OU2.5", "O"): "+2.5", ("OU3.5", "O"): "+3.5",
         ("BTTS", "Y"): "BTTS"}


def analyse(history: pd.DataFrame, fixtures: pd.DataFrame, odds: pd.DataFrame, cfg: dict,
            risk: RiskManager, today: pd.Timestamp) -> dict:
    """Run the walk-forward model up to the upcoming fixtures and build the day's output."""
    a = cfg["auto"]
    allm = pd.concat([history, fixtures[history.columns]]).drop_duplicates("match_id", keep="first")
    allm = allm.sort_values(["date", "match_id"]).reset_index(drop=True)
    start = today - pd.Timedelta(days=a["replay_days"])
    preds, wide, feats = walk_forward(allm, cfg, start_date=start)
    ids = set(fixtures["match_id"])
    wide = wide[wide["match_id"].isin(ids)].copy()
    preds = preds[preds["match_id"].isin(ids)]
    out = {"n_fixtures": len(fixtures), "n_predicted": len(wide), "matches": [], "tickets": [],
           "info_combo": None, "blocked": risk.blocked(),
           "model": wide["final_source"].iloc[0] if len(wide) else "n/a"}
    if wide.empty:
        return out
    info = wide.set_index("match_id")[["date", "home", "away", "elo_diff"]].join(
        feats[["gf5_h", "gf5_a", "n_hist_home", "n_hist_away"]])
    sel = evaluate_selections(preds, odds[odds["match_id"].isin(ids)], info,
                              cfg["value"]["devig_method"], bool(wide["calibrated"].any()))
    v = cfg["value"]
    for r in wide.sort_values(["date", "league", "home"]).itertuples():
        p = preds[preds["match_id"] == r.match_id].set_index(["market", "selection"])["p"]
        ms = sel[sel["match_id"] == r.match_id] if len(sel) else sel
        out["matches"].append({"match_id": r.match_id, "date": r.date, "league": r.league,
                               "home": r.home, "away": r.away, "probs": p.to_dict(),
                               "priced": ms, "pick": _pick(p, ms, r.home, r.away, v, a)})
    # Value tickets: the only ones with a stake.
    out["tickets"] = pick_singles(sel, risk, v) + build_combos(sel, risk, v, cfg["combos"])
    out["info_combo"] = _info_combo(sel, a["info_combo_legs"], a["min_odds_info"], v)
    out["selections"] = sel
    return out


def _pick(p: pd.Series, ms: pd.DataFrame, home: str, away: str, v: dict, a: dict) -> dict:
    """One proposal per match.

    With odds: the selection with the best EV among sensible prices (and a non-suspicious edge).
    Status 'VALUE' if EV passes the single threshold, else 'INFO' (no stake).
    Without odds: the most likely outcome whose fair odds are >= min_odds_info (no EV possible).
    """
    if len(ms):
        c = ms[(ms["odds"] >= a["min_odds_info"]) & (ms["odds"] <= v["max_odds_leg"]) & (ms["edge"] <= v["max_edge"])]
        if len(c):
            b = c.sort_values("ev", ascending=False).iloc[0]
            return {"label": b["label"], "p": b["p"], "odds": b["odds"], "ev": b["ev"], "edge": b["edge"],
                    "status": "VALUE" if b["ev"] > v["min_ev_single"] else "INFO", "reason": b["reason"]}
    cand = p[(p <= 1 / a["min_odds_info"]) & p.index.get_level_values(0).isin(["1X2", "DC", "OU1.5", "OU2.5", "OU3.5", "BTTS"])]
    if not len(cand):
        return {"label": "-", "p": np.nan, "odds": np.nan, "ev": np.nan, "edge": np.nan, "status": "INFO", "reason": ""}
    (mk, s), pv = cand.idxmax(), cand.max()
    return {"label": label(mk, s, home, away), "p": pv, "odds": np.nan, "ev": np.nan, "edge": np.nan,
            "status": "NO ODDS", "reason": f"issue la plus probable selon le modèle (cote juste {1 / pv:.2f})"}


def _info_combo(sel: pd.DataFrame, n_legs: int, min_odds: float, v: dict) -> dict | None:
    """The most likely n-leg combo (one leg per match, priced, odds >= min_odds). INFORMATION ONLY:
    it is shown every day, with its EV, which is usually negative."""
    if sel is None or not len(sel):
        return None
    c = sel[(sel["odds"] >= min_odds) & (sel["edge"] <= v["max_edge"])]
    c = c.sort_values("p", ascending=False).drop_duplicates("match_id").head(n_legs)
    if len(c) < 2:
        return None
    pw, o = float(c["p"].prod()), float(c["odds"].prod())
    return {"kind": "info_combo", "legs": c.to_dict("records"), "p_win": pw, "p_loss": 1 - pw,
            "odds": o, "ev": pw * o - 1, "stake": 0.0, "risk": risk_level(1 - pw)}


# ---------------------------------------------------------------------------------------------
# Rendering (French)
# ---------------------------------------------------------------------------------------------

def _f(x: float) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def render_markdown(out: dict, today: pd.Timestamp, risk: RiskManager, paper: str = "") -> str:
    L = [f"# Analyse foot-picks du {today:%d/%m/%Y}", "",
         f"Bankroll (suivi papier) : **{risk.bankroll:.2f} EUR**. Modèle 1X2 utilisé : {out['model']}. "
         f"{out['n_predicted']}/{out['n_fixtures']} matchs analysés.", ""]
    if out["blocked"]:
        L += [f"**{out['blocked']}**", ""]
    L += ["## Probabilités par match (modèle)", "",
          "| Date | Ligue | Match | " + " | ".join(SHORT[k] for k in DISPLAY) + " | Proposition | Cote | EV | Statut |",
          "|" + "---|" * (len(DISPLAY) + 7)]
    for m in out["matches"]:
        pk = m["pick"]
        odds = f"{pk['odds']:.2f}" if pd.notna(pk["odds"]) else "-"
        ev = f"{pk['ev']:+.0%}" if pd.notna(pk["ev"]) else "-"
        L.append(f"| {m['date']:%d/%m} | {m['league']} | {m['home']} - {m['away']} | "
                 + " | ".join(_f(m["probs"].get(k, np.nan)) for k in DISPLAY)
                 + f" | {pk['label']} ({_f(pk['p'])}) | {odds} | {ev} | {pk['status']} |")
    L += ["", "Statut **VALUE** : EV au-dessus du seuil. **INFO** : proposition sans valeur, ne pas miser. "
          "**NO ODDS** : pas de cote disponible, seule la probabilité est donnée.", ""]
    L += ["## Tickets avec mise (valeur positive selon le modèle)", ""]
    if not out["tickets"]:
        L += ["**Aucun ticket avec mise aujourd'hui.** Rien ne passe les seuils : mieux vaut ne pas miser.", ""]
    for i, t in enumerate(out["tickets"], 1):
        L += _ticket_md(t, i)
    if out["info_combo"]:
        c = out["info_combo"]
        L += ["## Combiné le plus probable du jour (INFO, mise 0 EUR)", ""]
        L += [f"- {l['home']} - {l['away']} : {l['label']} @ {l['odds']:.2f} (modèle {_f(l['p'])})" for l in c["legs"]]
        L += [f"- Cote totale **{c['odds']:.2f}**, probabilité de gagner **{_f(c['p_win'])}**, "
              f"de PERDRE **{_f(c['p_loss'])}**, EV **{c['ev']:+.1%}** ({c['risk']}).",
              "- " + ("EV positive mais hors règles de mise : voir les tickets ci-dessus." if c["ev"] > 0
                      else "EV négative : en moyenne ce ticket fait perdre de l'argent. Ne pas miser."), ""]
    if paper:
        L += ["## Suivi papier (ce que l'outil a proposé, résultats réels)", "", paper, ""]
    L += [f"> {DISCLAIMER}", ""]
    return "\n".join(L)


def _ticket_md(t: dict, i: int) -> list[str]:
    kind = "SIMPLE" if t["kind"] == "single" else f"COMBINÉ {len(t['legs'])} sélections"
    L = [f"### Ticket {i} : {kind}"]
    for l in t["legs"]:
        L.append(f"- {l['home']} - {l['away']} : **{l['label']}** @ {l['odds']:.2f} "
                 f"(modèle {_f(l['p'])}, edge {l['edge']:+.1%}, EV {l['ev']:+.1%}). Pourquoi : {l['reason']}")
    L += [f"- Cote **{t['odds']:.2f}** | gagner **{_f(t['p_win'])}** | PERDRE **{_f(t['p_loss'])}** | "
          f"EV {t['ev']:+.1%} | risque {t['risk']}",
          f"- Mise conseillée : **{t['stake']:.2f} EUR** (gain possible {t['potential_return']:.2f} EUR)", ""]
    return L


def render_telegram(out: dict, today: pd.Timestamp, risk: RiskManager) -> str:
    """Short plain-text version for a phone."""
    L = [f"⚽ foot-picks {today:%d/%m} | bankroll papier {risk.bankroll:.2f} EUR"]
    if out["blocked"]:
        L.append(f"⛔ {out['blocked']}")
    for m in out["matches"]:
        p, pk = m["probs"], m["pick"]
        L.append(f"\n{m['date']:%d/%m} {m['league']} {m['home']} - {m['away']}\n"
                 f"1 {_f(p.get(('1X2', 'H')))} · N {_f(p.get(('1X2', 'D')))} · 2 {_f(p.get(('1X2', 'A')))} | "
                 f"+2.5 {_f(p.get(('OU2.5', 'O')))} | BTTS {_f(p.get(('BTTS', 'Y')))}")
        odds = f" @{pk['odds']:.2f}" if pd.notna(pk["odds"]) else ""
        ev = f", EV {pk['ev']:+.0%}" if pd.notna(pk["ev"]) else ""
        icon = {"VALUE": "✅", "INFO": "ℹ️", "NO ODDS": "ℹ️"}[pk["status"]]
        L.append(f"{icon} {pk['label']}{odds} ({_f(pk['p'])}{ev}) {pk['status']}")
    L.append("\n💶 TICKETS AVEC MISE")
    if not out["tickets"]:
        L.append("Aucun aujourd'hui : rien n'a de valeur. Ne pas miser.")
    for i, t in enumerate(out["tickets"], 1):
        legs = " + ".join(f"{l['label']} @{l['odds']:.2f}" for l in t["legs"])
        L.append(f"{i}. {legs}\n   cote {t['odds']:.2f} | perdre {_f(t['p_loss'])} | EV {t['ev']:+.0%} | "
                 f"MISE {t['stake']:.2f} EUR")
    if out["info_combo"]:
        c = out["info_combo"]
        legs = " + ".join(f"{l['label']} @{l['odds']:.2f}" for l in c["legs"])
        L.append(f"\nℹ️ Combiné le plus probable (mise 0 EUR) : {legs}\n   cote {c['odds']:.2f} | "
                 f"perdre {_f(c['p_loss'])} | EV {c['ev']:+.0%}")
    L.append("\n⚠️ Aucun pari n'est sûr. Ne mise que ce que tu peux perdre. 18+. Joueurs Info Service 09 74 75 13 13")
    return "\n".join(L)
