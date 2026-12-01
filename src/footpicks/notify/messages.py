"""Messages Telegram en français (HTML échappé), courts, avec des emojis sobres.

Chaque message se termine par le pied « ARGENT RÉEL : NON (n/150 suivies, CLV moyenne x %) » et un
rappel sur les risques et l'ANJ. L'outil ne place jamais de pari : l'utilisateur mise lui-même dans
l'app Winamax ou Betclic.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from footpicks.notify.telegram import esc
from footpicks.picks.core import eur, num, pct, signed_pct
from footpicks.picks.odds import book_label

LEAGUE_NAME = {"EPL": "Premier League", "L1": "Ligue 1", "LIGA": "Liga", "BUN": "Bundesliga", "SA": "Serie A"}
DAYS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]
NO_BET = "Aucun pari aujourd'hui, mieux vaut ne pas miser"
RISK = ("⚠️ Jeu d'argent : risque réel de perte. Mise uniquement ce que tu peux perdre, sur un site agréé ANJ, "
        "jamais pour te refaire. Aide : Joueurs Info Service 09 74 75 13 13. Interdit aux mineurs.")


def bet_label(selection: str, home: str, away: str) -> str:
    """Pari en clair : « Victoire Lens », « Nul », « Lyon ou nul »…"""
    return {"H": f"Victoire {home}", "D": "Nul", "A": f"Victoire {away}",
            "1X": f"{home} ou nul", "X2": f"{away} ou nul", "12": f"{home} ou {away}",
            "O2.5": "Plus de 2,5 buts", "U2.5": "Moins de 2,5 buts"}.get(str(selection), str(selection))


def paris_dt(iso_utc: Any) -> str:
    """« sam. 05/12 à 17:15 » (heure de Paris)."""
    if iso_utc is None or (isinstance(iso_utc, float) and np.isnan(iso_utc)) or str(iso_utc) in ("", "None", "nan"):
        return "date inconnue"
    ts = pd.Timestamp(iso_utc)
    ts = (ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")).tz_convert("Europe/Paris")
    return f"{DAYS[ts.weekday()]} {ts:%d/%m} à {ts:%H:%M}"


def footer(gng: dict[str, Any]) -> str:
    clv = "n/d" if not np.isfinite(gng.get("clv", float("nan"))) else signed_pct(gng["clv"])
    word = "OUI" if gng.get("go") else "NON"
    return f"<b>ARGENT RÉEL : {word}</b> ({gng.get('n', 0)}/{gng.get('need_n', 150)} suivies, CLV moyenne {esc(clv)})\n" \
           f"<i>{esc(RISK)}</i>"


def with_footer(body: str, gng: dict[str, Any]) -> str:
    return f"{body}\n\n{footer(gng)}"


KEY_ABSENT_WARNING = "⚠️ titulaire(s) clé(s) absent(s) : vérifie avant de miser"
ABSENT_MARK = "titulaires habituels absents"


def _lineup(r: Any) -> str:
    """Compo avec sa SOURCE : « connue (Sportmonks) · compo officielle publiée », « connue (22 joueurs,
    API-Football) », « pas encore connue », « inconnue ». N'influence jamais les probabilités."""
    txt = str(r.get("lineup") or "")
    if str(r.get("stage") or "") == "après compo":
        if txt.startswith("connue ("):
            return txt
        return f"connue ({txt.removeprefix('connue').strip(' ()') or 'API-Football'})"
    if "Sportmonks" in txt:
        return "inconnue" if txt.startswith("inconnue") else "pas encore publiée (Sportmonks)"
    return "pas encore connue" + (" (API-Football indisponible)" if "indisponible" in txt else "")


def _absent_warning(r: Any) -> str | None:
    return KEY_ABSENT_WARNING if ABSENT_MARK in str(r.get("lineup") or "") else None


def pick_block(r: dict[str, Any] | pd.Series) -> str:
    """Une proposition, prête à être lue sur un téléphone."""
    r = dict(r)
    pid = int(r["id"])
    lg = LEAGUE_NAME.get(str(r.get("league")), str(r.get("league")))
    bet = bet_label(r["selection"], r["home_team"], r["away_team"])
    odds = float(r.get("odds_current") or r.get("odds_proposed"))
    mini, stake = float(r["min_odds"]), float(r["stake"])
    lines = [
        f"🎯 <b>Proposition #{pid}</b>",
        f"⚽ <b>{esc(r['home_team'])} – {esc(r['away_team'])}</b> ({esc(lg)})",
        f"📅 {esc(paris_dt(r.get('kickoff_utc')))} (heure de Paris)",
        f"👉 Pari : <b>{esc(bet)}</b>",
        f"🏦 {esc(book_label(r.get('bookmaker') or ''))} · cote relevée {esc(num(odds))} · cote mini {esc(num(mini))}",
        f"💶 MISE : <b>{esc(eur(stake))}</b>",
        f"📊 Proba {esc(pct(float(r['p_model'])))} · edge {esc(signed_pct(float(r['edge'])))}",
        f"👥 Compo : {esc(_lineup(r))}",
        *([esc(w)] if (w := _absent_warning(r)) else []),
        "",
        (f"Vérifie la cote dans l'app. Si elle est ≥ <b>{esc(num(mini))}</b>, mise <b>{esc(eur(stake))}</b>, "
         f"puis réponds <code>/pris &lt;cote&gt; {pid}</code> ou <code>/passe {pid}</code>"),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- today
def stop_message(bankroll: float, stop: float, gng: dict[str, Any]) -> str:
    body = (f"🛑 <b>STOP</b> : la bankroll est à {esc(eur(bankroll))} (seuil {esc(eur(stop))}).\n"
            "Plus aucune proposition ne sera envoyée. <b>Arrête de miser.</b>\n"
            "C'est la règle fixée à l'avance : ne cherche pas à te refaire.")
    return with_footer(body, gng)


def prudent_message(items: list[dict[str, Any]], gng: dict[str, Any], limit: int = 8) -> str:
    """Mode prudent : INFORMATIF, jamais présenté comme « à miser »."""
    head = ("ℹ️ <b>Pour information seulement (mode prudent)</b>\n"
            "Ces lignes ne sont PAS des paris à faire : taux de réussite élevé ≠ gain.")
    if not items:
        return with_footer(head + "\nAucune sélection au-dessus du seuil de probabilité.", gng)
    rows = []
    for p in items[:limit]:
        tag = "déjà proposée ci-dessus" if p.get("proposed") else "ne pas miser"
        rows.append(f"• {esc(p['home_team'])} – {esc(p['away_team'])} : {esc(bet_label(p['selection'], p['home_team'], p['away_team']))}"
                    f", proba {esc(pct(p['p_model']))}, cote {esc(num(p['odds']))}, espérance {esc(signed_pct(p['ev']))}"
                    f" → {tag}")
    return with_footer(head + "\n" + "\n".join(rows), gng)


def today_messages(res: Any, config: dict[str, Any], prudent: bool = False) -> list[str]:
    """Messages du relevé : une proposition par message, ou « Aucun pari aujourd'hui », ou STOP."""
    gng = getattr(res, "gng", None) or {"n": 0, "need_n": 150, "clv": float("nan"), "go": False}
    stop = float(config["bankroll"]["stop_loss_level"])
    if res.stopped:
        bk = res.bankrolls or {}
        return [stop_message(min(bk.get("group", bk.get("real", stop)), bk.get("real", stop)), stop, gng)]
    out: list[str] = []
    if res.proposals is not None and not res.proposals.empty:
        for _, r in res.proposals.iterrows():
            out.append(with_footer(pick_block(r), gng))
    elif res.earlier is not None and not res.earlier.empty:
        ids = ", ".join(f"#{int(i)}" for i in res.earlier["id"])
        out.append(with_footer(f"Aucune nouvelle proposition. Déjà envoyées pour ce relevé : {esc(ids)}.", gng))
    else:
        out.append(with_footer(f"🙅 <b>{esc(NO_BET)}</b>.", gng))
    if prudent:
        out.append(prudent_message(res.prudent or [], gng))
    return out


# --------------------------------------------------------------------------- lineups
def lineups_message(out: pd.DataFrame, gng: dict[str, Any]) -> str | None:
    if out is None or out.empty:
        return None
    rows = ["🔄 <b>Vérification avant le match</b>"]
    for _, r in out.iterrows():
        name = f"#{int(r['id'])} {esc(r['home_team'])} – {esc(r['away_team'])}"
        bet = esc(bet_label(r["selection"], r["home_team"], r["away_team"]))
        if r["status"] == "annulée":
            rows.append(f"❌ {name} ({bet}) : <b>ANNULÉ, ne mise pas</b> ({esc(r.get('cancel_reason') or '?')})")
        else:
            rows.append(f"✅ {name} ({bet}) : toujours valable (cote {esc(num(float(r['odds_current'])))} "
                        f"{esc(book_label(r['bookmaker']))}, mini {esc(num(float(r['min_odds'])))}, "
                        f"mise {esc(eur(float(r['stake'])))}) · compo {esc(_lineup(r))}")
            if (w := _absent_warning(r)) is not None:
                rows.append(f"   <b>{esc(w)}</b>")
    return with_footer("\n".join(rows), gng)


# --------------------------------------------------------------------------- settle
def settle_message(settled: pd.DataFrame, decisions: dict[int, dict[str, Any]], bankrolls: dict[str, float],
                   gng: dict[str, Any], scores: dict[str, str] | None = None) -> str | None:
    if settled is None or settled.empty:
        return None
    rows = ["🏁 <b>Résultats</b>"]
    for _, r in settled.iterrows():
        pid = int(r["id"])
        won = r["result"] == "gagné"
        score = (scores or {}).get(r["match_id"], "")
        head = f"{'✅' if won else '❌'} #{pid} {esc(r['home_team'])} {esc(score)} {esc(r['away_team'])}".replace("  ", " ")
        bet = esc(bet_label(r["selection"], r["home_team"], r["away_team"]))
        d = decisions.get(pid)
        if d and d.get("placed") == 1 and d.get("profit_real") is not None:
            money = f"ton pari : {'gagné' if won else 'perdu'} {esc(_signed_eur(float(d['profit_real'])))}"
        elif r["status"] == "annulée":
            money = "proposition annulée (rien à compter)"
        else:
            pf = r.get("profit_fictive")
            money = ("non misé" if d else "pas de réponse") + (
                f", fictif {esc(_signed_eur(float(pf)))}" if pf is not None and np.isfinite(float(pf)) else "")
        clv = r.get("clv")
        clv_txt = f" · CLV {esc(signed_pct(float(clv)))}" if clv is not None and np.isfinite(float(clv)) else " · CLV n/d"
        rows.append(f"{head} — {bet} : {money}{clv_txt}")
    rows.append(f"💰 Bankroll suivie (paris réels) : <b>{esc(eur(bankrolls['real']))}</b> · "
                f"fictive (toutes les propositions) : {esc(eur(bankrolls['fictive']))}")
    return with_footer("\n".join(rows), gng)


def _signed_eur(x: float) -> str:
    return f"{x:+.2f} €".replace(".", ",")


# --------------------------------------------------------------------------- report
def report_message(month: str, picks: pd.DataFrame, bankrolls: dict[str, float], gng: dict[str, Any]) -> str:
    from footpicks.picks.core import settled_bets

    b = settled_bets(picks)
    m = b[b["date"].astype(str).str[:7] == month] if not b.empty else b
    staked = float(m["stake"].sum()) if not m.empty else 0.0
    profit = float(m["profit"].sum()) if not m.empty else 0.0
    roi = profit / staked if staked > 0 else float("nan")
    clv = float(m["clv"].dropna().mean()) if not m.empty and m["clv"].notna().any() else float("nan")
    go = "GO (argent réel envisageable)" if gng.get("go") else "NO-GO (pas d'argent réel)"
    need = []
    if gng.get("n", 0) < gng.get("need_n", 150):
        need.append(f"{gng.get('n', 0)}/{gng.get('need_n', 150)} propositions suivies")
    if not (np.isfinite(gng.get("clv", float("nan"))) and gng["clv"] > gng.get("need_clv", 0.01)):
        need.append(f"CLV moyenne ≤ {pct(gng.get('need_clv', 0.01))}")
    if not (np.isfinite(gng.get("ci_lo", float("nan"))) and gng["ci_lo"] > 0):
        need.append("borne basse de l'IC95 du ROI ≤ 0")
    rows = [f"📈 <b>Bilan du mois {esc(month)}</b>",
            (f"Propositions réglées : {len(m)} · mises fictives {esc(eur(staked))} · résultat "
             f"{esc(_signed_eur(profit))} · ROI {esc(signed_pct(roi))}"),
            f"CLV moyenne du mois : {esc(signed_pct(clv))}",
            f"💰 Bankroll suivie : {esc(eur(bankrolls['real']))} · fictive : {esc(eur(bankrolls['fictive']))}",
            f"🚦 <b>{esc(go)}</b>" + (f" — manque : {esc('; '.join(need))}" if need and not gng.get("go") else ""),
            "Le rapport HTML complet est dans l'artefact du workflow GitHub (onglet Actions)."]
    return with_footer("\n".join(rows), gng)


# --------------------------------------------------------------------------- divers
def hello_message(gng: dict[str, Any]) -> str:
    return with_footer("✅ <b>Test foot-picks</b> : le bot fonctionne et t'enverra les propositions.\n"
                       "Rappel : l'outil ne place jamais de pari ; c'est toi qui mises dans l'app.", gng)



# --------------------------------------------------------------------------- observation (picks/observe.py)
OBS_HEAD = "👀 <b>OBSERVATION — ne pas miser</b>"
OBS_NOTE = ("<i>Suivi du modèle uniquement : aucune mise, ce ne sont pas des propositions. "
            "Bilan vers 23:35 (ou le lendemain si le résultat n'est pas encore publié).</i>")


def _day_fr(day: str) -> str:
    ts = pd.Timestamp(day)
    return f"{DAYS[ts.weekday()]} {ts:%d/%m}"


def observation_message(res: Any, gng: dict[str, Any]) -> str:
    """« 👀 OBSERVATION — ne pas miser » : une ligne par match du jour (modèle, marché sans marge, favori)."""
    from footpicks.picks.observe import NO_MATCH, match_line

    rows = [OBS_HEAD, f"📅 {esc(_day_fr(res.day))} · modèle {esc(str(res.rows['model_version'].iloc[0]) if not res.rows.empty else 'v2')} "
            "figé · marché = consensus sans marge (power)"]
    if res.rows is None or res.rows.empty:
        rows.append(f"{esc(NO_MATCH)}.")
    else:
        for _, r in res.rows.iterrows():
            rows.append("• " + esc(match_line(r, (res.picks or {}).get(r["match_id"]))))
        src = sorted({str(s) for s in res.rows["market_source"].dropna()})
        if src:
            rows.append(f"Cotes du marché : {esc(', '.join(src))}")
    rows += ["", OBS_NOTE]
    return with_footer("\n".join(rows), gng)


def observation_settle_message(settled: pd.DataFrame, waiting: pd.DataFrame, cum: dict[str, Any],
                               gng: dict[str, Any]) -> str | None:
    """« 📋 BILAN OBSERVATION » : score, ✅ si le favori du modèle a gagné, ❌ sinon, puis le cumul."""
    from footpicks.picks.observe import cumulative_lines, favorite_name

    if (settled is None or settled.empty) and (waiting is None or waiting.empty):
        return None
    rows = ["📋 <b>BILAN OBSERVATION</b> (aucune mise)"]
    for _, r in (settled if settled is not None else pd.DataFrame()).iterrows():
        ok = int(r["model_ok"]) == 1
        fav = favorite_name(r["favorite"], r["home_team"], r["away_team"])
        rows.append(f"{'✅' if ok else '❌'} {esc(r['home_team'])} {int(r['fthg'])}-{int(r['ftag'])} {esc(r['away_team'])}"
                    f" · favori du modèle : {esc(fav)}")
    for _, r in (waiting if waiting is not None else pd.DataFrame()).iterrows():
        rows.append(f"⏳ {esc(r['home_team'])} – {esc(r['away_team'])} : résultat pas encore publié (en attente)")
    rows.append("")
    rows += [esc(x) for x in cumulative_lines(cum)]
    return with_footer("\n".join(rows), gng)


def observation_cumul_message(cum: dict[str, Any], gng: dict[str, Any]) -> str:
    """Réponse à /observation : le cumul du mode Observation."""
    from footpicks.picks.observe import cumulative_lines

    return with_footer("👀 <b>Observation : cumul</b> (aucune mise)\n" + "\n".join(esc(x) for x in cumulative_lines(cum)),
                       gng)
