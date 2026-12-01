"""``python -m footpicks confirm`` : enregistre la décision de l'utilisateur pour une proposition.

L'utilisateur lit LUI-MÊME la cote affichée sur Winamax ou Betclic et la saisit ; l'outil recalcule
l'edge et ANNULE (ne pas miser) si edge ≤ 0 ou cote < 1,50. Une seule décision par proposition
(clé primaire) : pas de doublon. L'outil ne se connecte à aucun bookmaker et ne place aucun pari.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from footpicks.backtest.engine import clv_mask
from footpicks.picks import state
from footpicks.picks.core import eur, num, selection_label, signed_pct

log = logging.getLogger("footpicks.picks.confirm")

BOOKS = {"winamax": "winamax_fr", "winamax_fr": "winamax_fr", "betclic": "betclic_fr", "betclic_fr": "betclic_fr"}


@dataclass
class ConfirmResult:
    pick_id: int
    status: str
    placed: bool
    edge: float | None
    message: str


def confirm_pick(con, config: dict[str, Any], pick_id: int, odds: float | None, bookmaker: str | None,
                 bet: bool, stake: float | None = None, cancel_on_clv: bool = False) -> ConfirmResult:
    """``cancel_on_clv`` (réponses Telegram ``/pris``) : un filtre CLV KO ANNULE au lieu d'ajouter une note."""
    p = state.picks_df(con, "id = ?", (int(pick_id),))
    if p.empty:
        raise ValueError(f"proposition #{pick_id} inconnue")
    r = p.iloc[0]
    if r["status"] == "annulée":
        msg = f"#{pick_id} déjà annulée ({r['cancel_reason']}) : ne pas miser."
        state.insert_decision(con, pick_id, placed=0, status="annulé (proposition annulée)", note=msg)
        return ConfirmResult(pick_id, "annulé", False, None, msg)
    book = BOOKS.get((bookmaker or r["bookmaker"] or "").lower(), bookmaker or r["bookmaker"])
    if not bet:
        state.insert_decision(con, pick_id, placed=0, real_odds=odds, real_bookmaker=book, status="non placé")
        return ConfirmResult(pick_id, "non placé", False, None, f"#{pick_id} : non placé, décision enregistrée.")
    if odds is None or not (odds > 1.0):
        raise ValueError("cote réelle requise (ex. --odds 2.10) pour un pari placé")
    pk = config["picks"]
    edge = float(r["p_model"]) * float(odds) - 1.0
    reasons = []
    if edge <= float(pk.get("min_edge", 0.0)):
        reasons.append(f"edge {signed_pct(edge)} ≤ 0")
    if odds < float(pk["min_odds"]):
        reasons.append(f"cote {num(odds)} < {num(float(pk['min_odds']))}")
    clv_ok = bool(clv_mask(pd.DataFrame([{"odds": float(odds), "p_market": float(r["p_market"])}]), config)[0])
    if cancel_on_clv and not clv_ok:
        reasons.append("filtre CLV KO (la cote ne bat plus le marché sans marge de 2 %)")
    if reasons:
        msg = f"#{pick_id} ANNULÉ : {', '.join(reasons)} à la cote affichée {num(odds)}. Ne misez pas."
        state.insert_decision(con, pick_id, placed=0, real_odds=float(odds), real_bookmaker=book, real_edge=edge,
                              status="annulé", note=msg)
        return ConfirmResult(pick_id, "annulé", False, edge, msg)
    s = float(r["stake"]) if stake is None else float(stake)
    note = ""
    if s > float(r["stake"]) + 1e-9:
        note = f"mise saisie {eur(s)} > mise proposée {eur(float(r['stake']))}"
    if not clv_ok:
        note = (note + " ; " if note else "") + "attention : la cote ne bat plus le marché de 2 % (filtre CLV)"
    state.insert_decision(con, pick_id, placed=1, real_odds=float(odds), real_bookmaker=book, real_stake=s,
                          real_edge=edge, status="placé", note=note or None)
    msg = f"#{pick_id} : pari placé enregistré — {book} à {num(odds)}, mise {eur(s)}, edge {signed_pct(edge)}."
    return ConfirmResult(pick_id, "placé", True, edge, msg + (f" ({note})" if note else ""))


def open_picks(con) -> pd.DataFrame:
    p = state.picks_df(con, "result IS NULL AND id NOT IN (SELECT pick_id FROM decisions)")
    return p


def interactive(con, config: dict[str, Any], ask: Callable[[str], str] = input,
                say: Callable[[str], None] = print) -> list[ConfirmResult]:
    """Pose les questions une par une. Entrée vide = passer la proposition."""
    out = []
    todo = open_picks(con)
    if todo.empty:
        say("Aucune proposition à confirmer.")
        return out
    for _, r in todo.iterrows():
        say(f"#{int(r['id'])} {r['home_team']} – {r['away_team']} : "
            f"{selection_label(r['selection'], r['home_team'], r['away_team'])} — proposée à {num(r['odds_current'])} "
            f"({r['bookmaker']}), cote mini {num(r['min_odds'])}, mise {eur(float(r['stake']))}"
            + (f" [ANNULÉE : {r['cancel_reason']}]" if r["status"] == "annulée" else ""))
        if r["status"] == "annulée":
            res = confirm_pick(con, config, int(r["id"]), None, None, bet=False)
            say("  " + res.message)
            out.append(res)
            continue
        a = ask("  Cote réellement affichée sur Winamax/Betclic (ex. 2,10 ; « n » = je ne mise pas ; "
                "Entrée = plus tard) : ").strip().lower().replace(",", ".")
        if not a:
            continue
        if a.startswith("n"):
            res = confirm_pick(con, config, int(r["id"]), None, None, bet=False)
        else:
            o = float(a)
            book = ask("  Bookmaker (winamax/betclic, Entrée = " + str(r["bookmaker"]) + ") : ").strip() or r["bookmaker"]
            edge = float(r["p_model"]) * o - 1.0
            if edge <= float(config["picks"].get("min_edge", 0.0)) or o < float(config["picks"]["min_odds"]):
                res = confirm_pick(con, config, int(r["id"]), o, book, bet=True)  # enregistre l'ANNULATION
            else:
                say(f"  Edge recalculé à {num(o)} : {signed_pct(edge)} -> le pari reste valable.")
                placed = ask("  Placez-vous ce pari ? (o/n) : ").strip().lower().startswith("o")
                st = ask(f"  Mise (Entrée = {num(float(r['stake']))}) : ").strip().replace(",", ".") if placed else ""
                res = confirm_pick(con, config, int(r["id"]), o, book, bet=placed, stake=float(st) if st else None)
        say("  " + res.message)
        out.append(res)
    return out
