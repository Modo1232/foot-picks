"""Réponses de l'utilisateur sur Telegram (``python -m footpicks telegram poll``).

Interrogation de ``getUpdates`` à chaque exécution, avec un offset PERSISTANT dans state.sqlite
(``telegram_state``) et une clé unique par message (``telegram_updates``) : un message n'est jamais
traité deux fois. Commandes :

* ``/pris <cote> [id] [mise]`` : même logique que ``confirm`` (edge recalculé à la cote réelle) ; si
  edge ≤ 0, cote < 1,50 ou filtre CLV KO -> « ANNULÉ, ne mise pas » ; sinon décision enregistrée
  (une seule par proposition : pas de doublon).
* ``/passe [id]`` : décision « non placé ».
* ``/statut`` : propositions en cours, bankrolls, quotas d'API. ``/aide`` (et ``/start``) : l'aide.
* ``/observation`` : cumul du mode Observation (favori du modèle juste X/Y, log loss modèle contre marché).

SÉCURITÉ : seuls les messages dont ``chat.id == TELEGRAM_CHAT_ID`` sont lus ; les autres sont ignorés
et journalisés SANS leur contenu. Un webhook actif (409) est signalé clairement et n'est JAMAIS supprimé.
L'outil ne place jamais de pari : il enregistre ce que l'utilisateur a fait lui-même.
"""
from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from footpicks.notify import messages as M
from footpicks.notify.telegram import (
    WEBHOOK_MSG,
    TelegramClient,
    TelegramConflict,
    TelegramError,
    esc,
    tg_config,
)
from footpicks.picks import budget, confirm, state
from footpicks.picks.core import eur, go_no_go, num, signed_pct
from footpicks.picks.odds import book_label

log = logging.getLogger("footpicks.notify.replies")

EXIT_WEBHOOK = 6
HELP = ("🤖 <b>Commandes</b>\n"
        "<code>/pris &lt;cote&gt; [id] [mise]</code> : tu as vu cette cote dans l'app (ex. <code>/pris 2,10 12</code>). "
        "Je recalcule l'edge : si ce n'est plus bon, je réponds « ANNULÉ, ne mise pas ».\n"
        "<code>/passe [id]</code> : tu ne mises pas sur cette proposition.\n"
        "<code>/statut</code> : propositions en cours, bankroll, quotas.\n"
        "<code>/observation</code> : cumul du mode Observation (favori du modèle juste ou non ; aucune mise).\n"
        "<code>/aide</code> : cette aide.\n"
        "Sans id, la commande vise la seule proposition en attente (s'il n'y en a qu'une).\n"
        "Je ne place jamais de pari : c'est toi qui mises dans l'app Winamax ou Betclic.")
_NUM = re.compile(r"^#?\d+(?:[.,]\d+)?(?:€)?$")


@dataclass
class PollResult:
    processed: int = 0
    ignored: int = 0
    replies: list[str] = field(default_factory=list)
    conflict: bool = False
    disabled: bool = False
    message: str = ""


# --------------------------------------------------------------------------- offset persistant
def get_offset(con: sqlite3.Connection) -> int | None:
    r = con.execute("SELECT value FROM telegram_state WHERE key = 'offset'").fetchone()
    return int(r[0]) if r and r[0] is not None else None


def set_offset(con: sqlite3.Connection, offset: int) -> None:
    con.execute("INSERT INTO telegram_state (key, value) VALUES ('offset', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (str(int(offset)),))
    con.commit()


def _done(con: sqlite3.Connection, uid: int) -> bool:
    return con.execute("SELECT 1 FROM telegram_updates WHERE update_id = ?", (int(uid),)).fetchone() is not None


def _record(con: sqlite3.Connection, uid: int, command: str | None, pick_id: int | None, outcome: str) -> None:
    con.execute("INSERT OR IGNORE INTO telegram_updates (update_id, utc, command, pick_id, outcome) VALUES (?,?,?,?,?)",
                (int(uid), state.utc_iso(), command, pick_id, outcome[:200]))
    con.commit()


# --------------------------------------------------------------------------- analyse
def _num(tok: str) -> float:
    return float(tok.lstrip("#").rstrip("€").replace(",", "."))


def parse(text: str) -> tuple[str, list[str]]:
    """``"/pris@MonBot 2,10 #12"`` -> (``"pris"``, ``["2,10", "#12"]``)."""
    parts = (text or "").strip().split()
    if not parts or not parts[0].startswith("/"):
        return "", parts
    return parts[0][1:].split("@", 1)[0].lower(), parts[1:]


def open_picks(con: sqlite3.Connection) -> pd.DataFrame:
    """Propositions actives, non réglées, sans décision : celles qui attendent une réponse."""
    return state.picks_df(con, "status IN ('proposée', 'mise à jour') AND result IS NULL "
                               "AND id NOT IN (SELECT pick_id FROM decisions)")


def _target(con: sqlite3.Connection, tok: str | None) -> tuple[int | None, str | None]:
    if tok is not None:
        try:
            return int(tok.lstrip("#")), None
        except ValueError:
            return None, f"Identifiant invalide : {esc(tok)}. Exemple : <code>/passe 12</code>."
    op = open_picks(con)
    if len(op) == 1:
        return int(op.iloc[0]["id"]), None
    if op.empty:
        return None, "Aucune proposition en attente de réponse."
    ids = ", ".join(f"#{int(i)}" for i in op["id"])
    return None, f"Plusieurs propositions en attente ({esc(ids)}) : précise l'identifiant, ex. <code>/pris 2,10 {int(op.iloc[0]['id'])}</code>."


def handle(con: sqlite3.Connection, config: dict[str, Any], text: str) -> tuple[str, str, int | None, str]:
    """(réponse HTML, commande, id visé, issue). N'écrit qu'une décision au plus (clé unique)."""
    cmd, args = parse(text)
    if cmd in ("aide", "help", "start"):
        return HELP, cmd, None, "aide"
    if cmd == "statut":
        return status_text(con, config), cmd, None, "statut"
    if cmd in ("observation", "observations"):
        from footpicks.picks import observe

        gng = go_no_go(state.picks_df(con), config, n_boot=200)
        return M.observation_cumul_message(observe.cumulative(con), gng), cmd, None, "observation"
    if cmd == "passe":
        pid, err = _target(con, args[0] if args else None)
        if err:
            return err, cmd, None, "erreur"
        try:
            res = confirm.confirm_pick(con, config, pid, None, None, bet=False)
        except state.DuplicateDecision:
            return f"Décision déjà enregistrée pour #{pid} (pas de doublon).", cmd, pid, "doublon"
        except ValueError as exc:
            return esc(str(exc)), cmd, pid, "erreur"
        txt = f"👌 #{pid} : noté, tu ne mises pas." if res.status == "non placé" else f"#{pid} : {esc(res.message)}"
        return txt, cmd, pid, res.status
    if cmd == "pris":
        if not args or not _NUM.match(args[0]):
            return "Format : <code>/pris &lt;cote&gt; [id] [mise]</code>, ex. <code>/pris 2,10 12</code>.", cmd, None, "erreur"
        try:
            odds = _num(args[0])
            stake = _num(args[2]) if len(args) > 2 else None
        except ValueError:
            return "Cote ou mise illisible. Exemple : <code>/pris 2,10 12 2</code>.", cmd, None, "erreur"
        pid, err = _target(con, args[1] if len(args) > 1 else None)
        if err:
            return err, cmd, None, "erreur"
        if odds <= 1.0:
            return "Cote illisible : elle doit être supérieure à 1 (ex. 2,10).", cmd, pid, "erreur"
        try:
            res = confirm.confirm_pick(con, config, pid, odds, None, bet=True, stake=stake, cancel_on_clv=True)
        except state.DuplicateDecision:
            return f"Décision déjà enregistrée pour #{pid} (pas de doublon).", cmd, pid, "doublon"
        except ValueError as exc:
            return esc(str(exc)), cmd, pid, "erreur"
        if res.status == "placé":
            row = state.picks_df(con, "id = ?", (pid,)).iloc[0]
            s = stake if stake is not None else float(row["stake"])
            txt = (f"✅ #{pid} enregistré : {esc(M.bet_label(row['selection'], row['home_team'], row['away_team']))} "
                   f"à {esc(num(odds))} ({esc(book_label(row['bookmaker']))}), mise {esc(eur(s))}, "
                   f"edge {esc(signed_pct(res.edge))}.")
            if "(" in res.message:
                txt += f"\n<i>{esc(res.message[res.message.index('(') + 1:].rstrip(')'))}</i>"
            return txt, cmd, pid, "placé"
        reason = res.message.split("ANNULÉ :", 1)[-1].split(". Ne misez", 1)[0].strip() if "ANNULÉ" in res.message \
            else res.message
        return f"❌ #{pid} <b>ANNULÉ, ne mise pas</b> ({esc(reason)}).", cmd, pid, "annulé"
    if not cmd:
        return "Je ne comprends que les commandes. " + HELP, "", None, "inconnu"
    return f"Commande inconnue : /{esc(cmd)}.\n" + HELP, cmd, None, "inconnu"


def status_text(con: sqlite3.Connection, config: dict[str, Any], now: datetime | None = None) -> str:
    gng = go_no_go(state.picks_df(con), config, n_boot=500)
    cur = state.picks_df(con, "status IN ('proposée', 'mise à jour') AND result IS NULL")
    dec = {int(r[0]): r for r in con.execute("SELECT pick_id, placed, real_odds FROM decisions").fetchall()}
    rows = ["📋 <b>Statut</b>"]
    if cur.empty:
        rows.append("Aucune proposition en cours.")
    for _, r in cur.iterrows():
        d = dec.get(int(r["id"]))
        tag = ("en attente de ta réponse" if d is None else
               (f"pris à {num(float(d[2]))}" if d[1] == 1 and d[2] is not None else "passé"))
        rows.append(f"• #{int(r['id'])} {esc(r['home_team'])} – {esc(r['away_team'])} : "
                    f"{esc(M.bet_label(r['selection'], r['home_team'], r['away_team']))}, mise {esc(eur(float(r['stake'])))}, "
                    f"cote mini {esc(num(float(r['min_odds'])))}, {esc(M.paris_dt(r['kickoff_utc']))} — {esc(tag)}")
    bk = state.bankrolls(con, config)
    rows.append(f"💰 Bankroll suivie : {esc(eur(bk['real']))} · fictive : {esc(eur(bk['fictive']))}")
    st = budget.odds_status(con, config, now)
    used, cap = budget.af_status(con, config, now)
    rows.append(f"🔢 Quotas : The Odds API {st.used}/{st.budget} crédits ce mois · API-Football {used}/{cap} aujourd'hui")
    return M.with_footer("\n".join(rows), gng)


# --------------------------------------------------------------------------- boucle
def poll(con: sqlite3.Connection, config: dict[str, Any], client: TelegramClient) -> PollResult:
    """Traite les nouveaux messages. Ne supprime JAMAIS de webhook."""
    out = PollResult()
    if not tg_config(config).get("read_replies", True):
        out.disabled = True
        out.message = "Réponses Telegram désactivées (notify.telegram.read_replies: false)."
        return out
    try:
        updates = client.get_updates(get_offset(con))
    except TelegramConflict:
        out.conflict = True
        out.message = f"Telegram : {WEBHOOK_MSG}."
        return out
    allowed = str(client.chat_id)
    for u in sorted(updates, key=lambda x: int(x.get("update_id", 0))):
        uid = int(u["update_id"])
        if _done(con, uid):
            set_offset(con, uid + 1)
            continue
        msg = u.get("message") or {}
        chat = str((msg.get("chat") or {}).get("id", ""))
        if chat != allowed:
            log.warning("Telegram : message ignoré (chat non autorisé), update_id=%d", uid)  # jamais le contenu
            _record(con, uid, None, None, "ignoré : chat non autorisé")
            set_offset(con, uid + 1)
            out.ignored += 1
            continue
        reply, cmd, pid, outcome = handle(con, config, msg.get("text") or "")
        _record(con, uid, cmd or None, pid, outcome)
        set_offset(con, uid + 1)
        out.processed += 1
        try:
            client.send_message(reply)
            out.replies.append(reply)
        except TelegramError as exc:
            log.warning("Telegram : réponse non envoyée (%s)", type(exc).__name__)
    out.message = f"Telegram : {out.processed} message(s) traité(s), {out.ignored} ignoré(s)."
    return out


def whoami(client: TelegramClient) -> list[str]:
    """chat.id des derniers messages reçus par le bot (n'avance PAS l'offset : rien n'est consommé)."""
    ids: list[str] = []
    for u in client.get_updates(None):
        cid = (((u.get("message") or {}).get("chat")) or {}).get("id")
        if cid is not None and str(cid) not in ids:
            ids.append(str(cid))
    return ids

