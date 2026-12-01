"""Client Telegram minimal (``requests``) : sendMessage et getUpdates de l'API Bot.

* Envoi : ``https://api.telegram.org/bot<TOKEN>/sendMessage``, ``parse_mode=HTML`` (texte échappé avec
  ``esc``), découpe au-delà de 4 096 caractères, réessais avec temporisation, ``retry_after`` respecté en
  cas de 429. Si Telegram refuse le HTML d'un morceau (400 « can't parse entities »), il est renvoyé
  en texte brut.
* Configuration : ``TELEGRAM_BOT_TOKEN`` et ``TELEGRAM_CHAT_ID`` via ``secrets.get_key`` (.env ou
  variables d'environnement / secrets GitHub) ; activation ``notify.telegram.enabled`` de config.yaml
  ou option CLI ``--telegram`` / ``--no-telegram``.
* SÉCURITÉ : le jeton figure dans le CHEMIN de l'URL. Il n'apparaît jamais dans un journal (filtre
  ``bot<chiffres>:<...>`` -> ``bot***``, posé sur urllib3/requests/footpicks), ni dans une exception
  (les exceptions ``requests`` sont réécrites SANS l'URL et sans chaînage ``__cause__``/``__context__``),
  ni dans un cache (aucune réponse Telegram n'est mise en cache ni écrite sur disque).

L'outil ne place JAMAIS de pari et ne contacte aucun bookmaker : il envoie des PROPOSITIONS.
"""
from __future__ import annotations

import html
import logging
import re
import time
from collections.abc import Callable, Iterable
from typing import Any

import requests

from footpicks.secrets import MissingKeyError, get_key, install_log_redaction, redact

log = logging.getLogger("footpicks.notify.telegram")

API = "https://api.telegram.org"
MAX_LEN = 4096
TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
CHAT_ENV = "TELEGRAM_CHAT_ID"
_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")
WEBHOOK_MSG = ("ce bot est déjà utilisé par un autre service (webhook) : crée un bot dédié avec @BotFather "
               "ou désactive les réponses (notify.telegram.read_replies: false)")


class TelegramError(RuntimeError):
    """Erreur Telegram SANS l'URL (donc sans le jeton)."""


class TelegramConflict(TelegramError):
    """409 : un webhook est actif sur ce bot (ou un autre getUpdates tourne)."""


class TelegramConfigError(MissingKeyError):
    """Jeton ou chat_id absent."""


def redact_token(text: str) -> str:
    """``bot<chiffres>:<...>`` -> ``bot***`` (et toute autre clé connue de ``secrets.redact``)."""
    return redact(_TOKEN_RE.sub("bot***", str(text)))


class TelegramTokenFilter(logging.Filter):
    """Filtre de journalisation : masque le jeton Telegram dans le message ET ses arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        red = redact_token(msg)
        if red != msg:
            record.msg, record.args = red, None
        if record.exc_info and record.exc_info[1] is not None:
            # une trace complète pourrait contenir l'URL : on la remplace par son résumé masqué
            exc = record.exc_info[1]
            record.exc_info = None
            record.exc_text = None
            record.msg = f"{record.msg} [{type(exc).__name__}: {redact_token(str(exc))}]"
        return True


_FILTER = TelegramTokenFilter()


def install_token_filter() -> None:
    """Pose le filtre sur les journaux concernés et les handlers racine (idempotent)."""
    install_log_redaction()
    for name in ("urllib3", "urllib3.connectionpool", "requests", "footpicks", "footpicks.notify",
                 "footpicks.notify.telegram", "footpicks.notify.replies"):
        lg = logging.getLogger(name)
        if _FILTER not in lg.filters:
            lg.addFilter(_FILTER)
    for h in logging.getLogger().handlers:
        if _FILTER not in h.filters:
            h.addFilter(_FILTER)


def esc(x: Any) -> str:
    """Échappement HTML Telegram (``<``, ``>``, ``&``)."""
    return html.escape(str(x), quote=False)


_TAG = re.compile(r"<[^>]*>")


def strip_html(text: str) -> str:
    return html.unescape(_TAG.sub("", text))


def _safe_cut(text: str, limit: int) -> int:
    """Position de coupe ≤ limit qui ne tombe ni dans une balise ni dans une entité HTML."""
    cut = limit
    sp = text.rfind(" ", 0, limit)
    if sp > limit // 2:
        cut = sp
    lt, gt = text.rfind("<", 0, cut), text.rfind(">", 0, cut)
    if lt > gt:
        cut = lt
    amp = text.rfind("&", 0, cut)
    if amp != -1 and ";" not in text[amp:cut]:
        cut = amp
    stack: list[int] = []  # balises ouvertes non refermées avant la coupe : on coupe avant la première
    for m in re.finditer(r"<(/?)([a-zA-Z]+)[^>]*>", text[:cut]):
        if m.group(1):
            if stack:
                stack.pop()
        else:
            stack.append(m.start())
    if stack and stack[0] > 0:
        cut = stack[0]
    return max(cut, 1)


def split_message(text: str, limit: int = MAX_LEN) -> list[str]:
    """Découpe en morceaux ≤ ``limit`` : d'abord aux paragraphes, puis aux lignes, puis en dur
    (jamais au milieu d'une balise ou d'une entité HTML)."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    cur = ""
    for line in text.split("\n"):
        while len(line) > limit:  # ligne seule trop longue : coupe « sûre »
            if cur:
                chunks.append(cur)
                cur = ""
            c = _safe_cut(line, limit)
            chunks.append(line[:c].rstrip())
            line = line[c:].lstrip()
        cand = f"{cur}\n{line}" if cur else line
        if len(cand) > limit:
            chunks.append(cur)
            cur = line
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


class TelegramClient:
    """sendMessage / getUpdates. ``session`` et ``sleep`` sont injectables (tests sans réseau)."""

    def __init__(self, token: str, chat_id: str | int | None = None, *, session: requests.Session | None = None,
                 max_retries: int = 4, backoff: float = 2.0, timeout: float = 20.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        install_token_filter()
        self._token = token
        self.chat_id = str(chat_id) if chat_id is not None else None
        self.session = session or requests.Session()
        self.max_retries, self.backoff, self.timeout, self.sleep = max_retries, backoff, timeout, sleep

    def __repr__(self) -> str:  # jamais le jeton
        return f"TelegramClient(token=***, chat_id={'défini' if self.chat_id else 'absent'})"

    # ------------------------------------------------------------------ bas niveau
    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{API}/bot{self._token}/{method}"
        last = ""
        for attempt in range(self.max_retries + 1):
            err: str | None = None
            resp = None
            try:
                resp = self.session.post(url, json=params or {}, timeout=self.timeout)
            except requests.RequestException as exc:
                # message réécrit SANS l'URL ; l'exception d'origine n'est pas chaînée
                err = f"erreur réseau ({type(exc).__name__}) lors de {method}"
            if err is None:
                code = int(getattr(resp, "status_code", 0) or 0)
                try:
                    data = resp.json()
                except ValueError:
                    data = {}
                if code == 200 and data.get("ok"):
                    return data.get("result")
                desc = redact_token(str(data.get("description") or f"HTTP {code}"))
                if code == 409:
                    raise TelegramConflict(f"409 ({desc}) : {WEBHOOK_MSG}")
                if code == 429:
                    wait = float((data.get("parameters") or {}).get("retry_after") or self.backoff * (2 ** attempt))
                    log.warning("Telegram 429 (trop de messages) : attente de %.0f s demandée par Telegram", wait)
                    if attempt < self.max_retries:
                        self.sleep(wait)
                        continue
                    raise TelegramError(f"429 persistant lors de {method} ({desc})")
                if code >= 500 or code == 0:
                    err = f"HTTP {code} lors de {method} ({desc})"
                else:
                    raise TelegramError(f"HTTP {code} lors de {method} : {desc}")
            last = err
            log.warning("Telegram : %s (essai %d/%d)", err, attempt + 1, self.max_retries + 1)
            if attempt < self.max_retries:
                self.sleep(self.backoff * (2 ** attempt))
        raise TelegramError(last or f"échec de {method}")

    # ------------------------------------------------------------------ haut niveau
    def send_message(self, text: str, chat_id: str | int | None = None) -> int:
        """Envoie ``text`` (HTML, déjà échappé), découpé si besoin. Renvoie le nombre de morceaux."""
        cid = str(chat_id) if chat_id is not None else self.chat_id
        if not cid:
            raise TelegramConfigError(missing_message([CHAT_ENV]))
        parts = split_message(text)
        for part in parts:
            params = {"chat_id": cid, "text": part, "parse_mode": "HTML", "disable_web_page_preview": True}
            try:
                self.call("sendMessage", params)
            except TelegramError as exc:
                if "parse entities" not in str(exc):
                    raise
                # HTML refusé : renvoi en texte brut, jamais de perte du message
                self.call("sendMessage", {"chat_id": cid, "text": strip_html(part)[:MAX_LEN],
                                          "disable_web_page_preview": True})
        return len(parts)

    def send_all(self, texts: Iterable[str]) -> int:
        return sum(self.send_message(t) for t in texts if t and t.strip())

    def get_updates(self, offset: int | None = None, limit: int = 100) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"timeout": 0, "limit": limit, "allowed_updates": ["message"]}
        if offset is not None:
            params["offset"] = int(offset)
        return list(self.call("getUpdates", params) or [])


# --------------------------------------------------------------------------- configuration
def tg_config(config: dict[str, Any]) -> dict[str, Any]:
    return ((config.get("notify") or {}).get("telegram") or {})


def is_enabled(config: dict[str, Any], flag: bool | None) -> bool:
    """Option CLI (``--telegram`` / ``--no-telegram``) prioritaire, sinon ``notify.telegram.enabled``."""
    return bool(tg_config(config).get("enabled", False)) if flag is None else bool(flag)


def missing_message(names: list[str]) -> str:
    return (f"Telegram : {', '.join(names)} manquant(s). En local, ajoute-les dans le fichier .env (jamais dans un "
            "fichier suivi par git) ; sur GitHub, dans Settings → Secrets and variables → Actions. "
            "Pas à pas : docs/TELEGRAM.md.")


def from_env(need_chat: bool = True, **kw: Any) -> TelegramClient:
    token = get_key(TOKEN_ENV, required=False)
    chat = get_key(CHAT_ENV, required=False)
    missing = [n for n, v in ((TOKEN_ENV, token), (CHAT_ENV, chat if need_chat else "x")) if not v]
    if missing:
        raise TelegramConfigError(missing_message(missing))
    return TelegramClient(token, chat, **kw)


def notify(texts: list[str] | str, config: dict[str, Any], flag: bool | None,
           client: TelegramClient | None = None, say: Callable[[str], None] = print) -> bool | None:
    """Envoie ``texts`` si Telegram est activé. None = désactivé ; True = envoyé ; False = échec
    (message clair affiché, jamais le jeton)."""
    if not is_enabled(config, flag):
        return None
    if isinstance(texts, str):
        texts = [texts]
    try:
        c = client or from_env()
        n = c.send_all(texts)
    except TelegramConfigError as exc:
        say(str(exc))
        return False
    except TelegramError as exc:
        say(f"Telegram : envoi impossible : {redact_token(str(exc))}")
        return False
    say(f"Telegram : {n} message(s) envoyé(s).")
    return True
