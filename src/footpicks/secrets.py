"""Chargement des clés d'API depuis .env (python-dotenv) ou l'environnement.

Les clés ne sont jamais affichées ni journalisées en entier : utiliser `mask()`.
Dans le cloud claude.ai/code, la clé API-Football est injectée par le proxy réseau ;
.env contient alors le marqueur `proxy-injected`.
"""
from __future__ import annotations

import logging
import os
import re

from footpicks.config import ROOT

log = logging.getLogger("footpicks.secrets")

KEYS = {
    "API_FOOTBALL_KEY": "API-Football (compos, blessures) : https://dashboard.api-football.com",
    "ODDS_API_KEY": "The Odds API (cotes du jour) : https://the-odds-api.com",
    "SPORTMONKS_API_TOKEN": "Sportmonks (compos officielles, offre Football FREE) : https://my.sportmonks.com/api/tokens",
    "TELEGRAM_BOT_TOKEN": "Telegram : @BotFather -> /mybots -> ton bot -> API Token (voir docs/TELEGRAM.md)",
    "TELEGRAM_CHAT_ID": "Telegram : identifiant de TA conversation avec le bot (voir docs/TELEGRAM.md)",
}


class MissingKeyError(RuntimeError):
    pass


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        log.warning("python-dotenv absent : seules les variables d'environnement sont lues")
        return
    load_dotenv(ROOT / ".env", override=False)


def mask(value: str | None) -> str:
    """Indique qu'une clé est présente SANS en montrer le moindre caractère (objection 20 : même un
    préfixe de 4 caractères n'est pas masqué par GitHub dans les journaux)."""
    if not value:
        return "(vide)"
    return f"*** ({len(value)} car.)"


# --------------------------------------------------------------------------- journaux (objection 20)
# En DEBUG, urllib3 journalise l'URL complète (« GET /v4/...?apiKey=<clé> »). Deux protections :
# (1) les loggers urllib3/requests sont bridés à WARNING ; (2) un filtre masque toute valeur
# ``apiKey=``, ``api_key=``, ``api_token=`` (Sportmonks), ``key=``, ``token=``, ``x-apisports-key`` ou
# ``Authorization:`` (en-tête Sportmonks, éventuellement dans un repr de dict) dans les messages de ces loggers et
# des loggers ``footpicks``, au cas où un appelant remettrait urllib3 en DEBUG.
_SECRET_IN_TEXT = re.compile(
    r"(?i)\b((?:api[_-]?key|api[_-]?token|key|token|access_token|x-apisports-key|authorization)['\"]?\s*[=:]\s*"
    r"['\"]?)[^&\s\"',)}]+")
# Telegram : le jeton est DANS le chemin de l'URL (https://api.telegram.org/bot<chiffres>:<secret>/sendMessage).
_TG_BOT_URL = re.compile(r"bot\d+:[A-Za-z0-9_-]+")
_TG_BARE = re.compile(r"(?<![A-Za-z0-9_])\d{8,10}:[A-Za-z0-9_-]{30,}")
NOISY_LOGGERS = ("urllib3", "urllib3.connectionpool", "requests", "requests.packages.urllib3")


def redact(text: str) -> str:
    """Remplace la valeur de toute clé passée en paramètre d'URL ou d'en-tête par ``***``."""
    text = _TG_BOT_URL.sub("bot***", text)
    text = _TG_BARE.sub("***", text)
    return _SECRET_IN_TEXT.sub(r"\1***", text)


class RedactSecretsFilter(logging.Filter):
    """Filtre de journalisation : réécrit le message si une clé y apparaît (jamais de rejet)."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - message mal formé : on le laisse au handler
            return True
        red = redact(msg)
        if red != msg:
            record.msg, record.args = red, None
        return True


_FILTER = RedactSecretsFilter()


def install_log_redaction() -> None:
    """Bride urllib3/requests à WARNING et pose le filtre de masquage (idempotent)."""
    for name in NOISY_LOGGERS:
        lg = logging.getLogger(name)
        if lg.level == logging.NOTSET or lg.level < logging.WARNING:
            lg.setLevel(logging.WARNING)
        if _FILTER not in lg.filters:
            lg.addFilter(_FILTER)
    for name in ("footpicks", "footpicks.data.odds_api", "footpicks.data.api_football", "footpicks.data.sportmonks",
                 "footpicks.picks.lineups", "footpicks.notify",
                 "footpicks.notify.telegram", "footpicks.notify.replies"):
        lg = logging.getLogger(name)
        if _FILTER not in lg.filters:
            lg.addFilter(_FILTER)
    for h in logging.getLogger().handlers:  # handlers déjà posés (basicConfig) : dernier rempart
        if _FILTER not in h.filters:
            h.addFilter(_FILTER)


def get_key(name: str, required: bool = True) -> str | None:
    """Renvoie la clé `name`, ou lève MissingKeyError avec un message clair."""
    _load_dotenv()
    value = (os.environ.get(name) or "").strip()
    if value:
        return value
    if required:
        raise MissingKeyError(
            f"Clé {name} manquante. Ajoutez la ligne `{name}=...` dans le fichier .env "
            f"à la racine du projet ({ROOT / '.env'}), jamais dans .env.example. "
            f"Source : {KEYS.get(name, '?')}"
        )
    return None
