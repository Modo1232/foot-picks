"""Chargement des clés d'API depuis .env (python-dotenv) ou l'environnement.

Les clés ne sont jamais affichées ni journalisées en entier : utiliser `mask()`.
Dans le cloud claude.ai/code, la clé API-Football est injectée par le proxy réseau ;
.env contient alors le marqueur `proxy-injected`.
"""
from __future__ import annotations

import logging
import os

from footpicks.config import ROOT

log = logging.getLogger("footpicks.secrets")

KEYS = {
    "API_FOOTBALL_KEY": "API-Football (compos, blessures) : https://dashboard.api-football.com",
    "ODDS_API_KEY": "The Odds API (cotes du jour) : https://the-odds-api.com",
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
    if not value:
        return "(vide)"
    return value[:4] + "…"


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
