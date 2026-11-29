"""Journal des configurations essayées (objection 3 de l'auditeur) : docs/essais/configurations.jsonl.

Une ligne JSON par évaluation de réglage ou de validation :
``{"horodatage", "version", "etape", "parametres", "saisons", "metriques", "reconstitue", "note"}``.
Le fichier est versionné ; il ne doit jamais être réécrit, seulement complété (``log_trial``).
``count_trials`` donne le nombre d'essais à utiliser dans une correction pour tests multiples.
"""
from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from footpicks.config import ROOT

log = logging.getLogger("footpicks.models.trials")

TRIALS_PATH = ROOT / "docs" / "essais" / "configurations.jsonl"
ENV_PATH = "FOOTPICKS_TRIALS_PATH"  # redirection (tests) : ne jamais écrire dans le fichier versionné


def trials_path(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get(ENV_PATH) or TRIALS_PATH)


def _clean(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_clean(v) for v in x]
    if hasattr(x, "item"):  # scalaires numpy
        x = x.item()
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)  # JSON strict : NaN -> null
    return x


def log_trial(
    etape: str,
    parametres: Mapping[str, Any],
    saisons: Mapping[str, Iterable[str]] | Iterable[str],
    metriques: Mapping[str, Any],
    version: str = "v1.1",
    reconstitue: bool = False,
    note: str | None = None,
    path: str | Path | None = None,
    horodatage: str | None = None,
) -> dict[str, Any]:
    """Ajoute une ligne au journal (append-only) et la renvoie."""
    if "2526" in json.dumps(_clean(saisons)) and etape != "holdout":
        raise ValueError("2526 est grillée : elle ne sert à aucun réglage ni aucune validation")
    row = {
        "horodatage": horodatage or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": version,
        "etape": etape,
        "parametres": _clean(parametres),
        "saisons": _clean(saisons),
        "metriques": _clean(metriques),
        "reconstitue": bool(reconstitue),
    }
    if note:
        row["note"] = note
    p = trials_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")
    log.debug("essai journalisé : %s %s", etape, row["parametres"])
    return row


def load_trials(path: str | Path | None = None) -> list[dict[str, Any]]:
    p = trials_path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_trials(
    etapes: Iterable[str] | str | None = None,
    version: str | None = None,
    include_reconstitue: bool = True,
    path: str | Path | None = None,
) -> int:
    """Nombre d'essais journalisés (filtres optionnels : étape(s), version, reconstitués ou non).

    Pour une correction de tests multiples (Bonferroni/Holm), compter TOUTES les configurations
    évaluées sur les saisons concernées, v1 reconstituée comprise (``include_reconstitue=True``).
    Les lignes « rapport » / « holdout » (lectures finales, sans choix) ne sont pas des essais de
    sélection : les exclure avec ``etapes=``.
    """
    want = {etapes} if isinstance(etapes, str) else (set(etapes) if etapes is not None else None)
    n = 0
    for r in load_trials(path):
        if want is not None and r["etape"] not in want:
            continue
        if version is not None and r.get("version") != version:
            continue
        if not include_reconstitue and r.get("reconstitue"):
            continue
        n += 1
    return n
