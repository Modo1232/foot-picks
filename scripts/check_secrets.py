"""Échoue si un fichier suivi par git contient une clé d'API non vide.

Usage : python scripts/check_secrets.py            (tous les fichiers suivis)
        python scripts/check_secrets.py --staged   (fichiers indexés, pour le hook pre-commit)
Détecte (objection 25) : ``NOM_MAJUSCULE_KEY=valeur`` ET les clés passées dans une URL ou une chaîne
(``apiKey=``, ``api_key=``, ``api_token=`` (Sportmonks), ``key=`` suivis d'au moins 16 caractères alphanumériques) ET les jetons de bot
Telegram (``[0-9]{8,10}:[A-Za-z0-9_-]{35}``, seuls ou dans une URL ``/bot<jeton>/``).
Hors d'un dépôt git (ou sans git) : repli sur un parcours des fichiers du projet (``.gitignore``
simplifié respecté : ``.env``, ``/data/``, ``logs/``…).
Les valeurs trouvées ne sont jamais affichées (pas même un préfixe).
Une ligne qui contient ``check-secrets: ignore`` (valeur factice d'un test) est ignorée.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# NOM_EN_MAJUSCULES contenant KEY/TOKEN/SECRET/PASSWORD = valeur non vide
ASSIGN = re.compile(
    r"""^\s*(?:export\s+)?([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*)[ \t]*[=:][ \t]*["']?([^\s"'#]+)""",
    re.MULTILINE,
)
NAME_REF = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$")
TOKEN = re.compile(r"^[A-Za-z0-9_\-\.]{8,}$")
# clé dans une URL / une chaîne : apiKey=…, api_key=…, api_token=… (Sportmonks), key=… (≥ 16 caractères alphanumériques)
URL_KEY = re.compile(r"(?i)(?<![A-Za-z0-9_])(api[_-]?key|api[_-]?token|key)=([A-Za-z0-9]{16,})")
# jeton de bot Telegram : <8 à 10 chiffres>:<35 caractères>, n'importe où (URL api.telegram.org/bot<jeton>/…)
TELEGRAM_TOKEN = re.compile(r"(?<![0-9])(\d{8,10}:[A-Za-z0-9_-]{35})(?![A-Za-z0-9_-])")
PLACEHOLDERS = {"", "xxx", "changeme", "your_key_here", "<your-key>", "${{", "none", "null"}
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pkl", ".sqlite", ".ipynb_checkpoints", ".pyc", ".parquet", ".zip",
                 ".gz", ".pdf", ".joblib", ".npy", ".npz", ".lgb", ".txt.gz"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "node_modules", ".mypy_cache"}
IGNORE_PRAGMA = "check-secrets: ignore"
MAX_BYTES = 5_000_000


def _gitignore_patterns(root: Path) -> list[str]:
    p = root / ".gitignore"
    if not p.exists():
        return [".env"]
    pats = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()]
    return [x for x in pats if x and not x.startswith(("#", "!"))]


def _ignored(rel: str, is_dir: bool, pats: list[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    for pat in pats:
        dir_only = pat.endswith("/")
        pt = pat.rstrip("/")
        if dir_only and not is_dir:
            continue
        if pt.startswith("/"):
            if fnmatch.fnmatch(rel, pt[1:]):
                return True
        elif "/" in pt:
            if fnmatch.fnmatch(rel, pt):
                return True
        elif fnmatch.fnmatch(name, pt):
            return True
    return False


def walk_files(root: Path = ROOT) -> list[Path]:
    """Repli hors git : tous les fichiers du projet sauf ceux que .gitignore exclut (.env, /data/, logs/…)."""
    pats = _gitignore_patterns(root)
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not _ignored(rel_dir + d, True, pats)]
        for f in filenames:
            if not _ignored(rel_dir + f, False, pats):
                out.append(Path(dirpath) / f)
    return sorted(out)


def tracked_files(staged: bool, root: Path = ROOT) -> list[Path]:
    """Fichiers suivis par git ; sans git ou hors dépôt : parcours des fichiers (``walk_files``)."""
    cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"] if staged else ["git", "ls-files"]
    if shutil.which("git") is None:
        return walk_files(root)
    try:
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, OSError):
        return walk_files(root)
    return [root / p for p in r.stdout.splitlines() if p]


def mask(v: str) -> str:
    """Jamais de préfixe : seule la longueur est indiquée."""
    return f"*** ({len(v)} car.)"


def scan_text(text: str) -> list[tuple[str, str]]:
    hits = []
    for name, value in URL_KEY.findall(text):
        hits.append((name, value))
    for value in TELEGRAM_TOKEN.findall(text):
        hits.append(("TELEGRAM_BOT_TOKEN", value))
    for name, value in ASSIGN.findall(text):
        v = value.strip()
        if v.lower() in PLACEHOLDERS or v.startswith(("${", "$", "os.environ", "<")):
            continue
        if NAME_REF.match(v):  # référence à un nom de variable (KEY_NAME = "API_FOOTBALL_KEY")
            continue
        if not TOKEN.match(v):  # du code (KEYS = {...}, f(...)) plutôt qu'une valeur de clé
            continue
        hits.append((name, v))
    return hits


def scan(files: list[Path], root: Path = ROOT) -> list[tuple[str, str, str]]:
    found = []
    for f in files:
        if f.suffix in SKIP_SUFFIXES or not f.is_file():
            continue
        try:
            if f.stat().st_size > MAX_BYTES:
                continue
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        text = "\n".join(ln for ln in text.splitlines() if IGNORE_PRAGMA not in ln)
        for name, v in scan_text(text):
            try:
                rel = str(f.relative_to(root))
            except ValueError:
                rel = str(f)
            found.append((rel, name, mask(v)))
    return found


def main() -> int:
    found = scan(tracked_files("--staged" in sys.argv))
    for path, name, masked in found:
        print(f"CLÉ DÉTECTÉE : {path} : {name}={masked}", file=sys.stderr)
    if found:
        print("Commit refusé : mettez les clés dans .env (ignoré par git), jamais dans un fichier suivi.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
