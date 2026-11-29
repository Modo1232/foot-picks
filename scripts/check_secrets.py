"""Échoue si un fichier suivi par git contient une clé d'API non vide.

Usage : python scripts/check_secrets.py            (tous les fichiers suivis)
        python scripts/check_secrets.py --staged   (fichiers indexés, pour le hook pre-commit)
Les valeurs trouvées ne sont jamais affichées en entier (4 premiers caractères + « … »).
"""
from __future__ import annotations

import re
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
PLACEHOLDERS = {"", "xxx", "changeme", "your_key_here", "<your-key>", "${{", "none", "null"}
SKIP_SUFFIXES = {".png", ".jpg", ".pkl", ".sqlite", ".ipynb_checkpoints"}


def tracked_files(staged: bool) -> list[Path]:
    cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"] if staged else ["git", "ls-files"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.splitlines() if p]


def mask(v: str) -> str:
    return v[:4] + "…"


def scan_text(text: str) -> list[tuple[str, str]]:
    hits = []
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


def scan(files: list[Path]) -> list[tuple[str, str, str]]:
    found = []
    for f in files:
        if f.suffix in SKIP_SUFFIXES or not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, v in scan_text(text):
            found.append((str(f.relative_to(ROOT)), name, mask(v)))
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
