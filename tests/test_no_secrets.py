"""Aucun fichier suivi par git ne doit contenir de clé d'API non vide."""
import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_secrets", ROOT / "scripts" / "check_secrets.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def test_detects_non_empty_key():
    assert cs.scan_text("API_FOOTBALL_KEY=abcd1234\nODDS_API_KEY=\n") == [("API_FOOTBALL_KEY", "abcd1234")]


def test_ignores_empty_and_placeholders():
    assert cs.scan_text("API_FOOTBALL_KEY=\nODDS_API_KEY=\nX_TOKEN=${{ secrets.X }}\n") == []


def test_mask_never_shows_full_key():
    assert cs.mask("abcdefghijkl") == "abcd…"


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="pas de dépôt git")
def test_no_secret_in_tracked_files():
    assert cs.scan(cs.tracked_files(staged=False)) == []


def test_env_is_gitignored():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_ignores_code_assignments():
    assert cs.scan_text("KEYS = {\nAPI_KEY = get_key('X')\n") == []


def test_ignores_variable_name_references():
    assert cs.scan_text('KEY_NAME = "API_FOOTBALL_KEY"\n') == []
    assert cs.scan_text("ODDS_API_KEY=fake0fake1fake2\n") != []
