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
    assert cs.mask("abcdefghijkl") == "*** (12 car.)"  # pas même un préfixe (objection 20)


# --------------------------------------------------------------------------- objection 25 (valeurs FACTICES uniquement)
FAKE = "fake0fake1fake2fake3"


def test_detects_key_in_url_query():
    for txt in (f'u = "https://api.the-odds-api.com/v4/sports/x/odds?markets=h2h&apiKey={FAKE}"\n',
                f"GET /v4/odds?api_key={FAKE}&x=1\n", f"curl 'https://example.org/q?key={FAKE}'\n",
                f"requests.get(url, params={{'x': 1}})  # apikey={FAKE}\n"):
        assert cs.scan_text(txt), txt


def test_detects_sportmonks_api_token():
    """Sportmonks : ``api_token=`` dans une URL (valeur FACTICE) et SPORTMONKS_API_TOKEN=… sont détectés."""
    for txt in (f"https://api.sportmonks.com/v3/football/leagues?api_token={FAKE}\n",
                f"curl '/v3/football/fixtures?include=lineups&api_token={FAKE}'\n",
                f"SPORTMONKS_API_TOKEN={FAKE}\n"):
        assert cs.scan_text(txt), txt
    assert cs.scan_text("u = '/x?api_token=***'\n") == []
    assert cs.scan_text("SPORTMONKS_API_TOKEN=\nSPORTMONKS_API_TOKEN: ${{ secrets.SPORTMONKS_API_TOKEN }}\n") == []


def test_url_key_needs_16_alnum_chars():
    assert cs.scan_text("u = '/x?apiKey=short123'\n") == []
    assert cs.scan_text("monkey=fake0fake1fake2fake3\n") == []  # « key » doit être un mot entier
    assert cs.scan_text("u = '/x?apiKey=***'\n") == []           # valeur masquée dans un journal


def test_ignore_pragma_only_in_file_scan(tmp_path):
    f = tmp_path / "t.py"
    f.write_text(f'x = "?apiKey={FAKE}"  # check-secrets: ignore\ny = "?apiKey={FAKE}"\n', encoding="utf-8")
    assert len(cs.scan([f], root=tmp_path)) == 1


def test_works_outside_git_repo(tmp_path, monkeypatch):
    """Hors dépôt git : repli sur un parcours des fichiers ; .env et /data/ (gitignorés) sont sautés."""
    (tmp_path / ".gitignore").write_text("/data/\n.env\n__pycache__/\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "client.py").write_text(f'URL = "https://x.org/v4?apiKey={FAKE}"\n', encoding="utf-8")
    (tmp_path / "src" / "ok.py").write_text("print('rien')\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"ODDS_API_KEY={FAKE}\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "cache.json").write_text(f'{{"u": "?apiKey={FAKE}"}}', encoding="utf-8")
    files = cs.tracked_files(staged=False, root=tmp_path)  # pas de .git ici : git échoue -> parcours
    rel = sorted(p.relative_to(tmp_path).as_posix() for p in files)
    assert rel == [".gitignore", "src/client.py", "src/ok.py"]
    found = cs.scan(files, root=tmp_path)
    assert [(p, n) for p, n, _m in found] == [("src/client.py", "apiKey")]
    assert FAKE not in repr(found) and "fake" not in repr(found)  # jamais la valeur, pas même un préfixe
    monkeypatch.setattr(cs.shutil, "which", lambda name: None)    # git absent : même repli
    assert sorted(p.relative_to(tmp_path).as_posix() for p in cs.tracked_files(False, root=tmp_path)) == rel


def test_repository_scan_without_git_is_clean():
    assert cs.scan(cs.walk_files()) == []


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="pas de dépôt git")
def test_no_secret_in_tracked_files():
    assert cs.scan(cs.tracked_files(staged=False)) == []


def test_env_is_gitignored():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_ignores_code_assignments():
    assert cs.scan_text("KEYS = {\nAPI_KEY = get_key('X')\n") == []


def test_ignores_variable_name_references():
    assert cs.scan_text('KEY_NAME = "API_FOOTBALL_KEY"\n') == []
    assert cs.scan_text("ODDS_API_KEY=fake0fake1fake2\n") != []  # check-secrets: ignore


# --------------------------------------------------------------------------- jeton Telegram (valeur FACTICE évidente)
FAKE_TG = "123456789" + ":" + "FAKEfake" * 4 + "FAK"   # 9 chiffres : 35 caractères factices


def test_detects_telegram_token_alone_and_in_url():
    for txt in (f"jeton = '{FAKE_TG}'\n", f"https://api.telegram.org/bot{FAKE_TG}/sendMessage\n",
                f"TELEGRAM_BOT_TOKEN={FAKE_TG}\n", f"curl https://api.telegram.org/bot{FAKE_TG}/getUpdates"):
        hits = cs.scan_text(txt)
        assert hits and any(n == "TELEGRAM_BOT_TOKEN" for n, _v in hits), txt


def test_telegram_token_not_false_positive():
    assert cs.scan_text("TELEGRAM_BOT_TOKEN=\nTELEGRAM_CHAT_ID=\n") == []
    assert cs.scan_text("TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}\n") == []
    assert cs.scan_text("heure 20261201:" + "x" * 10 + "\n") == []          # trop court
    assert cs.scan_text("https://api.telegram.org/bot***/sendMessage\n") == []  # jeton masqué


def test_telegram_token_value_never_printed(tmp_path):
    f = tmp_path / "fuite.py"
    f.write_text(f'URL = "https://api.telegram.org/bot{FAKE_TG}/sendMessage"\n', encoding="utf-8")
    found = cs.scan([f], root=tmp_path)
    assert found and "FAKE" not in repr(found) and "123456789" not in repr(found)
