"""Tâches planifiées (Windows et GitHub Actions) : quotas vérifiés, secrets jamais affichés, sortie
immédiate de lineups sans proposition en attente. Sans réseau."""
from __future__ import annotations

import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import yaml

from footpicks.config import ROOT

WIN = ROOT / "scripts" / "windows"
WF = ROOT / ".github" / "workflows" / "footpicks.yml"


def test_windows_scripts_check_quota_first():
    for name in ("today", "lineups", "settle", "report"):
        bat = (WIN / f"{name}.bat").read_bytes()
        assert b"\r\n" in bat
        txt = bat.decode("ascii")
        check = txt.index(f"budget --check {name}")
        assert "errorlevel 3" in txt and "exit /b 3" in txt
        assert check < txt.index(f"-m footpicks {name} %TG% %*")
        assert "if not defined TG set TG=--telegram" in txt
        for secret in ("ODDS_API_KEY", "API_FOOTBALL_KEY", "TELEGRAM_BOT_TOKEN=", "TELEGRAM_CHAT_ID="):
            assert secret not in txt
    doc = (WIN / "INSTALL_WINDOWS.md").read_text(encoding="utf-8")
    for s in (".env", "Ne commitez jamais", "pip install", "core.hooksPath .githooks", "schtasks", "Planificateur",
              "217 crédits/mois", "ODDS_API_KEY", "Secrets and variables"):
        assert s in doc, s


def test_workflow_secrets_quota_and_state():
    raw = WF.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)
    crons = [c["cron"] for c in wf[True]["schedule"]]
    assert crons == ["5 11,12 * * 2,5", "17 9-22 * * *", "35 21,22 * * *", "7 7 1 * *", "15 10,11 * * *"]
    steps = wf["jobs"]["run"]["steps"]
    names = [s.get("name", s.get("uses", "")) for s in steps]
    i_pending = next(i for i, n in enumerate(names) if "attente" in n)
    i_setup = next(i for i, n in enumerate(names) if "setup-python" in n)
    assert i_pending < i_setup  # la garde (attente, heure de Paris) passe avant toute installation
    assert "schedule_guard.py" in raw
    for k in ("ODDS_API_KEY", "API_FOOTBALL_KEY", "SPORTMONKS_API_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        assert f"secrets.{k}" in raw
    for line in raw.splitlines():
        if "secrets." in line and not line.strip().startswith("#"):
            assert line.strip().startswith(("ODDS_API_KEY:", "API_FOOTBALL_KEY:", "SPORTMONKS_API_TOKEN:",
                                            "TELEGRAM_BOT_TOKEN:", "TELEGRAM_CHAT_ID:")), line
    assert "echo $ODDS" not in raw and "echo ${{ secrets" not in raw and "echo $TELEGRAM" not in raw
    assert "budget --check" in raw and "footpicks-state" in raw
    assert wf["concurrency"]["group"] == "footpicks-state"
    opts = wf[True]["workflow_dispatch"]["inputs"]["command"]["options"]
    assert {"telegram-test", "telegram-whoami", "today", "poll-lineups", "settle", "report", "sportmonks-test"} <= set(opts)
    assert "python -m footpicks sportmonks test" in raw and "echo $SPORTMONKS" not in raw
    assert "--telegram" in raw and "upload-artifact" in raw


def test_pending_check_no_api(tmp_path):
    db = tmp_path / "s.sqlite"
    script = ROOT / "scripts" / "pending_check.py"
    out = subprocess.run([sys.executable, str(script), str(db)], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "pending=0"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE picks (status TEXT, result TEXT, lineup_checked_utc TEXT, kickoff_utc TEXT)")
    ko = (datetime.now(UTC) + timedelta(minutes=70)).strftime("%Y-%m-%dT%H:%M:%SZ")
    con.execute("INSERT INTO picks VALUES ('proposée', NULL, NULL, ?)", (ko,))
    con.execute("INSERT INTO picks VALUES ('annulée', NULL, NULL, ?)", (ko,))
    con.commit()
    con.close()
    out = subprocess.run([sys.executable, str(script), str(db)], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "pending=1"
