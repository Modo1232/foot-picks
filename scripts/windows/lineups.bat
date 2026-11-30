@echo off
rem foot-picks : relecture des cotes et compos (toutes les heures de 11h a 21h ; sort tout de suite si rien n'est en attente)
rem L'outil ne place JAMAIS de pari et ne se connecte a aucun bookmaker : vous misez vous-meme.
chcp 65001 >nul
cd /d "%~dp0..\.."
set PYTHONPATH=src
set PYTHONIOENCODING=utf-8
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
if not exist logs mkdir logs
%PY% -m footpicks budget --check lineups > logs\lineups_last.txt 2>&1
if errorlevel 3 (
  echo QUOTA : lineups refuse pour ne pas depasser le budget d'API. >> logs\lineups_last.txt
  type logs\lineups_last.txt >> logs\lineups.log
  type logs\lineups_last.txt
  exit /b 3
)
%PY% -m footpicks lineups %* >> logs\lineups_last.txt 2>&1
set RC=%errorlevel%
type logs\lineups_last.txt >> logs\lineups.log
type logs\lineups_last.txt
exit /b %RC%
