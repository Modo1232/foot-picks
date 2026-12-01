@echo off
rem foot-picks : reglement des paris (le soir, vers 23h30)
rem L'outil ne place JAMAIS de pari et ne se connecte a aucun bookmaker : vous misez vous-meme.
rem Telegram : TG=--telegram envoie le resultat sur Telegram (TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_ID dans .env,
rem voir docs\TELEGRAM.md). Mettre "set TG=--no-telegram" pour ne rien envoyer.
chcp 65001 >nul
cd /d "%~dp0..\.."
set PYTHONPATH=src
set PYTHONIOENCODING=utf-8
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
if not defined TG set TG=--telegram
if not exist logs mkdir logs
%PY% -m footpicks budget --check settle > logs\settle_last.txt 2>&1
if errorlevel 3 (
  echo QUOTA : settle refuse pour ne pas depasser le budget d'API. >> logs\settle_last.txt
  type logs\settle_last.txt >> logs\settle.log
  type logs\settle_last.txt
  exit /b 3
)
%PY% -m footpicks settle %TG% %* >> logs\settle_last.txt 2>&1
set RC=%errorlevel%
type logs\settle_last.txt >> logs\settle.log
type logs\settle_last.txt
exit /b %RC%
