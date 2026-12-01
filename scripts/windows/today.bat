@echo off
rem foot-picks : propositions du jour (mardi et vendredi, 13h05 heure de Paris, apres le releve de 12h a Londres)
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
%PY% -m footpicks budget --check today > logs\today_last.txt 2>&1
if errorlevel 3 (
  echo QUOTA : today refuse pour ne pas depasser le budget d'API. >> logs\today_last.txt
  type logs\today_last.txt >> logs\today.log
  type logs\today_last.txt
  exit /b 3
)
rem reponses Telegram (/pris, /passe, /statut) : jamais bloquant
if "%TG%"=="--telegram" %PY% -m footpicks telegram poll >> logs\today_last.txt 2>&1
%PY% -m footpicks settle %TG% >> logs\today_last.txt 2>&1
%PY% -m footpicks today %TG% %* >> logs\today_last.txt 2>&1
set RC=%errorlevel%
type logs\today_last.txt >> logs\today.log
type logs\today_last.txt
exit /b %RC%
