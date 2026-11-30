@echo off
rem foot-picks : propositions du jour (a lancer le matin)
rem L'outil ne place JAMAIS de pari et ne se connecte a aucun bookmaker : vous misez vous-meme.
chcp 65001 >nul
cd /d "%~dp0..\.."
set PYTHONPATH=src
set PYTHONIOENCODING=utf-8
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
if not exist logs mkdir logs
%PY% -m footpicks budget --check today > logs\today_last.txt 2>&1
if errorlevel 3 (
  echo QUOTA : today refuse pour ne pas depasser le budget d'API. >> logs\today_last.txt
  type logs\today_last.txt >> logs\today.log
  type logs\today_last.txt
  exit /b 3
)
%PY% -m footpicks settle >> logs\today_last.txt 2>&1
%PY% -m footpicks today %* >> logs\today_last.txt 2>&1
set RC=%errorlevel%
type logs\today_last.txt >> logs\today.log
type logs\today_last.txt
exit /b %RC%
