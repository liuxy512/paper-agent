@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing project environment .venv
  pause
  exit /b 1
)
echo NACC work orders - http://127.0.0.1:8766/
".venv\Scripts\python.exe" -X utf8 -m business_agent serve
if errorlevel 1 pause
