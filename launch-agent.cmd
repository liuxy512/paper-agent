@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
".venv\Scripts\python.exe" -X utf8 -m business_agent.launch_agent
if errorlevel 1 pause
