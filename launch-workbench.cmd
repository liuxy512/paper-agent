@echo off
setlocal
cd /d "%~dp0"

set "WORKBENCH_PYTHON=%~dp0.venv\Scripts\python.exe"
set "WORKBENCH_URL=http://127.0.0.1:8765/"
set "WORKBENCH_MODEL=qwen3:1.7b"
set "WORKBENCH_OLLAMA_TAGS=http://127.0.0.1:11434/api/tags"

if not exist "%WORKBENCH_PYTHON%" (
    echo Project Python environment was not found under .venv.
    goto failed
)

powershell.exe -NoProfile -Command ^
    "try { $state = Invoke-RestMethod ($env:WORKBENCH_URL + 'api/state') -TimeoutSec 2; if ($state.model_provider -eq 'ollama' -and $state.model -eq $env:WORKBENCH_MODEL) { exit 0 }; exit 2 } catch { exit 1 }"
if "%errorlevel%"=="2" (
    echo Port 8765 already hosts a workbench with different settings. Close it, then run this launcher again.
    goto failed
)
if not errorlevel 1 (
    start "" "%WORKBENCH_URL%"
    exit /b 0
)

echo Checking local Ollama and %WORKBENCH_MODEL%...
powershell.exe -NoProfile -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "try { $tags = Invoke-RestMethod $env:WORKBENCH_OLLAMA_TAGS -TimeoutSec 2 } catch {" ^
    "  $ollama = Get-Command ollama.exe; Start-Process -FilePath $ollama.Source -ArgumentList 'serve' -WindowStyle Hidden;" ^
    "  $deadline = (Get-Date).AddSeconds(20);" ^
    "  do { try { $tags = Invoke-RestMethod $env:WORKBENCH_OLLAMA_TAGS -TimeoutSec 2 } catch { Start-Sleep -Milliseconds 500 } } until ($tags -or (Get-Date) -ge $deadline)" ^
    "};" ^
    "if (-not $tags) { throw 'Ollama did not answer on port 11434.' };" ^
    "if ($env:WORKBENCH_MODEL -notin @($tags.models.name)) { throw ('Model missing. Run: ollama pull ' + $env:WORKBENCH_MODEL) }"
if errorlevel 1 goto failed

echo Starting the workbench at %WORKBENCH_URL%
start "" /b powershell.exe -NoProfile -Command ^
    "$deadline = (Get-Date).AddSeconds(45);" ^
    "do {" ^
    "  try { $state = Invoke-RestMethod ($env:WORKBENCH_URL + 'api/state') -TimeoutSec 2; if ($state.mode -eq 'agent' -and $state.model_provider -eq 'ollama' -and $state.model -eq $env:WORKBENCH_MODEL) { Start-Process $env:WORKBENCH_URL; exit } } catch {};" ^
    "  Start-Sleep -Milliseconds 500" ^
    "} until ((Get-Date) -ge $deadline)"
"%WORKBENCH_PYTHON%" -X utf8 -m paper_workbench --ollama-model "%WORKBENCH_MODEL%"
if errorlevel 1 goto failed
exit /b 0

:failed
pause
exit /b 1
