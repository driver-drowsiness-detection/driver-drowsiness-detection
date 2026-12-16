@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-cognition\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv-perception\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_marvel.cmd first.
    pause
    exit /b 1
)
if "%~1"=="" (
    "%PY%" scripts\monitor.py --open-report
) else (
    "%PY%" scripts\monitor.py %*
)
if errorlevel 1 (
    echo See docs\RUN_MARVEL.md for setup checks.
    pause
    exit /b 1
)
