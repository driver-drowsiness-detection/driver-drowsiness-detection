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
"%PY%" scripts\check_marvel.py --open
if errorlevel 1 (
    echo The offline check failed. See docs\RUN_MARVEL.md
    pause
    exit /b 1
)
