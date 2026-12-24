@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-perception\Scripts\python.exe"
if not exist "%PY%" (
    py -3.11 -m venv .venv-perception || goto failed
)
"%PY%" -m pip install -r environments\windows-runtime.txt || goto failed
"%PY%" -m pip check || goto failed
"%PY%" scripts\download_landmarker.py || goto failed
"%PY%" scripts\monitor.py --help || goto failed
echo Setup complete. Run run_marvel.cmd with the model bundle.
exit /b 0
:failed
echo Setup failed. See docs\RUN_MARVEL.md
pause
exit /b 1
