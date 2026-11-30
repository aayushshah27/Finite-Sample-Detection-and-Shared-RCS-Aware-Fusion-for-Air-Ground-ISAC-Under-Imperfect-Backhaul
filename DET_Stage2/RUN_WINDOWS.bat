@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if exist .venv\Scripts\python.exe goto run
where py >nul 2>nul && (py -m venv .venv & goto install)
where python >nul 2>nul && (python -m venv .venv & goto install)
if exist "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" ("%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" -m venv .venv & goto install)
echo Python not found.
goto fail
:install
if errorlevel 1 goto fail
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto fail
:run
.venv\Scripts\python -m pytest -q
if errorlevel 1 goto fail
.venv\Scripts\python run_experiments.py
if errorlevel 1 goto fail
echo Done. Open results\RUN_SUMMARY.md and results\results.json.
pause
exit /b 0
:fail
echo Run failed. Read the error above; do not present incomplete results.
pause
exit /b 1
