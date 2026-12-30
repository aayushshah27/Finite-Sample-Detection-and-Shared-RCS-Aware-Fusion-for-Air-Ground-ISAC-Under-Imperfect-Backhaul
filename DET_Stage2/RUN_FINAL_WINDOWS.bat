@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title MAPRT Stage 2 V2 - Final Runner
set "PYTHON="
set "VENV_PY=.venv\Scripts\python.exe"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"

echo ============================================================
echo   MAPRT Air-Ground ISAC - Stage 2 V2
echo   Windows experiment launcher
echo ============================================================
echo.

if exist "%VENV_PY%" (
    set "PYTHON=%VENV_PY%"
    goto check_python
)

where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 --version >nul 2>nul
    if not errorlevel 1 (
        echo Creating virtual environment with Python 3.12...
        py -3.12 -m venv .venv
        if errorlevel 1 goto failed
        set "PYTHON=%VENV_PY%"
        goto install_deps
    )
)

where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3,12) else 1)" >nul 2>nul
    if not errorlevel 1 (
        echo Creating virtual environment with Python 3.12...
        python -m venv .venv
        if errorlevel 1 goto failed
        set "PYTHON=%VENV_PY%"
        goto install_deps
    )
)

echo ERROR: Python 3.12 was not found.
echo Install Python 3.12 from https://www.python.org/downloads/
goto failed

:install_deps
echo.
echo Installing pinned Stage 2 dependencies...
"%PYTHON%" -m pip install --upgrade pip
if errorlevel 1 goto failed
"%PYTHON%" -m pip install -r requirements-lock-tested.txt
if errorlevel 1 goto failed
goto check_python

:check_python
echo.
"%PYTHON%" -c "import sys; print('Using Python', sys.version.split()[0]); raise SystemExit(0 if sys.version_info[:2] == (3,12) else 1)"
if errorlevel 1 (
    echo ERROR: The existing .venv is not Python 3.12.
    echo Delete DET_Stage2\.venv and run this launcher again.
    goto failed
)

echo.
echo Select an action:
echo   1. Quick experiment (recommended first run)
echo   2. Full experiment (longer validation run)
echo   3. Run tests only
echo   4. Exit
echo.
set "CHOICE="
set /p "CHOICE=Enter 1, 2, 3 or 4: "
if "%CHOICE%"=="1" goto quick
if "%CHOICE%"=="2" goto full
if "%CHOICE%"=="3" goto tests
if "%CHOICE%"=="4" goto finished
echo Invalid choice.
goto failed

:quick
echo.
echo Running QUICK profile...
echo Output: results_runs\quick
"%PYTHON%" -m pytest -q
if errorlevel 1 goto failed
"%PYTHON%" run_experiments.py --output results_runs\quick
if errorlevel 1 goto failed
echo.
echo QUICK profile completed. Open results_runs\quick\RUN_SUMMARY.md
goto success

:full
echo.
echo Running FULL profile. This can take considerably longer.
echo Output: results_runs\full
"%PYTHON%" -m pytest -q
if errorlevel 1 goto failed
"%PYTHON%" run_experiments.py --full --output results_runs\full
if errorlevel 1 goto failed
echo.
echo FULL profile completed. Open results_runs\full\RUN_SUMMARY.md
goto success

:tests
echo.
echo Running Stage 2 test suite...
"%PYTHON%" -m pytest -q
if errorlevel 1 goto failed
echo.
echo All tests passed.
goto success

:success
echo.
echo ============================================================
echo Completed successfully. Existing results folder was not overwritten.
echo ============================================================
pause
exit /b 0

:finished
echo Exiting without running an experiment.
exit /b 0

:failed
echo.
echo ============================================================
echo RUN FAILED. Read the error above before using any results.
echo ============================================================
pause
exit /b 1
