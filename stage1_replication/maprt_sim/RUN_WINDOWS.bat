@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set PY=..\..\..\DET_Stage2_Implementation_v2\DET_Stage2\.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
"%PY%" theorem1_validation.py
if errorlevel 1 goto fail
"%PY%" run_sweep.py
if errorlevel 1 goto fail
"%PY%" make_figures.py
if errorlevel 1 goto fail
echo Done. Figures and results\sweep.json updated.
pause
exit /b 0
:fail
echo Run failed.
pause
exit /b 1
