# Running MAPRT Stage 2 V2 on Windows

This guide explains how to run the Stage 2 V2 implementation on Windows 10/11. The launcher is designed for Windows Command Prompt and also works when started from File Explorer.

## 1. Requirements

- Windows 10 or Windows 11, 64-bit.
- Python **3.12.x**.
- Internet access for the first dependency installation.
- Enough free disk space for the virtual environment and generated results.

Install Python 3.12 from [python.org](https://www.python.org/downloads/). If the installer offers the Python Launcher, enable it.

## 2. Extract and open the project

1. Download or clone the repository.
2. Extract the archive if you downloaded a ZIP.
3. Open the **DET_Stage2** folder.
4. Confirm that it contains **run_experiments.py**, **requirements-lock-tested.txt**, the **det_stage2** folder, and **RUN_FINAL_WINDOWS.bat**.

## 3. Run the launcher

Double-click **RUN_FINAL_WINDOWS.bat**.

The first run creates a local **.venv** virtual environment and installs pinned dependencies from **requirements-lock-tested.txt**. This can take a few minutes.

The launcher then displays a menu:

- **1. Quick experiment:** runs the quick profile, suitable for checking that the pipeline works.
- **2. Full experiment:** runs the wider profile with more seeds, parameter settings and Monte Carlo trials. It can take substantially longer.
- **3. Run tests only:** runs the Stage 2 automated test suite without launching the research experiments.
- **4. Exit:** closes the launcher without running anything.

Choose an option by entering its number and pressing Enter.

## 4. Run from PowerShell instead

Open PowerShell in the **DET_Stage2** folder.

Create and activate the environment:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1

Install the pinned dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements-lock-tested.txt

Run the tests:

    python -m pytest -q

Run the quick profile:

    python run_experiments.py --output results_runs\quick

Run the full profile:

    python run_experiments.py --full --output results_runs\full

## 5. Where outputs are saved

The final launcher writes new experiments into separate folders:

- Quick profile: **results_runs\quick\**
- Full profile: **results_runs\full\**

Each completed run should contain **results.json**, **RUN_SUMMARY.md**, and generated PNG figures.

The original archived results in **results\** are not overwritten by the new launcher.

## 6. Check whether a run completed

A run is complete only when the command exits successfully and the output folder contains both **results.json** and **RUN_SUMMARY.md**.

If the launcher displays **RUN FAILED**, do not use partial output as a completed experiment. Read the error, fix the environment or dependency issue, and rerun.

## 7. Reproducibility notes

- The experiment runner currently uses a fixed seed. Record the profile, seed, Python version, package versions, solver versions and machine information when reporting results.
- The quick profile is intended for fast pipeline verification. It is not a substitute for the full profile or independent multi-seed validation.
- A successful test suite checks software behaviour; it does not prove the scientific model or all paper claims.
- Runtime depends on the CPU, solver versions, and installed numerical libraries.
- Do not compare runtime numbers from different machines as if they were controlled hardware benchmarks.

## 8. Troubleshooting

### Python 3.12 not found

Install Python 3.12.x and reopen Command Prompt or PowerShell. Check with:

    py -3.12 --version

### Existing .venv uses another Python version

Close the terminal, delete the **DET_Stage2\.venv** folder, and launch **RUN_FINAL_WINDOWS.bat** again. It will recreate the environment using Python 3.12.

### Dependency installation fails

Check the internet connection and retry:

    .\.venv\Scripts\python.exe -m pip install -r requirements-lock-tested.txt

### Tests fail

Do not proceed to report new results until the failure is understood. Keep the full terminal output for debugging.

### Solver or CVXPY errors

Check that the pinned requirements installed successfully. Stage 2 optimization experiments use CVXPY and supported conic solvers.

## 9. Important distinction

The launcher creates new run outputs under **results_runs**. It does not modify the archived baseline data under **results**. Keep both folders when comparing or documenting experiments.