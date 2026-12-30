# Root README correction

The current root README says that `DET_Stage2/requirements-lock-tested.txt` lists the exact package versions of the recorded quick run. That statement is not supported by the files: the lock file identifies Python 3.12.14 and pins NumPy 2.3.5 / SciPy 1.17.0, while `results/results.json` records the quick run on Python 3.14.7 with NumPy 2.5.5 / SciPy 1.18.1 / CVXPY 1.9.3.

Replace the sentence:

> `DET_Stage2/requirements-lock-tested.txt` lists the exact package versions of the executed run.

with:

> `DET_Stage2/requirements-lock-tested.txt` records the pinned Python 3.12.14 compatibility/test environment. The archived quick-run metadata in `DET_Stage2/results/results.json` records a separate Python 3.14.7 execution environment and its NumPy, SciPy, and CVXPY versions.

This avoids claiming a full environment lock for a run whose complete solver/package freeze was not archived.
