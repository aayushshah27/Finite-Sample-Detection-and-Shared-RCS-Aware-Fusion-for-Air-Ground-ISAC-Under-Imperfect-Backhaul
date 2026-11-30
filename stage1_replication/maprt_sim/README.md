# MAPRT / AG-ISAC Stage 1 V2 Simulation Package

Improvised V2 baseline companion to Xu et al., *MAPRT Detector-Based Collaborative Target Detection in Air-Ground ISAC Systems*, GLOBECOM 2025.

## Genuine bugs fixed from Stage 1 V1

1. **Transmit steering conjugation bug (`optimization.py`, `theorem1_validation.py`)**:
   V1 initialized `w0` along `a0.conj()` even though the radar echo gain is `a0^H W` (requiring `w0` aligned with `a0`). Aligning with `a0` restores full transmit array gain.
2. **Separated radar benchmark bug (`benchmarks.py`, `optimization.py`, `run_sweep.py`)**:
   V1 evaluated `G_of(W, Bj, L)` over ALL columns `[w0, w1, ..., wK]` for Separated Radar, illegally reusing communication precoders for sensing. V2 restricts sensing energy strictly to `W[:, :1]`.
3. **Solver upgrade (`optimization.py`)**:
   Replaces the all-or-nothing SLSQP/1D-line-search substitution with the paper's native **CVXPY SDR + LP-refit + 2D local-region SCA + AO** pipeline when `cvxpy` is available (retaining fixed SLSQP as fallback), and removes silent infeasible fallbacks.
4. **Detector documentation fix (`detector.py`)**:
   Clarifies that exact finite-$L$ Swerling-I MAPRT ($r\,\chi^2_2$, mean $2r$) and Theorem 1's $\chi^2_2(2(r+1))$ (mean $2r+4$) do not have matching means, while retaining both `pd_maprt` (paper Eq. 14) and `pd_glrt` (exact law) for comparison.
5. **MATLAB feasibility check (`maprt_cvx_beamforming.m`)**:
   Verifies original user QoS constraints $R_k \ge \Gamma_k$ on every randomized $w_0$ candidate before returning `W_out`.

## How to run

Double-click `RUN_WINDOWS.bat` inside `maprt_sim/`, or run:
```powershell
..\..\..\DET_Stage2_Implementation_v2\DET_Stage2\.venv\Scripts\python.exe theorem1_validation.py
..\..\..\DET_Stage2_Implementation_v2\DET_Stage2\.venv\Scripts\python.exe run_sweep.py
..\..\..\DET_Stage2_Implementation_v2\DET_Stage2\.venv\Scripts\python.exe make_figures.py
```
