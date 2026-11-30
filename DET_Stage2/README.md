# DET Stage 2 V2 — Improvised & Verified Research Implementation

Companion to Xu et al., *MAPRT Detector-Based Collaborative Target Detection in Air-Ground ISAC Systems*, GLOBECOM 2025, pp. 6334–6339, DOI: 10.1109/GLOBECOM59602.2025.11431851.

This V2 package resolves key numerical, algorithmic, and modeling flaws identified in Stage 2 V1 while preserving full compatibility and auditability.

## Quick start (Windows)

Double-click `DET_Stage2_Implementation_v2\DET_Stage2\RUN_WINDOWS.bat`, or run from PowerShell:

```powershell
cd DET_Stage2_Implementation_v2\DET_Stage2
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe run_experiments.py
```

For Google Colab, use `START_COLAB.ipynb`.

## Key V1 → V2 improvements

| Module | V1 limitation / bug | V2 fix & verified outcome |
|---|---|---|
| `det_stage2/optimization.py` | Over-tight Clarabel `1e-10` tolerances caused `optimal_inaccurate` and a 101 m trust-region jump despite `radius=10`; stale-`W` check blocked AO steps so `sensing_only (0.7509) < joint (0.7711)`; `separated` used `r - sum(wc wc^H)` instead of `cov[0]` | Calibrated `1e-6` Clarabel tolerances, O(1)-scaled SCA constraints with strict trust-region clamp, direct `beamform(qnew)` evaluation during AO backtracking, `cov[0]` radar covariance for `separated=True`, and zero-power user guard at $\Gamma=0$. Verified hierarchy: `sensing_only (0.9152) > joint (0.8368) > separated (0.8212) > active (0.7367)` at $\Gamma=0.2$. |
| `det_stage2/localization.py` | Unweighted normalized-dot search discarded per-sensor/cell SNR weights; greedy Block OMP omitted projected-atom re-normalization (`0.967/2` matched, `0.900` false candidates); single-shot argmax jumped 44.7 m in replanning | Exact SNR-weighted MAPRT (`SNR/(1+SNR)`) and marginal LLR scoring; Projected Block OMP with coordinate swap + leave-one-out pruning + wide-area beam (`1.425/2` matched, `0.475` false candidates); Bayesian `GridPosterior` loop reducing error monotonically (`12.03 -> 5.49 m`). |
| `det_stage2/mobility.py` | Doppler bank and Kalman position tracker were separate decoupled demos | Added 3D bistatic Doppler geometry + vectorized rank-1 `_SpaceVelocityBank` + `joint_moving_waveform_experiment` coupling raw `X=WS` waveforms, bistatic Doppler, AR(1) RCS, 4D Kalman pos+vel tracking, and online AO replanning (`14.37 m` vs `28.21 m` fixed-UAV RMSE). |
| `det_stage2/fusion.py` | Independent-RCS fusion degraded under shared RCS; lost/late packets silently collapsed to `0` | Exact Gauss-Laguerre marginalized shared-RCS NP fusion + 3-symbol `{0,1,E}` erasure channel (`0.5883` mild / `0.2523` severe PD vs `0.5686` / `0.2245` V1, holding global PFA $\le 0.0095$). |
| `tests/test_research.py` | 17 tests | Expanded to 20 tests covering trust-region enforcement, `sensing_only >= joint`, `GridPosterior`, `_SpaceVelocityBank`, shared-RCS quadrature, and ternary erasure Monte Carlo (`20 passed`). |

## Files

- `det_stage2/model.py`: paper geometry, array/channel definitions, and communication rates.
- `det_stage2/detection.py`: exact/paper/conditional laws, empirical calibration, Clopper-Pearson intervals.
- `det_stage2/optimization.py`: normalized SDR, rank-one recovery, O(1)-scaled SCA/AO, fast LP comparator.
- `det_stage2/localization.py`: MAPRT/MLR/GLRT search, projected block OMP, Bayesian `GridPosterior`, `PositionTracker`.
- `det_stage2/mobility.py`: temporal Doppler bank, bistatic 3D Doppler, unified moving-waveform closed loop.
- `det_stage2/fusion.py`: independent-link, shared-RCS marginalized, and 3-symbol erasure NP fusion.
- `run_experiments.py` & `det_stage2/reporting.py`: repeatable experiments and automated reporting.
- `results/`: executed `results.json`, `RUN_SUMMARY.md`, `test_results.txt`, and PNG figures.
