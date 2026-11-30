# MAPRT Air-Ground ISAC: Finite-Sample Detection and Shared-RCS-Aware Fusion

Code, results and paper for **"Finite-Sample Detection and Shared-RCS-Aware Fusion for Air-Ground ISAC Under Imperfect Backhaul"**
(Shah Aayush Simitkumar and Anirudh R Rao, IIIT Bangalore, under the supervision of Prof. Priyanka Das).

The work builds on the MAPRT air-ground ISAC architecture of Xu *et al.*:
- L. Xu, W. Xia, Y. Zhu, Q. Zhu, W. Feng, "MAPRT detector-based collaborative target detection in air-ground ISAC systems," *IEEE GLOBECOM*, 2025, pp. 6334-6339.
- L. Xu, W. Xia, Y. Zhu, Q. Zhu, W. Feng, "MAPRT detector-based air-ground ISAC systems: Joint UAV placement and precoding," *IEEE J. Sel. Areas Commun.*, vol. 44, pp. 578-591, 2026, doi:10.1109/JSAC.2025.3610423.

All results are **simulation-based** on stated synthetic models and are a qualitative analogue of the published baseline, not an exact reproduction.

## Repository layout

| Folder | Contents |
|---|---|
| `DET_Stage2/` | Main package `det_stage2/`, experiment driver `run_experiments.py`, 20 unit tests, executed results in `results/` |
| `stage1_replication/` | Stage 1 replication of the baseline (Python, plus MATLAB/CVX files) and the Theorem 1 validation |
| `scripts/` | `theorem1_reconciliation.py` (journal vs Swerling-I laws), `quadrature_convergence.py` (Gauss-Laguerre check) |
| `paper/` | LaTeX source (`main.tex`, `figures/`) and the compiled PDF |
| `docs/` | Presentation (`.pptx`) and `Code_to_Paper_Map.xlsx` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd DET_Stage2
pytest -q                                   # 20 unit tests
python run_experiments.py --output results  # quick profile (about one minute)
python run_experiments.py --full --output results_full   # 50,000-trial profile (much longer)
cd ..

python scripts/theorem1_reconciliation.py   # three detection-probability laws vs Monte Carlo
python scripts/quadrature_convergence.py    # Gauss-Laguerre node-count check
```

Seed: `20261102`. The recorded run used Python 3.14.7 (see `DET_Stage2/results/results.json`); the code requires Python 3.10 or newer and the tests were also checked on Python 3.12. `DET_Stage2/requirements-lock-tested.txt` lists the exact package versions of the executed run. A Colab notebook is in `DET_Stage2/START_COLAB.ipynb`.

## Paper to code map

| Paper item | File | Main functions / classes |
|---|---|---|
| Scenario, steering, rates (Eqs. 1-2) | `det_stage2/model.py` | `Scenario`, `Bj`, `rate_k`, `all_rates` |
| MAPRT/GLRT audit (Eqs. 3-4, Prop. 1), Table I | `det_stage2/detection.py` | `map_statistic`, `threshold`, `pd_exact`, `pd_paper`, `pd_conditional`, `finite_waveform_energy`, `binomial_interval` |
| AO + SDR + SCA baseline (Fig. 1) | `det_stage2/optimization.py` | `beamform`, `sca_candidate`, `alternating_optimize`, `feasible` |
| Whitening and search (Eqs. 6-7), Table II, Fig. 4 | `det_stage2/localization.py` | `SearchModel`, `GridPosterior`, `uncertainty_cells` |
| Projected block OMP (Eq. 9) | `det_stage2/localization.py` | `multitarget`, `_projected_step_scores` |
| Bistatic Doppler (Eq. 10), Kalman loop, Fig. 5 | `det_stage2/mobility.py`, `localization.py` | `bistatic_doppler_hz`, `_SpaceVelocityBank`, `joint_moving_waveform_experiment`, `PositionTracker` |
| Ternary erasure channel (Eq. 11) | `det_stage2/fusion.py` | `delivered_ternary_probs`, `ternary_distribution` |
| Shared-RCS NP fusion (Eqs. 12-13), Table III, Fig. 6 | `det_stage2/fusion.py` | `shared_rcs_joint_probs`, `design_shared_rcs_fusion`, `design_erasure_fusion`, `design_fusion` |
| LP vs SDR scaling, Table IV | `det_stage2/optimization.py` | `beamform_light` vs `beamform` |

The study functions in `run_experiments.py` (`detector_study`, `baseline_study`, `search_study`, `multitarget_study`, `mobility_study`, `fusion_study`, `scaling_study`) produce the corresponding tables and figures. See `docs/Code_to_Paper_Map.xlsx` for the full spreadsheet, including a test-to-claim map.

## Operating points

Different experiments use different reflection-power settings: Stage 2 extensions use epsilon^2 = 5000 (20000 in stress tests), the Stage 1 sweep uses epsilon^2 = 1500 with seed 0, and the journal paper uses epsilon^2 = 200 with random AP/user positions. Compare trends across them, not absolute values.

## Known limitations

Synthetic propagation, clutter, backhaul and mobility models; a finite search grid; a greedy multi-target extractor that degrades for close targets; a single simulated trajectory for the tracking result; false-alarm intervals whose upper limits slightly exceed the 0.01 design target; and a fixed-direction LP that restricts the beamforming design space. See Section VII of the paper.

## License

MIT. See `LICENSE`. Check your institution's policy before making the repository public.
