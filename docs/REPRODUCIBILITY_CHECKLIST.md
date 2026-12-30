# Reproducibility checklist

- [ ] Use the Python version stated in the chosen environment file.
- [ ] Install the pinned dependencies for that environment.
- [ ] Run `pytest -q` from `DET_Stage2/`.
- [ ] Run `python run_experiments.py --output results_quick` and preserve the generated JSON and summary.
- [ ] Run `python run_experiments.py --full --output results_full` for multi-seed / high-trial validation.
- [ ] Preserve the seed, profile, runtime, package versions, solver versions, and machine information in the result metadata.
- [ ] Recompute all paper tables from the exact JSON associated with the paper release.
- [ ] Keep point estimates and confidence intervals separate in all false-alarm claims.
- [ ] Record the exact AP/user coordinates, search grid, antenna counts, channel gain, and noise normalization.
- [ ] Tag the source snapshot used to produce the manuscript and figures.
