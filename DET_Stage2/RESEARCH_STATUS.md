# Stage 2 V2 status and remaining research milestones

## Resolved in V2

1. **Optimization & AO monotonicity**: Fixed SCA O(1) coordinate scaling, enforced trust-region bounds, removed stale-`W` rejection in AO backtracking, separated `cov[0]` radar covariance extraction, and verified `sensing_only >= joint >= separated >= active` across tested QoS targets.
2. **Localization & multi-target resolution**: Added SNR-weighted MAPRT & marginal LLR scoring, Bayesian `GridPosterior` closed-loop filtering, Projected Block OMP with coordinate swap & backward pruning, wide-area surveillance beamforming, and closer / power-imbalanced stress tests.
3. **Unified moving-waveform experiment**: Coupled raw transmitted waveforms `X = W S`, changing target geometry, 3D bistatic Doppler across all `J+1` sensors, AR(1) RCS, space-velocity bank detection, 4D Kalman tracking, and online UAV AO replanning.
4. **Correlated shared-RCS & erasure-aware fusion**: Replaced independence assumption with exact Gauss-Laguerre quadrature over `|epsilon|^2 ~ Exp(1)` and added explicit 3-symbol `{0, 1, E}` erasure handling.
5. **Automated tests**: 20/20 unit & integration tests passing in `tests/test_research.py`.

## Remaining milestones before journal/conference publication

1. Independently review the conditional-vs-marginal Theorem 1 discrepancy with the mentor and literature before claiming a formal paper correction.
2. Obtain original paper AP/user RNG coordinates and numeric `eps2` if exact point-by-point reproduction of Figs. 2–4 is required; run `--full` multi-seed sweep (`python run_experiments.py --full --output results_full`).
3. Extend elevation-only ULAs to 2D planar arrays or delay/TOA measurements to eliminate intrinsic range/elevation-cone ambiguities in multi-target scenes.
4. Replace sampled worst-case target cells with continuous-region S-procedure or Lipschitz uncertainty guarantees.
5. Port the validated V2 Python AO+SCA+SDR pipeline to MATLAB/CVX if a pure MATLAB deliverable is required (the updated `maprt_cvx_beamforming.m` in `Project/maprt_agisac_sim_v2` adds QoS verification on randomized `w0`).
