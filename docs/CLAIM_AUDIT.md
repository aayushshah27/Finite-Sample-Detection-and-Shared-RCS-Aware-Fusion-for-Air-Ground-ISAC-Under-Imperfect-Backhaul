# Claim audit for the current manuscript

## Claims supported by the recorded quick profile

- Stage 2 baseline local-PD ordering at the tested settings: sensing-only > joint > separated > active.
- Bayesian grid-posterior error on the reported four-step seeded trajectory: 12.03 m to 5.49 m. This is one trajectory, not a population guarantee.
- Moving-target tracking RMSE on the reported trajectory: 28.21 m fixed UAV versus 14.37 m adaptive replanning.
- Under severe backhaul, the naive rule's measured global PFA is 0.0689, while the link/RCS-aware rule's measured point estimate is 0.0095. Its 95% CI upper limit is 0.0116.
- Explicit erasure handling improves the reported shared-RCS PD from 0.2245 to 0.2523 in the severe setting.
- Fixed-direction LP timings are much lower than SDR timings in the listed single-run cases, but the feasible design spaces differ.

## Claims that must remain qualified

- The 48-node Gauss--Laguerre calculation is a numerical approximation to the integral; convergence against a 96-node reference is reported.
- The robust beamforming uncertainty set is sampled on a finite grid. It is not a continuous-space worst-case guarantee.
- Multi-target OMP is greedy and degrades for close targets.
- The tracking result is a single simulated trajectory.
- The baseline curves are qualitative analogues, not point-by-point reproduction of the published paper.
- The full multi-seed profile has not been reported in the current quick-run paper.

## Numerical provenance

The current archived result metadata records Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1, CVXPY 1.9.3, seed 20261102, quick profile, and runtime 56.912 s. The separate pinned compatibility file identifies Python 3.12.14; it should not be described as the exact environment that produced that JSON.
