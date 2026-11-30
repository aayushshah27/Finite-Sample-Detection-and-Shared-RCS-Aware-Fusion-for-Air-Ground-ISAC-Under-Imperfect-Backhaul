# Executed Stage 2 V2 results

Profile: **quick**. Seed: 20261102. Runtime: 56.9 s on the execution host.

## Extension 1 — robust localization (MAPRT vs. GLRT cell scoring + Bayesian replanning)

| INR | Whitening | Mode | Detection PD (95% CI) | Global PFA (95% CI) | RMSE (m) | Within 15 m |
|---:|---|---|---|---:|---:|---|
| 0 | oracle | maprt | 0.9017 [0.8750, 0.9243] | 0.0083 [0.0027, 0.0193] | 28.05 | 0.3817 [0.3426, 0.4219] |
| 0 | oracle | glrt | 0.9183 [0.8935, 0.9390] | 0.0217 [0.0116, 0.0368] | 30.40 | 0.3300 [0.2925, 0.3692] |
| 0 | estimated | maprt | 0.8883 [0.8604, 0.9124] | 0.0050 [0.0010, 0.0145] | 26.97 | 0.3750 [0.3361, 0.4151] |
| 0 | unaware | maprt | 0.8917 [0.8640, 0.9154] | 0.0033 [0.0004, 0.0120] | 28.35 | 0.3750 [0.3361, 0.4151] |
| 10 | oracle | maprt | 0.8967 [0.8695, 0.9199] | 0.0217 [0.0116, 0.0368] | 29.36 | 0.3533 [0.3151, 0.3931] |
| 10 | estimated | maprt | 0.8733 [0.8440, 0.8989] | 0.0133 [0.0058, 0.0261] | 28.18 | 0.3317 [0.2941, 0.3709] |
| 10 | unaware | maprt | 0.8100 [0.7763, 0.8406] | 0.0067 [0.0018, 0.0170] | 34.47 | 0.2083 [0.1765, 0.2431] |
| 100 | oracle | maprt | 0.8950 [0.8677, 0.9184] | 0.0133 [0.0058, 0.0261] | 28.60 | 0.3650 [0.3264, 0.4049] |
| 100 | oracle | glrt | 0.8850 [0.8567, 0.9094] | 0.0117 [0.0047, 0.0239] | 31.86 | 0.2767 [0.2412, 0.3143] |
| 100 | estimated | maprt | 0.8950 [0.8677, 0.9184] | 0.0133 [0.0058, 0.0261] | 29.21 | 0.3883 [0.3491, 0.4286] |
| 100 | unaware | maprt | 0.4100 [0.3703, 0.4506] | 0.0083 [0.0027, 0.0193] | 38.60 | 0.0533 [0.0368, 0.0745] |

Closed-loop Bayesian GridPosterior replanning:

| Step | Detected | Raw meas (m) | Posterior mean (m) | Posterior err (m) | UAV pos (m) |
|---:|---|---|---|---|---|
| 0 | True | [120.0, 80.0] | [120.0, 83.4] | 12.03 | [138.6, 124.3] |
| 1 | True | [110.0, 80.0] | [117.9, 81.4] | 11.69 | [124.4, 109.3] |
| 2 | True | [100.0, 100.0] | [105.4, 95.2] | 6.97 | [116.3, 99.5] |
| 3 | True | [110.0, 90.0] | [105.1, 92.4] | 5.49 | [115.1, 95.6] |

| Beam design | Mean held-out local PD | Worst held-out local PD |
|---|---:|---:|
| nominal | 0.7509 | 0.6020 |
| mean | 0.7507 | 0.5962 |
| worst | 0.7380 | 0.6498 |

## Extension 2 — finite-L detector, projected multi-target OMP, and unified moving-waveform tracking

| Snapshots | Total SNR | Measured PD (95% CI) | Waveform-conditioned PD | Paper formula |
|---:|---:|---|---:|---:|
| 30 | 0.1 | 0.0149 [0.0126, 0.0175] | 0.0152 | 0.0948 |
| 30 | 1 | 0.0995 [0.0937, 0.1055] | 0.1001 | 0.2039 |
| 30 | 10 | 0.6530 [0.6436, 0.6623] | 0.6522 | 0.9632 |

Multi-target (separated `[80,80]` & `[120,120]`, 80 trials): mean matched within 15 m = **1.425 of 2**, mean unmatched false candidates = **0.475**, global H0 FA = 0.0000 [0.0000, 0.0451].
- Closer targets (`[85,95]` & `[115,105]`): matched = **0.575 of 2**, unmatched = **1.038**.
- Power-imbalanced (`1.0 : 0.5`): matched = **1.300 of 2**, unmatched = **0.425**.

| Doppler (Hz), corr=1 | Stationary detector PD | Doppler-bank PD |
|---:|---:|---:|
| 0 | 0.6515 | 0.5114 |
| 50 | 0.0422 | 0.5204 |
| 125 | 0.0115 | 0.5064 |
| 137 | 0.0097 | 0.4479 |

Unified raw-waveform moving-target experiment (target v=[4.0, 2.0] m/s, fc=3.0 GHz):
- Adaptive replanning: bank PD = 1.000, zero-Doppler PD = 1.000, tracking RMSE = **14.37 m**.
- Fixed UAV comparator: bank PD = 1.000, zero-Doppler PD = 1.000, tracking RMSE = **28.21 m**.

## Extension 3 — backhaul-aware, shared-RCS, and erasure-aware fusion + scaling

| Bit error / loss / delay (s) | Shared-RCS PFA (95% CI) | Naive PFA (95% CI) | V1 Indep-rule PD (shared RCS) | V2 Shared-RCS PD | V2 Shared+Erasure PD |
|---|---|---|---|---:|---:|
| 0 / 0 / 0 | 0.0089 [0.0072, 0.0109] | 0.0087 [0.0070, 0.0107] | 0.6625 | 0.6654 | 0.6639 |
| 0.02 / 0.1 / 0.01 | 0.0091 [0.0073, 0.0112] | 0.0281 [0.0249, 0.0315] | 0.5686 | 0.5679 | 0.5883 |
| 0.1 / 0.2 / 0.05 | 0.0095 [0.0077, 0.0116] | 0.0689 [0.0640, 0.0740] | 0.2245 | 0.2247 | 0.2523 |

| J | K | Method | Status | Time (s) | Mean local PD |
|---:|---:|---|---|---:|---:|
| 2 | 2 | Fixed-direction LP | feasible | 0.0027 | 0.9574 |
| 2 | 2 | SDR, deterministic recovery | feasible | 0.2898 | 0.9597 |
| 2 | 2 | SDR, randomized recovery | feasible | 0.3184 | 0.9597 |
| 2 | 5 | Fixed-direction LP | feasible | 0.0041 | 0.9533 |
| 2 | 5 | SDR, deterministic recovery | feasible | 0.6254 | 0.9597 |
| 2 | 5 | SDR, randomized recovery | feasible | 0.6461 | 0.9597 |
| 5 | 2 | Fixed-direction LP | feasible | 0.0023 | 0.9702 |
| 5 | 2 | SDR, deterministic recovery | feasible | 0.3140 | 0.9712 |
| 5 | 2 | SDR, randomized recovery | feasible | 0.3612 | 0.9712 |
| 5 | 5 | Fixed-direction LP | feasible | 0.0028 | 0.9676 |
| 5 | 5 | SDR, deterministic recovery | feasible | 0.9441 | 0.9712 |
| 5 | 5 | SDR, randomized recovery | feasible | 1.0725 | 0.9712 |
| 10 | 2 | Fixed-direction LP | feasible | 0.0052 | 0.9653 |
| 10 | 2 | SDR, deterministic recovery | feasible | 0.4025 | 0.9656 |
| 10 | 2 | SDR, randomized recovery | feasible | 0.4799 | 0.9656 |
| 10 | 5 | Fixed-direction LP | feasible | 0.0054 | 0.9624 |
| 10 | 5 | SDR, deterministic recovery | feasible | 0.8239 | 0.9656 |
| 10 | 5 | SDR, randomized recovery | feasible | 0.9631 | 0.9656 |

## Baseline AO feasibility audit (V2 fixed trust-region + SDR)

| Scheme | QoS target | Outcome | Mean local PD (exact law) | Final UAV q0 |
|---|---:|---|---:|---|
| joint | 0.2 | feasible | 0.8368 | [178.1, 132.3] |
| active | 0.2 | feasible | 0.7367 | [178.1, 132.3] |
| separated | 0.2 | feasible | 0.8212 | [178.6, 132.6] |
| sensing_only | 0.2 | feasible | 0.9152 | [100.0, 100.0] |
| joint | 0.8 | feasible | 0.5265 | [200.0, 200.0] |
| active | 0.8 | feasible | 0.1831 | [200.0, 200.0] |
| separated | 0.8 | feasible | 0.2821 | [207.0, 144.3] |
| sensing_only | 0.8 | feasible | 0.9152 | [100.0, 100.0] |
