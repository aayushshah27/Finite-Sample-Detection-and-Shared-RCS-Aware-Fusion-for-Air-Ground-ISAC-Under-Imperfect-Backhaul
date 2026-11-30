# Audit of the supplied paper and Stage 1 code

Source: paper supplied inside Project_DET.zip, GLOBECOM 2025 pp. 6334–6339. Presentation future-work directions are slides 35–37 (visible slide numbering 32–34).

## 1. Exact detector derived from Eqs. (8)–(11)

Use y = alpha*d + n, n ~ CN(0,sigma^2 I), alpha ~ CN(0,v), g=d^H d>0, s=d^H y and r=vg/sigma^2.

The penalized exponent to minimize under H1 is

    ||y-alpha*d||^2/sigma^2 + |alpha|^2/v.

Completing the square gives

    alpha_MAP = s / (g + sigma^2/v),
    T_MAP = 2|s|^2 / [sigma^2*g + sigma^4/v].

Define T_GLRT = 2|s|^2/(sigma^2*g) and c=r/(1+r). Therefore

    T_MAP = c*T_GLRT.

For a fixed design, c is a positive constant independent of observations. This proves identical decisions if the threshold is scaled by c. A wrong *positive scalar prior variance* changes c but not the ROC when thresholds are recalibrated. This equivalence does not automatically extend to searching many cells with different parameters and a shared threshold, unknown covariance, nonlinear nuisance models or cross-sensor joint inference.

### H0 law

s ~ CN(0,sigma^2*g), so

    T_GLRT ~ chi2_2,
    T_MAP  ~ c*chi2_2,
    tau_MAP = c*chi2_2.isf(PFA).

At r -> infinity, c -> 1. L -> infinity produces this limit only if energy grows with L while other parameters remain fixed. Finite L by itself does not specify r.

### H1, conditional on a fixed alpha

    T_GLRT | alpha ~ noncentral_chi2_2(2|alpha|^2*g/sigma^2),
    T_MAP | alpha ~ c*noncentral_chi2_2(2|alpha|^2*g/sigma^2).

### H1, averaging over Swerling-I alpha

s is zero-mean Gaussian with variance sigma^2*g*(1+r), hence

    T_GLRT ~ (1+r)*chi2_2,
    T_MAP ~ r*chi2_2,
    PD = PFA^(1/(1+r)).

The conditional noncentral law and prior-averaged scaled-central law answer different questions. The paper's Eq.(13) instead puts 2(r+1) into a noncentrality parameter. We retain that claim as a numerical comparator and flag the discrepancy. It is not resolved by saying these laws have matching means: the exact MAP statistic has mean 2r, while a noncentral chi-square with noncentrality 2(r+1) has mean 2r+4.

The supplied Stage 1 detector docstring claimed matching means and consistency of these different distributions. That interpretation is incorrect. Its algebraic scale expressions were otherwise compatible with the formulas above after simplification.

A revealing limiting check: as r approaches zero, Eq.(8) makes H1 approach H0 and PD must approach PFA. At PFA=.01 the paper's Eq.(13)-(14) extrapolates to about .08448. This is an inconsistency of that extrapolation with the model, not by itself a proof about every asymptotic regime. Stage 2 also checks finite nonzero SNR, raw waveforms, and the conditional-law mixture integral.

No claim about a theorem's absolute novelty or an author's intent follows from these checks. The paper's proof is omitted; independent review remains appropriate.

## 2. Finite waveform handling (Eq. (7))

For iid Gaussian stream waveforms, E[SS^H]/L=I does not make SS^H/L exactly I for a finite realization. Matched-filter noise across stream outputs has a waveform-conditioned covariance. Stage 1 directly simulated the already-simplified sufficient statistic, so that test alone did not validate finite-snapshot waveform orthogonality.

Stage 2 generates the actual effective transmitted temporal waveform x and evaluates |x^H y|^2/(sigma^2||x||^2). This handles the realized energy exactly for a known spatial channel and scalar reflection coefficient. The sampled waveform projection v^H S is iid complex Gaussian for fixed unit-norm v, so generating x directly is distributionally exact for this temporal subproblem. It is not a simulation of the complete UAV/AP raw data cube.

The current finite-L sweep holds average total SNR fixed as L changes, isolating waveform variability. A physical fixed-power sweep also increases SNR with L and should be treated separately before making high-L convergence claims.

## 3. Optimization and numerical audit

| Stage 1 issue | Stage 2 treatment |
|---|---|
| a.conj() used as sensing beam although echo gain is a^H W | Use a, normalized; tested original channel equations |
| SLSQP may return a random infeasible fallback | Explicit failure; verify original power and rate constraints on every W |
| Placement admitted 90% of required QoS | No intentional QoS relaxation; accept only exact-model feasibility within numerical tolerance |
| Figure sweeps restricted placement to a line | Two-dimensional local-region SCA candidates with exact acceptance |
| Beamforming substitution did not solve the paper SDP | Complex Hermitian SDR solved with CVXPY; normalize covariance variables and objective |
| Residual radar covariance possibly higher-rank | Single radar beam recovered from deterministic/random directions, then LP power refit |
| Separated-radar metric counted every W column | Sensing energy includes only W[:,0] for that comparator |
| Schematic/differently calibrated results mixed with reproduction language | Explicit paper-formula vs model-law labels, assumptions, seeds and numerical status |

Paper (P1)->(P2) is a surrogate, as the paper itself says. Individual monotonicity does not prove equivalence of sums. Stage 2 uses sum-SNR for its SDR design and evaluates exact mean local PD separately.

The SCA tangent is a valid lower bound for frozen steering and inverse distance functions. It is not automatically a global lower bound for the actual angle-dependent objective. Stage 2 recomputes full steering and original rates before accepting a step. This can stop the optimizer early and does not guarantee a global optimum.

The SDR relaxation value is an approximate numerical upper bound at a fixed UAV position for its stated surrogate. It is not a certified bound on the full AO search or the exact PD objective. Gaussian randomization does not guarantee rank-one realizability at every draw.

## 4. Fusion and shared RCS

The paper writes alpha_j=epsilon*sqrt(beta_j), using a shared target epsilon. Independent receiver noise does not imply marginally independent sensor decisions under H1. Stage 2 simulates both shared and independent RCS, without assuming independence for the shared-RCS Monte Carlo.

For a local positive-decision probability p, independent flip probability e, loss probability l, exponential delay with mean mu, deadline D, and missing/late packets mapped to zero:

    p_delivered = (1-l)*Pr(delay <= D)*[e+(1-2e)*p].

For independent delivered decisions, the fusion score is the Bernoulli log-likelihood ratio:

    sum_j [b_j log(p1_j/p0_j) + (1-b_j) log((1-p1_j)/(1-p0_j))].

The fusion design enumerates 2^P outcomes and randomizes on the boundary to meet global PFA exactly under the assumed probability model. It is NP-optimal for the *independent* binary-link model. Shared-RCS results explicitly test the consequences when that H1 model is wrong. A full correlated-likelihood fusion optimizer remains future work.

## 5. Localization and model scope

Eq.(8) tests for a target at candidate qt. Treating qt as specified is valid for a surveillance-cell test; it is not inherently a logical contradiction. Unknown-location search is an extension requiring multiple-cell calibration.

Grid search uses the paper's actual elevation-only array geometry. No time-of-flight, azimuth or synthetic range information is added. The detector sums normalized, whitened per-sensor matched-filter energies. Null Monte Carlo calibrates the maximum over all cells, then held-out null samples measure achieved PFA and its interval. Estimated covariance is trained from independent synthetic target-free observations. This is a covariance-level model of imperfect cancellation/clutter, not a physical clutter map or time-varying calibration system.

Multi-target block OMP repeatedly selects a candidate cell and jointly refits all selected cells per sensor. It is not a full optimal M-ary test over every possible target subset. Under H0 the first-stage threshold controls any declaration; under H1, sidelobes and model mismatch can cause false extra targets. The current results show those failures and should motivate refinement.

Doppler is a temporal phase factor exp(j*2*pi*fd*t), not a modification of the spatial steering angle. A separate Doppler bank incurs a search penalty; its threshold is calibrated accordingly. The Kalman tracker uses actual coarse-search detections and handles missed detections with prediction only.
