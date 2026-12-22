"""
detector.py
===========
MAPRT and GLRT local detectors (Sec. III of the paper), plus exact
finite-snapshot test-statistic generators.

Detection laws exposed here:
  - pd_exact_swerling1 / pd_glrt : Exact Swerling-I law PFA^(1/(1+SNR)).
      By Proposition 1(4), calibrated single-cell MAPRT and GLRT make
      identical decisions and share this exact law under alpha ~ CN(0, v).
  - pd_fixed_rcs : Exact fixed mean-power RCS law, chi'^2_2(2*SNR).
  - pd_journal / pd_maprt : Journal [2, Eq. (14)] surrogate,
      chi'^2_2(2*(SNR + 1)) (high-SNR approximation; kept for comparison).
"""
import numpy as np
from scipy.stats import chi2, ncx2


def G_of(W, Bj, L):
    """G_j = d^H d = L * ||vec(Bj W)||^2 = L * Tr(W^H Bj^H Bj W)."""
    M = Bj @ W
    return float(L * np.real(np.trace(M.conj().T @ M)))


def snr_of(sigma_j2, Gj, sigma2):
    return np.maximum(np.asarray(sigma_j2, dtype=float) * np.asarray(Gj, dtype=float) / sigma2, 0.0)


def rho_of(sigma_j2, Gj, sigma2):
    """Journal [2, Eq. (13)] non-centrality parameter: rho_j = 2*(SNR_j + 1)."""
    return 2.0 * (snr_of(sigma_j2, Gj, sigma2) + 1.0)


def pfa_threshold(pfa):
    """xi~ = Q^-1_chi2_2(PFA) = -2 ln(PFA)."""
    return chi2.isf(pfa, df=2)


def pd_maprt(sigma_j2, Gj, sigma2, pfa):
    """Journal [2, Eq. (14)] non-central chi^2 surrogate with nc = 2*(SNR+1)."""
    xi = pfa_threshold(pfa)
    rho = rho_of(sigma_j2, Gj, sigma2)
    return ncx2.sf(xi, df=2, nc=rho)


def pd_journal(sigma_j2, Gj, sigma2, pfa):
    """Explicit alias for the journal [2, Eq. (14)] approximation."""
    return pd_maprt(sigma_j2, Gj, sigma2, pfa)


def pd_fixed_rcs(sigma_j2, Gj, sigma2, pfa):
    """Exact conditional detection probability for fixed |alpha|^2 = sigma_j2."""
    xi = pfa_threshold(pfa)
    snr = snr_of(sigma_j2, Gj, sigma2)
    return ncx2.sf(xi, df=2, nc=2.0 * snr)


def pd_glrt(sigma_j2, Gj, sigma2, pfa):
    """Exact Swerling-I detection probability: PFA^(1 / (1 + SNR))."""
    snr = snr_of(sigma_j2, Gj, sigma2)
    return pfa ** (1.0 / (1.0 + snr))


def pd_exact_swerling1(sigma_j2, Gj, sigma2, pfa):
    """Explicit alias for the exact Swerling-I law (identical for MAPRT and GLRT)."""
    return pd_glrt(sigma_j2, Gj, sigma2, pfa)


def exact_T_maprt_scale(sigma_j2, Gj, sigma2):
    """c0 (H0 scale) and c1 (H1 scale) s.t. T ~ c*chi2_2 EXACTLY (finite L)."""
    c0 = Gj / (Gj + sigma2 / sigma_j2)
    c1 = (sigma_j2 * Gj / sigma2 + 1.0) * c0
    return c0, c1


def simulate_T_maprt(sigma_j2, Gj, sigma2, n_trials, hypothesis, rng):
    """Monte-Carlo draw of the exact finite-N MAPRT statistic T(y) under H0/H1."""
    if hypothesis == 'H0':
        var_s = sigma2 * Gj
    elif hypothesis == 'H1':
        var_s = Gj ** 2 * sigma_j2 + sigma2 * Gj
    else:
        raise ValueError(hypothesis)
    s = (rng.standard_normal(n_trials) + 1j * rng.standard_normal(n_trials)) * np.sqrt(var_s / 2)
    T = 2 * np.abs(s) ** 2 / (sigma2 * Gj + sigma2 ** 2 / sigma_j2)
    return T
