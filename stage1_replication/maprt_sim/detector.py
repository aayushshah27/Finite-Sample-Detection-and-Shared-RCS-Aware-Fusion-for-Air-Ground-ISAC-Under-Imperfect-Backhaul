"""
detector.py (Stage 1 V2)
========================
MAPRT and GLRT local detectors (Sec. III of the paper), plus the exact
finite-snapshot test-statistic distribution derived from Eqs. (8)-(11).

V2 fix: Corrected docstring explanation of Theorem 1 vs exact finite-L law.
Under Swerling-I alpha ~ CN(0, sigma_j^2), the exact marginalized MAPRT
statistic T(y) = 2|s|^2 / (sigma^2 G + sigma^4/sigma_j^2) = c0 * T_GLRT
follows c0 * chi2_2 under H0 and c1 * chi2_2 under H1 (mean 2*SNR), whereas
Theorem 1 Eq. (13) claims ncx2_2(2*(SNR+1)) (mean 2*SNR + 4). Thus, under
Eq. (8), calibrated MAPRT and GLRT yield identical ROC PD = PFA^(1/(1+SNR)).
"""
import numpy as np
from scipy.stats import chi2, ncx2


def G_of(W, Bj, L):
    """G_j = d^H d = L * ||vec(Bj W)||^2 = L * Tr(W^H Bj^H Bj W)."""
    M = Bj @ W
    return L * np.real(np.trace(M.conj().T @ M))


def snr_of(sigma_j2, Gj, sigma2):
    return sigma_j2 * Gj / sigma2


def rho_of(sigma_j2, Gj, sigma2):
    """Theorem 1's claimed non-centrality parameter, Eq. (13): 2(SNR_j + 1)."""
    return 2.0 * (snr_of(sigma_j2, Gj, sigma2) + 1.0)


def pfa_threshold(pfa):
    """xi~ = Q^-1_chi2_2(PFA) (Slide 13)."""
    return chi2.isf(pfa, df=2)


def pd_maprt(sigma_j2, Gj, sigma2, pfa):
    """Paper's claimed asymptotic P_Dj for MAPRT, Eq. (14)."""
    xi = pfa_threshold(pfa)
    rho = rho_of(sigma_j2, Gj, sigma2)
    return ncx2.sf(xi, df=2, nc=rho)


def pd_glrt(sigma_j2, Gj, sigma2, pfa):
    """Exact Swerling-I calibrated detection probability (shared by GLRT and MAPRT)."""
    snr = snr_of(sigma_j2, Gj, sigma2)
    return pfa ** (1.0 / (1.0 + snr))


def exact_T_maprt_scale(sigma_j2, Gj, sigma2):
    """c0 (H0 scale) and c1 (H1 scale) s.t. T ~ c*chi2_2 EXACTLY (finite L)."""
    c0 = Gj / (Gj + sigma2 / sigma_j2)
    c1 = (sigma_j2 * Gj / sigma2 + 1.0) * c0
    return c0, c1


def simulate_T_maprt(sigma_j2, Gj, sigma2, n_trials, hypothesis, rng):
    """Monte-Carlo draw of the EXACT finite-N MAPRT statistic T(y) under H0/H1."""
    if hypothesis == 'H0':
        var_s = sigma2 * Gj
    elif hypothesis == 'H1':
        var_s = Gj ** 2 * sigma_j2 + sigma2 * Gj
    else:
        raise ValueError(hypothesis)
    s = (rng.standard_normal(n_trials) + 1j * rng.standard_normal(n_trials)) * np.sqrt(var_s / 2)
    T = 2 * np.abs(s) ** 2 / (sigma2 * Gj + sigma2 ** 2 / sigma_j2)
    return T
