"""
model.py
========
System / signal model for the AG-ISAC paper:
  "MAPRT Detector-Based Collaborative Target Detection in Air-Ground ISAC
   Systems" (Xu, Xia, Zhu, Zhu, Feng - GLOBECOM 2025).

Implements the geometry, array responses, and channel definitions of
Section II (Eqs. 1-5). All symbols follow the paper's notation as closely
as Python identifiers allow:  q0 (UAV pos), qt (target), qj (AP j pos),
uk (user k pos), H / Ha (altitudes), Nt/N0/Nj (antenna counts), theta0/
thetaj (AoD/AoA elevation angles), phik (AoD to user k).

Units: all powers are LINEAR (Watts-equivalent / mW-equivalent, self
consistent), all dB quantities from the paper are converted once, here,
via db2lin().
"""
import numpy as np


def db2lin(x_db):
    return 10.0 ** (x_db / 10.0)


def dbm2lin(x_dbm):
    """dBm -> linear mW."""
    return 10.0 ** (x_dbm / 10.0)


# ----------------------------------------------------------------------
# Scenario parameters, exactly as listed on Slide 20 / Sec. V of the paper.
# The one parameter the paper does NOT publish a numeric value for is the
# RCS variance eps^2 (only its distribution eps ~ CN(0, eps^2) is given).
#
# ASSUMPTION (documented, not from the paper): with PT=23dBm, beta=-50dB,
# sigma2=-110dBm and the paper's geometry, eps2=1 makes the received SNR
# per AP astronomically small (rho_j ~ 2.00000... regardless of L or
# beamforming) because of the double path loss beta_j = beta^2/(d0t^2 djt^2).
# Since the paper's own Fig. 3/4 curves clearly span Pd in [0,1], some
# eps^2 was used that puts the system in a non-trivial SNR regime. We
# calibrate EPS2 = 2.5e5 so that, with a target-matched beamformer at the
# initial geometry, a representative AP sits at SNR ~ O(1-10) at L=30 --
# i.e. in the operationally interesting regime -- and treat this as a
# free calibration constant. It changes absolute SNR/Pd levels but not
# the qualitative trends (monotonicity in Gamma, PFA, benchmark ranking)
# that Figs. 2-4 report.
# ----------------------------------------------------------------------
class Scenario:
    def __init__(self,
                 q0=(200.0, 200.0),
                 qt=(100.0, 100.0),
                 H=100.0, Ha=30.0,
                 Nt=12, N0=16, Nj=16,
                 J=5, K=5,
                 PT_dBm=23.0, beta_dB=-50.0, sigma2_dBm=-110.0,
                 PFA=1e-5, L=30,
                 eps2=2.5e5,
                 seed=0):
        self.q0 = np.array(q0, dtype=float)
        self.qt = np.array(qt, dtype=float)
        self.H = H
        self.Ha = Ha
        self.Nt, self.N0, self.Nj = Nt, N0, Nj
        self.J, self.K = J, K
        self.PT = dbm2lin(PT_dBm)          # linear "mW"
        self.beta = db2lin(beta_dB)        # reference channel power gain at 1 m
        self.sigma2 = dbm2lin(sigma2_dBm)  # noise power, linear "mW"
        self.PFA = PFA
        self.L = L
        self.eps2 = eps2

        rng = np.random.default_rng(seed)
        # J APs uniformly on a disc of radius 150 m around the target (Sec. V)
        r = 150.0 * np.sqrt(rng.uniform(0, 1, J))
        ang = rng.uniform(0, 2 * np.pi, J)
        self.q_ap = self.qt + np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)

        # K users uniformly on a disc of radius 200 m around the UAV start (Sec. V)
        r = 200.0 * np.sqrt(rng.uniform(0, 1, K))
        ang = rng.uniform(0, 2 * np.pi, K)
        self.u_k = self.q0 + np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)

    # -- geometry -------------------------------------------------------
    def d0t(self, q0):
        return np.sqrt(np.sum((np.asarray(q0) - self.qt) ** 2) + self.H ** 2)

    def djt(self, j):
        return np.sqrt(np.sum((self.q_ap[j] - self.qt) ** 2) + self.Ha ** 2)

    def dk(self, q0, k):
        return np.sqrt(np.sum((np.asarray(q0) - self.u_k[k]) ** 2) + self.H ** 2)

    def sin_theta0(self, q0):
        return np.clip(self.H / self.d0t(q0), -1.0, 1.0)

    def sin_thetaj(self, j):
        return np.clip(self.Ha / self.djt(j), -1.0, 1.0)

    def sin_phik(self, q0, k):
        return np.clip(self.H / self.dk(q0, k), -1.0, 1.0)

    # -- array responses (Eqs. before (2), half-wavelength ULA) --------
    @staticmethod
    def steering(N, sin_ang):
        n = np.arange(N)
        return np.exp(-1j * np.pi * n * sin_ang)

    def a0(self, q0):
        return self.steering(self.Nt, self.sin_theta0(q0))          # transmit AoD steering

    def b0(self, q0):
        return self.steering(self.N0, self.sin_theta0(q0))          # UAV receive steering

    def bj(self, j):
        return self.steering(self.Nj, self.sin_thetaj(j))           # AP j receive steering

    def ak(self, q0, k):
        return self.steering(self.Nt, self.sin_phik(q0, k))         # transmit steering to user k

    def Bj(self, q0, j):
        """B_j = b(theta_j) a^H(theta_0)  in C^{Nj x Nt}. j=None/'-1' -> UAV self-echo B_0."""
        b = self.b0(q0) if j is None else self.bj(j)
        return np.outer(b, self.a0(q0).conj())

    # -- path losses / reflection-coefficient variances (Eq. 2-3) ------
    def beta0(self, q0):
        return self.beta ** 2 / self.d0t(q0) ** 4

    def betaj(self, q0, j):
        return self.beta ** 2 / (self.d0t(q0) ** 2 * self.djt(j) ** 2)

    def sigma0_sq(self, q0):
        return self.eps2 * self.beta0(q0)

    def sigmaj_sq(self, q0, j):
        return self.eps2 * self.betaj(q0, j)

    # -- communication channel (Eq. before (4)) -------------------------
    def hk(self, q0, k):
        return np.sqrt(self.beta) / self.dk(q0, k) * self.ak(q0, k)

    def rate_k(self, q0, W, k):
        """R_k per Eq. (5).  W: (Nt, K+1) with columns [w0, w1,...,wK]."""
        h = self.hk(q0, k)
        num = np.abs(h.conj() @ W[:, k + 1]) ** 2
        den = self.sigma2
        for j in range(self.K + 1):
            if j != k + 1:
                den += np.abs(h.conj() @ W[:, j]) ** 2
        return np.log2(1.0 + num / den)

    def all_rates(self, q0, W):
        return np.array([self.rate_k(q0, W, k) for k in range(self.K)])
