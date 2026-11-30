"""
theorem1_validation.py (Stage 1 V2)
===================================
V2 fix: Uses a0 (not a0.conj()) for the target-matched transmit beamformer w0,
consistent with echo gain a^H(theta_0) W.
"""
import numpy as np
from scipy.stats import chi2, ncx2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import Scenario
from detector import G_of, rho_of, pfa_threshold, pd_maprt, pd_glrt, simulate_T_maprt

N_TRIALS = 200_000
PFA = 1e-5
L_LIST = [10, 30, 100, 1000]


def representative_SNR_per_snapshot(sc: Scenario, j=1):
    """SNR-per-snapshot factor (Gj/L) for AP j using target-matched w0 = a0 / ||a0|| * sqrt(PT)."""
    a0 = sc.a0(sc.q0)
    w0 = a0 / np.linalg.norm(a0) * np.sqrt(sc.PT)
    W = w0.reshape(-1, 1)
    Bj = sc.Bj(sc.q0, j)
    G_at_L1 = G_of(W, Bj, 1)
    sigma_j2 = sc.sigmaj_sq(sc.q0, j)
    return G_at_L1, sigma_j2, sc.sigma2


def run():
    sc = Scenario()
    G1, sigma_j2, sigma2 = representative_SNR_per_snapshot(sc, j=1)
    rng = np.random.default_rng(1)

    fig, axes = plt.subplots(1, len(L_LIST), figsize=(4.2 * len(L_LIST), 4), sharey=True)
    results = []
    xi = pfa_threshold(PFA)

    for ax, L in zip(axes, L_LIST):
        Gj = G1 * L
        rho = rho_of(sigma_j2, Gj, sigma2)
        T0 = simulate_T_maprt(sigma_j2, Gj, sigma2, N_TRIALS, 'H0', rng)
        T1 = simulate_T_maprt(sigma_j2, Gj, sigma2, N_TRIALS, 'H1', rng)

        xs = np.sort(T0)
        ks0 = np.max(np.abs(np.arange(1, len(xs) + 1) / len(xs) - chi2.cdf(xs, df=2)))
        xs1 = np.sort(T1)
        ks1 = np.max(np.abs(np.arange(1, len(xs1) + 1) / len(xs1) - ncx2.cdf(xs1, df=2, nc=rho)))

        pd_empirical = np.mean(T1 > xi)
        pfa_empirical = np.mean(T0 > xi)
        pd_theorem1 = pd_maprt(sigma_j2, Gj, sigma2, PFA)
        pd_exact_val = pd_glrt(sigma_j2, Gj, sigma2, PFA)

        results.append(
            dict(
                L=L,
                rho=rho,
                ks_H0=ks0,
                ks_H1=ks1,
                pfa_empirical=pfa_empirical,
                pfa_target=PFA,
                pd_empirical=pd_empirical,
                pd_theorem1=pd_theorem1,
                pd_exact=pd_exact_val,
            )
        )

        grid = np.linspace(0, np.percentile(T1, 99.5), 400)
        ax.plot(grid, [np.mean(T1 <= g) for g in grid], label='Empirical (exact finite-L)')
        ax.plot(grid, ncx2.cdf(grid, df=2, nc=rho), '--', label='Theorem 1 (asymptotic ncx2)')
        ax.axvline(xi, color='gray', ls=':', lw=1)
        ax.set_title(f'L = {L}\nKS(H1) = {ks1:.4f}')
        ax.set_xlabel('T(y)')
    axes[0].set_ylabel('CDF under H1')
    axes[0].legend(fontsize=8)
    fig.suptitle(
        'Theorem 1 validation (V2 fixed steering): exact finite-L MAPRT vs. asymptotic chi2 '
        f'(PFA={PFA:g})'
    )
    fig.tight_layout()
    fig.savefig('./theorem1_validation.png', dpi=150)
    plt.close(fig)

    print(
        f"{'L':>6} {'rho_j':>8} {'KS(H0)':>8} {'KS(H1)':>8} "
        f"{'PFA_emp':>10} {'Pd_emp':>8} {'Pd_exact':>8} {'Pd_Thm1':>8}"
    )
    for r in results:
        print(
            f"{r['L']:>6} {r['rho']:>8.2f} {r['ks_H0']:>8.4f} {r['ks_H1']:>8.4f} "
            f"{r['pfa_empirical']:>10.2e} {r['pd_empirical']:>8.4f} "
            f"{r['pd_exact']:>8.4f} {r['pd_theorem1']:>8.4f}"
        )
    return results


if __name__ == '__main__':
    run()
