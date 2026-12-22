"""
benchmarks.py
=============
Benchmarks built on top of optimization.py.
All functions default to detector='exact' (exact Swerling-I law) so
cross-benchmark comparisons share one consistent detection law.
Pass detector='journal' to evaluate the journal [2, Eq. (14)] surrogate,
or detector='fixed_rcs' for the fixed mean-power RCS law.
"""
import numpy as np
from detector import G_of, pd_exact_swerling1, pd_fixed_rcs, pd_journal
from optimization import optimize_system, sensor_list, zf_feasible_init


def _avg_pd(sc, q0, W, sensors, detector='exact'):
    if W is None:
        return float('nan')
    if detector in ('exact', 'glrt', 'swerling1'):
        fn = pd_exact_swerling1
    elif detector in ('journal', 'maprt'):
        fn = pd_journal
    elif detector == 'fixed_rcs':
        fn = pd_fixed_rcs
    else:
        raise ValueError(f'Unknown detector: {detector}')
    pds = []
    for j in sensors:
        sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
        Bj = sc.Bj(q0, j)
        Gj = G_of(W, Bj, sc.L)
        pds.append(fn(sigma_j2, Gj, sc.sigma2, sc.PFA))
    return float(np.mean(pds))


def run_proposed(sc, Gamma, n_points=7, n_restarts=2, seed=0, detector='exact'):
    sensors = sensor_list(sc)
    q0, W = optimize_system(sc, Gamma, sensors, n_points=n_points, n_restarts=n_restarts, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, detector)


def run_glrt(sc, Gamma, n_points=7, n_restarts=2, seed=0, detector='exact'):
    sensors = sensor_list(sc)
    q0, W = optimize_system(sc, Gamma, sensors, n_points=n_points, n_restarts=n_restarts, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, detector)


def run_active_sensing(sc, Gamma, n_points=7, n_restarts=2, seed=0, detector='exact'):
    """UAV-only: no cooperating ground APs."""
    sensors = sensor_list(sc, include_aps=False)
    q0, W = optimize_system(sc, Gamma, sensors, n_points=n_points, n_restarts=n_restarts, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, detector)


def run_separated_radar(sc, Gamma, seed=0, detector='exact'):
    """No joint reuse: ZF comm precoders + dedicated sensing beam (proxy for [2])."""
    q0 = sc.q0.copy()
    W = zf_feasible_init(sc, q0, Gamma)
    if W is None:
        return q0, None, float('nan')
    sensors = sensor_list(sc)
    return q0, W, _avg_pd(sc, q0, W, sensors, detector)


def run_sensing_only(sc, n_points=7, n_restarts=2, seed=0, detector='exact'):
    """Gamma = 0: QoS ignored -- upper bound on sensing performance."""
    Gamma = np.zeros(sc.K)
    sensors = sensor_list(sc)
    q0, W = optimize_system(sc, Gamma, sensors, n_points=n_points, n_restarts=n_restarts, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, detector)
