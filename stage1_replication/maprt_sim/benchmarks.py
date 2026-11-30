"""
benchmarks.py (Stage 1 V2)
=========================
V2 fix: Separated radar evaluates sensing gain using ONLY the dedicated sensing
beam W[:, :1], never the communication precoders W[:, 1:].
"""
import numpy as np
from model import Scenario
from detector import G_of, pd_maprt, pd_glrt
from optimization import optimize_system, separated_radar_search, sensor_list


def _avg_pd(sc, q0, W, sensors, detector='maprt', sensing_only_col=False):
    if W is None:
        return np.nan
    pds = []
    W_eff = W[:, :1] if sensing_only_col else W
    for j in sensors:
        sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
        Bj = sc.Bj(q0, j)
        Gj = G_of(W_eff, Bj, sc.L)
        if detector == 'maprt':
            pds.append(pd_maprt(sigma_j2, Gj, sc.sigma2, sc.PFA))
        else:
            pds.append(pd_glrt(sigma_j2, Gj, sc.sigma2, sc.PFA))
    return float(np.mean(pds))


def run_proposed(sc, Gamma, seed=0):
    sensors = sensor_list(sc)
    q0, W = optimize_system(sc, Gamma, sensors, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, 'maprt')


def run_glrt(sc, Gamma, seed=0):
    sensors = sensor_list(sc)
    q0, W = optimize_system(sc, Gamma, sensors, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, 'glrt')


def run_active_sensing(sc, Gamma, seed=0):
    sensors = sensor_list(sc, include_aps=False)
    q0, W = optimize_system(sc, Gamma, sensors, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, 'maprt')


def run_separated_radar(sc, Gamma, seed=0):
    sensors = sensor_list(sc)
    q0, W = separated_radar_search(sc, sensors, Gamma, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, 'maprt', sensing_only_col=True)


def run_sensing_only(sc, seed=0):
    Gamma = np.zeros(sc.K)
    sensors = sensor_list(sc)
    q0, W = optimize_system(sc, Gamma, sensors, seed=seed)
    return q0, W, _avg_pd(sc, q0, W, sensors, 'maprt')
