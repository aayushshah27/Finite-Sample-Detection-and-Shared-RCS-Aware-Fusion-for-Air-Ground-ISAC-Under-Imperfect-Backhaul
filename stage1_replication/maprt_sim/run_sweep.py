"""
run_sweep.py (Stage 1 V2)
=======================
V2 fix: Uses CVXPY SDR+SCA AO pipeline and strictly isolates W[:, :1] for
the Separated Radar benchmark.
"""
import json
import os
import time
import numpy as np

from model import Scenario
from detector import G_of, pd_maprt, pd_glrt
from optimization import optimize_system, sensor_list, separated_radar_search

OUT = './results'
os.makedirs(OUT, exist_ok=True)

GAMMA_GRID = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]
PFA_GRID = np.logspace(-6, -1, 12).tolist()
PFA_REF = 1e-5
GAMMA_REF_FOR_FIG4 = 0.8


def sensor_data(sc, q0, W, sensors, sensing_only_col=False):
    out = []
    W_eff = W[:, :1] if sensing_only_col else W
    for j in sensors:
        sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
        Bj = sc.Bj(q0, j)
        Gj = G_of(W_eff, Bj, sc.L)
        out.append((float(sigma_j2), float(Gj)))
    return out


def avg_pd_from_data(data, sigma2, pfa, kind='maprt'):
    fn = pd_maprt if kind == 'maprt' else pd_glrt
    return float(np.mean([fn(s2, G, sigma2, pfa) for s2, G in data]))


def run():
    t_start = time.time()
    sc = Scenario(eps2=1500, seed=0)
    sensors_all = sensor_list(sc)
    sensors_uav = sensor_list(sc, include_aps=False)

    results = {
        'meta': {
            'version': 'stage1_v2',
            'seed': 0,
            'eps2': sc.eps2,
            'PFA_ref': PFA_REF,
            'gamma_grid': GAMMA_GRID,
            'pfa_grid': PFA_GRID,
            'gamma_ref_fig4': GAMMA_REF_FOR_FIG4,
            'q0_start': sc.q0.tolist(),
            'qt': sc.qt.tolist(),
            'q_ap': sc.q_ap.tolist(),
            'u_k': sc.u_k.tolist(),
        },
        'proposed': [],
        'glrt': [],
        'active': [],
        'separated': [],
    }

    for g in GAMMA_GRID:
        Gamma = np.full(sc.K, g)
        t0 = time.time()
        q0, W = optimize_system(sc, Gamma, sensors_all, seed=0)
        if W is not None:
            data_all = sensor_data(sc, q0, W, sensors_all)
            pd_prop = avg_pd_from_data(data_all, sc.sigma2, PFA_REF, 'maprt')
            pd_glrt_ = avg_pd_from_data(data_all, sc.sigma2, PFA_REF, 'glrt')
        else:
            data_all, pd_prop, pd_glrt_ = None, float('nan'), float('nan')
        results['proposed'].append({'gamma': g, 'q0': q0.tolist(), 'pd': pd_prop, 'sensor_data': data_all})
        results['glrt'].append({'gamma': g, 'q0': q0.tolist(), 'pd': pd_glrt_, 'sensor_data': data_all})
        print(f'[proposed/glrt] gamma={g}: q0={q0}, pd_maprt={pd_prop:.4f}, pd_glrt={pd_glrt_:.4f} ({time.time()-t0:.1f}s)', flush=True)

        t0 = time.time()
        q0a, Wa = optimize_system(sc, Gamma, sensors_uav, seed=0)
        if Wa is not None:
            data_uav = sensor_data(sc, q0a, Wa, sensors_uav)
            pd_active = avg_pd_from_data(data_uav, sc.sigma2, PFA_REF, 'maprt')
        else:
            data_uav, pd_active = None, float('nan')
        results['active'].append({'gamma': g, 'q0': q0a.tolist(), 'pd': pd_active, 'sensor_data': data_uav})
        print(f'[active]         gamma={g}: q0={q0a}, pd={pd_active:.4f} ({time.time()-t0:.1f}s)', flush=True)

        q0sep, Wsep = separated_radar_search(sc, sensors_all, Gamma, seed=0)
        if Wsep is not None:
            data_sep = sensor_data(sc, q0sep, Wsep, sensors_all, sensing_only_col=True)
            pd_sep = avg_pd_from_data(data_sep, sc.sigma2, PFA_REF, 'maprt')
        else:
            data_sep, pd_sep = None, float('nan')
        results['separated'].append({'gamma': g, 'q0': np.asarray(q0sep).tolist(), 'pd': pd_sep, 'sensor_data': data_sep})
        print(f'[separated]      gamma={g}: q0={q0sep}, pd={pd_sep:.4f}', flush=True)

    q0s, Ws = optimize_system(sc, np.zeros(sc.K), sensors_all, seed=0)
    data_s = sensor_data(sc, q0s, Ws, sensors_all)
    pd_sensing_only = avg_pd_from_data(data_s, sc.sigma2, PFA_REF, 'maprt')
    results['sensing_only'] = {'q0': q0s.tolist(), 'pd': pd_sensing_only, 'sensor_data': data_s}
    print(f'[sensing_only] q0={q0s}, pd={pd_sensing_only:.4f}')

    results['meta']['sigma2'] = sc.sigma2
    with open(f'{OUT}/sweep.json', 'w') as f:
        json.dump(results, f, indent=1)
    print(f'Done in {time.time()-t_start:.1f}s. Saved to {OUT}/sweep.json')


if __name__ == '__main__':
    run()
