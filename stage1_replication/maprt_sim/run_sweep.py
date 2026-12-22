"""
run_sweep.py
============
Runs the Stage 1 optimization sweep and caches results/sweep.json for
UAV placement, Pd vs. Gamma (paper Fig. 4), and Pd vs. PFA.

All curves store:
  - 'pd'           : exact Swerling-I law PFA^(1/(1+SNR)) (primary, matched law)
  - 'pd_fixed_rcs' : exact fixed mean-power RCS law chi'^2_2(2*SNR)
  - 'pd_journal'   : journal [2, Eq. (14)] surrogate chi'^2_2(2*(SNR+1))
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np

from model import Scenario
from detector import G_of, pd_exact_swerling1, pd_fixed_rcs, pd_journal
from optimization import optimize_system, sensor_list, separated_radar_search

HERE = Path(__file__).resolve().parent
PFA_GRID = np.logspace(-6, -1, 12).tolist()
DEFAULT_GAMMAS = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]


def sensor_data(sc, q0, W, sensors):
    out = []
    for j in sensors:
        sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
        Bj = sc.Bj(q0, j)
        Gj = G_of(W, Bj, sc.L)
        out.append((float(sigma_j2), float(Gj)))
    return out


def eval_all_laws(data, sigma2, pfa):
    if data is None:
        return dict(pd=float('nan'), pd_fixed_rcs=float('nan'), pd_journal=float('nan'))
    return dict(
        pd=float(np.mean([pd_exact_swerling1(s2, G, sigma2, pfa) for s2, G in data])),
        pd_fixed_rcs=float(np.mean([pd_fixed_rcs(s2, G, sigma2, pfa) for s2, G in data])),
        pd_journal=float(np.mean([pd_journal(s2, G, sigma2, pfa) for s2, G in data])),
    )


def pack_entry(gamma, q0, data, sigma2, pfa):
    scores = eval_all_laws(data, sigma2, pfa)
    entry = {'q0': np.asarray(q0, dtype=float).tolist(), 'sensor_data': data, **scores}
    if gamma is not None:
        entry['gamma'] = float(gamma)
    return entry


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--eps2', type=float, default=1500.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--pfa', type=float, default=1e-5)
    p.add_argument('--gamma-grid', type=float, nargs='+', default=DEFAULT_GAMMAS)
    p.add_argument('--gamma-ref-fig4', type=float, default=0.8)
    p.add_argument('--n-points', type=int, default=7)
    p.add_argument('--n-restarts', type=int, default=2)
    p.add_argument('--out-dir', type=str, default=str(HERE / 'results'))
    return p.parse_args()


def run():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'sweep.json'

    t_start = time.time()
    sc = Scenario(eps2=args.eps2, seed=args.seed)
    sensors_all = sensor_list(sc)
    sensors_uav = sensor_list(sc, include_aps=False)
    gammas = [float(g) for g in args.gamma_grid]

    results = {
        'meta': {
            'seed': args.seed,
            'eps2': float(sc.eps2),
            'L': int(sc.L),
            'sigma2': float(sc.sigma2),
            'PFA_ref': float(args.pfa),
            'gamma_grid': gammas,
            'pfa_grid': PFA_GRID,
            'gamma_ref_fig4': float(args.gamma_ref_fig4),
            'n_points': int(args.n_points),
            'n_restarts': int(args.n_restarts),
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

    for g in gammas:
        Gamma = np.full(sc.K, g)

        t0 = time.time()
        q0, W = optimize_system(
            sc, Gamma, sensors_all,
            n_points=args.n_points, n_restarts=args.n_restarts, seed=args.seed,
        )
        data_all = sensor_data(sc, q0, W, sensors_all) if W is not None else None
        ep = pack_entry(g, q0, data_all, sc.sigma2, args.pfa)
        eg = pack_entry(g, q0, data_all, sc.sigma2, args.pfa)
        results['proposed'].append(ep)
        results['glrt'].append(eg)
        print(
            f"[proposed/glrt] g={g:4.2f}: q0=({q0[0]:5.1f},{q0[1]:5.1f}) "
            f"pd_exact={ep['pd']:.4f} pd_journal={ep['pd_journal']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        t0 = time.time()
        q0a, Wa = optimize_system(
            sc, Gamma, sensors_uav,
            n_points=args.n_points, n_restarts=args.n_restarts, seed=args.seed,
        )
        data_uav = sensor_data(sc, q0a, Wa, sensors_uav) if Wa is not None else None
        ea = pack_entry(g, q0a, data_uav, sc.sigma2, args.pfa)
        results['active'].append(ea)
        print(
            f"[active]        g={g:4.2f}: q0=({q0a[0]:5.1f},{q0a[1]:5.1f}) "
            f"pd_exact={ea['pd']:.4f} pd_journal={ea['pd_journal']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        q0sep, Wsep = separated_radar_search(sc, sensors_all, Gamma, n_points=args.n_points)
        data_sep = sensor_data(sc, q0sep, Wsep, sensors_all) if Wsep is not None else None
        es = pack_entry(g, q0sep, data_sep, sc.sigma2, args.pfa)
        results['separated'].append(es)
        print(
            f"[separated]     g={g:4.2f}: q0=({q0sep[0]:5.1f},{q0sep[1]:5.1f}) "
            f"pd_exact={es['pd']:.4f} pd_journal={es['pd_journal']:.4f}",
            flush=True,
        )

        with open(out_file, 'w') as f:
            json.dump(results, f, indent=1)

    q0s, Ws = optimize_system(
        sc, np.zeros(sc.K), sensors_all,
        n_points=max(args.n_points, 9), n_restarts=args.n_restarts, seed=args.seed,
    )
    data_s = sensor_data(sc, q0s, Ws, sensors_all) if Ws is not None else None
    eso = pack_entry(None, q0s, data_s, sc.sigma2, args.pfa)
    results['sensing_only'] = eso
    print(
        f"[sensing_only]  q0=({q0s[0]:5.1f},{q0s[1]:5.1f}) "
        f"pd_exact={eso['pd']:.4f} pd_journal={eso['pd_journal']:.4f}",
        flush=True,
    )

    with open(out_file, 'w') as f:
        json.dump(results, f, indent=1)
    print(f'Done in {time.time() - t_start:.1f}s. Saved to {out_file}')


if __name__ == '__main__':
    run()
