"""
make_figures.py
================
Builds IEEE-ready placement, Pd vs. Gamma (paper Fig. 4), and Pd vs. PFA
plots from results/sweep.json, scoring EVERY curve with the exact Swerling-I
law PFA^(1/(1+SNR)). Optionally overlays one dashed curve for the journal
[2, Eq. (14)] approximation to visualize the formula optimism gap.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from detector import pd_exact_swerling1, pd_journal

HERE = Path(__file__).resolve().parent


def avg_law(data, sigma2, pfa, fn):
    if data is None:
        return float('nan')
    return float(np.mean([fn(s2, G, sigma2, pfa) for s2, G in data]))


def entry_at_gamma(entries, g):
    for e in entries:
        if abs(e['gamma'] - g) < 1e-9:
            return e
    return min(entries, key=lambda e: abs(e['gamma'] - g))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=str, default=str(HERE / 'results' / 'sweep.json'))
    p.add_argument('--out-dir', type=str, default=str(HERE / 'results'))
    p.add_argument('--no-journal', action='store_true',
                   help='Hide the dashed journal [2, Eq. (14)] reference curve.')
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.input) as f:
        R = json.load(f)

    meta = R['meta']
    gammas = np.array(meta['gamma_grid'], dtype=float)
    sigma2 = float(meta['sigma2'])
    pfa_ref = float(meta['PFA_ref'])
    qt = np.array(meta['qt'], dtype=float)
    q0_start = np.array(meta['q0_start'], dtype=float)
    q_ap = np.array(meta['q_ap'], dtype=float)
    u_k = np.array(meta['u_k'], dtype=float)

    STYLE = {
        'proposed': dict(color='#1f77b4', marker='o', ls='-', lw=1.8, ms=5.5,
                         label='Proposed (MAPRT, exact)'),
        'glrt': dict(color='#d62728', marker='s', ls='--', lw=1.4, ms=4.8,
                     mfc='none', mew=1.3, label='GLRT (exact)'),
        'active': dict(color='#2ca02c', marker='^', ls='-', lw=1.6, ms=5.5,
                       label='Active sensing (exact)'),
        'separated': dict(color='#9467bd', marker='d', ls='-', lw=1.6, ms=5.5,
                          label='Separated radar [2] (exact)'),
    }

    # ------------------------------------------------- UAV placement plot
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.scatter(*qt, marker='*', s=280, color='red', zorder=5, label='Target')
    ax.scatter(*q0_start, marker='X', s=130, color='black', zorder=5, label='UAV start')
    ax.scatter(q_ap[:, 0], q_ap[:, 1], marker='^', s=75, color='gray', label='Ground APs (SRs)')
    ax.scatter(u_k[:, 0], u_k[:, 1], marker='.', s=70, color='orange', label='Users')

    pts = np.array([e['q0'] for e in R['proposed']], dtype=float)
    sc_ = ax.scatter(pts[:, 0], pts[:, 1], c=gammas, cmap='viridis', s=85, zorder=4,
                     edgecolor='k', label='Optimal UAV placement')
    ax.plot(pts[:, 0], pts[:, 1], '--', color='gray', lw=1.0, alpha=0.6, zorder=3)
    cbar = fig.colorbar(sc_, ax=ax)
    cbar.set_label(r'QoS requirement $\Gamma$ (bits/s/Hz)', fontsize=10)
    ax.set_xlabel('x (m)', fontsize=10)
    ax.set_ylabel('y (m)', fontsize=10)
    ax.tick_params(labelsize=9)
    ax.legend(loc='upper left', fontsize=8)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(out_dir / 'uav_placement.pdf', bbox_inches='tight')
    fig.savefig(out_dir / 'fig2_placement.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # --------------------------------------- Pd vs. Gamma (paper Fig. 4)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    series = {}
    for key in ['proposed', 'glrt', 'active', 'separated']:
        pds = np.array([avg_law(e['sensor_data'], sigma2, pfa_ref, pd_exact_swerling1)
                        for e in R[key]], dtype=float)
        series[key] = pds
        ax.plot(gammas, pds, **STYLE[key])

    journal_prop = np.array([avg_law(e['sensor_data'], sigma2, pfa_ref, pd_journal)
                             for e in R['proposed']], dtype=float)
    if not args.no_journal:
        ax.plot(gammas, journal_prop, color='#4d4d4d', ls='-.', lw=1.3, marker='x',
                ms=4.5, label='Proposed (journal [2, Eq. (14)])')

    so_data = R['sensing_only']['sensor_data']
    so_exact = avg_law(so_data, sigma2, pfa_ref, pd_exact_swerling1)
    if np.isfinite(so_exact):
        ax.axhline(so_exact, ls=':', color='black', lw=1.4,
                   label=rf'Sensing only ($\Gamma=0$, exact) = {so_exact:.3f}')

    ax.set_xlabel(r'QoS requirement $\Gamma$ (bits/s/Hz)', fontsize=11)
    ax.set_ylabel(r'Average detection probability $\bar{P}_D$', fontsize=11)
    ax.set_ylim(-0.02, 1.04)
    ax.tick_params(labelsize=9.5)
    ax.legend(fontsize=8.2, loc='best', frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'pd_vs_gamma.pdf', bbox_inches='tight')
    fig.savefig(out_dir / 'fig3_pd_vs_gamma.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------- Pd vs. PFA
    pfa_grid = np.array(meta['pfa_grid'], dtype=float)
    gamma_ref = float(meta['gamma_ref_fig4'])
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for key in ['proposed', 'glrt', 'active', 'separated']:
        e = entry_at_gamma(R[key], gamma_ref)
        if e['sensor_data'] is None:
            continue
        pds = [avg_law(e['sensor_data'], sigma2, pfa, pd_exact_swerling1) for pfa in pfa_grid]
        ax.plot(pfa_grid, pds, **STYLE[key])

    if not args.no_journal:
        e_prop = entry_at_gamma(R['proposed'], gamma_ref)
        if e_prop['sensor_data'] is not None:
            pds_j = [avg_law(e_prop['sensor_data'], sigma2, pfa, pd_journal) for pfa in pfa_grid]
            ax.plot(pfa_grid, pds_j, color='#4d4d4d', ls='-.', lw=1.3, marker='x',
                    ms=4.5, label='Proposed (journal [2, Eq. (14)])')

    if so_data is not None:
        pds_so = [avg_law(so_data, sigma2, pfa, pd_exact_swerling1) for pfa in pfa_grid]
        ax.plot(pfa_grid, pds_so, ':', color='black', lw=1.4, label=r'Sensing only ($\Gamma=0$, exact)')

    ax.set_xscale('log')
    ax.set_xlabel(r'False-alarm probability $P_{\mathrm{FA}}$', fontsize=11)
    ax.set_ylabel(r'Average detection probability $\bar{P}_D$', fontsize=11)
    ax.set_ylim(-0.02, 1.04)
    ax.tick_params(labelsize=9.5)
    ax.legend(fontsize=8.2, loc='best', frameon=True)
    ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(out_dir / 'pd_vs_pfa.pdf', bbox_inches='tight')
    fig.savefig(out_dir / 'fig4_pd_vs_pfa.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ------------------------------------------------- Verification table
    print(f'\nConfig: eps2={meta["eps2"]}, seed={meta["seed"]}, PFA={pfa_ref:g}, L={meta.get("L", 30)}')
    print(f'Sensing only (exact): {so_exact:.4f}')
    print('\nGamma | Proposed |   GLRT   |  Active  | Separated | Journal[2]')
    print('-' * 66)
    for i, g in enumerate(gammas):
        print(
            f'{g:5.2f} | {series["proposed"][i]:8.4f} | {series["glrt"][i]:8.4f} | '
            f'{series["active"][i]:8.4f} | {series["separated"][i]:9.4f} | {journal_prop[i]:10.4f}'
        )
    max_diff = np.nanmax(np.abs(series['proposed'] - series['glrt']))
    print(f'\nmax |Proposed(exact) - GLRT(exact)| = {max_diff:.2e}  (must be 0.00e+00)')
    print(f'Saved PDF + PNG figures to {out_dir}')


if __name__ == '__main__':
    main()
