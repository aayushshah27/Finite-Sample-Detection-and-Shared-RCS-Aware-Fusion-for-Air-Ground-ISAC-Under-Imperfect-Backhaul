"""
make_figures.py
================
Builds Fig.2 / Fig.3 / Fig.4 analogues from results/sweep.json.
Fig. 4 (Pd vs PFA) is computed purely analytically from each benchmark's
cached (sigma_j^2, G_j) sensor data at GAMMA_REF_FOR_FIG4 -- no
re-optimization needed, since Pd(PFA) is closed-form (Eqs. 13-14) once
the geometry/beamformer is fixed.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from detector import pd_maprt, pd_glrt

with open('./results/sweep.json') as f:
    R = json.load(f)

meta = R['meta']
gammas = meta['gamma_grid']
sigma2 = meta['sigma2']
qt = np.array(meta['qt'])
q0_start = np.array(meta['q0_start'])
q_ap = np.array(meta['q_ap'])
u_k = np.array(meta['u_k'])

STYLE = {
    'proposed': dict(color='#1f77b4', marker='o', label='Proposed (MAPRT)'),
    'glrt': dict(color='#d62728', marker='s', label='GLRT'),
    'active': dict(color='#2ca02c', marker='^', label='Active sensing'),
    'separated': dict(color='#9467bd', marker='d', label='Separated radar [3]'),
}

# ---------------------------------------------------------------- Fig. 2
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(*qt, marker='*', s=300, color='red', zorder=5, label='Target')
ax.scatter(*q0_start, marker='X', s=150, color='black', zorder=5, label='UAV start')
ax.scatter(q_ap[:, 0], q_ap[:, 1], marker='^', s=80, color='gray', label='Ground APs (SRs)')
ax.scatter(u_k[:, 0], u_k[:, 1], marker='.', s=60, color='orange', label='Users')

pts = np.array([e['q0'] for e in R['proposed']])
sc_ = ax.scatter(pts[:, 0], pts[:, 1], c=gammas, cmap='viridis', s=90, zorder=4,
                  edgecolor='k', label='Optimal UAV placement')
ax.plot(pts[:, 0], pts[:, 1], '--', color='gray', lw=1, alpha=0.6, zorder=3)
cbar = fig.colorbar(sc_, ax=ax)
cbar.set_label(r'QoS requirement $\Gamma$ (bits/s/Hz)')
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
ax.set_title('Fig. 2 analogue: optimal UAV placement vs. $\\Gamma$',
             fontsize=10)
ax.legend(loc='upper left', fontsize=8)
ax.set_aspect('equal')
fig.tight_layout()
fig.savefig('./fig2_placement.png', dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 3
fig, ax = plt.subplots(figsize=(7, 5))
for key in ['proposed', 'glrt', 'active', 'separated']:
    pds = [e['pd'] for e in R[key]]
    ax.plot(gammas, pds, '-', **STYLE[key])
so = R['sensing_only']['pd']
ax.axhline(so, ls=':', color='black', label=f'Sensing only (Γ=0 upper bound) = {so:.3f}')
ax.set_xlabel(r'QoS requirement $\Gamma$ (bits/s/Hz)')
ax.set_ylabel('Average detection probability $\\bar{P}_D$')
ax.set_ylim(-0.02, 1.02)
ax.set_title('Fig. 3 analogue: average detection rate vs. $\\Gamma$\n'
             f'(PFA={meta["PFA_ref"]:g}, L=30, this replication)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('./fig3_pd_vs_gamma.png', dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 4
pfa_grid = np.array(meta['pfa_grid'])
gamma_ref = meta['gamma_ref_fig4']


def entry_at_gamma(key, g):
    for e in R[key]:
        if abs(e['gamma'] - g) < 1e-9:
            return e
    return min(R[key], key=lambda e: abs(e['gamma'] - g))


fig, ax = plt.subplots(figsize=(7, 5))
for key in ['proposed', 'active', 'separated']:
    e = entry_at_gamma(key, gamma_ref)
    if e['sensor_data'] is None:
        continue
    pds = [np.mean([pd_maprt(s2, G, sigma2, pfa) for s2, G in e['sensor_data']])
           for pfa in pfa_grid]
    ax.plot(pfa_grid, pds, '-', **STYLE[key])
e = entry_at_gamma('glrt', gamma_ref)
if e['sensor_data'] is not None:
    pds = [np.mean([pd_glrt(s2, G, sigma2, pfa) for s2, G in e['sensor_data']])
           for pfa in pfa_grid]
    ax.plot(pfa_grid, pds, '-', **STYLE['glrt'])
so_data = R['sensing_only']['sensor_data']
pds_so = [np.mean([pd_maprt(s2, G, sigma2, pfa) for s2, G in so_data]) for pfa in pfa_grid]
ax.plot(pfa_grid, pds_so, ':', color='black', label='Sensing only')

ax.set_xscale('log')
ax.set_xlabel(r'False-alarm rate $P_{FA}$')
ax.set_ylabel('Average detection probability $\\bar{P}_D$')
ax.set_ylim(-0.02, 1.02)
ax.set_title(f'Fig. 4 analogue: average detection rate vs. $P_{{FA}}$\n'
             f'(at $\\Gamma$={gamma_ref}, L=30, this replication)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')
fig.tight_layout()
fig.savefig('./fig4_pd_vs_pfa.png', dpi=150)
plt.close(fig)

print('Saved fig2_placement.png, fig3_pd_vs_gamma.png, fig4_pd_vs_pfa.png')
