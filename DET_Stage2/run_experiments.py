"""Run all three extensions in Stage 2 V2. Quick is a fast research run; full is wider."""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import scipy, cvxpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from det_stage2.model import Scenario
from det_stage2.detection import (
    complex_normal,
    threshold,
    pd_exact,
    pd_paper,
    binomial_interval,
    finite_waveform_energy,
)
from det_stage2.optimization import beamform, beamform_light, alternating_optimize, snrs, target_view
from det_stage2.localization import SearchModel, GridPosterior, uncertainty_cells, PositionTracker
from det_stage2.mobility import temporal_samples, doppler_scores, calibrate_bank, joint_moving_waveform_experiment
from det_stage2.fusion import (
    delivered_prob,
    design_fusion,
    design_shared_rcs_fusion,
    design_erasure_fusion,
    q_out_of_p,
    correlated_decisions,
    transmit,
    transmit_erasure,
    apply_rule,
)


def rate_record(bits):
    k = int(np.count_nonzero(bits))
    n = len(bits)
    return {'estimate': k / n, 'successes': k, 'trials': n, 'ci95': binomial_interval(k, n)}


def detector_study(rng, n):
    records = []
    for L in [6, 10, 30, 100, 1000]:
        for rho in [0.1, 1.0, 10.0]:
            h0, h1, c, g = finite_waveform_energy(rng, n, L, 4, rho)
            pfa = 0.01
            t = threshold(pfa)
            records.append(
                {
                    'L': L,
                    'total_snr': rho,
                    'pfa': rate_record(h0 > t),
                    'pd': rate_record(h1 > t),
                    'pd_exact_orthogonal': float(pd_exact(rho, pfa)),
                    'pd_exact_conditional_on_waveform': float(np.mean(pfa ** (1 / (1 + rho * g / L)))),
                    'pd_paper': float(pd_paper(rho, pfa)),
                    'map_glrt_disagreements': int(np.count_nonzero((h1 > t) != (c * h1 > c * t))),
                }
            )
    prior = []
    y = complex_normal(rng, n) * np.sqrt(1 + 3.0)
    for ratio in [0.1, 0.5, 1.0, 2.0, 10.0]:
        c = 3 * ratio / (1 + 3 * ratio)
        prior.append({'assumed_to_true_prior_ratio': ratio, 'pd': rate_record(2 * c * np.abs(y) ** 2 > c * threshold(0.01))})
    rcs_models = []
    for model in ['gaussian', 'constant_modulus', 'heavy_tail', 'swerling_II']:
        if model == 'gaussian':
            alpha = complex_normal(rng, n)
        elif model == 'constant_modulus':
            alpha = np.exp(2j * np.pi * rng.random(n))
        elif model == 'heavy_tail':
            alpha = complex_normal(rng, n) * np.sqrt(np.exp(rng.normal(-0.5, 1.0, n)))
        else:
            alpha = complex_normal(rng, n) / np.sqrt(30)
        y = np.sqrt(3.0) * alpha + complex_normal(rng, n)
        rcs_models.append({'model': model, 'pd': rate_record(2 * np.abs(y) ** 2 > threshold(0.01))})
    return {
        'finite_L': records,
        'prior_variance_mismatch': prior,
        'rcs_model_mismatch': rcs_models,
        'zero_snr': {'exact_pd': 0.01, 'paper_pd': float(pd_paper(0, 0.01))},
    }


def baseline_study(full):
    rows = []
    seeds = range(3) if full else [0]
    for seed in seeds:
        sc = Scenario(seed=seed, eps2=5000, **({} if full else dict(Nt=6, N0=6, Nj=6, J=3, K=3)))
        for gamma in ([0.0, 0.2, 0.8, 1.4, 2.0] if full else [0.2, 0.8]):
            for kind in ['joint', 'active', 'separated', 'sensing_only']:
                try:
                    g = 0.0 if kind == 'sensing_only' else gamma
                    sensors = [None] if kind == 'active' else None
                    sol = alternating_optimize(
                        sc,
                        g,
                        iterations=12 if full else 10,
                        radius=15.0,
                        separated=kind == 'separated',
                        sensors=sensors,
                        seed=seed,
                    )
                    local_snrs = snrs(sc, sol.q, sol.W, kind == 'separated')
                    if kind == 'active':
                        local_snrs = local_snrs[:1]
                    rows.append(
                        {
                            'seed': seed,
                            'gamma': gamma,
                            'kind': kind,
                            'status': 'feasible',
                            'q': sol.q.tolist(),
                            'mean_pd_exact': float(pd_exact(local_snrs, sc.PFA).mean()),
                            'mean_pd_paper': float(pd_paper(local_snrs, sc.PFA).mean()),
                            'snrs': local_snrs.tolist(),
                            'ao_log': sol.log,
                            'min_rate': float(sc.all_rates(sol.q, sol.W).min()),
                            'power_fraction': float(np.linalg.norm(sol.W) ** 2 / sc.PT),
                        }
                    )
                except RuntimeError as e:
                    rows.append({'seed': seed, 'gamma': gamma, 'kind': kind, 'status': 'failed', 'reason': str(e)})
    return rows


def search_study(rng, full, out):
    sc = Scenario(Nt=6, N0=6, Nj=6, J=3, K=3, eps2=5000, seed=4, PFA=0.01)
    estimate = np.array([100.0, 100.0])
    truth = np.array([110.0, 90.0])
    sc.qt = estimate.copy()
    cells = np.array([[x, y] for x in np.arange(60, 141, 10) for y in np.arange(60, 141, 10)])
    W, _ = beamform(sc, sc.q0, 0.2, targets=uncertainty_cells(estimate, 30), robust='worst')
    rows = []
    ncal = 8000 if full else 2000
    ntest = 2000 if full else 600
    v1_glrt_map = None
    v2_maprt_map = None

    for inr in [0.0, 10.0, 100.0]:
        for whitening in ['oracle', 'estimated', 'unaware']:
            for score_mode in (['maprt', 'glrt'] if whitening == 'oracle' and inr in (0.0, 100.0) else ['maprt']):
                model = SearchModel(
                    sc,
                    sc.q0,
                    W,
                    cells,
                    inr=inr,
                    clutter=inr,
                    training=1000 if whitening == 'estimated' else 0,
                    seed=5,
                    score_mode=score_mode,
                )
                if whitening == 'unaware':
                    model.set_unaware_whitening()
                th = model.calibrate(rng, ncal, 0.01)
                h0 = model.sample(rng, ntest)
                h1 = model.sample(rng, ntest, [truth])
                fa, _, _ = model.detect(h0, th)
                detected, pos, scores = model.detect(h1, th)
                errors = np.linalg.norm(pos - truth, axis=1)
                row = {
                    'inr': inr,
                    'whitening': whitening,
                    'score_mode': score_mode,
                    'threshold': th,
                    'pfa': rate_record(fa),
                    'pd': rate_record(detected),
                    'rmse_detected_m': float(np.sqrt(np.mean(errors[detected] ** 2))) if detected.any() else None,
                    'detected_within_15m': rate_record(detected & (errors <= 15)),
                }
                rows.append(row)
                if inr == 0.0 and whitening == 'oracle':
                    if score_mode == 'glrt':
                        v1_glrt_map = scores.mean(axis=0).reshape(9, 9).T
                    elif score_mode == 'maprt':
                        v2_maprt_map = scores.mean(axis=0).reshape(9, 9).T

    # Closed-loop detect -> Bayesian GridPosterior update -> adaptive uncertainty replan
    q = sc.q0.copy()
    posterior = GridPosterior(cells, process_sigma_m=8.0)
    est_curr = estimate.copy()
    rad_curr = 20.0
    loop = []
    for step in range(4):
        st = target_view(sc, est_curr)
        st.q0 = q.copy()
        sol = alternating_optimize(
            st, 0.2, targets=uncertainty_cells(est_curr, min(rad_curr, 25.0)), robust='worst', iterations=4, seed=step
        )
        model = SearchModel(st, sol.q, sol.W, cells, inr=10, clutter=10, training=500, seed=7, score_mode='maprt')
        th = model.calibrate(rng, ncal, 0.01)
        obs = model.sample(rng, 1, [truth])
        flag, loc, _ = model.detect(obs, th)
        mlr = model.scores(obs, mode='mlr')[0]
        post_mean, post_std = posterior.update(mlr if flag[0] else None)
        loop.append(
            {
                'step': step,
                'planning_estimate': est_curr.tolist(),
                'uav': sol.q.tolist(),
                'detected': bool(flag[0]),
                'raw_measurement': loc[0].tolist() if flag[0] else None,
                'posterior_mean': post_mean.tolist(),
                'posterior_std_m': post_std,
                'posterior_err_m': float(np.linalg.norm(post_mean - truth)),
                'min_rate': float(st.all_rates(sol.q, sol.W).min()),
            }
        )
        est_curr = post_mean
        rad_curr = max(10.0, min(25.0, post_std))
        q = sol.q

    # Plot search comparison (V1 unweighted GLRT vs V2 MAPRT)
    if v1_glrt_map is not None and v2_maprt_map is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, mat, title in zip(
            axes,
            [v1_glrt_map, v2_maprt_map],
            ['V1 Unweighted GLRT Score Map', 'V2 SNR-Weighted MAPRT Score Map'],
        ):
            im = ax.imshow(mat, extent=[55, 145, 55, 145], origin='lower', aspect='equal')
            ax.scatter(*truth, c='red', marker='x', s=80, lw=2, label='True target')
            ax.set(xlabel='x (m)', ylabel='y (m)', title=title)
            ax.legend(loc='upper right', fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / 'extension1_search.png', dpi=160)
        plt.close(fig)

    # Robust vs nominal across identical held-out off-center target locations
    robust_rows = []
    heldout_common = sc.qt + rng.uniform(-30, 30, (100, 2))
    for design in ['nominal', 'mean', 'worst']:
        targets = None if design == 'nominal' else uncertainty_cells(sc.qt, 25)
        w, log = beamform(sc, sc.q0, 0.2, targets=targets, robust='mean' if design == 'nominal' else design)
        ps = np.array([pd_exact(snrs(target_view(sc, t), sc.q0, w), 0.01).mean() for t in heldout_common])
        robust_rows.append({'design': design, 'mean_local_pd': float(ps.mean()), 'worst_local_pd': float(ps.min()), 'log': log})
    return {'search': rows, 'detection_localization_replanning': loop, 'robust_design': robust_rows}


def _eval_multitarget(rng, model, th, truth_pts, n_trials, rel_amplitudes=None):
    matches = []
    false = []
    null = []
    for _ in range(n_trials):
        if rel_amplitudes is None:
            ys = model.sample(rng, 1, truth_pts)
        else:
            # Independent amplitudes scaled by rel_amplitudes
            sigs = model.signatures(truth_pts)
            eps = complex_normal(rng, (1, len(truth_pts))) * np.asarray(rel_amplitudes)[None, :]
            ys = []
            for j, (root, white) in enumerate(zip(model.roots, model.whiteners)):
                noise = complex_normal(rng, (1, len(root))) @ (white @ root).T
                ys.append(noise + eps @ sigs[j])
        found, _ = model.multitarget(ys, th, max_targets=3)
        if len(found):
            distances = np.linalg.norm(np.asarray(truth_pts)[:, None, :] - found[None, :, :], axis=2)
            a, b = linear_sum_assignment(distances)
            good = int(np.sum(distances[a, b] <= 15.0))
        else:
            good = 0
        matches.append(good)
        false.append(len(found) - good)
        empty, _ = model.multitarget(model.sample(rng, 1), th, max_targets=3)
        null.append(len(empty) > 0)
    return {
        'trials': n_trials,
        'targets': np.asarray(truth_pts).tolist(),
        'mean_targets_matched_within_15m': float(np.mean(matches)),
        'mean_unmatched_candidates': float(np.mean(false)),
        'global_h0_false_alarm': rate_record(null),
    }


def multitarget_study(rng, full):
    sc = Scenario(Nt=6, N0=6, Nj=6, J=4, K=2, eps2=20000, seed=6, PFA=0.01)
    cells = np.array([[x, y] for x in np.arange(60, 141, 10) for y in np.arange(60, 141, 10)])
    # Wide-area surveillance beam illuminates the entire search grid instead of one point
    coarse = np.array([[x, y] for x in (75.0, 100.0, 125.0) for y in (75.0, 100.0, 125.0)])
    w_wide, _ = beamform(sc, sc.q0, 0.2, targets=coarse, robust='mean')
    model_v2 = SearchModel(sc, sc.q0, w_wide, cells, score_mode='maprt')
    th_v2 = model_v2.calibrate(rng, 6000 if full else 2000, 0.01)
    n = 250 if full else 80

    sep_res = _eval_multitarget(rng, model_v2, th_v2, [[80.0, 80.0], [120.0, 120.0]], n)
    close_res = _eval_multitarget(rng, model_v2, th_v2, [[85.0, 95.0], [115.0, 105.0]], n)
    imb_res = _eval_multitarget(rng, model_v2, th_v2, [[80.0, 80.0], [120.0, 120.0]], n, rel_amplitudes=[1.0, 0.5])
    return {
        'trials': n,
        'targets': [[80.0, 80.0], [120.0, 120.0]],
        'mean_targets_matched_within_15m': sep_res['mean_targets_matched_within_15m'],
        'mean_unmatched_candidates': sep_res['mean_unmatched_candidates'],
        'global_h0_false_alarm': sep_res['global_h0_false_alarm'],
        'closer_targets': close_res,
        'power_imbalanced_targets': imb_res,
        'threshold': th_v2,
        'method': 'Projected Block OMP + coordinate swap + leave-one-out pruning + wide-area beam',
    }


def mobility_study(rng, n, full):
    L = 30
    freqs = np.arange(-200, 201, 25)
    dt = 0.001
    pfa = 0.01
    tb = calibrate_bank(rng, 10000, L, freqs, pfa, dt)
    tz = -np.log(pfa)
    rows = []
    null = complex_normal(rng, (n, L))
    null_bank = rate_record(doppler_scores(null, freqs, dt).max(axis=1) > tb)
    null_zero = rate_record(doppler_scores(null, [0], dt)[:, 0] > tz)
    for fd in [0.0, 50.0, 125.0, 137.0]:
        for corr in [1.0, 0.95, 0.7]:
            y = temporal_samples(rng, n, L, 10.0, fd, dt, corr)
            score = doppler_scores(y, freqs, dt)
            rows.append(
                {
                    'doppler_hz': fd,
                    'rcs_correlation': corr,
                    'zero_doppler_pd': rate_record(doppler_scores(y, [0], dt)[:, 0] > tz),
                    'bank_pd': rate_record(score.max(axis=1) > tb),
                    'frequency_rmse_hz': float(np.sqrt(np.mean((freqs[score.argmax(axis=1)] - fd) ** 2))),
                }
            )
    # Unified raw-waveform moving target + bistatic Doppler + Kalman + online replanning
    sc = Scenario(Nt=6, N0=6, Nj=6, J=4, K=2, eps2=20000, seed=8)
    cells = np.array([[x, y] for x in np.arange(60, 141, 20) for y in np.arange(60, 141, 20)])
    joint_replan = joint_moving_waveform_experiment(
        rng, sc, cells, q_tgt0=(80.0, 80.0), v_tgt=(4.0, 2.0), n_cpi=10 if full else 8, replan=True, n_cal=600 if full else 250
    )
    joint_static = joint_moving_waveform_experiment(
        rng, sc, cells, q_tgt0=(80.0, 80.0), v_tgt=(4.0, 2.0), n_cpi=10 if full else 8, replan=False, n_cal=600 if full else 250
    )
    return {
        'doppler': rows,
        'bank_pfa': null_bank,
        'zero_doppler_pfa': null_zero,
        'joint_moving_replan': joint_replan,
        'joint_moving_fixed_uav': joint_static,
        'tracking_rmse_m': joint_replan['tracking_rmse_m'],
    }


def fusion_study(rng, n):
    snr = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 10.0])
    pfa = 0.01
    p0 = np.full(6, pfa)
    p1 = pd_exact(snr, pfa)
    rows = []
    for bit_error, loss, delay in [(0.0, 0.0, 0.0), (0.02, 0.1, 0.01), (0.1, 0.2, 0.05)]:
        kwargs = dict(bit_error=bit_error, loss=loss, mean_delay=delay, deadline=0.05)
        delivered0 = delivered_prob(p0, **kwargs)
        delivered1 = delivered_prob(p1, **kwargs)
        aware_indep = design_fusion(delivered0, delivered1, 0.01)
        aware_shared = design_shared_rcs_fusion(snr, pfa, 0.01, **kwargs, erasure=False)
        aware_erasure_shared = design_shared_rcs_fusion(snr, pfa, 0.01, **kwargs, erasure=True)
        aware_erasure_indep = design_erasure_fusion(p0, p1, 0.01, **kwargs)
        naive = design_fusion(p0, p1, 0.01)

        h0_raw = rng.random((n, 6)) < p0
        h0_bin = transmit(rng, h0_raw, **kwargs)
        h0_ter = transmit_erasure(rng, h0_raw, **kwargs)

        row = {
            'link': kwargs,
            'aware_pfa': rate_record(apply_rule(rng, h0_bin, aware_indep)),
            'shared_rcs_rule_pfa': rate_record(apply_rule(rng, h0_bin, aware_shared)),
            'erasure_shared_pfa': rate_record(apply_rule(rng, h0_ter, aware_erasure_shared, base=3)),
            'naive_pfa': rate_record(apply_rule(rng, h0_bin, naive)),
            'independence_prediction_pd': aware_indep['pd'],
            'shared_rcs_prediction_pd': aware_shared['pd'],
            'erasure_shared_prediction_pd': aware_erasure_shared['pd'],
            'erasure_indep_prediction_pd': aware_erasure_indep['pd'],
            'eta_paper': int(min(6, np.ceil(6 / (1 + p1.mean())))),
        }
        for shared in [False, True]:
            raw1 = correlated_decisions(rng, n, snr, pfa, shared)
            b1 = transmit(rng, raw1, **kwargs)
            t1 = transmit_erasure(rng, raw1, **kwargs)
            tag = 'shared_rcs' if shared else 'independent_rcs'
            row[f'{tag}_pd'] = rate_record(apply_rule(rng, b1, aware_indep))
            row[f'{tag}_shared_rule_pd'] = rate_record(apply_rule(rng, b1, aware_shared))
            row[f'{tag}_erasure_rule_pd'] = rate_record(apply_rule(rng, t1, aware_erasure_shared, base=3))
        choices = [
            (q_out_of_p(delivered1, e), e, q_out_of_p(delivered0, e))
            for e in range(1, 8)
            if q_out_of_p(delivered0, e) <= 0.01
        ]
        row['best_feasible_integer_count_rule'] = max(choices)
        rows.append(row)
    return rows


def scaling_study(full):
    rows = []
    for seed in (range(3) if full else [0]):
        for J in (range(2, 11) if full else [2, 5, 10]):
            for K in (range(2, 11) if full else [2, 5]):
                sc = Scenario(J=J, K=K, seed=seed, eps2=5000)
                start = time.perf_counter()
                for randomizations in [-1, 0, 32]:
                    try:
                        w, log = (
                            beamform_light(sc, sc.q0, 0.2)
                            if randomizations == -1
                            else beamform(sc, sc.q0, 0.2, randomizations=randomizations, seed=seed)
                        )
                        rows.append(
                            {
                                'seed': seed,
                                'J': J,
                                'K': K,
                                'randomizations': randomizations,
                                'status': 'feasible',
                                'mean_pd': float(pd_exact(snrs(sc, sc.q0, w), 0.01).mean()),
                                'backhaul_bits_per_interval': J + 1,
                                'backhaul_bps_at_10Hz': 10 * (J + 1),
                                **log,
                            }
                        )
                    except RuntimeError as e:
                        rows.append(
                            {
                                'seed': seed,
                                'J': J,
                                'K': K,
                                'randomizations': randomizations,
                                'status': 'failed',
                                'reason': str(e),
                                'seconds': time.perf_counter() - start,
                            }
                        )
    return rows


def make_figures(data, out):
    # Extension 2 validation: 3 panels (finite-L, Doppler bank, unified moving-waveform tracking)
    rows = data['detector']['finite_L']
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for rho in [0.1, 1.0, 10.0]:
        r = [x for x in rows if x['total_snr'] == rho]
        ax[0].plot([x['L'] for x in r], [x['pd']['estimate'] for x in r], '-o', label=f'SNR={rho:g}')
        ax[0].axhline(r[0]['pd_paper'], ls=':', alpha=0.5)
    ax[0].set(xscale='log', xlabel='Snapshots L (fixed total SNR)', ylabel='Detection probability')
    ax[0].legend(fontsize=8)
    ax[0].set_title('Finite-L MC vs. paper formula')

    m = [x for x in data['mobility']['doppler'] if x['rcs_correlation'] == 1.0]
    ax[1].plot([x['doppler_hz'] for x in m], [x['zero_doppler_pd']['estimate'] for x in m], '-o', label='Zero Doppler')
    ax[1].plot([x['doppler_hz'] for x in m], [x['bank_pd']['estimate'] for x in m], '-o', label='Calibrated bank')
    ax[1].set(xlabel='True Doppler (Hz)', ylabel='Detection probability', title='Doppler-bank vs. static')
    ax[1].legend(fontsize=8)

    tr = data['mobility']['joint_moving_replan']['path']
    true_xy = np.array([p['true_pos'] for p in tr])
    filt_xy = np.array([p['filtered_pos'] for p in tr])
    uav_xy = np.array([p['uav_pos'] for p in tr])
    ax[2].plot(true_xy[:, 0], true_xy[:, 1], 'k-o', ms=4, label='True target path')
    ax[2].plot(filt_xy[:, 0], filt_xy[:, 1], 'r--s', ms=4, label='Kalman + Doppler track')
    ax[2].plot(uav_xy[:, 0], uav_xy[:, 1], 'b-^', ms=4, label='Adaptive UAV path')
    ax[2].set(xlabel='x (m)', ylabel='y (m)', title='Unified moving-waveform loop')
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / 'extension2_validation.png', dpi=160)
    plt.close(fig)

    # Extension 3 fusion: PFA control + shared-RCS PD comparison
    r = data['fusion']
    x = np.arange(len(r))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].bar(x - 0.18, [z['shared_rcs_rule_pfa']['estimate'] for z in r], 0.36, label='V2 Link+RCS aware')
    ax[0].bar(x + 0.18, [z['naive_pfa']['estimate'] for z in r], 0.36, label='Ideal-link rule on real link')
    ax[0].axhline(0.01, color='black', ls='--', label='Global target PFA')
    ax[0].set_xticks(x, ['Ideal', 'Mild', 'Severe'])
    ax[0].set(ylabel='Measured global PFA', title='Backhaul-aware PFA control')
    ax[0].legend(fontsize=8)

    ax[1].bar(x - 0.25, [z['shared_rcs_pd']['estimate'] for z in r], 0.25, label='V1 Aware (indep. rule)')
    ax[1].bar(x, [z['shared_rcs_shared_rule_pd']['estimate'] for z in r], 0.25, label='V2 Shared-RCS rule')
    ax[1].bar(x + 0.25, [z['shared_rcs_erasure_rule_pd']['estimate'] for z in r], 0.25, label='V2 Shared-RCS + Erasure')
    ax[1].set_xticks(x, ['Ideal', 'Mild', 'Severe'])
    ax[1].set(ylabel='Measured global PD (shared RCS)', title='Shared-RCS & erasure fusion gain')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'extension3_fusion.png', dpi=160)
    plt.close(fig)

    # Baseline AO comparison plot
    b = [row for row in data['baseline'] if row['seed'] == 0 and row['status'] == 'feasible']
    if b:
        gammas = sorted({row['gamma'] for row in b})
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        for kind, label, marker in [
            ('sensing_only', 'Sensing only (Gamma=0)', 'k:^'),
            ('joint', 'Proposed Joint MAPRT', 'b-o'),
            ('separated', 'Separated radar', 'm-d'),
            ('active', 'Active sensing (UAV only)', 'g-s'),
        ]:
            ys = [next((row['mean_pd_exact'] for row in b if row['kind'] == kind and row['gamma'] == g), np.nan) for g in gammas]
            ax.plot(gammas, ys, marker, lw=2, label=label)
        ax.set(xlabel='QoS target Gamma (bits/s/Hz)', ylabel='Mean local PD (exact law)', ylim=(0, 1.02))
        ax.set_title('Stage 2 V2 Baseline AO Verification (Fixed Trust-Region + SDR)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / 'baseline_comparison.png', dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261102)
    start = time.perf_counter()
    n = 50000 if args.full else 10000
    data = {
        'metadata': {
            'version': 'v2',
            'profile': 'full' if args.full else 'quick',
            'seed': 20261102,
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'cvxpy': cvxpy.__version__,
            'solvers': cvxpy.installed_solvers(),
            'eps2_demo': 5000,
        }
    }
    tasks = [
        ('detector', lambda: detector_study(rng, n)),
        ('baseline', lambda: baseline_study(args.full)),
        ('localization', lambda: search_study(rng, args.full, out)),
        ('multitarget', lambda: multitarget_study(rng, args.full)),
        ('mobility', lambda: mobility_study(rng, n, args.full)),
        ('fusion', lambda: fusion_study(rng, n)),
        ('scaling', lambda: scaling_study(args.full)),
    ]
    for name, fn in tasks:
        print('Running', name, flush=True)
        t = time.perf_counter()
        data[name] = fn()
        data['metadata'][name + '_seconds'] = time.perf_counter() - t
        (out / 'results.json').write_text(json.dumps(data, indent=2))
        print('Completed', name, 'in', round(time.perf_counter() - t, 2), 's', flush=True)
    data['metadata']['total_seconds'] = time.perf_counter() - start
    make_figures(data, out)
    from det_stage2.reporting import write_summary

    write_summary(data, out)
    (out / 'results.json').write_text(json.dumps(data, indent=2))
    print('Saved', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
