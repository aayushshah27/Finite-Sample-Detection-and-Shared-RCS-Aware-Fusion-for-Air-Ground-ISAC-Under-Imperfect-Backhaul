"""Generate a human-readable summary from the V2 run's actual JSON values."""
from pathlib import Path


def interval(r):
    return f"{r['estimate']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"


def write_summary(data, out):
    out = Path(out)
    lines = [
        '# Executed Stage 2 V2 results',
        '',
        f"Profile: **{data['metadata']['profile']}**. Seed: {data['metadata']['seed']}. "
        f"Runtime: {data['metadata'].get('total_seconds', 0):.1f} s on the execution host.",
        '',
        '## Extension 1 — robust localization (MAPRT vs. GLRT cell scoring + Bayesian replanning)',
        '',
        '| INR | Whitening | Mode | Detection PD (95% CI) | Global PFA (95% CI) | RMSE (m) | Within 15 m |',
        '|---:|---|---|---|---:|---:|---|',
    ]
    for r in data['localization']['search']:
        rmse = f"{r['rmse_detected_m']:.2f}" if r['rmse_detected_m'] is not None else 'N/A'
        lines.append(
            f"| {r['inr']:g} | {r['whitening']} | {r.get('score_mode', 'maprt')} | "
            f"{interval(r['pd'])} | {interval(r['pfa'])} | {rmse} | {interval(r['detected_within_15m'])} |"
        )
    lines += [
        '',
        'Closed-loop Bayesian GridPosterior replanning:',
        '',
        '| Step | Detected | Raw meas (m) | Posterior mean (m) | Posterior err (m) | UAV pos (m) |',
        '|---:|---|---|---|---|---|',
    ]
    for s in data['localization']['detection_localization_replanning']:
        lines.append(
            f"| {s['step']} | {s['detected']} | {s['raw_measurement']} | "
            f"[{s['posterior_mean'][0]:.1f}, {s['posterior_mean'][1]:.1f}] | {s['posterior_err_m']:.2f} | "
            f"[{s['uav'][0]:.1f}, {s['uav'][1]:.1f}] |"
        )
    lines += ['', '| Beam design | Mean held-out local PD | Worst held-out local PD |', '|---|---:|---:|']
    for r in data['localization']['robust_design']:
        lines.append(f"| {r['design']} | {r['mean_local_pd']:.4f} | {r['worst_local_pd']:.4f} |")

    lines += [
        '',
        '## Extension 2 — finite-L detector, projected multi-target OMP, and unified moving-waveform tracking',
        '',
        '| Snapshots | Total SNR | Measured PD (95% CI) | Waveform-conditioned PD | Paper formula |',
        '|---:|---:|---|---:|---:|',
    ]
    for r in data['detector']['finite_L']:
        if r['L'] == 30:
            lines.append(
                f"| {r['L']} | {r['total_snr']:g} | {interval(r['pd'])} | "
                f"{r['pd_exact_conditional_on_waveform']:.4f} | {r['pd_paper']:.4f} |"
            )
    m = data['multitarget']
    lines += [
        '',
        f"Multi-target (separated `[80,80]` & `[120,120]`, {m['trials']} trials): "
        f"mean matched within 15 m = **{m['mean_targets_matched_within_15m']:.3f} of 2**, "
        f"mean unmatched false candidates = **{m['mean_unmatched_candidates']:.3f}**, "
        f"global H0 FA = {interval(m['global_h0_false_alarm'])}.",
        f"- Closer targets (`[85,95]` & `[115,105]`): matched = **{m['closer_targets']['mean_targets_matched_within_15m']:.3f} of 2**, "
        f"unmatched = **{m['closer_targets']['mean_unmatched_candidates']:.3f}**.",
        f"- Power-imbalanced (`1.0 : 0.5`): matched = **{m['power_imbalanced_targets']['mean_targets_matched_within_15m']:.3f} of 2**, "
        f"unmatched = **{m['power_imbalanced_targets']['mean_unmatched_candidates']:.3f}**.",
        '',
        '| Doppler (Hz), corr=1 | Stationary detector PD | Doppler-bank PD |',
        '|---:|---:|---:|',
    ]
    for r in data['mobility']['doppler']:
        if r['rcs_correlation'] == 1:
            lines.append(f"| {r['doppler_hz']:g} | {r['zero_doppler_pd']['estimate']:.4f} | {r['bank_pd']['estimate']:.4f} |")
    jr = data['mobility']['joint_moving_replan']
    jf = data['mobility']['joint_moving_fixed_uav']
    lines += [
        '',
        f"Unified raw-waveform moving-target experiment (target v={jr['true_velocity']} m/s, fc={jr['fc_hz']/1e9:.1f} GHz):",
        f"- Adaptive replanning: bank PD = {jr['bank_detection_rate']:.3f}, zero-Doppler PD = {jr['zero_doppler_detection_rate']:.3f}, tracking RMSE = **{jr['tracking_rmse_m']:.2f} m**.",
        f"- Fixed UAV comparator: bank PD = {jf['bank_detection_rate']:.3f}, zero-Doppler PD = {jf['zero_doppler_detection_rate']:.3f}, tracking RMSE = **{jf['tracking_rmse_m']:.2f} m**.",
        '',
        '## Extension 3 — backhaul-aware, shared-RCS, and erasure-aware fusion + scaling',
        '',
        '| Bit error / loss / delay (s) | Shared-RCS PFA (95% CI) | Naive PFA (95% CI) | V1 Indep-rule PD (shared RCS) | V2 Shared-RCS PD | V2 Shared+Erasure PD |',
        '|---|---|---|---|---:|---:|',
    ]
    for r in data['fusion']:
        k = r['link']
        lines.append(
            f"| {k['bit_error']:g} / {k['loss']:g} / {k['mean_delay']:g} | {interval(r['shared_rcs_rule_pfa'])} | "
            f"{interval(r['naive_pfa'])} | {r['shared_rcs_pd']['estimate']:.4f} | "
            f"{r['shared_rcs_shared_rule_pd']['estimate']:.4f} | {r['shared_rcs_erasure_rule_pd']['estimate']:.4f} |"
        )
    lines += ['', '| J | K | Method | Status | Time (s) | Mean local PD |', '|---:|---:|---|---|---:|---:|']
    for r in data['scaling']:
        method = {-1: 'Fixed-direction LP', 0: 'SDR, deterministic recovery', 32: 'SDR, randomized recovery'}[r['randomizations']]
        lines.append(
            f"| {r['J']} | {r['K']} | {method} | {r['status']} | {r['seconds']:.4f} | {r.get('mean_pd', float('nan')):.4f} |"
        )
    lines += [
        '',
        '## Baseline AO feasibility audit (V2 fixed trust-region + SDR)',
        '',
        '| Scheme | QoS target | Outcome | Mean local PD (exact law) | Final UAV q0 |',
        '|---|---:|---|---:|---|',
    ]
    for r in data['baseline']:
        outcome = r['status'] if r['status'] == 'feasible' else r['reason']
        pd = f"{r['mean_pd_exact']:.4f}" if r['status'] == 'feasible' else 'N/A'
        q_str = f"[{r['q'][0]:.1f}, {r['q'][1]:.1f}]" if 'q' in r else 'N/A'
        lines.append(f"| {r['kind']} | {r['gamma']:g} | {outcome} | {pd} | {q_str} |")
    lines.append('')
    (out / 'RUN_SUMMARY.md').write_text('\n'.join(lines))
