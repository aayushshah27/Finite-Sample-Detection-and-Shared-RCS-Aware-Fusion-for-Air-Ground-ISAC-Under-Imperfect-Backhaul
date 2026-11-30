"""Temporal Doppler-bank detector and unified moving-waveform closed-loop tracker.

V2 upgrades from V1:
1. Retains V1's single-sensor temporal Doppler bank + AR(1) coherence tests.
2. Adds bistatic 3D Doppler shift geometry across UAV + J ground APs.
3. Adds an end-to-end joint moving-waveform CPI simulation coupling raw
   transmitted ISAC waveforms X = W S, evolving target geometry q_t(m),
   bistatic Doppler shifts, AR(1) RCS fluctuation, vectorized space-velocity
   matched filtering with empirical H0 calibration, Kalman position/velocity
   tracking, and adaptive UAV trajectory/beam replanning.
"""
import numpy as np
from .detection import complex_normal, empirical_threshold
from .localization import PositionTracker, uncertainty_cells
from .optimization import alternating_optimize, beamform, target_view


def doppler_scores(samples, frequencies, dt):
    t = np.arange(samples.shape[1]) * dt
    bank = np.exp(2j * np.pi * np.asarray(frequencies)[:, None] * t)
    return np.abs(samples @ bank.conj().T) ** 2 / samples.shape[1]


def temporal_samples(rng, n, L, snr, frequency=0.0, dt=0.001, coherence=1.0):
    """Total coherent SNR=snr for constant alpha and matched Doppler."""
    if not 0 <= coherence <= 1:
        raise ValueError('coherence must be in [0,1]')
    alpha = np.empty((n, L), complex)
    alpha[:, 0] = complex_normal(rng, n)
    for k in range(1, L):
        alpha[:, k] = coherence * alpha[:, k - 1] + np.sqrt(1 - coherence ** 2) * complex_normal(rng, n)
    phase = np.exp(2j * np.pi * frequency * np.arange(L) * dt)
    return np.sqrt(snr / L) * alpha * phase + complex_normal(rng, (n, L))


def calibrate_bank(rng, n, L, frequencies, pfa, dt=0.001):
    scores = doppler_scores(complex_normal(rng, (n, L)), frequencies, dt).max(axis=1)
    return empirical_threshold(scores, pfa)


def bistatic_doppler_hz(sc, q0, qt, vt, fc_hz=3.0e9):
    """Bistatic Doppler shifts [fd_0, fd_1, ..., fd_J] in Hz for 2D velocity vt."""
    c_light = 3.0e8
    lam = c_light / fc_hz
    vt_3d = np.array([vt[0], vt[1], 0.0], float)
    p_uav = np.array([q0[0], q0[1], sc.H], float)
    p_tgt = np.array([qt[0], qt[1], 0.0], float)
    u_tx = (p_tgt - p_uav) / np.linalg.norm(p_tgt - p_uav)
    fds = [-2.0 * float(np.dot(u_tx, vt_3d)) / lam]
    for j in range(sc.J):
        p_ap = np.array([sc.q_ap[j, 0], sc.q_ap[j, 1], sc.Ha], float)
        u_rx = (p_tgt - p_ap) / np.linalg.norm(p_tgt - p_ap)
        fds.append(-float(np.dot(u_tx + u_rx, vt_3d)) / lam)
    return np.asarray(fds, float)


class _SpaceVelocityBank:
    """Precomputed vectorized space-velocity bank exploiting rank-1 Bj(c) = b_j a_0^H."""

    def __init__(self, sc, q0, W, cells, vels, dt, fc_hz):
        self.sc = sc
        self.q0 = np.asarray(q0, float)
        self.W = W
        self.L = sc.L
        self.t = np.arange(self.L) * dt
        self.M = len(cells)
        self.V = len(vels)
        self.a0_cells = np.array([target_view(sc, c).a0(q0) for c in cells])  # (M, Nt)
        self.a0W = self.a0_cells.conj() @ W  # (M, K+1)
        tx_norm2 = np.sum(np.abs(self.a0W) ** 2, axis=1)  # (M,)

        self.sensors = [None] + list(range(sc.J))
        self.b_cells = []
        self.weights = []
        self.norms2 = []
        self.doppler_kernels = []

        for idx, j in enumerate(self.sensors):
            n_rx = sc.N0 if j is None else sc.Nj
            b_mat = np.array([target_view(sc, c).b0(q0) if j is None else target_view(sc, c).bj(j) for c in cells])
            vars_c = np.array([target_view(sc, c).sigma0_sq(q0) if j is None else target_view(sc, c).sigmaj_sq(q0, j) for c in cells])
            snr = sc.L * vars_c / sc.sigma2 * n_rx * tx_norm2
            w_maprt = snr / (1.0 + snr)
            fds = np.array([[bistatic_doppler_hz(sc, q0, c, v, fc_hz)[idx] for v in vels] for c in cells])
            kernel = np.exp(-2j * np.pi * fds[:, :, None] * self.t[None, None, :])  # (M, V, L)
            self.b_cells.append(b_mat)
            self.weights.append(w_maprt)
            self.norms2.append(np.maximum(self.L * n_rx * tx_norm2, 1e-30))
            self.doppler_kernels.append(kernel)

    def score_batch(self, Y_batch_norm, S_tx):
        """Score a batch of raw normalized sensor tensors: Y_batch_norm[idx] has shape (B, N_rx, L)."""
        B = Y_batch_norm[0].shape[0]
        # tx_seq: (M, L) = a_0(c)^H W S_tx
        tx_seq = self.a0W @ S_tx  # (M, L)
        total = np.zeros((B, self.M, self.V), float)
        for idx in range(len(self.sensors)):
            b_mat = self.b_cells[idx]  # (M, N_rx)
            # rx_seq: (B, M, L)
            rx_seq = np.einsum('mn,bnl->bml', b_mat.conj(), Y_batch_norm[idx])
            z = rx_seq * tx_seq.conj()[None, :, :]  # (B, M, L)
            # mf: (B, M, V)
            mf = np.einsum('bml,mvl->bmv', z, self.doppler_kernels[idx])
            energy = np.abs(mf) ** 2 / self.norms2[idx][None, :, None]
            total += energy * self.weights[idx][None, :, None]
        return total


def joint_moving_waveform_experiment(
    rng,
    sc,
    cells,
    q_tgt0=(85.0, 85.0),
    v_tgt=(4.0, 2.0),
    n_cpi=8,
    cpi_dt=1.0,
    sample_dt=0.001,
    fc_hz=3.0e9,
    coherence=0.98,
    gamma=0.2,
    pfa=0.01,
    replan=True,
    n_cal=400,
):
    """Unified raw-waveform moving-target detection, Doppler estimation, tracking, and replanning."""
    L = sc.L
    t = np.arange(L) * sample_dt
    vels = np.array([[vx, vy] for vx in (-4.0, 0.0, 4.0) for vy in (-4.0, 0.0, 4.0)], float)
    zero_idx = int(np.argmin(np.sum(vels ** 2, axis=1)))

    q_uav = sc.q0.copy()
    est_pos = np.mean(cells, axis=0)
    tracker = PositionTracker(est_pos, velocity=(0.0, 0.0), measurement_std=12.0, vel_std=3.0, accel_std=1.5)
    path = []

    for m in range(n_cpi):
        qt_true = np.asarray(q_tgt0, float) + np.asarray(v_tgt, float) * (m * cpi_dt)
        st_plan = target_view(sc, est_pos)
        st_plan.q0 = q_uav.copy()
        if replan:
            sol = alternating_optimize(
                st_plan, gamma, targets=uncertainty_cells(est_pos, 15.0), robust='worst', iterations=3, seed=10 + m
            )
            q_uav = sol.q
            W = sol.W
        else:
            W, _ = beamform(st_plan, q_uav, gamma, targets=uncertainty_cells(est_pos, 25.0), robust='worst', seed=10 + m)

        S_tx = complex_normal(rng, (sc.K + 1, L))
        bank = _SpaceVelocityBank(sc, q_uav, W, cells, vels, sample_dt, fc_hz)

        # Calibrate H0 threshold on raw noise waveforms in batches
        null_bank = []
        null_zero = []
        for start in range(0, n_cal, 80):
            bs = min(80, n_cal - start)
            y0_norm = [
                complex_normal(rng, (bs, sc.N0 if j is None else sc.Nj, L))
                for j in [None] + list(range(sc.J))
            ]
            sc0 = bank.score_batch(y0_norm, S_tx)
            null_bank.extend(sc0.max(axis=(1, 2)))
            null_zero.extend(sc0[:, :, zero_idx].max(axis=1))
        th_bank = empirical_threshold(null_bank, pfa)
        th_zero = empirical_threshold(null_zero, pfa)

        # Generate H1 raw multi-sensor spatio-temporal waveforms for the moving target
        eps_base = complex_normal(rng, 1)[0]
        X_tx = W @ S_tx
        fds_true = bistatic_doppler_hz(sc, q_uav, qt_true, v_tgt, fc_hz)
        st_true = target_view(sc, qt_true)
        y1_norm = []
        for idx, j in enumerate([None] + list(range(sc.J))):
            n_rx = sc.N0 if j is None else sc.Nj
            var = st_true.sigma0_sq(q_uav) if j is None else st_true.sigmaj_sq(q_uav, j)
            alpha_seq = np.empty(L, complex)
            alpha_seq[0] = eps_base
            for l in range(1, L):
                alpha_seq[l] = coherence * alpha_seq[l - 1] + np.sqrt(1 - coherence ** 2) * complex_normal(rng, 1)[0]
            alpha_seq = alpha_seq * np.sqrt(var)
            doppler_phase = np.exp(2j * np.pi * fds_true[idx] * t)
            echo_spatial = st_true.Bj(q_uav, j) @ X_tx
            signal = echo_spatial * (alpha_seq * doppler_phase)[None, :]
            noise = complex_normal(rng, (n_rx, L)) * np.sqrt(sc.sigma2)
            y1_norm.append(((signal + noise) / np.sqrt(sc.sigma2))[None, :, :])

        sc1 = bank.score_batch(y1_norm, S_tx)[0]
        sc_zero = sc1[:, zero_idx]
        det_bank = bool(sc1.max() > th_bank)
        det_zero = bool(sc_zero.max() > th_zero)
        m_idx, v_idx = np.unravel_index(np.argmax(sc1), sc1.shape)
        meas_pos = cells[m_idx] if det_bank else None
        meas_vel = vels[v_idx] if det_bank else None
        filtered = tracker.step(meas_pos, dt=cpi_dt, vel_measurement=meas_vel)
        est_pos = tracker.predict(dt=cpi_dt)
        path.append(
            {
                'cpi': m,
                'true_pos': qt_true.tolist(),
                'uav_pos': q_uav.tolist(),
                'detected_bank': det_bank,
                'detected_zero_doppler': det_zero,
                'measured_pos': meas_pos.tolist() if meas_pos is not None else None,
                'measured_vel': meas_vel.tolist() if meas_vel is not None else None,
                'filtered_pos': filtered.tolist(),
                'min_rate': float(sc.all_rates(q_uav, W).min()),
            }
        )
    rmse = float(np.sqrt(np.mean([np.sum((np.array(p['true_pos']) - np.array(p['filtered_pos'])) ** 2) for p in path])))
    return {
        'replan': replan,
        'fc_hz': fc_hz,
        'true_velocity': list(v_tgt),
        'bank_detection_rate': float(np.mean([p['detected_bank'] for p in path])),
        'zero_doppler_detection_rate': float(np.mean([p['detected_zero_doppler'] for p in path])),
        'tracking_rmse_m': rmse,
        'path': path,
    }
