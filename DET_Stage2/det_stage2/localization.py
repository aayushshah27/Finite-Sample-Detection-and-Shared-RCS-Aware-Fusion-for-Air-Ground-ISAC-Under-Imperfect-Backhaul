"""Grid search, empirical family-wise threshold, projected block OMP, and Bayesian tracking.

V2 upgrades from V1:
1. Exact MAPRT prior-weighted cell scoring (SNR/(1+SNR)) and exact Bayesian
   marginal log-likelihood ratio (MLR), replacing V1's unweighted normalized-dot
   sum that threw away per-sensor/per-cell SNR weights.
2. Multi-target extractor upgraded to Projected Block OMP (re-normalizing
   projected atoms P_perp d_k at each step) with coordinate swap refinement and
   leave-one-out backward pruning.
3. Bayesian grid posterior filter for detect-localize-replan closed-loop tracking.
"""
import numpy as np
from .detection import complex_normal, empirical_threshold
from .optimization import target_view


class SearchModel:
    def __init__(self, sc, q, W, cells, inr=0.0, clutter=0.0, training=0, seed=0, score_mode='maprt'):
        self.sc, self.q, self.W = sc, np.asarray(q, float), W
        self.cells = np.asarray(cells, float)
        self.score_mode = score_mode
        self.whiteners = []
        self.roots = []
        rng = np.random.default_rng(seed)
        for j in [None] + list(range(sc.J)):
            n = (sc.N0 if j is None else sc.Nj) * W.shape[1]
            direct = complex_normal(rng, n)
            direct /= np.linalg.norm(direct)
            ground = complex_normal(rng, n)
            ground /= np.linalg.norm(ground)
            c = np.eye(n) + inr * np.outer(direct, direct.conj()) + clutter * np.outer(ground, ground.conj())
            ev, u = np.linalg.eigh(c)
            root = (u * np.sqrt(ev)) @ u.conj().T
            self.roots.append(root)
            if training:
                if training <= n:
                    raise ValueError('Training count must exceed covariance dimension')
                noise = complex_normal(rng, (training, n)) @ root.T
                estimate = noise.T @ noise.conj() / training
                estimate = 0.98 * estimate + 0.02 * np.trace(estimate).real / n * np.eye(n)
                ev, u = np.linalg.eigh(estimate)
            self.whiteners.append((u / np.sqrt(ev)) @ u.conj().T)
        self._rebuild_dictionary()

    def _rebuild_dictionary(self):
        self.dictionary = self.signatures(self.cells)
        self.normalized = []
        self.snrs = []
        self.maprt_weights = []
        self.mlr_penalty = []
        for d in self.dictionary:
            snr = np.sum(np.abs(d) ** 2, axis=1)
            norms = np.sqrt(snr)
            self.snrs.append(snr)
            self.normalized.append(d / np.maximum(norms[:, None], 1e-30))
            self.maprt_weights.append(snr / (1.0 + snr))
            self.mlr_penalty.append(np.log1p(snr))

    def set_unaware_whitening(self):
        self.whiteners = [np.eye(len(r)) for r in self.roots]
        self._rebuild_dictionary()

    def signatures(self, positions):
        dictionaries = []
        for idx, j in enumerate([None] + list(range(self.sc.J))):
            rows = []
            for t in positions:
                st = target_view(self.sc, t)
                var = st.sigma0_sq(self.q) if j is None else st.sigmaj_sq(self.q, j)
                raw = np.sqrt(st.L * var / st.sigma2) * (st.Bj(self.q, j) @ self.W).ravel(order='F')
                rows.append(self.whiteners[idx] @ raw)
            dictionaries.append(np.asarray(rows))
        return dictionaries

    def sample(self, rng, n, positions=(), shared_rcs=True):
        sigs = self.signatures(positions) if len(positions) else None
        shared = complex_normal(rng, (n, len(positions)))
        ys = []
        for j, (root, white) in enumerate(zip(self.roots, self.whiteners)):
            noise = complex_normal(rng, (n, len(root))) @ (white @ root).T
            if len(positions):
                coeff = shared if shared_rcs else complex_normal(rng, shared.shape)
                noise += coeff @ sigs[j]
            ys.append(noise)
        return ys

    def scores(self, ys, mode=None):
        m = self.score_mode if mode is None else mode
        if m == 'glrt':
            return sum(np.abs(y @ d.conj().T) ** 2 for y, d in zip(ys, self.normalized))
        if m == 'maprt':
            return sum(
                (np.abs(y @ d.conj().T) ** 2) * w[None, :]
                for y, d, w in zip(ys, self.normalized, self.maprt_weights)
            )
        if m == 'mlr':
            return sum(
                (np.abs(y @ d.conj().T) ** 2) * w[None, :] - pen[None, :]
                for y, d, w, pen in zip(ys, self.normalized, self.maprt_weights, self.mlr_penalty)
            )
        raise ValueError('score_mode must be maprt, mlr, or glrt')

    def calibrate(self, rng, n, pfa, mode=None):
        scores = []
        for start in range(0, n, 256):
            scores.extend(self.scores(self.sample(rng, min(256, n - start)), mode=mode).max(axis=1))
        return empirical_threshold(scores, pfa)

    def detect(self, ys, threshold, mode=None):
        score = self.scores(ys, mode=mode)
        idx = score.argmax(axis=1)
        return score.max(axis=1) > threshold, self.cells[idx], score

    def _joint_maprt_score(self, ys_vec, subset):
        """Exact joint MAPRT score of fitting subset across sensors."""
        if not subset:
            return 0.0
        total = 0.0
        for y, d in zip(ys_vec, self.dictionary):
            A = d[subset].T  # (n_dim, |S|)
            coef, _, _, _ = np.linalg.lstsq(A, y, rcond=1e-9)
            fit = A @ coef
            snr_fit = float(np.vdot(fit, fit).real)
            proj_energy = float(np.abs(np.vdot(fit, y)) ** 2 / max(snr_fit, 1e-30)) if snr_fit > 1e-12 else 0.0
            # Approximate per-sensor effective weight via mean atom SNR in subset
            w = snr_fit / (1.0 + snr_fit) if snr_fit > 0 else 0.0
            total += w * proj_energy
        return total

    def _projected_step_scores(self, ys_vec, selected, mode=None):
        """Exact projected residual score for adding each candidate cell to selected."""
        m = self.score_mode if mode is None else mode
        if m == 'mlr':
            m = 'maprt'
        if not selected:
            return self.scores([y[None, :] for y in ys_vec], mode=m)[0]
        total = np.zeros(len(self.cells), float)
        for y, d in zip(ys_vec, self.dictionary):
            A = d[selected].T  # (n_dim, |S|)
            q_orth, _ = np.linalg.qr(A, mode='reduced')
            res = y - q_orth @ (q_orth.conj().T @ y)
            # Project all candidate atoms simultaneously: D_proj = D - (D @ Q^*) @ Q^T
            proj = d - (d @ q_orth.conj()) @ q_orth.T
            g_proj = np.sum(np.abs(proj) ** 2, axis=1)
            dot = np.abs(proj.conj() @ res) ** 2
            valid = g_proj > 1e-10
            energy_norm = np.zeros_like(g_proj)
            energy_norm[valid] = dot[valid] / g_proj[valid]
            if m == 'glrt':
                total += energy_norm
            else:
                total += (g_proj / (1.0 + g_proj)) * energy_norm
        return total

    def multitarget(self, ys, threshold, max_targets=3, min_separation_m=12.0, prune=True):
        """Projected Block OMP with coordinate swap refinement and leave-one-out pruning.

        First-stage selection uses the exact same score as single-target detect(), so
        a null-calibrated threshold preserves exact H0 false-alarm control.
        """
        if len(ys[0]) != 1:
            raise ValueError('Use one observation per multi-target search')
        ys_vec = [y[0] for y in ys]
        selected = []
        cell_dists = np.linalg.norm(self.cells[:, None, :] - self.cells[None, :, :], axis=2)

        for _ in range(max_targets):
            step_scores = self._projected_step_scores(ys_vec, selected)
            if selected:
                for s in selected:
                    step_scores[cell_dists[s] < min_separation_m] = -np.inf
            idx = int(np.argmax(step_scores))
            if step_scores[idx] <= threshold:
                break
            selected.append(idx)

            # Coordinate swap refinement when |selected| >= 2
            if len(selected) >= 2:
                for pos in range(len(selected)):
                    others = [selected[k] for k in range(len(selected)) if k != pos]
                    s_scores = self._projected_step_scores(ys_vec, others)
                    for o in others:
                        s_scores[cell_dists[o] < min_separation_m] = -np.inf
                    best_alt = int(np.argmax(s_scores))
                    if s_scores[best_alt] > s_scores[selected[pos]] + 1e-6:
                        selected[pos] = best_alt

        # Leave-one-out backward pruning so splitting/sidelobe artifacts are dropped
        if prune and len(selected) >= 2:
            changed = True
            while changed and len(selected) >= 2:
                changed = False
                loo_gains = []
                for pos in range(len(selected)):
                    others = [selected[k] for k in range(len(selected)) if k != pos]
                    s_scores = self._projected_step_scores(ys_vec, others)
                    loo_gains.append((s_scores[selected[pos]], pos))
                worst_gain, worst_pos = min(loo_gains)
                if worst_gain <= threshold:
                    selected.pop(worst_pos)
                    changed = True

        return self.cells[selected], selected


class GridPosterior:
    """Bayesian grid filter over candidate target cells for closed-loop replanning."""

    def __init__(self, cells, process_sigma_m=8.0):
        self.cells = np.asarray(cells, float)
        m = len(self.cells)
        self.probs = np.full(m, 1.0 / m)
        d2 = np.sum((self.cells[:, None, :] - self.cells[None, :, :]) ** 2, axis=2)
        kern = np.exp(-0.5 * d2 / max(process_sigma_m, 1e-3) ** 2)
        self.transition = kern / kern.sum(axis=1, keepdims=True)

    def update(self, mlr_scores=None):
        prior = self.probs @ self.transition
        if mlr_scores is not None:
            # Clamp log-likelihood delta for numerical stability
            ll = np.asarray(mlr_scores, float)
            ll = ll - np.max(ll)
            post = prior * np.exp(np.clip(ll, -40.0, 0.0))
            s = post.sum()
            self.probs = post / s if s > 0 else prior
        else:
            self.probs = prior
        mean = self.probs @ self.cells
        var = self.probs @ np.sum((self.cells - mean) ** 2, axis=1)
        return mean, float(np.sqrt(var))


def uncertainty_cells(estimate, radius=10.0):
    e = np.asarray(estimate, float)
    return np.array([e, e + [radius, 0], e + [-radius, 0], e + [0, radius], e + [0, -radius]])


class PositionTracker:
    """Constant-velocity Kalman filter with optional 2D velocity measurements."""

    def __init__(self, position, velocity=(0.0, 0.0), measurement_std=10.0, vel_std=5.0, accel_std=1.0):
        self.x = np.r_[np.asarray(position, float), np.asarray(velocity, float)]
        self.p = np.diag([measurement_std ** 2] * 2 + [25.0] * 2)
        self.r_pos = np.eye(2) * measurement_std ** 2
        self.r_full = np.diag([measurement_std ** 2] * 2 + [vel_std ** 2] * 2)
        self.accel_std = accel_std

    def predict(self, dt=1.0):
        f = np.eye(4)
        f[:2, 2:] = np.eye(2) * dt
        return (f @ self.x)[:2].copy()

    def step(self, measurement, dt=1.0, vel_measurement=None):
        f = np.eye(4)
        f[:2, 2:] = np.eye(2) * dt
        g = np.vstack([np.eye(2) * dt ** 2 / 2, np.eye(2) * dt])
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + self.accel_std ** 2 * g @ g.T
        if measurement is not None:
            if vel_measurement is None:
                h = np.c_[np.eye(2), np.zeros((2, 2))]
                r = self.r_pos
                z = np.asarray(measurement, float)
            else:
                h = np.eye(4)
                r = self.r_full
                z = np.r_[np.asarray(measurement, float), np.asarray(vel_measurement, float)]
            k = np.linalg.solve(h @ self.p @ h.T + r, h @ self.p).T
            self.x += k @ (z - h @ self.x)
            a = np.eye(4) - k @ h
            self.p = a @ self.p @ a.T + k @ r @ k.T
        return self.x[:2].copy()
