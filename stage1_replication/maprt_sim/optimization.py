"""
optimization.py
================
Joint UAV-placement + beamforming optimization via Alternating Optimization
(AO) / line search using scipy SLSQP on the original (non-relaxed) variables.
"""
import numpy as np
from scipy.optimize import minimize

from model import Scenario
from detector import G_of, rho_of


def _pack(W):
    return np.concatenate([W.real.ravel(), W.imag.ravel()])


def _unpack(x, shape):
    n = shape[0] * shape[1]
    re = x[:n].reshape(shape)
    im = x[n:].reshape(shape)
    return re + 1j * im


def _dominant_tx_dir(Bj):
    """Unit transmit vector maximizing ||Bj @ w||_2 (convention-agnostic)."""
    _, _, vh = np.linalg.svd(Bj, full_matrices=False)
    return vh[0].conj()


def sensor_list(sc: Scenario, include_uav=True, include_aps=True, ap_subset=None):
    """Returns list of 'sensor ids': None for UAV self-echo (j=0), else AP index."""
    ids = []
    if include_uav:
        ids.append(None)
    if include_aps:
        js = range(sc.J) if ap_subset is None else ap_subset
        ids.extend(list(js))
    return ids


def objective_terms(sc: Scenario, q0, W, sensors):
    """Return list of (mu_j, Bj) for the surrogate objective sum mu_j*Tr(W^H Bj^H Bj W)."""
    terms = []
    for j in sensors:
        sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
        mu = 2 * sc.L * sigma_j2 / sc.sigma2
        Bj = sc.Bj(q0, j)
        terms.append((mu, Bj))
    return terms


def zf_feasible_init(sc: Scenario, q0, Gamma, sensing_dirs=None):
    """
    Zero-forcing initializer: comm precoders w_1..w_K meet R_k = Gamma_k
    with minimum power and zero inter-user interference; remaining power
    goes to a dedicated sensing beam w_0 aimed at the target direction
    (projected onto the user null space when possible).
    Returns None if ZF power already exceeds PT.
    """
    K = sc.K
    H = np.stack([sc.hk(q0, k) for k in range(K)], axis=1)  # (Nt, K)
    Hpinv = np.linalg.pinv(H.conj().T)  # (Nt, K)
    req_p = (2.0 ** Gamma - 1.0) * sc.sigma2
    gains = np.array([np.abs(sc.hk(q0, k).conj() @ Hpinv[:, k]) for k in range(K)])
    gains = np.where(gains < 1e-12, 1e-12, gains)
    Wc = Hpinv * (np.sqrt(req_p) / gains)[None, :]
    p_used = np.real(np.trace(Wc.conj().T @ Wc))
    if p_used > sc.PT:
        return None
    p_left = sc.PT - p_used
    w0_dir = _dominant_tx_dir(sc.Bj(q0, None))
    Q, _ = np.linalg.qr(H)
    w0_proj = w0_dir - Q @ (Q.conj().T @ w0_dir)
    if np.linalg.norm(w0_proj) > 1e-8:
        w0 = w0_proj / np.linalg.norm(w0_proj) * np.sqrt(p_left)
    else:
        w0 = w0_dir * np.sqrt(p_left)
    return np.concatenate([w0.reshape(-1, 1), Wc], axis=1)


def optimize_beamforming(sc: Scenario, q0, sensors, Gamma, W_init=None, n_restarts=2, seed=0):
    """
    Solve (P2-1): max_W sum_j mu_j Tr(W^H Bj^H Bj W)
                  s.t. Tr(WW^H) <= PT,  R_k(q0,W) >= Gamma  for all k.
    """
    shape = (sc.Nt, sc.K + 1)
    rng = np.random.default_rng(seed)

    terms = objective_terms(sc, q0, None, sensors)
    Mats = [t[1] for t in terms]
    mus = np.array([t[0] for t in terms])
    obj_scale = max(
        float(sum(mu * np.real(np.trace(Bj.conj().T @ Bj)) for mu, Bj in zip(mus, Mats)) * sc.PT),
        1e-12,
    )
    w0_dir = _dominant_tx_dir(sc.Bj(q0, None))

    def neg_obj(x):
        W = _unpack(x, shape)
        val = 0.0
        for mu, Bj in zip(mus, Mats):
            M = Bj @ W
            val += mu * np.real(np.trace(M.conj().T @ M))
        return -val / obj_scale

    def power_con(x):
        W = _unpack(x, shape)
        return sc.PT - np.real(np.trace(W.conj().T @ W))

    def rate_cons(x):
        W = _unpack(x, shape)
        return sc.all_rates(q0, W) - Gamma

    cons = [{'type': 'ineq', 'fun': power_con},
            {'type': 'ineq', 'fun': rate_cons}]

    inits = []
    if W_init is not None:
        inits.append(W_init)
    zf = zf_feasible_init(sc, q0, Gamma)
    if zf is not None:
        inits.append(zf)
    for _ in range(n_restarts):
        Wr = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        Wr *= np.sqrt(sc.PT / shape[1]) / (np.linalg.norm(Wr, axis=0, keepdims=True) + 1e-12)
        Wr[:, 0] = w0_dir * np.sqrt(sc.PT / shape[1])
        inits.append(Wr)

    best = None
    for W0 in inits:
        scale = np.sqrt(sc.PT / max(np.real(np.trace(W0.conj().T @ W0)), 1e-12))
        x0 = _pack(W0 * min(scale, 1.0))
        res = minimize(
            neg_obj, x0, method='SLSQP', constraints=cons,
            options={'maxiter': 200, 'ftol': 1e-8},
        )
        feasible = power_con(res.x) >= -1e-6 and np.all(rate_cons(res.x) >= -1e-3)
        if feasible and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return zf if zf is not None else None
    return _unpack(best.x, shape)


def optimize_placement(sc: Scenario, W, q0_init, sensors, Gamma, trust_radius=60.0, n_restarts=6, seed=0):
    """Solve (P2-2): max_q0 sum_j rho_j(q0,W) s.t. R_k(q0,W) >= Gamma within trust region."""
    rng = np.random.default_rng(seed)

    def neg_obj(q0):
        total = 0.0
        for j in sensors:
            sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
            Bj = sc.Bj(q0, j)
            Gj = G_of(W, Bj, sc.L)
            total += rho_of(sigma_j2, Gj, sc.sigma2)
        return -total

    def rate_cons(q0):
        return sc.all_rates(q0, W) - 0.9 * Gamma

    def trust_con(q0):
        return trust_radius ** 2 - np.sum((q0 - q0_init) ** 2)

    cons = [{'type': 'ineq', 'fun': rate_cons},
            {'type': 'ineq', 'fun': trust_con}]

    best = None
    starts = [q0_init]
    for _ in range(n_restarts):
        ang = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0, trust_radius * 0.9)
        starts.append(q0_init + r * np.array([np.cos(ang), np.sin(ang)]))

    for s0 in starts:
        res = minimize(
            neg_obj, s0, method='SLSQP', constraints=cons,
            options={'maxiter': 200, 'ftol': 1e-10},
        )
        feasible = np.all(rate_cons(res.x) >= -1e-3) and trust_con(res.x) >= -1e-3
        if feasible and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return q0_init
    return best.x


def optimize_placement_search(sc: Scenario, sensors, Gamma, q0_start=None, q0_end=None,
                              n_points=7, n_restarts=2, seed=0):
    """Line search from q0_start to q0_end, re-optimizing W at every candidate."""
    if q0_start is None:
        q0_start = sc.q0
    if q0_end is None:
        q0_end = sc.qt
    ts = np.linspace(0.0, 1.0, n_points)
    best_q0, best_W, best_obj = q0_start, None, -np.inf
    for t in ts:
        q0 = (1 - t) * q0_start + t * q0_end
        W = optimize_beamforming(sc, q0, sensors, Gamma, n_restarts=n_restarts, seed=seed)
        if W is None:
            continue
        p_used = np.real(np.trace(W.conj().T @ W))
        rates = sc.all_rates(q0, W)
        if p_used > sc.PT + 1e-5 or np.any(rates < Gamma - 1e-2):
            continue
        obj = 0.0
        for j in sensors:
            sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
            Bj = sc.Bj(q0, j)
            Gj = G_of(W, Bj, sc.L)
            obj += rho_of(sigma_j2, Gj, sc.sigma2)
        if obj > best_obj:
            best_obj, best_q0, best_W = obj, q0, W
    if best_W is None:
        best_q0 = q0_start
        best_W = zf_feasible_init(sc, q0_start, Gamma)
    return best_q0, best_W


def alternating_optimize(sc: Scenario, Gamma, sensors=None, n_ao_iters=4,
                         q0_init=None, seed=0, verbose=False):
    """Full AO loop: alternate beamforming and placement subproblems."""
    if sensors is None:
        sensors = sensor_list(sc)
    q0 = np.array(q0_init if q0_init is not None else sc.q0, dtype=float)
    W = None
    for it in range(n_ao_iters):
        W = optimize_beamforming(sc, q0, sensors, Gamma, W_init=W, seed=seed + it)
        if W is None:
            return q0, None
        q0 = optimize_placement(sc, W, q0, sensors, Gamma, seed=seed + 100 + it)
        if verbose:
            print(f'  AO iter {it}: q0={q0}')
    W = optimize_beamforming(sc, q0, sensors, Gamma, W_init=W, seed=seed + 999)
    return q0, W


def separated_radar_search(sc, sensors, Gamma, q0_start=None, q0_end=None, n_points=7):
    """Separated-radar benchmark (no joint signal reuse, proxy for [2])."""
    if q0_start is None:
        q0_start = sc.q0
    if q0_end is None:
        q0_end = sc.qt
    ts = np.linspace(0.0, 1.0, n_points)
    best_q0, best_W, best_obj = None, None, -np.inf
    for t in ts:
        q0 = (1 - t) * q0_start + t * q0_end
        W = zf_feasible_init(sc, q0, Gamma)
        if W is None:
            continue
        obj = 0.0
        for j in sensors:
            sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
            Bj = sc.Bj(q0, j)
            Gj = G_of(W, Bj, sc.L)
            obj += rho_of(sigma_j2, Gj, sc.sigma2)
        if obj > best_obj:
            best_obj, best_q0, best_W = obj, q0, W
    if best_W is None:
        return q0_start, None
    return best_q0, best_W


def optimize_system(sc: Scenario, Gamma, sensors=None, q0_start=None, q0_end=None,
                    n_points=7, n_restarts=2, seed=0):
    """Line-search placement with W re-fit at every candidate + final refinement."""
    if sensors is None:
        sensors = sensor_list(sc)
    q0, W = optimize_placement_search(
        sc, sensors, Gamma, q0_start, q0_end,
        n_points=n_points, n_restarts=n_restarts, seed=seed,
    )
    if W is None:
        return q0, None
    W_ref = optimize_beamforming(
        sc, q0, sensors, Gamma, W_init=W, n_restarts=n_restarts, seed=seed + 999,
    )
    return q0, (W_ref if W_ref is not None else W)
