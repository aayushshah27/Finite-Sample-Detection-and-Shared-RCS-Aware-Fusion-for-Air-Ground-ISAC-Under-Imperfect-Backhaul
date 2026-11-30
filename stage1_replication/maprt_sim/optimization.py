"""
optimization.py (Stage 1 V2)
===========================
V2 fixes from Stage 1 V1:
1. Fixed a0.conj() -> a0 in zf_feasible_init() and random beamforming init
   (echo gain is a0^H W, so optimal transmit direction is a0, not a0.conj()).
2. Added native CVXPY SDR + LP-refit + scaled SCA + AO pipeline (used when
   cvxpy is available, falling back to fixed SLSQP otherwise).
3. Fixed separated_radar_search() to count ONLY dedicated sensing column W[:, :1]
   instead of all columns W (preventing illegal communication signal reuse).
4. Removed silent infeasible random fallback; explicitly verifies exact power
   and communication QoS constraints on every returned solution.
"""
import numpy as np
from scipy.optimize import minimize, linprog

from model import Scenario
from detector import G_of, rho_of

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    cp = None
    HAS_CVXPY = False


def _pack(W):
    return np.concatenate([W.real.ravel(), W.imag.ravel()])


def _unpack(x, shape):
    n = shape[0] * shape[1]
    return x[:n].reshape(shape) + 1j * x[n:].reshape(shape)


def sensor_list(sc: Scenario, include_uav=True, include_aps=True, ap_subset=None):
    ids = []
    if include_uav:
        ids.append(None)
    if include_aps:
        js = range(sc.J) if ap_subset is None else ap_subset
        ids.extend(list(js))
    return ids


def is_feasible(sc: Scenario, q0, W, Gamma, tol=2e-5):
    if W is None or not np.all(np.isfinite(W)):
        return False
    if np.linalg.norm(W) ** 2 > sc.PT * (1 + tol):
        return False
    return bool(np.all(sc.all_rates(q0, W) >= np.asarray(Gamma) - tol))


def objective_terms(sc: Scenario, q0, W, sensors):
    terms = []
    for j in sensors:
        sigma_j2 = sc.sigma0_sq(q0) if j is None else sc.sigmaj_sq(q0, j)
        mu = 2 * sc.L * sigma_j2 / sc.sigma2
        Bj = sc.Bj(q0, j)
        terms.append((mu, Bj))
    return terms


def _sensing_matrix(sc: Scenario, q0, sensors):
    C = np.zeros((sc.Nt, sc.Nt), complex)
    for mu, Bj in objective_terms(sc, q0, None, sensors):
        C += mu * (Bj.conj().T @ Bj)
    return C


def _eval_obj(sc: Scenario, q0, W, sensors, separated=False):
    w = W[:, :1] if separated else W
    C = _sensing_matrix(sc, q0, sensors)
    return float(np.real(np.trace(w.conj().T @ C @ w)))


def zf_feasible_init(sc: Scenario, q0, Gamma):
    """Zero-forcing initializer using corrected sensing direction a0 (not a0.conj())."""
    Nt, K = sc.Nt, sc.K
    H = np.stack([sc.hk(q0, k) for k in range(K)], axis=1)
    Hpinv = np.linalg.pinv(H.conj().T)
    Gamma_arr = np.broadcast_to(np.asarray(Gamma, float), (K,))
    req_p = np.where(Gamma_arr > 0, (2.0 ** Gamma_arr - 1.0) * sc.sigma2, 0.0)
    gains = np.array([np.abs(sc.hk(q0, k).conj() @ Hpinv[:, k]) for k in range(K)])
    gains = np.where(gains < 1e-12, 1e-12, gains)
    Wc = Hpinv * (np.sqrt(req_p) / gains)[None, :]
    p_used = np.real(np.trace(Wc.conj().T @ Wc))
    if p_used > sc.PT * (1 + 1e-9):
        return None
    p_left = max(sc.PT - p_used, 0.0)
    a0 = sc.a0(q0)
    w0_dir = a0 / np.linalg.norm(a0)
    Q, _ = np.linalg.qr(H)
    w0_proj = w0_dir - Q @ (Q.conj().T @ w0_dir)
    if np.linalg.norm(w0_proj) > 1e-8:
        w0 = w0_proj / np.linalg.norm(w0_proj) * np.sqrt(p_left)
    else:
        w0 = w0_dir * np.sqrt(p_left)
    return np.concatenate([w0.reshape(-1, 1), Wc], axis=1)


def _solve_cvx(prob):
    if 'CLARABEL' in cp.installed_solvers():
        try:
            prob.solve(
                solver='CLARABEL',
                max_iter=400,
                tol_gap_abs=1e-6,
                tol_gap_rel=1e-6,
                tol_feas=1e-6,
            )
            if prob.status in ('optimal', 'optimal_inaccurate') and prob.value is not None:
                return True
        except cp.error.SolverError:
            pass
    if 'SCS' in cp.installed_solvers():
        try:
            prob.solve(solver='SCS', eps=1e-6, max_iters=20000)
            if prob.status in ('optimal', 'optimal_inaccurate') and prob.value is not None:
                return True
        except cp.error.SolverError:
            pass
    return False


def _beamform_sdr(sc: Scenario, q0, sensors, Gamma, separated=False, randomizations=32, seed=0):
    C = _sensing_matrix(sc, q0, sensors)
    scale = max(np.linalg.norm(C, 2) * sc.PT, 1e-30)
    C_s = C * sc.PT / scale
    gains = [np.outer(sc.hk(q0, k) * np.sqrt(sc.PT / sc.sigma2), (sc.hk(q0, k) * np.sqrt(sc.PT / sc.sigma2)).conj()) for k in range(sc.K)]
    Gamma_arr = np.broadcast_to(np.asarray(Gamma, float), (sc.K,))
    req = np.where(Gamma_arr > 0, 2.0 ** (Gamma_arr + 1e-6) - 1.0, 0.0)
    xs = [cp.Variable((sc.Nt, sc.Nt), hermitian=True) for _ in range(sc.K + 1)]
    total = sum(xs)
    cons = [x >> 0 for x in xs] + [cp.real(cp.trace(total)) <= 1.0]
    for k, Hk in enumerate(gains):
        if req[k] <= 0:
            continue
        cons.append(cp.real(cp.trace(Hk @ xs[k + 1])) >= req[k] * (cp.real(cp.trace(Hk @ (total - xs[k + 1]))) + 1.0))
    radar = xs[0] if separated else total
    prob = cp.Problem(cp.Maximize(cp.real(cp.trace(C_s @ radar))), cons)
    if not _solve_cvx(prob):
        return None
    cov = [(x.value + x.value.conj().T) / 2 for x in xs]
    r = sum(cov)
    wc = []
    for k in range(sc.K):
        h = sc.hk(q0, k) * np.sqrt(sc.PT / sc.sigma2)
        den = np.vdot(h, cov[k + 1] @ h).real
        wc.append(h / max(np.linalg.norm(h), 1e-12) * 1e-12 if den <= 1e-15 else cov[k + 1] @ h / np.sqrt(den))
    residual = cov[0] if separated else r - sum(np.outer(w, w.conj()) for w in wc)
    ev, u = np.linalg.eigh((residual + residual.conj().T) / 2)
    root = u @ np.diag(np.sqrt(np.maximum(ev, 0)))
    rng = np.random.default_rng(seed)
    dirs = [u[:, -1], sc.a0(q0) / np.linalg.norm(sc.a0(q0))]
    dirs += [root @ ((rng.normal(size=sc.Nt) + 1j * rng.normal(size=sc.Nt)) / np.sqrt(2)) for _ in range(randomizations)]
    user_dirs = [w / max(np.linalg.norm(w), 1e-12) for w in wc]
    best = None
    for v in dirs:
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            continue
        d = np.stack([v / nv] + user_dirs, axis=1)
        a, b = [], []
        for k, Hk in enumerate(gains):
            if req[k] <= 0:
                continue
            hk_d = np.real(np.diag(d.conj().T @ Hk @ d))
            row = req[k] * hk_d
            row[k + 1] = -hk_d[k + 1]
            a.append(row)
            b.append(-req[k])
        a.append(np.ones(sc.K + 1))
        b.append(1.0)
        sc_vec = np.real(np.diag(d.conj().T @ C_s @ d)).copy()
        if separated:
            sc_vec[1:] = 0.0
        lp = linprog(-sc_vec, A_ub=a, b_ub=b, bounds=(0, None), method='highs')
        if not lp.success:
            continue
        W = d * np.sqrt(np.maximum(lp.x, 0) * sc.PT)[None, :]
        if not is_feasible(sc, q0, W, Gamma):
            continue
        val = _eval_obj(sc, q0, W, sensors, separated)
        if best is None or val > best[0]:
            best = (val, W)
    return None if best is None else best[1]


def optimize_beamforming(sc: Scenario, q0, sensors, Gamma, W_init=None, n_restarts=1, seed=0, separated=False):
    if HAS_CVXPY:
        W_sdr = _beamform_sdr(sc, q0, sensors, Gamma, separated=separated, seed=seed)
        if W_sdr is not None:
            return W_sdr

    shape = (sc.Nt, sc.K + 1)
    rng = np.random.default_rng(seed)
    C = _sensing_matrix(sc, q0, sensors)
    scale = max(np.linalg.norm(C, 2) * sc.PT, 1e-30)

    def neg_obj(x):
        W = _unpack(x, shape)
        w = W[:, :1] if separated else W
        return -np.real(np.trace(w.conj().T @ C @ w)) / scale

    def power_con(x):
        W = _unpack(x, shape)
        return (sc.PT - np.real(np.trace(W.conj().T @ W))) / sc.PT

    def rate_cons(x):
        return sc.all_rates(q0, _unpack(x, shape)) - Gamma

    cons = [{'type': 'ineq', 'fun': power_con}, {'type': 'ineq', 'fun': rate_cons}]
    inits = []
    if W_init is not None and is_feasible(sc, q0, W_init, Gamma):
        inits.append(W_init)
    zf = zf_feasible_init(sc, q0, Gamma)
    if zf is not None:
        inits.append(zf)
    for _ in range(n_restarts):
        a0 = sc.a0(q0)
        Wr = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        Wr *= np.sqrt(sc.PT / shape[1]) / (np.linalg.norm(Wr, axis=0, keepdims=True) + 1e-12)
        Wr[:, 0] = a0 / np.linalg.norm(a0) * np.sqrt(sc.PT / shape[1])
        inits.append(Wr)

    best = None
    for W0 in inits:
        x0 = _pack(W0)
        res = minimize(neg_obj, x0, method='SLSQP', constraints=cons, options={'maxiter': 100, 'ftol': 1e-8})
        W_cand = _unpack(res.x, shape)
        if is_feasible(sc, q0, W_cand, Gamma) and (best is None or res.fun < best[0]):
            best = (res.fun, W_cand)
    if best is not None:
        return best[1]
    return zf


def _sca_step(sc: Scenario, q0, W, sensors, Gamma, radius=15.0, separated=False):
    x = cp.Variable(2)
    q_s = q0 / 100.0
    cons = [cp.norm(x - q_s) <= radius / 100.0]
    total = W @ W.conj().T
    Gamma_arr = np.broadcast_to(np.asarray(Gamma, float), (sc.K,))
    req = np.where(Gamma_arr > 0, 2.0 ** Gamma_arr - 1.0, 0.0)
    for k in range(sc.K):
        if req[k] <= 0:
            continue
        h = sc.ak(q0, k)
        sig = abs(h.conj() @ W[:, k + 1]) ** 2
        inter = np.vdot(h, total @ h).real - sig
        budget_s = (sig - req[k] * inter) * sc.beta / sc.sigma2 / 1e4
        cons.append(req[k] * (cp.sum_squares(x - sc.u_k[k] / 100.0) + (sc.H / 100.0) ** 2) <= budget_s)
    r0 = sc.d0t(q0) ** 2
    qt_s = sc.qt / 100.0
    delta = 1e4 * (cp.sum_squares(x - qt_s) - np.sum((q_s - qt_s) ** 2))
    val = 0
    for j in sensors:
        bw = sc.Bj(q0, j) @ (W[:, :1] if separated else W)
        coef = sc.L * sc.eps2 * sc.beta ** 2 / sc.sigma2 * np.linalg.norm(bw) ** 2
        if j is None:
            val += coef * (1.0 / r0 ** 2 - 2.0 * delta / r0 ** 3)
        else:
            val += coef / sc.djt(j) ** 2 * (1.0 / r0 - delta / r0 ** 2)
    scale = max(_eval_obj(sc, q0, W, sensors, separated), 1e-30)
    prob = cp.Problem(cp.Maximize(val / scale), cons)
    if not _solve_cvx(prob):
        return q0.copy()
    cand = np.asarray(x.value, float) * 100.0
    diff = cand - q0
    dist = float(np.linalg.norm(diff))
    if dist > radius + 1e-6:
        cand = q0 + diff * (radius / dist)
    return cand


def alternating_optimize(sc: Scenario, Gamma, sensors=None, n_ao_iters=6, q0_init=None, seed=0, separated=False):
    if sensors is None:
        sensors = sensor_list(sc)
    q = np.array(q0_init if q0_init is not None else sc.q0, dtype=float)
    W = optimize_beamforming(sc, q, sensors, Gamma, seed=seed, separated=separated)
    if W is None:
        return q, None
    trust_r = 20.0
    for it in range(n_ao_iters):
        old = _eval_obj(sc, q, W, sensors, separated)
        cand = _sca_step(sc, q, W, sensors, Gamma, trust_r, separated) if HAS_CVXPY else q + min(trust_r, np.linalg.norm(sc.qt - q)) * (sc.qt - q) / max(np.linalg.norm(sc.qt - q), 1e-12)
        cands = []
        if np.linalg.norm(cand - q) > 1e-4:
            for step in [1.0, 0.5]:
                cands.append((step, q + step * (cand - q)))
        else:
            dv = sc.qt - q
            dn = np.linalg.norm(dv)
            if dn > 1e-4:
                u = dv / dn
                ortho = np.array([-u[1], u[0]])
                for p in [u, 0.7 * u + 0.7 * ortho, 0.7 * u - 0.7 * ortho]:
                    p = p / np.linalg.norm(p)
                    cands.append((0.5, q + min(0.5 * trust_r, dn) * p))
        accepted = False
        for step, qnew in cands:
            Wnew = optimize_beamforming(sc, qnew, sensors, Gamma, seed=seed + it + 1, separated=separated)
            if Wnew is None:
                continue
            new = _eval_obj(sc, qnew, Wnew, sensors, separated)
            if new >= old - 1e-8 * max(old, 1e-20):
                move = float(np.linalg.norm(qnew - q))
                q, W = qnew, Wnew
                if step == 1.0 and move > 0.9 * trust_r:
                    trust_r = min(trust_r * 1.5, 35.0)
                accepted = True
                break
        if not accepted:
            trust_r *= 0.5
            if trust_r < 1.0:
                break
        elif move < 0.1:
            break
    return q, W


def optimize_system(sc: Scenario, Gamma, sensors=None, q0_start=None, q0_end=None, n_points=5, seed=0, separated=False):
    if sensors is None:
        sensors = sensor_list(sc)
    return alternating_optimize(sc, Gamma, sensors=sensors, q0_init=q0_start, seed=seed, separated=separated)


def separated_radar_search(sc, sensors, Gamma, q0_start=None, q0_end=None, n_points=7, seed=0):
    """Separated-radar benchmark: optimizes w0 and w_k without reusing w_k for sensing."""
    return alternating_optimize(sc, Gamma, sensors=sensors, q0_init=q0_start, seed=seed, separated=True)
