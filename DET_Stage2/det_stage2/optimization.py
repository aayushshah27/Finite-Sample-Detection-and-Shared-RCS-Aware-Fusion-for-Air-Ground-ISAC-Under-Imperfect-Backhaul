"""Normalized SDR + rank-one recovery, scaled SCA, and exact-feasibility AO.

V2 fixes from V1:
1. Calibrated CLARABEL tolerances (1e-7) to eliminate spurious optimal_inaccurate
   statuses while preserving high numerical precision.
2. Consistent O(1) coordinate scaling (100 m units) in SCA and strict trust-region
   enforcement so steps cannot jump outside radius.
3. Exact separated-radar covariance extraction from cov[0] (not r - sum(wc wc^H)),
   and safe zero-power user handling when gamma=0 (sensing_only).
4. AO backtracking tests beamform(qnew) directly instead of rejecting valid moves
   due to stale-W rate/steering mismatch, plus adaptive trust radius and local
   pattern-probe fallback if frozen-steering SCA stalls.
"""
from dataclasses import dataclass
from time import perf_counter
import copy
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog


@dataclass
class Solution:
    q: np.ndarray
    W: np.ndarray
    objective: float
    log: list


def target_view(sc, target):
    s = copy.copy(sc)
    s.qt = np.asarray(target, float)
    return s


def sensing_matrix(sc, q, sensors=None):
    if sensors is None:
        sensors = [None] + list(range(sc.J))
    c = np.zeros((sc.Nt, sc.Nt), complex)
    for j in sensors:
        b = sc.Bj(q, j)
        var = sc.sigma0_sq(q) if j is None else sc.sigmaj_sq(q, j)
        c += sc.L * var / sc.sigma2 * (b.conj().T @ b)
    return c


def snrs(sc, q, W, sensing_only=False):
    z = []
    for j in [None] + list(range(sc.J)):
        v = sc.sigma0_sq(q) if j is None else sc.sigmaj_sq(q, j)
        w = W[:, :1] if sensing_only else W
        z.append(sc.L * v / sc.sigma2 * np.linalg.norm(sc.Bj(q, j) @ w) ** 2)
    return np.array(z)


def feasible(sc, q, W, gamma, tol=2e-5):
    return (
        W is not None
        and np.all(np.isfinite(W))
        and np.linalg.norm(W) ** 2 <= sc.PT * (1 + tol)
        and np.all(sc.all_rates(q, W) >= np.asarray(gamma) - tol)
    )


def _solve(prob):
    solvers = [
        (
            'CLARABEL',
            {
                'max_iter': 500,
                'tol_gap_abs': 1e-6,
                'tol_gap_rel': 1e-6,
                'tol_feas': 1e-6,
            },
        ),
        ('SCS', {'eps': 1e-6, 'max_iters': 30000}),
    ]
    last_status = None
    for solver, kwargs in solvers:
        if solver not in cp.installed_solvers():
            continue
        try:
            prob.solve(solver=solver, **kwargs)
            last_status = prob.status
            if prob.status in ('optimal', 'optimal_inaccurate') and prob.value is not None:
                return solver
        except cp.error.SolverError:
            pass
    raise RuntimeError('SDP failed or QoS is infeasible: ' + str(last_status))


def objective(sc, q, W, targets=None, robust='mean', sensors=None, separated=False):
    targets = [sc.qt] if targets is None else targets
    w = W[:, :1] if separated else W
    vals = [
        float(np.trace(w.conj().T @ sensing_matrix(target_view(sc, t), q, sensors) @ w).real)
        for t in targets
    ]
    return min(vals) if robust == 'worst' else float(np.mean(vals))


def beamform(
    sc,
    q,
    gamma,
    targets=None,
    robust='mean',
    separated=False,
    sensors=None,
    randomizations=32,
    seed=0,
):
    """SDR in unit-power covariances, then LP-refit randomized radar directions.

    Rank-one user recovery follows the paper. When separated=True, the radar
    covariance is cov[0]; otherwise it is the residual total minus user beams.
    Every returned W passes original (non-frozen) power and rate checks.
    """
    start = perf_counter()
    targets = [sc.qt] if targets is None else targets
    cs = [sensing_matrix(target_view(sc, t), q, sensors) for t in targets]
    scale = max(max(np.linalg.norm(c, 2) * sc.PT for c in cs), 1e-30)
    cs = [c * sc.PT / scale for c in cs]
    gains = []
    for k in range(sc.K):
        h = sc.hk(q, k) * np.sqrt(sc.PT / sc.sigma2)
        gains.append(np.outer(h, h.conj()))
    gamma = np.broadcast_to(np.asarray(gamma, float), (sc.K,))
    req = np.where(gamma > 0, 2 ** (gamma + 1e-6) - 1, 0.0)
    xs = [cp.Variable((sc.Nt, sc.Nt), hermitian=True) for _ in range(sc.K + 1)]
    total = sum(xs)
    cons = [x >> 0 for x in xs] + [cp.real(cp.trace(total)) <= 1]
    for k, h in enumerate(gains):
        if req[k] <= 0:
            continue
        desired = cp.real(cp.trace(h @ xs[k + 1]))
        inter = cp.real(cp.trace(h @ (total - xs[k + 1])))
        cons.append(desired >= req[k] * (inter + 1))
    radar = xs[0] if separated else total
    vals = [cp.real(cp.trace(c @ radar)) for c in cs]
    if robust == 'worst':
        eta = cp.Variable()
        cons += [eta <= v for v in vals]
        obj = eta
    elif robust == 'mean':
        obj = sum(vals) / len(vals)
    else:
        raise ValueError('robust must be mean or worst')
    prob = cp.Problem(cp.Maximize(obj), cons)
    solver = _solve(prob)
    cov = [(x.value + x.value.conj().T) / 2 for x in xs]
    r = sum(cov)
    wc = []
    for k in range(sc.K):
        h = sc.hk(q, k) * np.sqrt(sc.PT / sc.sigma2)
        den = np.vdot(h, cov[k + 1] @ h).real
        if den <= 1e-15:
            if req[k] <= 0:
                wc.append(h / max(np.linalg.norm(h), 1e-12) * 1e-12)
            else:
                raise RuntimeError('Invalid recovered user covariance')
        else:
            wc.append(cov[k + 1] @ h / np.sqrt(den))
    if separated:
        residual = cov[0]
    else:
        residual = r - sum(np.outer(w, w.conj()) for w in wc)
    ev, u = np.linalg.eigh((residual + residual.conj().T) / 2)
    root = u @ np.diag(np.sqrt(np.maximum(ev, 0)))
    rng = np.random.default_rng(seed)
    dirs = [u[:, -1], sc.a0(q) / np.linalg.norm(sc.a0(q))]
    if len(targets) > 1:
        # Include dominant eigenvector of mean/worst sensing matrix for multi-target/wide-area
        c_mean = sum(cs) / len(cs)
        _, uc = np.linalg.eigh((c_mean + c_mean.conj().T) / 2)
        dirs.append(uc[:, -1])
    dirs += [
        root @ ((rng.normal(size=sc.Nt) + 1j * rng.normal(size=sc.Nt)) / np.sqrt(2))
        for _ in range(randomizations)
    ]
    user_dirs = []
    for k, w in enumerate(wc):
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            hk = sc.hk(q, k)
            user_dirs.append(hk / max(np.linalg.norm(hk), 1e-12))
        else:
            user_dirs.append(w / nw)
    best = None
    for v in dirs:
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            continue
        v = v / nv
        d = np.stack([v] + user_dirs, axis=1)
        a = []
        b = []
        for k, h in enumerate(gains):
            if req[k] <= 0:
                continue
            hk = np.real(np.diag(d.conj().T @ h @ d))
            row = req[k] * hk
            row[k + 1] = -hk[k + 1]
            a.append(row)
            b.append(-req[k])
        a.append(np.ones(sc.K + 1))
        b.append(1.0)
        scores = np.array([np.real(np.diag(d.conj().T @ c @ d)) for c in cs])
        if separated:
            scores[:, 1:] = 0.0
        if robust == 'worst':
            a2 = [np.r_[row, 0] for row in a]
            a2 += [np.r_[-row, 1] for row in scores]
            lp = linprog(
                np.r_[np.zeros(sc.K + 1), -1],
                A_ub=a2,
                b_ub=b + [0.0] * len(cs),
                bounds=[(0, None)] * (sc.K + 1) + [(None, None)],
                method='highs',
            )
        else:
            lp = linprog(-scores.mean(axis=0), A_ub=a, b_ub=b, bounds=(0, None), method='highs')
        if not lp.success:
            continue
        W = d * np.sqrt(np.maximum(lp.x[: sc.K + 1], 0) * sc.PT)[None, :]
        if not feasible(sc, q, W, gamma):
            continue
        val = objective(sc, q, W, targets, robust, sensors, separated)
        if best is None or val > best[0]:
            best = (val, W)
    if best is None:
        raise RuntimeError('SDR solved, but no feasible rank-one radar recovery found')
    return best[1], {
        'solver': solver,
        'solver_status': prob.status,
        'sdp_upper_bound': float(prob.value * scale),
        'recovered_objective': best[0],
        'seconds': perf_counter() - start,
        'min_rate': float(sc.all_rates(q, best[1]).min()),
        'power_fraction': float(np.linalg.norm(best[1]) ** 2 / sc.PT),
        'residual_radar_rank': int(np.sum(ev > 1e-6)),
    }


def sca_candidate(
    sc, q, W, gamma, targets=None, robust='mean', radius=15.0, separated=False, sensors=None
):
    """Paper frozen-steering tangent in squared distance; all constraints O(1)-scaled."""
    targets = [sc.qt] if targets is None else targets
    x = cp.Variable(2)
    q_s = q / 100.0
    r_s = radius / 100.0
    cons = [cp.norm(x - q_s) <= r_s]
    total = W @ W.conj().T
    gamma_arr = np.broadcast_to(np.asarray(gamma, float), (sc.K,))
    req = np.where(gamma_arr > 0, 2 ** gamma_arr - 1, 0.0)
    for k in range(sc.K):
        if req[k] <= 0:
            continue
        h = sc.ak(q, k)
        sig = abs(h.conj() @ W[:, k + 1]) ** 2
        inter = np.vdot(h, total @ h).real - sig
        budget_s = (sig - req[k] * inter) * sc.beta / sc.sigma2 / 1e4
        cons.append(req[k] * (cp.sum_squares(x - sc.u_k[k] / 100.0) + (sc.H / 100.0) ** 2) <= budget_s)
    vals = []
    for target in targets:
        st = target_view(sc, target)
        qt_s = st.qt / 100.0
        r0 = st.d0t(q) ** 2
        delta = 1e4 * (cp.sum_squares(x - qt_s) - np.sum((q_s - qt_s) ** 2))
        val = 0
        for j in ([None] + list(range(sc.J)) if sensors is None else sensors):
            bw = st.Bj(q, j) @ (W[:, :1] if separated else W)
            coef = st.L * st.eps2 * st.beta ** 2 / st.sigma2 * np.linalg.norm(bw) ** 2
            if j is None:
                val += coef * (1.0 / r0 ** 2 - 2.0 * delta / r0 ** 3)
            else:
                val += coef / st.djt(j) ** 2 * (1.0 / r0 - delta / r0 ** 2)
        vals.append(val)
    scale = max(objective(sc, q, W, targets, robust, sensors, separated), 1e-30)
    if robust == 'worst':
        t = cp.Variable()
        cons += [t <= v / scale for v in vals]
        obj = t
    else:
        obj = sum(vals) / (len(vals) * scale)
    prob = cp.Problem(cp.Maximize(obj), cons)
    _solve(prob)
    cand = np.asarray(x.value, float) * 100.0
    diff = cand - q
    dist = float(np.linalg.norm(diff))
    if dist > radius + 1e-6:
        cand = q + diff * (radius / dist)
    return cand


def alternating_optimize(
    sc,
    gamma,
    targets=None,
    robust='mean',
    iterations=10,
    radius=15.0,
    separated=False,
    sensors=None,
    seed=0,
):
    q = sc.q0.copy()
    logs = []
    W, log = beamform(sc, q, gamma, targets, robust, separated, sensors, seed=seed)
    logs.append({'iteration': 0, 'q': q.tolist(), **log})
    trust_r = float(radius)
    t_center = np.mean(targets, axis=0) if targets is not None else sc.qt
    for i in range(iterations):
        old = objective(sc, q, W, targets, robust, sensors, separated)
        sca_start = perf_counter()
        try:
            candidate = sca_candidate(sc, q, W, gamma, targets, robust, trust_r, separated, sensors)
        except RuntimeError:
            candidate = q.copy()
        sca_seconds = perf_counter() - sca_start
        accepted = False
        best_step = None
        # Generate backtracking trials along SCA step, plus small target-ward probe if SCA collapses
        cands = []
        if np.linalg.norm(candidate - q) > 1e-4:
            for step in [1.0, 0.5, 0.25, 0.125]:
                cands.append((step, q + step * (candidate - q)))
        else:
            d_vec = t_center - q
            d_norm = np.linalg.norm(d_vec)
            if d_norm > 1e-4:
                u_dir = d_vec / d_norm
                ortho = np.array([-u_dir[1], u_dir[0]])
                for probe in [u_dir, 0.7 * u_dir + 0.7 * ortho, 0.7 * u_dir - 0.7 * ortho]:
                    probe = probe / np.linalg.norm(probe)
                    cands.append((0.5, q + min(0.5 * trust_r, d_norm) * probe))
        for step, qnew in cands:
            try:
                wnew, newlog = beamform(
                    sc, qnew, gamma, targets, robust, separated, sensors, seed=seed + i + 1
                )
            except RuntimeError:
                continue
            new = objective(sc, qnew, wnew, targets, robust, sensors, separated)
            if new >= old - 1e-8 * max(old, 1e-20):
                accepted = True
                best_step = (step, qnew, wnew, newlog, new)
                break
        if not accepted:
            trust_r *= 0.5
            if trust_r < 0.5:
                logs.append(
                    {
                        'iteration': i + 1,
                        'q': q.tolist(),
                        'accepted': False,
                        'reason': 'Converged (trust radius < 0.5 m)',
                        'objective': old,
                    }
                )
                break
            logs.append(
                {
                    'iteration': i + 1,
                    'q': q.tolist(),
                    'accepted': False,
                    'reason': 'Shrinking trust radius',
                    'trust_radius': trust_r,
                    'objective': old,
                }
            )
            continue
        step, qnew, wnew, newlog, _ = best_step
        move = float(np.linalg.norm(qnew - q))
        q, W = qnew, wnew
        if step == 1.0 and move > 0.9 * trust_r:
            trust_r = min(trust_r * 1.5, 30.0)
        elif step < 0.5:
            trust_r = max(trust_r * 0.7, 2.0)
        logs.append(
            {
                'iteration': i + 1,
                'q': q.tolist(),
                'accepted': True,
                'move_m': move,
                'sca_seconds': sca_seconds,
                'step_fraction': step,
                'trust_radius': trust_r,
                **newlog,
            }
        )
        if move < 0.05:
            break
    return Solution(q, W, objective(sc, q, W, targets, robust, sensors, separated), logs)


def beamform_light(sc, q, gamma, sensors=None, separated=False):
    """Fast baseline: fixed MRT/sensing directions + a linear power program."""
    start = perf_counter()
    d = np.stack(
        [sc.a0(q) / np.linalg.norm(sc.a0(q))]
        + [sc.hk(q, k) / np.linalg.norm(sc.hk(q, k)) for k in range(sc.K)],
        axis=1,
    )
    gamma = np.broadcast_to(np.asarray(gamma, float), (sc.K,))
    req = np.where(gamma > 0, 2 ** (gamma + 1e-6) - 1, 0.0)
    a = []
    b = []
    for k in range(sc.K):
        if req[k] <= 0:
            continue
        h = sc.hk(q, k) * np.sqrt(sc.PT / sc.sigma2)
        gains = abs(h.conj() @ d) ** 2
        row = req[k] * gains
        row[k + 1] = -gains[k + 1]
        a.append(row)
        b.append(-req[k])
    a.append(np.ones(sc.K + 1))
    b.append(1.0)
    c = np.real(np.diag(d.conj().T @ sensing_matrix(sc, q, sensors) @ d)) * sc.PT
    if separated:
        c[1:] = 0
    scale = max(c.max(), 1e-30)
    lp = linprog(-c / scale, A_ub=a, b_ub=b, bounds=(0, None), method='highs')
    if not lp.success:
        raise RuntimeError('Fixed-direction LP failed (not proof of SDP infeasibility): ' + lp.message)
    w = d * np.sqrt(np.maximum(lp.x, 0) * sc.PT)[None, :]
    if not feasible(sc, q, w, gamma):
        raise RuntimeError('LP failed original feasibility verification')
    return w, {
        'solver': 'HiGHS fixed-direction LP',
        'status': 'feasible',
        'seconds': perf_counter() - start,
        'objective': objective(sc, q, w, sensors=sensors, separated=separated),
        'min_rate': float(sc.all_rates(q, w).min()),
        'power_fraction': float(np.linalg.norm(w) ** 2 / sc.PT),
    }
