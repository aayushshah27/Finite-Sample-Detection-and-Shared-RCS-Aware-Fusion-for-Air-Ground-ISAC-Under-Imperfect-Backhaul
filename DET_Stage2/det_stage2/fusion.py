"""Independent-link, shared-RCS marginalized, and 3-symbol erasure fusion rules.

V2 upgrades from V1:
1. Exact shared-RCS marginalized NP fusion via Gauss-Laguerre quadrature over
   |epsilon|^2 ~ Exp(1), accounting for positive H1 dependence across sensors.
2. Explicit 3-symbol ternary channel {0, 1, E=2} where lost or late packets
   are flagged as erasures (E) instead of silently collapsed to H0 (0).
"""
import itertools
import numpy as np
from scipy.stats import expon, ncx2
from .detection import complex_normal


def delivered_prob(p, bit_error=0.0, loss=0.0, mean_delay=0.0, deadline=1.0):
    """Late/lost messages map to zero; receiver uses this binary channel."""
    if np.any(np.asarray(bit_error) < 0) or np.any(np.asarray(bit_error) > 0.5):
        raise ValueError('bit_error must lie in [0,.5]')
    if np.any(np.asarray(loss) < 0) or np.any(np.asarray(loss) > 1):
        raise ValueError('loss must lie in [0,1]')
    ontime = 1.0 if mean_delay == 0 else expon.cdf(deadline, scale=mean_delay)
    return (1 - np.asarray(loss)) * ontime * (np.asarray(bit_error) + (1 - 2 * np.asarray(bit_error)) * np.asarray(p))


def delivered_ternary_probs(p, bit_error=0.0, loss=0.0, mean_delay=0.0, deadline=1.0):
    """3-symbol channel {0, 1, E=2}: returns probabilities (q0, q1, qE) per sensor."""
    if np.any(np.asarray(bit_error) < 0) or np.any(np.asarray(bit_error) > 0.5):
        raise ValueError('bit_error must lie in [0,.5]')
    if np.any(np.asarray(loss) < 0) or np.any(np.asarray(loss) > 1):
        raise ValueError('loss must lie in [0,1]')
    ontime = 1.0 if mean_delay == 0 else expon.cdf(deadline, scale=mean_delay)
    rx_prob = (1.0 - np.asarray(loss)) * ontime
    e = np.asarray(bit_error)
    p = np.asarray(p)
    q1 = rx_prob * (e + (1.0 - 2.0 * e) * p)
    q0 = rx_prob * ((1.0 - e) - (1.0 - 2.0 * e) * p)
    qE = np.broadcast_to(1.0 - rx_prob, q1.shape).astype(float)
    return q0, q1, qE


def distribution(p):
    p = np.asarray(p, float)
    bits = np.array(list(itertools.product([0, 1], repeat=len(p))))
    probs = np.prod(np.where(bits, p, 1 - p), axis=1)
    return bits, probs


def ternary_distribution(q0, q1, qE):
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    qE = np.asarray(qE, float)
    syms = np.array(list(itertools.product([0, 1, 2], repeat=len(q0))))
    probs = np.ones(len(syms), float)
    for j in range(len(q0)):
        probs *= np.where(syms[:, j] == 0, q0[j], np.where(syms[:, j] == 1, q1[j], qE[j]))
    return syms, probs


def llr(bits, p0, p1):
    p0 = np.clip(p0, 1e-15, 1 - 1e-15)
    p1 = np.clip(p1, 1e-15, 1 - 1e-15)
    return bits @ np.log(p1 / p0) + (1 - bits) @ np.log((1 - p1) / (1 - p0))


def _np_from_distributions(patterns, a, b, global_pfa=0.01):
    a_safe = np.maximum(a, 1e-300)
    b_safe = np.maximum(b, 1e-300)
    scores = np.where((a == 0) & (b > 0), np.inf, np.log(b_safe / a_safe))
    order = np.argsort(-scores, kind='stable')
    rule = np.zeros(len(a))
    remaining = global_pfa
    for idx in order:
        if a[idx] <= remaining:
            rule[idx] = 1.0
            remaining -= a[idx]
        elif a[idx] > 0:
            rule[idx] = remaining / a[idx]
            break
    return {
        'bits': patterns,
        'rule': rule,
        'pfa': float(a @ rule),
        'pd': float(b @ rule),
        'scores': scores,
    }


def design_fusion(p0, p1, global_pfa=0.01):
    """Optimal randomized NP test for independent, heterogeneous binary links."""
    bits, a = distribution(p0)
    _, b = distribution(p1)
    return _np_from_distributions(bits, a, b, global_pfa)


def shared_rcs_joint_probs(
    snrs, pfa, bit_error=0.0, loss=0.0, mean_delay=0.0, deadline=1.0, erasure=False, n_quad=48
):
    """Exact H1 joint pattern distribution under shared Swerling-I RCS epsilon ~ CN(0,1).

    Conditional on x = |epsilon|^2 ~ Exp(1), sensor decisions are independent
    with local detection prob Q_1(sqrt(2*snr_j*x), sqrt(-2*ln(pfa))).
    """
    snrs = np.asarray(snrs, float)
    nodes, weights = np.polynomial.laguerre.laggauss(n_quad)
    thresh = -2.0 * np.log(pfa)
    # Conditional local detection probability matrix: (n_quad, P)
    p_cond = ncx2.sf(thresh, 2, 2.0 * nodes[:, None] * snrs[None, :])
    if not erasure:
        patterns = np.array(list(itertools.product([0, 1], repeat=len(snrs))))
        probs = np.zeros(len(patterns), float)
        for w, pc in zip(weights, p_cond):
            pd_del = delivered_prob(pc, bit_error, loss, mean_delay, deadline)
            probs += w * np.prod(np.where(patterns, pd_del, 1.0 - pd_del), axis=1)
        return patterns, probs
    patterns = np.array(list(itertools.product([0, 1, 2], repeat=len(snrs))))
    probs = np.zeros(len(patterns), float)
    for w, pc in zip(weights, p_cond):
        q0, q1, qE = delivered_ternary_probs(pc, bit_error, loss, mean_delay, deadline)
        term = np.ones(len(patterns), float)
        for j in range(len(snrs)):
            term *= np.where(patterns[:, j] == 0, q0[j], np.where(patterns[:, j] == 1, q1[j], qE[j]))
        probs += w * term
    return patterns, probs


def design_shared_rcs_fusion(
    snrs,
    pfa,
    global_pfa=0.01,
    bit_error=0.0,
    loss=0.0,
    mean_delay=0.0,
    deadline=1.0,
    erasure=False,
    n_quad=48,
):
    """NP-optimal randomized fusion rule integrating shared-RCS H1 correlation."""
    p0_local = np.full(len(snrs), pfa, float)
    if not erasure:
        p0_del = delivered_prob(p0_local, bit_error, loss, mean_delay, deadline)
        patterns, a = distribution(p0_del)
    else:
        q0, q1, qE = delivered_ternary_probs(p0_local, bit_error, loss, mean_delay, deadline)
        patterns, a = ternary_distribution(q0, q1, qE)
    _, b = shared_rcs_joint_probs(
        snrs, pfa, bit_error, loss, mean_delay, deadline, erasure=erasure, n_quad=n_quad
    )
    return _np_from_distributions(patterns, a, b, global_pfa)


def design_erasure_fusion(p0, p1, global_pfa=0.01, bit_error=0.0, loss=0.0, mean_delay=0.0, deadline=1.0):
    """NP-optimal randomized fusion rule for independent links with {0, 1, E=2} erasures."""
    q0_0, q1_0, qE_0 = delivered_ternary_probs(p0, bit_error, loss, mean_delay, deadline)
    q0_1, q1_1, qE_1 = delivered_ternary_probs(p1, bit_error, loss, mean_delay, deadline)
    patterns, a = ternary_distribution(q0_0, q1_0, qE_0)
    _, b = ternary_distribution(q0_1, q1_1, qE_1)
    return _np_from_distributions(patterns, a, b, global_pfa)


def q_out_of_p(p, eta):
    bits, a = distribution(p)
    return float(a[bits.sum(axis=1) >= eta].sum())


def correlated_decisions(rng, n, snrs, pfa, shared_rcs=True):
    """Paper's shared epsilon makes H1 decisions dependent after averaging."""
    snrs = np.asarray(snrs)
    alpha = complex_normal(rng, (n, 1) if shared_rcs else (n, len(snrs)))
    z = complex_normal(rng, (n, len(snrs)))
    return np.abs(np.sqrt(snrs) * alpha + z) ** 2 > -np.log(pfa)


def transmit(rng, bits, bit_error=0.0, loss=0.0, mean_delay=0.0, deadline=1.0):
    flips = rng.random(bits.shape) < bit_error
    valid = rng.random(bits.shape) >= loss
    if mean_delay > 0:
        valid &= rng.exponential(mean_delay, bits.shape) <= deadline
    return (np.logical_xor(bits, flips) & valid).astype(int)


def transmit_erasure(rng, bits, bit_error=0.0, loss=0.0, mean_delay=0.0, deadline=1.0):
    """Transmit binary decisions over ternary erasure link: 0, 1, or 2 (erased)."""
    flips = rng.random(bits.shape) < bit_error
    valid = rng.random(bits.shape) >= loss
    if mean_delay > 0:
        valid &= rng.exponential(mean_delay, bits.shape) <= deadline
    out = np.logical_xor(bits, flips).astype(int)
    return np.where(valid, out, 2)


def apply_rule(rng, bits, design, base=2):
    p_len = bits.shape[1]
    powers = base ** np.arange(p_len - 1, -1, -1)
    idx = bits @ powers
    return rng.random(len(bits)) < design['rule'][idx]
