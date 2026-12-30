"""Algebraic regression checks for H0 bit-flip false-alarm inflation."""
import numpy as np
from det_stage2.fusion import delivered_prob


def test_bit_flip_inflation_threshold_identity():
    # For an on-time report probability rho, pi0 = rho[e + (1-2e) pfa].
    # Solving pi0 > pfa gives e > pfa(1-rho)/(rho(1-2pfa)).
    pfa = 0.01
    rho = 0.8
    threshold = pfa * (1.0 - rho) / (rho * (1.0 - 2.0 * pfa))
    e_below = threshold * 0.5
    e_above = min(0.5, threshold * 1.5)
    pi_below = float(delivered_prob(np.array([pfa]), bit_error=e_below, loss=1-rho)[0])
    pi_above = float(delivered_prob(np.array([pfa]), bit_error=e_above, loss=1-rho)[0])
    assert pi_below <= pfa + 1e-14
    assert pi_above > pfa


def test_pure_erasure_does_not_inflate_binary_one_probability():
    pfa = 0.01
    rho = 0.7
    observed = float(delivered_prob(np.array([pfa]), bit_error=0.0, loss=1-rho)[0])
    assert observed < pfa
