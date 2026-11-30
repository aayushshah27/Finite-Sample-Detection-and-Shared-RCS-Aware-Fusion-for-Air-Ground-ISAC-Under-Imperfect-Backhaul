import numpy as np
import pytest
from scipy.stats import ncx2, chi2
from det_stage2.detection import (
    complex_normal,
    energy,
    map_statistic,
    threshold,
    pd_exact,
    empirical_threshold,
    binomial_interval,
    finite_waveform_energy,
)
from det_stage2.model import Scenario
from det_stage2.optimization import beamform, feasible, alternating_optimize, snrs, sca_candidate
from det_stage2.localization import SearchModel, GridPosterior, PositionTracker
from det_stage2.mobility import temporal_samples, doppler_scores, bistatic_doppler_hz, _SpaceVelocityBank
from det_stage2.fusion import (
    delivered_prob,
    delivered_ternary_probs,
    design_fusion,
    design_shared_rcs_fusion,
    design_erasure_fusion,
    shared_rcs_joint_probs,
    distribution,
    q_out_of_p,
    correlated_decisions,
    transmit,
    transmit_erasure,
    apply_rule,
)


def test_map_optimization_matches_closed_form():
    rng = np.random.default_rng(2)
    d = complex_normal(rng, 9)
    y = complex_normal(rng, 9)
    noise = 1.3
    prior = 0.7
    ahat = np.vdot(d, y) / (np.vdot(d, d).real + noise / prior)
    direct = 2 * ((np.linalg.norm(y) ** 2 - np.linalg.norm(y - ahat * d) ** 2) / noise - abs(ahat) ** 2 / prior)
    assert np.allclose(map_statistic(y, d, noise, prior), direct, rtol=1e-12)


def test_calibrated_map_glrt_identical_decisions_and_roc():
    rng = np.random.default_rng(3)
    d = complex_normal(rng, 7)
    n = 50000
    snr = 3.0
    v = snr / np.vdot(d, d).real
    y = complex_normal(rng, (n, 7)) + complex_normal(rng, (n, 1)) * np.sqrt(v) * d
    a = energy(y, d) > threshold(0.01)
    b = map_statistic(y, d, 1.0, v) > threshold(0.01, snr)
    assert np.array_equal(a, b)
    assert abs(a.mean() - pd_exact(snr, 0.01)) < 0.009


def test_finite_waveform_false_alarm():
    rng = np.random.default_rng(5)
    h0, h1, c, g = finite_waveform_energy(rng, 30000, 6, 3, 2.0)
    assert abs((h0 > threshold(0.02)).mean() - 0.02) < 0.004
    assert np.array_equal(h1 > threshold(0.02), c * h1 > c * threshold(0.02))


def test_conditional_mixture_integrates_to_exact_pd():
    from scipy.integrate import quad

    value = quad(lambda x: ncx2.sf(chi2.isf(0.01, 2), 2, 8 * x) * np.exp(-x), 0, 100)[0]
    assert np.isclose(value, pd_exact(4, 0.01), atol=1e-8)


def test_probability_boundaries():
    assert binomial_interval(0, 100)[0] == 0
    assert binomial_interval(0, 100)[1] > 0
    with pytest.raises(ValueError):
        empirical_threshold([0, 1, 2], 0.01)
    assert pd_exact(0, 0.01) == 0.01


@pytest.fixture(scope='module')
def small_solution():
    sc = Scenario(Nt=4, N0=4, Nj=4, J=2, K=2, seed=17, eps2=5000)
    w, log = beamform(sc, sc.q0, 0.2, randomizations=8)
    return sc, w, log


def test_sdr_recovery_original_constraints(small_solution):
    sc, w, log = small_solution
    assert feasible(sc, sc.q0, w, 0.2)
    assert log['recovered_objective'] <= log['sdp_upper_bound'] * (1 + 2e-4)
    assert np.all(snrs(sc, sc.q0, w) >= snrs(sc, sc.q0, w, True) - 1e-12)


def test_sca_trust_region_enforced(small_solution):
    sc, w, _ = small_solution
    cand = sca_candidate(sc, sc.q0, w, 0.2, radius=10.0)
    assert np.linalg.norm(cand - sc.q0) <= 10.0 + 1e-4


def test_infeasible_qos_raises():
    sc = Scenario(Nt=3, N0=3, Nj=3, J=1, K=2, seed=9)
    with pytest.raises(RuntimeError):
        beamform(sc, sc.q0, 100, randomizations=1)


def test_separated_sensing_excludes_communication(small_solution):
    sc, w, _ = small_solution
    c = w.copy()
    c[:, 1:] *= 3
    assert np.allclose(snrs(sc, sc.q0, c, True), snrs(sc, sc.q0, w, True))
    assert np.all(snrs(sc, sc.q0, c) >= snrs(sc, sc.q0, w))


def test_ao_exact_feasibility_and_nondecrease(small_solution):
    sc, _, _ = small_solution
    sol = alternating_optimize(sc, 0.2, iterations=3)
    assert feasible(sc, sol.q, sol.W, 0.2)
    vals = [x['recovered_objective'] for x in sol.log if 'recovered_objective' in x]
    assert np.all(np.diff(vals) >= -1e-6 * np.maximum(vals[:-1], 1e-20))


def test_sensing_only_upper_bounds_joint():
    sc = Scenario(Nt=6, N0=6, Nj=6, J=3, K=3, seed=0, eps2=5000)
    sol_so = alternating_optimize(sc, 0.0, iterations=10, radius=15.0, seed=0)
    sol_j = alternating_optimize(sc, 0.2, iterations=10, radius=15.0, seed=0)
    pd_so = pd_exact(snrs(sc, sol_so.q, sol_so.W), sc.PFA).mean()
    pd_j = pd_exact(snrs(sc, sol_j.q, sol_j.W), sc.PFA).mean()
    assert pd_so >= pd_j - 1e-4


def test_dictionary_recovers_noiseless_grid_target(small_solution):
    sc, w, _ = small_solution
    cells = np.array([[60, 90], [100, 100], [130, 120]])
    model = SearchModel(sc, sc.q0, w, cells)
    ys = [d[1][None, :] for d in model.dictionary]
    yes, pos, _ = model.detect(ys, 0)
    assert yes[0]
    assert np.array_equal(pos[0], cells[1])


def test_grid_posterior_concentrates_on_peak():
    cells = np.array([[80, 80], [100, 100], [120, 120]], float)
    gp = GridPosterior(cells, process_sigma_m=5.0)
    mean, std = gp.update(np.array([0.0, 20.0, 0.0]))
    assert np.linalg.norm(mean - [100, 100]) < 1.0
    assert std < 5.0


def test_doppler_peak_and_space_velocity_bank():
    rng = np.random.default_rng(7)
    y = temporal_samples(rng, 300, 64, 1000, frequency=125.0)
    scores = doppler_scores(y, [-125, 0, 125], 0.001)
    assert np.mean(scores.argmax(axis=1) == 2) > 0.98

    sc = Scenario(Nt=4, N0=4, Nj=4, J=2, K=2, seed=1, eps2=5000, L=20)
    w, _ = beamform(sc, sc.q0, 0.2, randomizations=4)
    cells = np.array([[100.0, 100.0], [120.0, 120.0]])
    vels = np.array([[0.0, 0.0], [4.0, 2.0]])
    S_tx = complex_normal(rng, (sc.K + 1, sc.L))
    X_tx = w @ S_tx
    t = np.arange(sc.L) * 0.001
    fds = bistatic_doppler_hz(sc, sc.q0, cells[0], vels[1], 3.0e9)
    y_raw = [
        ((sc.Bj(sc.q0, j) @ X_tx) * np.exp(2j * np.pi * fds[idx] * t)[None, :])[None, :, :]
        for idx, j in enumerate([None] + list(range(sc.J)))
    ]
    bank = _SpaceVelocityBank(sc, sc.q0, w, cells, vels, 0.001, 3.0e9)
    sc_out = bank.score_batch(y_raw, S_tx)[0]
    assert np.unravel_index(np.argmax(sc_out), sc_out.shape) == (0, 1)


def test_tracker_constant_velocity():
    t = PositionTracker([0, 0], measurement_std=0.1, accel_std=0.1)
    for i in range(20):
        p = t.step([i, 2 * i])
    assert np.linalg.norm(p - [19, 38]) < 0.1


def test_fusion_probability_and_shared_rcs_erasure():
    p0 = np.array([0.01, 0.03, 0.02])
    p1 = np.array([0.7, 0.6, 0.5])
    design = design_fusion(p0, p1, 0.05)
    assert np.isclose(design['pfa'], 0.05)
    assert distribution(p1)[1].sum() == pytest.approx(1.0)
    for eta in range(1, 4):
        if q_out_of_p(p0, eta) <= 0.05:
            assert q_out_of_p(p1, eta) <= design['pd'] + 1e-12
    assert np.allclose(delivered_prob(p1, loss=1), 0)
    assert np.allclose(delivered_prob(p1, bit_error=0.5), 0.5)

    # Shared-RCS joint distribution sums to 1 and beats independent rule under shared RCS
    snrs_vec = np.array([1.0, 3.0, 6.0, 9.0])
    _, probs_bin = shared_rcs_joint_probs(snrs_vec, 0.01, loss=0.1, erasure=False)
    _, probs_ter = shared_rcs_joint_probs(snrs_vec, 0.01, loss=0.1, erasure=True)
    assert probs_bin.sum() == pytest.approx(1.0, abs=1e-6)
    assert probs_ter.sum() == pytest.approx(1.0, abs=1e-6)
    d_shared = design_shared_rcs_fusion(snrs_vec, 0.01, 0.01, loss=0.2, erasure=False)
    d_erase = design_shared_rcs_fusion(snrs_vec, 0.01, 0.01, loss=0.2, erasure=True)
    assert np.isclose(d_shared['pfa'], 0.01)
    assert np.isclose(d_erase['pfa'], 0.01)
    assert d_erase['pd'] >= d_shared['pd'] - 1e-9


def test_light_solver_checks_original_constraints(small_solution):
    from det_stage2.optimization import beamform_light

    sc, _, _ = small_solution
    w, log = beamform_light(sc, sc.q0, 0.05)
    assert feasible(sc, sc.q0, w, 0.05)


def test_whitened_null_covariance(small_solution):
    sc, w, _ = small_solution
    model = SearchModel(sc, sc.q0, w, [[100, 100]], inr=100, clutter=30)
    for white, root in zip(model.whiteners, model.roots):
        assert np.allclose(white @ root @ (white @ root).conj().T, np.eye(len(root)), atol=1e-9)


def test_delivery_monte_carlo_matches_binary_and_ternary():
    rng = np.random.default_rng(99)
    p = np.array([0.01, 0.3, 0.8])
    b = rng.random((100000, 3)) < p
    options = dict(bit_error=0.05, loss=0.1, mean_delay=0.03, deadline=0.05)
    observed = transmit(rng, b, **options).mean(axis=0)
    assert np.allclose(observed, delivered_prob(p, **options), atol=0.004)
    ter = transmit_erasure(rng, b, **options)
    q0, q1, qE = delivered_ternary_probs(p, **options)
    assert np.allclose((ter == 0).mean(axis=0), q0, atol=0.004)
    assert np.allclose((ter == 1).mean(axis=0), q1, atol=0.004)
    assert np.allclose((ter == 2).mean(axis=0), qE, atol=0.004)


def test_multi_target_noiseless_residual(small_solution):
    sc, w, _ = small_solution
    model = SearchModel(sc, sc.q0, w, [[60, 60], [100, 100], [140, 140]])
    ys = [(d[0] + d[2])[None, :] for d in model.dictionary]
    found, ids = model.multitarget(ys, 0, max_targets=2)
    assert set(ids) == {0, 2}
