import numpy as np
import pytest

from ximinf import nn_test as nnt


# ------------------------------------------------------------- TARP core
def test_tarp_f_values_posterior_equals_truth():
    # posterior samples identical to the truth -> d_samples == d_true -> f = 0
    true = np.array([[0.5], [0.7]])
    theta_ref = np.zeros((2, 1))
    post = np.repeat(true[:, None, :], 5, axis=1)  # (N=2, S=5, ndim=1)
    f = nnt.tarp_f_values(post, true, theta_ref, [0.0], [1.0])
    np.testing.assert_allclose(f, [0.0, 0.0])


def test_tarp_f_values_posterior_at_ref():
    # posterior exactly at the reference -> d_samples = 0 < d_true -> f = 1
    true = np.array([[0.5], [0.7]])
    theta_ref = np.zeros((2, 1))
    post = np.zeros((2, 5, 1))
    f = nnt.tarp_f_values(post, true, theta_ref, [0.0], [1.0])
    np.testing.assert_allclose(f, [1.0, 1.0])


def test_ecp_from_f_hand_computed():
    f = np.array([0.1, 0.5, 0.9])
    ecp = nnt.ecp_from_f(f, np.array([0.5]))
    np.testing.assert_allclose(ecp, [1 / 3])  # only 0.1 < 1 - 0.5
    ecp = nnt.ecp_from_f(f, np.array([0.0, 1.0]))
    np.testing.assert_allclose(ecp, [1.0, 0.0])


def test_run_tarp_from_samples_shapes_with_fixed_ref():
    rng = np.random.default_rng(0)
    N, S, ndim = 6, 50, 2
    true = rng.uniform(0, 1, size=(N, ndim))
    post = true[:, None, :] + rng.normal(0, 0.05, size=(N, S, ndim))
    theta_ref = rng.uniform(0, 1, size=(N, ndim))
    alphas, ecp, f = nnt.run_tarp_from_samples(
        post, true, [0.0] * ndim, [1.0] * ndim, n_alpha=11, theta_ref=theta_ref
    )
    assert alphas.shape == (11,) and ecp.shape == (11,) and f.shape == (N,)
    assert alphas[0] == 0.0 and alphas[-1] == 1.0
    assert np.all((f >= 0.0) & (f <= 1.0))


def test_sample_reference_points_within_bounds():
    ref = nnt.sample_reference_points(42, [0.0, 10.0], [1.0, 20.0], 100)
    assert ref.shape == (100, 2)
    assert np.all(ref[:, 0] >= 0.0) and np.all(ref[:, 0] <= 1.0)
    assert np.all(ref[:, 1] >= 10.0) and np.all(ref[:, 1] <= 20.0)


def test_tarp_ks_pvalue_range():
    f = np.random.default_rng(1).uniform(0, 1, 200)
    p = nnt.tarp_ks_pvalue(f)
    assert 0.0 <= p <= 1.0


# ------------------------------------------------------------- autocorr
def test_autocorr_fft_lag0_is_one_and_length():
    x = np.random.default_rng(0).normal(size=200)
    acf = nnt.autocorr_fft(x, 20)
    assert acf.shape == (20,)
    assert acf[0] == pytest.approx(1.0)


def test_autocorr_fft_periodic_signal():
    n = 100
    x = np.tile([1.0, -1.0], n // 2)  # period 2
    acf = nnt.autocorr_fft(x, 6)
    assert acf[0] == pytest.approx(1.0)
    # zero-padded FFT estimator: acf[k] is scaled by (n - k) / n
    assert acf[1] == pytest.approx(-(n - 1) / n, abs=1e-5)
    assert acf[2] == pytest.approx((n - 2) / n, abs=1e-5)


# ------------------------------------------------------------- mean/cov
def test_samples_to_mean_cov_matches_numpy():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(4, 30, 3))  # N=4, S=30, ndim=3
    mu, cov = nnt.samples_to_mean_cov(s)
    np.testing.assert_allclose(mu, s.mean(axis=1))
    for n in range(s.shape[0]):
        np.testing.assert_allclose(cov[n], np.cov(s[n], rowvar=False))


# ------------------------------------------------------------- bookkeeping
def test_prior_bounds_and_stack_thetas():
    priors = {"a": {"range": (0.0, 1.0)}, "b": {"range": (-2.0, 2.0)}}
    low, high = nnt.prior_bounds(priors, ["b", "a"])  # order follows `names`
    np.testing.assert_allclose(low, [-2.0, 0.0])
    np.testing.assert_allclose(high, [2.0, 1.0])

    params = {"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]}
    theta = nnt.stack_thetas(params, ["b", "a"])
    np.testing.assert_allclose(theta, [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])


# ------------------------------------------------------------- NN posteriors
def test_sample_nn_posteriors_return_info():
    import jax
    import jax.numpy as jnp

    from ximinf import data_helper as dh
    from ximinf import nn_inference as nninf

    # plain callable suffices: log_prob_fn_groups only calls model(x).squeeze();
    # theta is the last column of the model input
    def fake_model(x):
        return -0.5 * x[..., -1:] ** 2  # standard-normal log-ratio in theta

    param_names, param_groups = ["a"], ["a"]
    priors = {"a": {"range": np.array([-5.0, 5.0]), "type": "uniform"}}
    param_stats = {"a": {"mu": 0.0, "sigma": 1.0}}
    norm_priors = dh.normalize_priors(priors, param_stats)
    group_names_list = dh.group_names_as_lists(param_groups)
    visible_indices, group_indices = nninf.preprocess_groups(param_groups, param_names)

    N, F = 3, 5
    x_list = jnp.zeros((N, F))
    theta_init = jnp.zeros((N, 1))
    key = jax.random.PRNGKey(0)

    post, _ = nnt.sample_nn_posteriors(
        [fake_model], x_list, theta_init, norm_priors, param_names,
        visible_indices, group_indices, group_names_list, param_stats,
        n_warmup=100, n_samples=50, rng_key=key,
    )
    assert post.shape == (N, 50, 1)  # default: unchanged 2-tuple

    post2, _, infos = nnt.sample_nn_posteriors(
        [fake_model], x_list, theta_init, norm_priors, param_names,
        visible_indices, group_indices, group_names_list, param_stats,
        n_warmup=100, n_samples=50, rng_key=key, return_info=True,
    )
    assert post2.shape == (N, 50, 1)
    # same key -> same chains whether or not info is requested
    np.testing.assert_allclose(np.asarray(post), np.asarray(post2), atol=1e-6)
    assert set(infos) == set(nninf.NUTS_DIAG_FIELDS)
    assert infos["is_divergent"].shape == (N, 50)
    assert infos["acceptance_rate"].shape == (N, 50)
    # chains must be mostly clean after warmup
    assert np.mean(np.asarray(infos["is_divergent"], dtype=float)) < 0.05
