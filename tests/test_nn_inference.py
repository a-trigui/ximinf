from collections import namedtuple

import jax
import numpy as np
import jax.numpy as jnp

from ximinf.nn_inference import (
    NUTS_DIAG_FIELDS,
    inference_loop,
    preprocess_groups,
    log_group_prior,
    sample_posterior,
)


def test_preprocess_groups():
    param_groups = [["H0"], ["Om", "w0"]]
    global_param_names = ["H0", "Om", "w0"]

    visible_indices, group_indices = preprocess_groups(param_groups, global_param_names)

    assert len(visible_indices) == 2
    assert len(group_indices) == 2

    # Group 0: visible is [H0] -> index [0]
    assert np.array_equal(visible_indices[0], [0])
    assert np.array_equal(group_indices[0], [0])

    # Group 1: visible is [H0, Om, w0] -> indices [0, 1, 2], group is [Om, w0] -> indices [1, 2]
    assert np.array_equal(visible_indices[1], [0, 1, 2])
    assert np.array_equal(group_indices[1], [1, 2])


def test_preprocess_groups_string_names():
    # Individual group passed as string instead of list
    param_groups = ["H0", ["Om"]]
    global_param_names = ["H0", "Om"]

    visible_indices, group_indices = preprocess_groups(param_groups, global_param_names)
    assert np.array_equal(visible_indices[0], [0])
    assert np.array_equal(group_indices[0], [0])
    assert np.array_equal(visible_indices[1], [0, 1])
    assert np.array_equal(group_indices[1], [1])


def test_log_group_prior_uniform():
    priors = {
        "H0": {"range": (60.0, 80.0), "type": "uniform"},
    }
    # Within bounds
    theta = jnp.array([70.0])
    logp = log_group_prior(theta, priors, ["H0"], [0])
    assert np.isfinite(logp)
    assert np.isclose(logp, -np.log(20.0))

    # Below bounds -> -inf
    theta_low = jnp.array([55.0])
    assert log_group_prior(theta_low, priors, ["H0"], [0]) == -jnp.inf

    # Above bounds -> -inf
    theta_high = jnp.array([85.0])
    assert log_group_prior(theta_high, priors, ["H0"], [0]) == -jnp.inf


# ------------------------------------------------------------- MCMC loop info
MockState = namedtuple("MockState", ["position"])
MockInfo = namedtuple("MockInfo", list(NUTS_DIAG_FIELDS))


def test_inference_loop_return_info_plumbing_with_mock_kernel():
    # deterministic mock kernel: position advances by 1 each step, divergence
    # flag set once pos[0] > 5
    def kernel(rng_key, state):
        pos = state.position + 1.0
        info = MockInfo(
            is_divergent=jnp.asarray(pos[0] > 5.0),
            acceptance_rate=jnp.asarray(0.9),
            num_integration_steps=jnp.asarray(3, jnp.int32),
            energy=jnp.asarray(0.5),
        )
        return MockState(pos), info

    init = MockState(jnp.zeros(2))
    key = jax.random.PRNGKey(0)
    rng_key, positions, info = inference_loop(init, kernel, 10, key, return_info=True)
    assert positions.shape == (10, 2)
    np.testing.assert_array_equal(np.asarray(positions)[:, 0], np.arange(1, 11))
    for f in NUTS_DIAG_FIELDS:
        assert info[f].shape == (10,)
    assert int(np.sum(np.asarray(info["is_divergent"]))) == 5  # steps with pos 6..10

    # default path: 2-tuple, identical positions for the same key
    rng_key2, positions2 = inference_loop(init, kernel, 10, key)
    np.testing.assert_array_equal(np.asarray(positions2), np.asarray(positions))


def test_sample_posterior_gaussian_return_info():
    # 2-D standard normal: easy target, no divergences expected
    def log_prob(theta):
        return -0.5 * jnp.sum(theta**2)

    key = jax.random.PRNGKey(0)
    init = jnp.zeros(2)
    k1, pos = sample_posterior(log_prob, n_warmup=100, n_samples=400,
                               init_position=init, rng_key=key)
    assert pos.shape == (400, 2)  # default: unchanged 2-tuple

    k2, pos2, info = sample_posterior(log_prob, n_warmup=100, n_samples=400,
                                      init_position=init, rng_key=key,
                                      return_info=True)
    assert pos2.shape == (400, 2)
    # same key -> same chain whether or not info is requested
    np.testing.assert_allclose(np.asarray(pos), np.asarray(pos2), atol=1e-6)
    assert set(info) == set(NUTS_DIAG_FIELDS)
    assert info["is_divergent"].shape == (400,)
    assert info["acceptance_rate"].shape == (400,)
    # short warmup: allow a few early divergences, but the chain must be mostly clean
    assert np.mean(np.asarray(info["is_divergent"], dtype=float)) < 0.05
    ar = np.asarray(info["acceptance_rate"])
    assert np.all(ar > 0.0) and np.all(ar <= 1.0 + 1e-6)  # 1.0 itself can round up in f32
    # sampler actually converged to the standard normal
    np.testing.assert_allclose(np.asarray(pos2).mean(axis=0), 0.0, atol=0.2)
    np.testing.assert_allclose(np.asarray(pos2).std(axis=0), 1.0, atol=0.2)

