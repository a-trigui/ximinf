import numpy as np
import pytest
import jax
import jax.numpy as jnp

from ximinf import nn_train as nntr


CFG = {"min_delta": 1e-4, "min_acc_for_stopping": 0.7, "patience": 2}


# ------------------------------------------------------------- should_stop
def test_should_stop_first_epoch_never_a_strike():
    stop, best, strikes = nntr.should_stop(1.0, 0.5, np.inf, 0, CFG)
    assert not stop
    assert best == 1.0
    assert strikes == 0


def test_should_stop_counts_strikes_and_stops():
    stop, best, strikes = nntr.should_stop(1.0, 0.5, np.inf, 0, CFG)
    # no improvement, high accuracy: strikes accumulate until patience
    stop, best, strikes = nntr.should_stop(1.0, 0.8, best, strikes, CFG)
    assert not stop and strikes == 1
    stop, best, strikes = nntr.should_stop(1.0, 0.8, best, strikes, CFG)
    assert stop and strikes == 2


def test_should_stop_low_accuracy_never_stops():
    stop, best, strikes = nntr.should_stop(1.0, 0.5, np.inf, 0, CFG)
    for _ in range(5):
        stop, best, strikes = nntr.should_stop(1.0, 0.5, best, strikes, CFG)
    assert not stop


# ------------------------------------------------------------- make_group_xy
def test_make_group_xy_donor_never_self():
    rng = np.random.default_rng(0)
    N, ndim, F = 16, 3, 4
    true_params = jnp.asarray(rng.uniform(size=(N, ndim)))
    split = {"true_params": true_params}
    base = jnp.zeros((N, F))
    cur, vis = jnp.array([1]), jnp.array([0, 1, 2])

    x, y = nntr.make_group_xy(split, base, (cur, vis), jax.random.PRNGKey(0),
                              jax.devices("cpu")[0])
    x, y = np.asarray(x), np.asarray(y)[:, 0]
    params = x[:, F:]
    true_p = np.asarray(true_params)

    assert y.sum() == N // 2  # half positive, half negative
    for i in range(N):
        if y[i] == 1:
            np.testing.assert_allclose(params[i], true_p[i])
        else:  # swapped with a donor: the current-group column must differ
            assert not np.isclose(params[i, 1], true_p[i, 1])


# ------------------------------------------------------------- average_states
def test_average_states():
    s1 = {"a": jnp.array([1.0, 3.0])}
    s2 = {"a": jnp.array([3.0, 5.0])}
    avg = nntr.average_states([s1, s2])
    np.testing.assert_allclose(np.asarray(avg["a"]), [2.0, 4.0])


# ------------------------------------------------------------- split_dataset
def test_split_dataset_partitions_are_disjoint():
    N = 100
    idx = jnp.arange(N, dtype=jnp.float32)[:, None]
    arrays = {
        "data": jnp.zeros((N, 3)),
        "mask": jnp.ones((N, 2)),
        "m_norm": jnp.zeros(N),
        "true_params": jnp.concatenate([idx, idx], axis=1),
    }
    cfg = {"val_frac": 0.2, "test_frac": 0.1}
    out = nntr.split_dataset(arrays, jax.random.PRNGKey(0), cfg)

    assert out["test"]["data"].shape[0] == 10
    assert out["val"]["data"].shape[0] == 20
    assert out["train"]["data"].shape[0] == 70
    assert out["train"]["m_norm"].shape == (70, 1)  # extra axis added

    seen = np.concatenate([
        np.asarray(out[s]["true_params"][:, 0]) for s in ("test", "val", "train")
    ])
    assert len(np.unique(seen)) == N  # disjoint and covering
