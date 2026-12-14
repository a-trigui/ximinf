import numpy as np
import pytest
import jax
import jax.numpy as jnp

from ximinf import nn_train as nntr


CFG = {"min_delta": 1e-4, "patience": 2, "smooth_window": 3}


# ------------------------------------------------------------- should_stop
def test_should_stop_first_epoch_never_a_strike():
    stop, best, strikes = nntr.should_stop(1.0, np.inf, 0, CFG)
    assert not stop
    assert best == 1.0
    assert strikes == 0


def test_should_stop_counts_strikes_and_stops():
    stop, best, strikes = nntr.should_stop(1.0, np.inf, 0, CFG)
    # no improvement: strikes accumulate until patience
    stop, best, strikes = nntr.should_stop(1.0, best, strikes, CFG)
    assert not stop and strikes == 1
    stop, best, strikes = nntr.should_stop(1.0, best, strikes, CFG)
    assert stop and strikes == 2


def test_should_stop_improvement_resets_strikes():
    stop, best, strikes = nntr.should_stop(1.0, np.inf, 0, CFG)
    stop, best, strikes = nntr.should_stop(1.0, best, strikes, CFG)
    assert strikes == 1
    stop, best, strikes = nntr.should_stop(0.5, best, strikes, CFG)
    assert not stop and strikes == 0 and best == 0.5


# ------------------------------------------------------------- moving_average
def test_moving_average_window_3():
    out = nntr.moving_average([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    np.testing.assert_allclose(out, [1.0, 1.5, 2.0, 3.0, 4.0])


def test_moving_average_window_1_is_identity():
    values = [3.0, 1.0, 4.0]
    np.testing.assert_allclose(nntr.moving_average(values, 1), values)


def test_moving_average_window_larger_than_history_is_cumulative_mean():
    np.testing.assert_allclose(nntr.moving_average([2.0, 4.0], 10), [2.0, 3.0])


def test_smoothed_val_loss_softens_noise_for_strikes():
    # noisy plateau: raw val loss accumulates strikes, the windowed average
    # smooths the noise away and does not
    raw = [1.0, 1.001, 0.999, 1.0005, 1.0]
    cfg = {**CFG, "patience": 10}  # large patience: count final strikes only

    def final_strikes(values):
        best, strikes = np.inf, 0
        for v in values:
            _, best, strikes = nntr.should_stop(float(v), best, strikes, cfg)
        return strikes

    smoothed = nntr.moving_average(raw, cfg["smooth_window"])
    assert final_strikes(smoothed) < final_strikes(raw)


# ------------------------------------------------------------- make_lr_schedule
def test_make_lr_schedule_warmup_then_decay():
    cfg = {"lr": 1e-3, "warmup_steps": 100, "decay_steps": 1000, "decay_rate": 0.9}
    sched = nntr.make_lr_schedule(cfg)
    assert float(sched(0)) == 0.0
    assert float(sched(50)) == pytest.approx(5e-4)
    assert float(sched(100)) == pytest.approx(1e-3)
    assert float(sched(1100)) == pytest.approx(1e-3 * 0.9, rel=1e-6)


def test_make_lr_schedule_no_warmup_is_pure_exponential():
    cfg = {"lr": 1e-3, "warmup_steps": 0, "decay_steps": 1000, "decay_rate": 0.9}
    sched = nntr.make_lr_schedule(cfg)
    assert float(sched(0)) == pytest.approx(1e-3)


def test_make_optimizer_builds_with_warmup():
    from flax import nnx
    model = nnx.Linear(3, 1, rngs=nnx.Rngs(0))
    cfg = {"lr": 1e-3, "warmup_steps": 10, "decay_steps": 100,
           "decay_rate": 0.9, "b1": 0.9, "wd": 0.0}
    opt = nntr.make_optimizer(model, cfg)
    assert isinstance(opt, nnx.Optimizer)


# ------------------------------------------------------------- weight_decay_mask
def test_weight_decay_mask_decays_only_hidden_kernels():
    params = {
        "hidden": {"kernel": jnp.zeros((4, 4)), "bias": jnp.zeros(4)},
        "norm": {"scale": jnp.ones(4), "bias": jnp.zeros(4)},
        "head": {"kernel": jnp.zeros((4, 1)), "bias": jnp.zeros(1)},
    }
    mask = nntr.weight_decay_mask(params)
    assert bool(mask["hidden"]["kernel"])
    assert not mask["hidden"]["bias"]
    assert not mask["norm"]["scale"]
    assert not mask["norm"]["bias"]
    assert not mask["head"]["kernel"]
    assert not mask["head"]["bias"]


def test_make_optimizer_weight_decay_skips_norm_bias_and_logit_head():
    from flax import nnx

    class Toy(nnx.Module):
        def __init__(self, rngs):
            self.hidden = nnx.Linear(4, 4, rngs=rngs)
            self.norm = nnx.LayerNorm(4, rngs=rngs)
            self.head = nnx.Linear(4, 1, rngs=rngs)

        def __call__(self, x):
            return self.head(self.norm(self.hidden(x)))

    model = Toy(nnx.Rngs(0))
    cfg = {"lr": 1e-3, "warmup_steps": 0, "decay_steps": 100,
           "decay_rate": 0.9, "b1": 0.9, "wd": 0.5}
    opt = nntr.make_optimizer(model, cfg)

    def zero_loss(m):
        # zero gradients: the only update is the decoupled decay term
        return 0.0 * (jnp.sum(m.hidden.kernel) + jnp.sum(m.norm.scale)
                      + jnp.sum(m.head.kernel))

    @nnx.jit
    def step(model, opt):
        _, grads = nnx.value_and_grad(zero_loss)(model)
        opt.update(grads)

    before = dict(jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0])
    step(model, opt)
    after = dict(jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0])

    shrink = 1.0 - cfg["lr"] * cfg["wd"]
    for path in before:
        name = ".".join(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
        if "hidden" in name and "kernel" in name:
            # 2-D hidden kernel: pure shrink by (1 - lr * wd)
            np.testing.assert_allclose(after[path], before[path] * shrink,
                                       rtol=1e-6)
        else:
            # biases, LayerNorm scale/bias, (N, 1) logit head: untouched
            np.testing.assert_array_equal(after[path], before[path])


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
