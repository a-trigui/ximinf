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
def _toy_group_xy_inputs(N=16, ndim=3, F=4, seed=1):
    rng = np.random.default_rng(seed)
    true_params = jnp.asarray(rng.uniform(size=(N, ndim)))
    split = {"true_params": true_params}
    base = jnp.asarray(rng.normal(size=(N, F)))
    cur, vis = jnp.array([1]), jnp.array([0, 1, 2])
    return split, base, (cur, vis), np.asarray(true_params)


def test_make_group_xy_emits_both_labels_per_sample():
    # every sample appears twice, interleaved: 2N rows, N positives at even rows
    N, F = 16, 4
    split, base, group_idx, true_p = _toy_group_xy_inputs(N=N, F=F)
    cpu = jax.devices("cpu")[0]

    x, y = nntr.make_group_xy(split, base, group_idx, jax.random.PRNGKey(0),
                              cpu, permute=False)
    x, y = np.asarray(x), np.asarray(y)[:, 0]

    assert x.shape[0] == 2 * N
    assert y.sum() == N
    assert (y[0::2] == 1).all() and (y[1::2] == 0).all()  # interleaved pos/neg

    base_np = np.asarray(base)
    params = x[:, F:]
    for i in range(N):
        # rows 2i and 2i+1 both carry sample i's base features
        np.testing.assert_array_equal(x[2 * i, :F], base_np[i])
        np.testing.assert_array_equal(x[2 * i + 1, :F], base_np[i])
        # positive row keeps the true params; negative row is donor-swapped
        np.testing.assert_allclose(params[2 * i], true_p[i])
        donor = (i + 1) % N  # cyclic donor when permute=False
        assert donor != i  # never its own donor
        assert np.isclose(params[2 * i + 1, 1], true_p[donor, 1])
        np.testing.assert_allclose(params[2 * i + 1, [0, 2]], true_p[i, [0, 2]])


def test_make_group_xy_donor_never_self_when_permuted():
    # default permute=True: random cyclic-shift donors, still never self
    N, F = 16, 4
    split, base, group_idx, true_p = _toy_group_xy_inputs(N=N, F=F)
    cpu = jax.devices("cpu")[0]

    x, y = nntr.make_group_xy(split, base, group_idx, jax.random.PRNGKey(0), cpu)
    params, y = np.asarray(x)[:, F:], np.asarray(y)[:, 0]

    assert y.sum() == N
    for i in range(N):
        # negative row swapped with a donor: the current-group column must differ
        assert not np.isclose(params[2 * i + 1, 1], true_p[i, 1])


def test_make_group_xy_permute_false_is_key_independent():
    split, base, group_idx, _ = _toy_group_xy_inputs()
    cpu = jax.devices("cpu")[0]

    x1, y1 = nntr.make_group_xy(split, base, group_idx, jax.random.PRNGKey(0),
                                cpu, permute=False)
    x2, y2 = nntr.make_group_xy(split, base, group_idx, jax.random.PRNGKey(123),
                                cpu, permute=False)
    np.testing.assert_array_equal(np.asarray(x1), np.asarray(x2))
    np.testing.assert_array_equal(np.asarray(y1), np.asarray(y2))


def test_make_group_xy_permute_true_randomizes_donors_only():
    # labels are the fixed interleaved pattern; only the donor swaps differ
    split, base, group_idx, _ = _toy_group_xy_inputs()
    cpu = jax.devices("cpu")[0]

    x1, y1 = nntr.make_group_xy(split, base, group_idx, jax.random.PRNGKey(0), cpu)
    x2, y2 = nntr.make_group_xy(split, base, group_idx, jax.random.PRNGKey(123), cpu)
    np.testing.assert_array_equal(np.asarray(y1), np.asarray(y2))
    assert not np.array_equal(np.asarray(x1), np.asarray(x2))  # default permute=True


# ------------------------------------------------------------- make_group_data
def _toy_dataset(N=16, F=2, seed=2):
    rng = np.random.default_rng(seed)
    dataset = {}
    for name in ("train", "val", "test"):
        dataset[name] = {
            "data": jnp.asarray(rng.normal(size=(N, F))),
            "mask": jnp.ones((N, 1)),
            "m_norm": jnp.zeros((N, 1)),
            "noise_scale": jnp.zeros((N, F)),
            "true_params": jnp.asarray(rng.uniform(size=(N, 3))),
        }
    group_idx = (jnp.array([1]), jnp.array([0, 1, 2]))
    return dataset, group_idx


def test_make_group_data_permute_false_resampler_is_deterministic():
    # zero noise_scale + permute=False: resampled train batches do not depend
    # on the key at all; rows are the 2N interleaved pos/neg pairs
    N = 16
    dataset, group_idx = _toy_dataset(N=N)
    cpu = jax.devices("cpu")[0]

    data = nntr.make_group_data(dataset, group_idx, jax.random.PRNGKey(0), cpu,
                                permute=False)
    x1, y1 = data["resample_train"](jax.random.PRNGKey(0))
    x2, y2 = data["resample_train"](jax.random.PRNGKey(99))
    assert x1.shape[0] == 2 * N
    assert int(np.asarray(y1).sum()) == N
    np.testing.assert_array_equal(np.asarray(x1), np.asarray(x2))
    np.testing.assert_array_equal(np.asarray(y1), np.asarray(y2))


def test_make_group_data_doubles_rows_on_all_splits():
    # train resampler, val and test all emit the 2N interleaved pos/neg rows
    N = 16
    dataset, group_idx = _toy_dataset(N=N, seed=3)
    cpu = jax.devices("cpu")[0]

    data = nntr.make_group_data(dataset, group_idx, jax.random.PRNGKey(0), cpu,
                                permute=False)
    for name in ("val", "test"):
        assert data[name][0].shape[0] == 2 * N
        assert int(np.asarray(data[name][1]).sum()) == N


# ------------------------------------------------------------- _is_improvement
def test_is_improvement_first_epoch_is_true():
    assert nntr._is_improvement(1.0, np.inf, CFG)


def test_is_improvement_requires_relative_min_delta():
    # exactly at min_delta (1e-4 relative) is not an improvement, above is
    assert not nntr._is_improvement(1.0 - 1e-4, 1.0, CFG)
    assert nntr._is_improvement(1.0 - 2e-4, 1.0, CFG)


def test_is_improvement_matches_should_stop_strike_reset():
    best, strikes = np.inf, 0
    for v in [1.0, 1.0, 0.9, 1.0, 1.0, 0.8]:
        improved = bool(nntr._is_improvement(v, best, CFG))
        _, best, strikes = nntr.should_stop(v, best, strikes, CFG)
        assert (strikes == 0) == improved


# ------------------------------------------------------------- swa window
def _drive_swa_window(flags, radius):
    win = nntr.make_swa_window(radius)
    for epoch, improved in enumerate(flags):
        nntr.update_swa_window(win, f"snap_{epoch}", improved, epoch)
    return win


def test_swa_window_centres_on_last_improvement():
    # improvements at epochs 0, 2, 5 of 8; radius 2 -> window covers epochs 3..7
    flags = [True, False, True, False, False, True, False, False]
    win = _drive_swa_window(flags, radius=2)
    assert win["best_epoch"] == 5
    assert nntr.get_swa_window(win) == ["snap_3", "snap_4", "snap_5", "snap_6", "snap_7"]


def test_swa_window_truncates_at_start_of_training():
    # best at epoch 0: window is truncated on the left
    flags = [True, False, False, False]
    win = _drive_swa_window(flags, radius=2)
    assert win["best_epoch"] == 0
    assert nntr.get_swa_window(win) == ["snap_0", "snap_1", "snap_2"]


def test_swa_window_keeps_only_epochs_closest_to_best():
    # improvement at epoch 1, then many non-improving epochs: post side keeps
    # the radius epochs closest to the best epoch
    flags = [True, True] + [False] * 6
    win = _drive_swa_window(flags, radius=2)
    assert nntr.get_swa_window(win) == ["snap_0", "snap_1", "snap_2", "snap_3"]


def test_swa_window_reimprovement_recentres():
    # a later improvement drops the earlier post-best snapshots
    flags = [True, False, False, True, False]
    win = _drive_swa_window(flags, radius=1)
    assert nntr.get_swa_window(win) == ["snap_2", "snap_3", "snap_4"]


def test_swa_window_radius_zero_keeps_only_best_epoch():
    flags = [True, False, True, False]
    win = _drive_swa_window(flags, radius=0)
    assert nntr.get_swa_window(win) == ["snap_2"]


def test_swa_window_never_exceeds_two_radius_plus_one():
    flags = [False, False, False, True] + [False] * 50
    win = _drive_swa_window(flags, radius=3)
    assert len(nntr.get_swa_window(win)) == 7
    flags = [True] + [False] * 50  # best at epoch 0: truncated, not oversized
    win = _drive_swa_window(flags, radius=3)
    assert len(nntr.get_swa_window(win)) == 4


def test_swa_window_empty_before_first_epoch():
    win = nntr.make_swa_window(2)
    assert nntr.get_swa_window(win) == []
    assert win["best_epoch"] == -1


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


def _toy_arrays(N=50):
    return {
        "data": jnp.ones((N, 3)),
        "mask": jnp.ones((N, 2)),
        "m_norm": jnp.zeros(N),
        "true_params": jnp.zeros((N, 2)),
        "noise_scale": jnp.ones((N, 3)),
    }


def test_split_dataset_noise_false_zeroes_noise_scale_on_all_splits():
    arrays = _toy_arrays()
    cfg = {"val_frac": 0.2, "test_frac": 0.1, "noise": False}
    out = nntr.split_dataset(arrays, jax.random.PRNGKey(0), cfg)

    for s in ("train", "val", "test"):
        assert bool(jnp.all(out[s]["noise_scale"] == 0.0))
    # the caller's arrays are not mutated
    assert bool(jnp.all(arrays["noise_scale"] == 1.0))


def test_split_dataset_noise_default_keeps_noise_scale():
    arrays = _toy_arrays()
    cfg = {"val_frac": 0.2, "test_frac": 0.1}  # no "noise" key: default True
    out = nntr.split_dataset(arrays, jax.random.PRNGKey(0), cfg)

    for s in ("train", "val", "test"):
        assert bool(jnp.all(out[s]["noise_scale"] == 1.0))


def test_freeze_noise_with_zero_scale_leaves_data_unchanged():
    N = 10
    data = jnp.arange(N, dtype=jnp.float32)[:, None]
    dataset = {
        name: {"data": data, "noise_scale": jnp.zeros((N, 1))}
        for name in ("val", "test")
    }
    out = nntr.freeze_noise(dataset, jax.random.PRNGKey(0))

    for name in ("val", "test"):
        np.testing.assert_array_equal(np.asarray(out[name]["data"]),
                                      np.asarray(data))
        assert "noise_scale" not in out[name]


def test_make_base_inputs_zero_noise_scale_is_key_independent():
    # with noise=False the per-epoch draw multiplies a zero scale: a no-op
    split = {
        "data": jnp.arange(8, dtype=jnp.float32).reshape(4, 2),
        "mask": jnp.ones((4, 1)),
        "m_norm": jnp.zeros((4, 1)),
        "noise_scale": jnp.zeros((4, 2)),
    }
    a = nntr.make_base_inputs(split, jax.random.PRNGKey(0))
    b = nntr.make_base_inputs(split, jax.random.PRNGKey(1))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ------------------------------------------------------------- default_cfg
def test_default_cfg_has_sampling_flags():
    cfg = nntr.default_cfg()
    assert cfg["permute"] is True
    assert cfg["noise"] is True
    assert "duplicate" not in cfg  # no half/half mode anymore: always 2N rows
