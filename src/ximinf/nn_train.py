# Standard and scientific
import matplotlib.pyplot as plt
from collections import deque
from IPython.display import clear_output

# JAX and Flax (new NNX API)
import jax  # Automatic differentiation library
import jax.numpy as jnp  # Numpy for JAX
from flax import nnx  # The Flax NNX API
import numpy as np

import ximinf.nn_inference as nninf

# Optimization
import optax  # Optimisers for JAX

def print_jax_memory():
    """
    Print the number, total size, and top live JAX memory allocations.

    Inspects all currently live JAX arrays and prints summary statistics
    including total count, aggregate gigabytes, and detailed shapes and
    data types for the 15 largest arrays.
    """
    arrs = jax.live_arrays()
    print(f"{len(arrs)} live arrays")
    print(f"Total: {sum(a.nbytes for a in arrs) / 1e9:.3f} GB")

    for i, a in enumerate(sorted(arrs, key=lambda x: -x.nbytes)[:15]):
        print(
            f"{i:2d}: "
            f"{a.nbytes / 1e9:.3f} GB "
            f"{a.shape} "
            f"{a.dtype}"
        )

def detect_jax_backend():
    """
    Detect and display the available JAX backend and devices.

    Checks accelerator backends in the order ``"metal"``, ``"cuda"``, and
    ``"gpu"`` (backend names are lowercase) and falls back to the first CPU
    device. Nothing is set globally: this is a pure detection/display helper
    and no default device is modified.

    Returns
    -------
    backend : str
        Name of the active default JAX backend.
    cpu : jax.Device
        First available CPU device.
    gpu : jax.Device or None
        First detected accelerator device, or ``None`` if no accelerator
        backend is available.
    """
    gpu = None
    for backend in ("metal", "cuda", "gpu"):
        try:
            devs = jax.devices(backend)
        except RuntimeError:
            continue
        if devs:
            gpu = devs[0]
            break

    cpu = jax.devices("cpu")[0]
    backend = jax.default_backend()
    print(f"JAX backend: {backend} | cpu: {cpu} | accelerator: {gpu}")

    return backend, cpu, gpu


@nnx.jit
def loss_fn(model, batch):
    """
    Compute sigmoid binary cross-entropy loss and logits for a batch.

    Parameters
    ----------
    model : nnx.Module
        Neural network model mapping input features to raw logits.
    batch : tuple of jax.Array
        Tuple ``(x_batch, labels)`` containing feature inputs and binary
        targets.

    Returns
    -------
    loss : jax.Array
        Scalar mean binary cross-entropy loss.
    logits : jax.Array
        Model prediction logits for the batch.
    """
    x_batch, labels = batch
    logits = model(x_batch)
    loss = optax.sigmoid_binary_cross_entropy(logits, labels).mean()
    return loss, logits

def accuracy_from_logits(logits, labels):
    """
    Compute classification accuracy from raw logits and binary labels.

    Parameters
    ----------
    logits : jax.Array
        Raw model logits (pre-sigmoid).
    labels : jax.Array
        Binary targets.

    Returns
    -------
    accuracy : jax.Array
        Fraction of correctly classified instances.
    """
    preds = jax.nn.sigmoid(logits) > 0.5
    return (preds == (labels > 0.5)).mean()

@nnx.jit
def accuracy_fn(model, batch):
    """
    Compute classification accuracy for a batch.

    Parameters
    ----------
    model : nnx.Module
        Neural network model mapping input features to raw logits.
    batch : tuple of jax.Array
        Tuple ``(x_batch, labels)`` containing feature inputs and binary
        targets.

    Returns
    -------
    accuracy : jax.Array
        Fraction of correctly classified instances in the batch.
    """
    x_batch, labels = batch
    logits = model(x_batch)
    return accuracy_from_logits(logits, labels)

@nnx.jit
def train_step(model: nnx.Module, optimizer: nnx.Optimizer, batch):
    """
    Perform a single optimization step using model gradients.

    Parameters
    ----------
    model : nnx.Module
        Flax NNX model to optimize.
    optimizer : nnx.Optimizer
        Flax NNX optimizer instance managing model parameters.
    batch : tuple of jax.Array
        Tuple ``(x_batch, labels)`` containing feature inputs and binary
        targets.

    Returns
    -------
    loss : jax.Array
        Scalar mean binary cross-entropy loss evaluated before the
        parameter update.
    logits : jax.Array
        Model prediction logits for the batch (pre-update).
    """
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, batch)
    optimizer.update(grads)
    return loss, logits

@nnx.jit
def pred_step(model, x_batch):
    """
    Compute model logits for an input batch.

    Parameters
    ----------
    model : nnx.Module
        Neural network model used to generate predictions.
    x_batch : array-like
        Input data batch.

    Returns
    -------
    logits : jax.Array
        Raw model logits for the input batch (pre-sigmoid).
    """
  
    logits = model(x_batch)
    return logits

# ===============================================================
# Config
# ===============================================================
def default_cfg():
    """
    Return the default hyperparameter configuration for neural network training.

    Returns
    -------
    dict
        Default configuration dictionary containing optimizer parameters,
        batch size, learning rate schedule, early stopping thresholds,
        validation-loss smoothing window, dataset split ratios,
        ``"swa_radius"`` (epochs kept on each side of the last improved epoch
        for stochastic weight averaging), and the
        sampling flags ``"permute"`` (random per-epoch donor permutation) and
        ``"noise"`` (add noise on top of the data).
    """
    return dict(
        epochs=500, patience=10, lr=1e-4, batch_size=500,
        wd=1e-3, b1=0.9, decay_steps=1000, decay_rate=0.9, warmup_steps=1000,
        val_frac=0.15, test_frac=0.15,
        min_delta=1e-4, smooth_window=5,
        plot=True, plot_step=1, swa_radius=5,
        permute=True, noise=True,
    )



# ===============================================================
# 2. Train / val / test split  ->  {"train": {...}, "val": {...}, "test": {...}}
# ===============================================================
def split_dataset(arrays, key, cfg):
    """
    Split dataset arrays randomly into train, validation, and test subsets.

    Parameters
    ----------
    arrays : dict of jax.Array
        Dictionary mapping array names (such as ``"data"``, ``"mask"``,
        ``"m_norm"``, ``"true_params"``) to tensors with matching leading
        dimension. ``"m_norm"`` must be 1-D of shape ``(N,)``; the trailing
        axis is added by this function.
    key : jax.Array
        JAX PRNG key used to randomly permute sample indices.
    cfg : dict
        Configuration dictionary containing split proportions ``"val_frac"``
        and ``"test_frac"``, and optionally ``"noise"`` (default ``True``).
        When ``"noise"`` is ``False``, ``"noise_scale"`` is zeroed on a copy
        of ``arrays`` before splitting, so no noise is added to any split
        (neither the per-epoch training noise nor the frozen val/test noise);
        use this when the noise is already present in ``"data"``. If
        ``"noise_scale"`` is absent, there is nothing to disable and the
        flag is a no-op.

    Returns
    -------
    dict of dict
        Nested dictionary with keys ``"train"``, ``"val"``, and ``"test"``,
        each holding the corresponding partition of the input arrays.

    Raises
    ------
    ValueError
        If ``"m_norm"`` is not 1-D.
    """
    if arrays["m_norm"].ndim != 1:
        raise ValueError(
            f"'m_norm' must be 1-D with shape (N,), got {arrays['m_norm'].shape}; "
            "split_dataset adds the trailing axis itself."
        )
    if not cfg.get("noise", True) and "noise_scale" in arrays:
        # work on a copy: the caller's arrays must not be mutated
        arrays = {**arrays, "noise_scale": jnp.zeros_like(arrays["noise_scale"])}
    N = arrays["data"].shape[0]
    perm = jax.random.permutation(key, N)
    n_test = int(cfg["test_frac"] * N)
    n_val = int(cfg["val_frac"] * N)

    idx = {
        "test": perm[:n_test],
        "val": perm[n_test:n_test + n_val],
        "train": perm[n_test + n_val:],
    }
    out = {}
    for name, ix in idx.items():
        out[name] = {k: v[ix] for k, v in arrays.items()}
        out[name]["m_norm"] = out[name]["m_norm"][:, None]
    return out


# ===============================================================
# 3. Group indices
# ===============================================================
def build_group_indices(param_groups, param_names):
    """
    Build parameter index pairs for autoregressive inference groups.

    Parameters
    ----------
    param_groups : list
        List of parameter groups defining the autoregressive ordering.
    param_names : list of str
        Global ordered list of parameter names.

    Returns
    -------
    list of tuple of (jax.Array, jax.Array)
        List of ``(current_idx, visible_idx)`` index pairs for each group.
    """
    visible_indices, group_indices = nninf.preprocess_groups(param_groups, param_names)
    return list(zip(group_indices, visible_indices))

# ===============================================================
# 4. Inputs / labels for one group
# ===============================================================
def add_noise(data, scale, key):
    """
    Add zero-mean Gaussian noise scaled by standard deviation to data.

    Parameters
    ----------
    data : jax.Array
        Input data array.
    scale : float or jax.Array
        Standard deviation of the Gaussian noise.
    key : jax.Array
        JAX PRNG key.

    Returns
    -------
    jax.Array
        Data perturbed by additive Gaussian noise.
    """
    return data + scale * jax.random.normal(key, data.shape, data.dtype)


def freeze_noise(dataset, key, names=("val", "test")):
    """
    Apply a single fixed noise realization to validation and test splits.

    Parameters
    ----------
    dataset : dict of dict
        Dataset containing split dictionaries with ``"data"`` and
        ``"noise_scale"`` entries.
    key : jax.Array
        JAX PRNG key.
    names : tuple of str, optional
        Names of splits on which to apply fixed noise. Default is
        ``("val", "test")``.

    Returns
    -------
    dict of dict
        Dataset with perturbed ``"data"`` arrays and removed
        ``"noise_scale"`` entries in the specified splits.
    """
    for name in names:
        key, k = jax.random.split(key)
        s = dataset[name]
        s["data"] = add_noise(s["data"], s["noise_scale"], k)
        del s["noise_scale"]
    return dataset


def make_base_inputs(split, key=None):
    """
    Concatenate observational data, object validity mask, and normalized count.

    Parameters
    ----------
    split : dict
        Dataset split dictionary containing ``"data"``, ``"mask"``,
        ``"m_norm"``, and optionally ``"noise_scale"``.
    key : jax.Array, optional
        JAX PRNG key. When supplied, noise is freshly drawn and added to the
        data.

    Returns
    -------
    jax.Array
        Concatenated base feature tensor along the last dimension.
    """
    data = split["data"]
    if key is not None:
        data = add_noise(data, split["noise_scale"], key)
    return jnp.concatenate([data, split["mask"], split["m_norm"]], axis=-1)


def make_resampler(split, group_idx, device, permute=True):
    """
    Create a resampling function that generates fresh noisy batches and labels.

    Parameters
    ----------
    split : dict
        Dataset split dictionary containing base features and true parameters.
    group_idx : tuple of (jax.Array, jax.Array)
        Tuple of ``(current_idx, visible_idx)`` parameter index arrays.
    device : jax.Device
        JAX device onto which generated batches are moved.
    permute : bool, optional
        Forwarded to :func:`make_group_xy`: whether the per-epoch donor
        assignment is randomly permuted. Default is ``True``.

    Returns
    -------
    callable
        Function taking a JAX PRNG key and returning a new ``(x, y)`` batch
        on ``device``.
    """
    def resample(key):
        key_noise, key_xy = jax.random.split(key)
        base = make_base_inputs(split, key_noise)          # fresh noise every epoch
        return make_group_xy(split, base, group_idx, key_xy, device, permute=permute)
    return resample


def make_group_xy(split, base, group_idx, key, device, permute=True):
    """
    Generate inputs and binary classification labels for ratio estimation.

    Every sample is emitted twice in interleaved rows: row ``2i`` is a
    positive instance (holding the sample's true parameters, label 1) and row
    ``2i + 1`` is a negative instance (same base features, current-group
    parameters swapped with a donor sample, label 0). The output therefore has
    ``2N`` rows with exactly ``N`` positive and ``N`` negative labels, and
    every batch of even size is class-balanced under in-order batching. With
    ``permute=True`` the donor assignment is a random cyclic shift; with
    ``permute=False`` the donor of sample ``i`` is sample ``(i + 1) % n``.

    Parameters
    ----------
    split : dict
        Dataset split dictionary containing ``"true_params"``.
    base : jax.Array
        Base feature tensor for all samples, shape ``(N, F)``.
    group_idx : tuple of (jax.Array, jax.Array)
        Tuple ``(cur, vis)`` of current parameter indices and all visible
        parameter indices up to this group.
    key : jax.Array
        JAX PRNG key; used only to draw the donor permutation when
        ``permute=True``.
    device : jax.Device
        Target JAX device for placing output tensors.
    permute : bool, optional
        Whether to draw a random donor permutation. Default is ``True``.

    Returns
    -------
    x : jax.Array
        Concatenated feature tensor containing base features and visible
        parameters, shape ``(2N, F + len(vis))``.
    y : jax.Array
        Binary target tensor of shape ``(2N, 1)`` with the interleaved
        ``1, 0, 1, 0, ...`` pattern.
    """
    cur, vis = group_idx
    n = base.shape[0]
    assert n > 1, "need at least 2 samples so that donors are never self"

    # donor permutation: random when permute, identity (cyclic) otherwise
    p = jax.random.permutation(key, n) if permute else jnp.arange(n)
    # donor for each sample: a cyclic shift of p, so no sample is its own donor
    src = jnp.zeros(n, dtype=int).at[p].set(jnp.roll(p, -1))   # src[p[i]] = p[(i+1) % n]

    true_p = split["true_params"]
    swapped = true_p.at[:, cur].set(true_p[src][:, cur])

    # every sample twice, interleaved: row 2i positive (true params), row 2i+1
    # negative (donor-swapped)
    base = jnp.repeat(base, 2, axis=0)
    true_p = jnp.repeat(true_p, 2, axis=0)
    swapped = jnp.repeat(swapped, 2, axis=0)
    is_pos = jnp.arange(2 * n) % 2 == 0

    params = jnp.where(is_pos[:, None], true_p, swapped)

    x = jnp.concatenate([base, params[:, vis]], axis=-1)
    y = is_pos.astype(jnp.int32)[:, None]
    return jax.device_put(x, device), jax.device_put(y, device)



def make_group_data(dataset, group_idx, key, device, permute=True):
    """
    Construct training resampler and fixed validation/test datasets for a group.

    Parameters
    ----------
    dataset : dict of dict
        Full dataset dictionary containing ``"train"``, ``"val"``, and
        ``"test"`` splits.
    group_idx : tuple of (jax.Array, jax.Array)
        Tuple of ``(current_idx, visible_idx)`` for the current group.
    key : jax.Array
        JAX PRNG key.
    device : jax.Device
        Target JAX device for tensor placement.
    permute : bool, optional
        Forwarded to :func:`make_resampler` and to the fixed val/test
        :func:`make_group_xy` calls: whether the donor assignment is randomly
        permuted. Default is ``True``.

    Returns
    -------
    dict
        Dictionary containing ``"resample_train"`` callable alongside fixed
        validation and test pairs ``"val"`` and ``"test"``.
    """
    k_val, k_test = jax.random.split(key)
    fixed = {}
    for name, k in [("val", k_val), ("test", k_test)]:
        base = make_base_inputs(dataset[name])
        fixed[name] = make_group_xy(dataset[name], base, group_idx, k, device,
                                     permute=permute)

    return {
        "resample_train": make_resampler(dataset["train"], group_idx, device,
                                         permute=permute),
        "val": fixed["val"],
        "test": fixed["test"],
    }


# ===============================================================
# 5. Optimiser
# ===============================================================
def make_lr_schedule(cfg):
    """
    Build the learning-rate schedule: linear warmup, then exponential decay.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary containing ``"lr"``, ``"warmup_steps"``,
        ``"decay_steps"``, and ``"decay_rate"``.

    Returns
    -------
    optax.Schedule
        Schedule mapping a step count to a learning rate: linear ramp from 0
        to ``cfg["lr"]`` over ``cfg["warmup_steps"]`` steps, then exponential
        decay. ``warmup_steps <= 0`` skips the warmup and returns the pure
        exponential decay.
    """
    decay = optax.exponential_decay(
        init_value=cfg["lr"],
        transition_steps=cfg["decay_steps"],
        decay_rate=cfg["decay_rate"],
    )
    warmup_steps = cfg.get("warmup_steps", 0)
    if warmup_steps <= 0:
        return decay
    warmup = optax.linear_schedule(0.0, cfg["lr"], warmup_steps)
    return optax.join_schedules([warmup, decay], [warmup_steps])


def weight_decay_mask(params):
    """
    Build the boolean mask selecting which parameters receive weight decay.

    Only 2-D kernels with more than one output unit are decayed. Biases,
    LayerNorm scale/bias (all 1-D), and the final ``(N, 1)`` logit head are
    excluded: decoupled weight decay shrinks them toward zero, which fights
    the LayerNorm's unit-scale restoration and flattens the NRE logit
    (pulling the posterior toward the prior), with no downstream layer left
    to absorb the shrinkage. Decay on hidden kernels, by contrast, is largely
    renormalized away by the LayerNorm after pooling.

    Parameters
    ----------
    params : pytree of jax.Array
        Parameter pytree, as seen by the optax transform.

    Returns
    -------
    pytree of bool
        Boolean pytree with the same structure as ``params``: ``True`` where
        weight decay applies, ``False`` where the plain Adam update is kept.
    """
    return jax.tree.map(
        lambda p: getattr(p, "ndim", 0) == 2 and p.shape[-1] > 1,
        params,
    )


def make_optimizer(model, cfg):
    """
    Instantiate an AdamW optimizer with a warmup + exponential decay schedule.

    Weight decay is masked via :func:`weight_decay_mask`: only 2-D hidden
    kernels are decayed; biases, LayerNorm parameters, and the final
    ``(N, 1)`` logit head receive the plain Adam update only.

    Parameters
    ----------
    model : nnx.Module
        Neural network model whose parameters will be optimized.
    cfg : dict
        Configuration dictionary containing ``"lr"``, ``"warmup_steps"``,
        ``"decay_steps"``, ``"decay_rate"``, ``"b1"``, and ``"wd"``.

    Returns
    -------
    nnx.Optimizer
        Configured Flax NNX optimizer.
    """
    return nnx.Optimizer(
        model,
        optax.adamw(learning_rate=make_lr_schedule(cfg), b1=cfg["b1"],
                    weight_decay=cfg["wd"], mask=weight_decay_mask),
    )


# ===============================================================
# 6. Training loop helpers
# ===============================================================
def run_epoch(model, x, y, batch_size, gpu, optimizer=None):
    """
    Run one pass over a dataset, optionally performing optimization steps.

    Parameters
    ----------
    model : nnx.Module
        Neural network model to evaluate or train.
    x, y : jax.Array
        Feature and label arrays with a matching leading dimension; rows
        are iterated in order.
    batch_size : int
        Number of rows per batch.
    gpu : jax.Device
        Device onto which each batch is moved.
    optimizer : nnx.Optimizer, optional
        When given, each batch also triggers a :func:`train_step`, and the
        reported loss/accuracy are the pre-update training metrics returned
        by that step (no extra forward pass). When ``None``, the model is
        set to evaluation mode and no update is performed.

    Returns
    -------
    loss : jax.Array
        Sample-weighted mean binary cross-entropy over the epoch.
    accuracy : jax.Array
        Sample-weighted mean accuracy over the epoch.
    """
    total_loss, total_acc, total_n = 0.0, 0.0, 0

    for i in range(0, len(x), batch_size):
        bx = jax.device_put(x[i:i + batch_size], gpu)
        by = jax.device_put(y[i:i + batch_size], gpu)

        if optimizer is not None:
            model.train()
            loss, logits = train_step(model, optimizer, (bx, by))
        else:
            model.eval()
            loss, logits = loss_fn(model, (bx, by))

        acc = accuracy_from_logits(logits, by)

        n = len(bx)
        total_loss += loss * n
        total_acc += acc * n
        total_n += n

    return total_loss / total_n, total_acc / total_n


def plot_history(history, epoch, M, N, patience, group_id, group_params):
    """
    Display dynamic plots of training and validation loss and accuracy.

    Parameters
    ----------
    history : dict of list
        Dictionary recording loss and accuracy trajectories per epoch.
    epoch : int
        Current epoch index (0-indexed).
    M : int
        Number of objects per simulation.
    N : int
        Number of training simulations.
    patience : int
        Early stopping patience in epochs.
    group_id : int
        Index of the active parameter group.
    group_params : list or str
        Parameter names in the active group.
    """
    clear_output(wait=True)
    print(f"=== Training model for group {group_id}: {group_params} ===")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    epochs_axis = np.arange(1, epoch + 2)

    ax1.set_title(f"Loss for M:{M} and N:{N} with patience:{patience}")
    for name in ("train", "val"):
        ax1.plot(epochs_axis, history[f"{name}_loss"], label=f"{name}_loss")
    smoothed = history.get("val_loss_smooth")
    if smoothed is not None and len(smoothed) > 0:
        ax1.plot(epochs_axis, smoothed, "--", label="val_loss_smooth")
    ax1.legend()
    ax1.set_yscale("log")

    ax2.set_title(f'Accuracy : {history["val_accuracy"][-1]:.3f}')
    for name in ("train", "val"):
        ax2.plot(epochs_axis, history[f"{name}_accuracy"], label=f"{name}_accuracy")
    ax2.legend()

    plt.show()
    plt.close(fig)


def moving_average(values, window):
    """
    Compute the trailing simple moving average of a sequence.

    Parameters
    ----------
    values : sequence of float
        Input series, e.g. per-epoch validation losses.
    window : int
        Number of trailing entries averaged at each position. ``window <= 1``
        returns the input unchanged; a window larger than the available
        history averages all entries seen so far.

    Returns
    -------
    np.ndarray
        Array of the same length as ``values``, where entry ``i`` is the mean
        of ``values[max(0, i - window + 1):i + 1]``.
    """
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) == 0:
        return values.copy()
    csum = np.concatenate([[0.0], np.cumsum(values)])
    n = np.arange(1, len(values) + 1)
    start = np.maximum(0, n - window)
    return (csum[n] - csum[start]) / (n - start)


def _is_improvement(val_loss, best_val_loss, cfg):
    """
    Check whether ``val_loss`` improves on ``best_val_loss``.

    Parameters
    ----------
    val_loss : float
        Current (smoothed) validation loss.
    best_val_loss : float
        Lowest validation loss observed so far; ``np.inf`` before the first epoch.
    cfg : dict
        Configuration containing ``"min_delta"``.

    Returns
    -------
    bool
        True if the relative improvement over ``best_val_loss`` exceeds
        ``cfg["min_delta"]``. The first epoch (``best_val_loss = np.inf``)
        always counts as an improvement.
    """
    if np.isinf(best_val_loss):
        return True
    return (best_val_loss - val_loss) / abs(best_val_loss) > cfg["min_delta"]


def should_stop(val_loss, best_val_loss, strikes, cfg):
    """
    Evaluate early stopping criteria on the validation loss.

    Parameters
    ----------
    val_loss : float
        Current epoch validation loss, typically the smoothed value from
        :func:`moving_average` so that single-epoch noise does not count as
        a strike.
    best_val_loss : float
        Lowest validation loss observed across earlier epochs.
    strikes : int
        Number of consecutive epochs without sufficient loss improvement.
    cfg : dict
        Configuration containing ``"min_delta"`` and ``"patience"``.

    Returns
    -------
    stop : bool
        Whether early stopping conditions are met.
    new_best_val_loss : float
        Updated minimum validation loss.
    new_strikes : int
        Updated count of consecutive non-improving epochs.
    """
    improved = _is_improvement(val_loss, best_val_loss, cfg)

    strikes = 0 if improved else strikes + 1
    stop = strikes >= cfg["patience"]
    return stop, min(best_val_loss, val_loss), strikes

def average_states(states):
    """
    Compute the uniform element-wise mean across NNX parameter state pytrees.

    Parameters
    ----------
    states : list of nnx.State
        Sequence of model parameter states collected across epochs.

    Returns
    -------
    nnx.State
        Averaged parameter state pytree.
    """
    return jax.tree.map(lambda *xs: jnp.mean(jnp.stack(xs), axis=0), *states)


def make_swa_window(radius):
    """
    Initialise the buffered SWA window centred on the last improved epoch.

    Only ``2 * radius + 1`` snapshots are ever held, so memory does not grow
    with training length. The window is frozen at the most recent epoch where
    the smoothed validation loss improved (the same criterion ``should_stop``
    uses) and accumulates up to ``radius`` epochs after it.

    Parameters
    ----------
    radius : int
        Number of epochs to keep on each side of the best epoch.

    Returns
    -------
    window : dict
        Dictionary with keys ``"radius"``, ``"pre"`` (deque of the last
        ``radius`` snapshots), ``"pre_win"`` (list of snapshots up to and
        including the best epoch), ``"post_win"`` (list of the up to
        ``radius`` snapshots following the best epoch) and ``"best_epoch"``
        (epoch index of the last improvement, or ``-1`` before the first).
    """
    return {"radius": radius,
            "pre": deque(maxlen=radius),
            "pre_win": [],
            "post_win": [],
            "best_epoch": -1}


def update_swa_window(window, snapshot, improved, epoch):
    """
    Fold one epoch's snapshot into the SWA window.

    Parameters
    ----------
    window : dict
        Window created by :func:`make_swa_window`. Modified in place.
    snapshot : nnx.State
        Raw parameter state at the end of the epoch.
    improved : bool
        Whether the smoothed validation loss improved this epoch, as computed
        by :func:`_is_improvement`.
    epoch : int
        Zero-based epoch index, recorded in ``window["best_epoch"]`` on
        improvement.

    Returns
    -------
    window : dict
        The updated window.
    """
    if improved:
        window["pre_win"] = list(window["pre"]) + [snapshot]
        window["post_win"] = []
        window["best_epoch"] = epoch
    elif window["best_epoch"] >= 0 and len(window["post_win"]) < window["radius"]:
        # keep the epochs closest to the best epoch, not the most recent ones
        window["post_win"].append(snapshot)
    window["pre"].append(snapshot)
    return window


def get_swa_window(window):
    """
    Collect the snapshots inside the SWA window.

    Parameters
    ----------
    window : dict
        Window created by :func:`make_swa_window` and updated by
        :func:`update_swa_window`.

    Returns
    -------
    list of nnx.State
        At most ``2 * window["radius"] + 1`` snapshots, centred on the last
        improved epoch (truncated at the boundaries of training). Empty only
        when no epoch has ever improved.
    """
    return list(window["pre_win"]) + list(window["post_win"])


# ===============================================================
# 7. Training loop for one group
# ===============================================================
def train_loop(model, optimizer, resample_fn, val_xy, key, cfg, gpu, plot_info):
    """
    Train a single parameter group model over multiple epochs.

    Performs dynamic batch resampling, tracks loss and accuracy metrics,
    applies stochastic weight averaging (SWA) over the ``cfg["swa_radius"]``
    epochs on each side of the last epoch whose smoothed validation loss
    improved (the same criterion used for early stopping), and terminates
    upon early stopping or reaching maximum epochs. Early
    stopping strikes are computed on the trailing moving average of the
    validation loss over ``cfg["smooth_window"]`` epochs (recorded as
    ``history["val_loss_smooth"]``), not on the raw per-epoch value.

    Parameters
    ----------
    model : nnx.Module
        Neural network model to train.
    optimizer : nnx.Optimizer
        Flax NNX optimizer.
    resample_fn : callable
        Function taking a JAX PRNG key and returning fresh ``(train_x, train_y)``
        batches for each epoch.
    val_xy : tuple of (jax.Array, jax.Array)
        Fixed validation features and labels ``(val_x, val_y)``.
    key : jax.Array
        JAX PRNG key.
    cfg : dict
        Training configuration dictionary.
    gpu : jax.Device
        Target computation device.
    plot_info : dict
        Dictionary containing ``M``, ``N``, ``group_id``, and
        ``group_params`` used for logging and real-time visualization.

    Returns
    -------
    model : nnx.Module
        Trained model with averaged weights updated and set to evaluation mode.
    history : dict of list
        Dictionary recording loss and accuracy trajectories over epochs.
        Also stores ``"best_epoch"`` (int): the epoch of the last smoothed
        validation-loss improvement around which the SWA window is centred,
        or ``-1`` if no epoch improved (only possible with ``epochs=0``).
    key : jax.Array
        Updated JAX PRNG key.
    """
    val_x, val_y = val_xy
    history = {"train_loss": [], "train_accuracy": [],
               "val_loss": [], "val_loss_smooth": [], "val_accuracy": []}
    best_val_loss, strikes = np.inf, 0
    smooth_window = cfg.get("smooth_window", 1)

    swa_window = make_swa_window(cfg.get("swa_radius", 5))

    for epoch in range(cfg["epochs"]):
        key, resample_key = jax.random.split(key)

        # fresh donor assignment and noise each epoch; rows alternate
        # positive/negative (make_group_xy emits 2N interleaved rows), so no
        # extra shuffle is needed
        train_x, train_y = resample_fn(resample_key)

        tr_loss, tr_acc = run_epoch(model, train_x, train_y, cfg["batch_size"], gpu, optimizer)

        va_loss, va_acc = run_epoch(model, val_x, val_y, cfg["batch_size"], gpu)

        # snapshot the raw weights at the end of every epoch
        snapshot = jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))

        history["train_loss"].append(tr_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_loss"].append(va_loss)
        smoothed_loss = float(moving_average(history["val_loss"], smooth_window)[-1])
        history["val_loss_smooth"].append(smoothed_loss)
        history["val_accuracy"].append(va_acc)

        improved = _is_improvement(smoothed_loss, best_val_loss, cfg)
        update_swa_window(swa_window, snapshot, improved, epoch)

        stop, best_val_loss, strikes = should_stop(smoothed_loss, best_val_loss, strikes, cfg)
        if stop:
            print(f"\n Early stopping at epoch {epoch + 1} "
                  f"({cfg['patience']} strikes) \n")
            break

        if cfg["plot"] and epoch % cfg["plot_step"] == 0:
            plot_history(history, epoch, plot_info["M"], plot_info["N"],
                         cfg["patience"], plot_info["group_id"], plot_info["group_params"])

    else:
        print(f"\n Reached maximum epochs: {cfg['epochs']} \n")

    history["best_epoch"] = swa_window["best_epoch"]

    selected = get_swa_window(swa_window)
    if selected:  # empty when epochs == 0: nothing to average
        swa_state = average_states(selected)
        nnx.update(model, swa_state)
    model.eval()
    return model, history, key


# ===============================================================
# 8. Loop over groups
# ===============================================================
def train_all_groups(models, param_groups, dataset, key, cfg, ctx):
    """
    Train an autoregressive sequence of models across all parameter groups.

    Generates data lazily for each group to minimize peak memory, trains each
    model using :func:`train_loop`, and aggregates metrics and test sets.

    Parameters
    ----------
    models : list of nnx.Module
        List of neural network models, one for each parameter group.
    param_groups : list
        List of parameter group definitions specifying the autoregressive order.
    dataset : dict of dict
        Full dataset containing train, validation, and test partitions.
    key : jax.Array
        JAX PRNG key.
    cfg : dict
        Training configuration dictionary. ``"permute"`` (default ``True``)
        controls whether the per-epoch donor assignment is randomly
        permuted; ``"noise"`` is consumed upstream by :func:`split_dataset`.
    ctx : dict
        Context dictionary containing ``"param_names"``, ``"cpu"``,
        ``"gpu"``, ``"M"``, and ``"N"``.

    Returns
    -------
    models : list of nnx.Module
        Trained neural network models.
    histories : list of dict
        Training and validation histories for each parameter group.
    test_sets : list of tuple
        Test feature and label pairs ``(x, y)`` for each group.
    key : jax.Array
        Updated JAX PRNG key.
    """
    group_indices = build_group_indices(param_groups, ctx["param_names"])
    histories, test_sets = [], []

    for g, (group, gidx) in enumerate(zip(param_groups, group_indices)):
        print(f"\n=== Training model for group {g}: {group} ===")

        key, data_key = jax.random.split(key)
        data = make_group_data(dataset, gidx, data_key, ctx["cpu"],
                               permute=cfg.get("permute", True))
        
        n_train = int(ctx["N"] * (1 - cfg["val_frac"] - cfg["test_frac"]))
        
        models[g], hist, key = train_loop(
            model=models[g],
            optimizer=make_optimizer(models[g], cfg),
            resample_fn=data["resample_train"],
            val_xy=data["val"],
            key=key,
            cfg=cfg,
            gpu=ctx["gpu"],
            plot_info=dict(M=ctx["M"], N=n_train, group_id=g, group_params=group),
        )
        histories.append(hist)
        test_sets.append(data["test"])

    return models, histories, test_sets, key