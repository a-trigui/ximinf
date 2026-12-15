import jax
import jax.numpy as jnp
import blackjax


from ximinf.data_helper import group_names_as_lists


# Diagnostic fields of blackjax's NUTSInfo collected by inference_loop when
# return_info=True. The remaining fields (momentum, trajectory endpoint
# states) are bulky and not needed for chain-quality checks.
NUTS_DIAG_FIELDS = ("is_divergent", "acceptance_rate", "num_integration_steps", "energy")


# ----------------------------
# Utilities
# ----------------------------
def preprocess_groups(param_groups, global_param_names):
    """
    Construct visible and group-specific parameter indices for each group.

    Parameters
    ----------
    param_groups : list
        Groups of parameter names. Each group can be either a single
        parameter name or an iterable of parameter names. Parameters from
        previous groups are included in the visible parameters of subsequent
        groups.
    global_param_names : list
        Ordered list of all parameter names defining the global parameter
        vector.

    Returns
    -------
    visible_indices : list of jax.Array
        For each group, indices of all parameters visible to that group,
        including parameters from preceding groups and the parameters in
        the current group.
    group_indices : list of jax.Array
        For each group, indices corresponding only to the parameters in that
        group.

    Notes
    -----
    The ordering of the indices follows the ordering of the parameter names
    in `global_param_names` as determined by their occurrence in the
    constructed visible or group-specific name lists.
    """
    visible_indices = []
    group_indices = []
    prev = []
    for group_list in group_names_as_lists(param_groups):
        visible = prev + group_list
        visible_indices.append(jnp.array([global_param_names.index(name) for name in visible]))
        group_indices.append(jnp.array([global_param_names.index(name) for name in group_list]))
        prev = visible
    return visible_indices, group_indices

def log_group_prior(theta, priors, group_names, group_indices):
    """
    Compute the joint log-prior probability for a parameter group.

    Parameters
    ----------
    theta : jax.Array
        Flat parameter vector containing the parameters of the full
        inference problem.
    priors : dict
        Dictionary mapping parameter names to prior specifications. Each
        specification must contain ``"range"`` and ``"type"`` entries.
        The only supported prior type is ``"uniform"``.
    group_names : list
        Names of the parameters belonging to the current group.
    group_indices : array-like
        Indices into `theta` corresponding to `group_names`.

    Returns
    -------
    logp : jax.Array or float
        Sum of the log-prior probabilities of the parameters in the group.
        Parameters outside the support of their prior contribute
        ``-jnp.inf``.
    
    Notes
    -----
    The uniform prior is defined by the lower and upper bounds stored in
    ``priors[name]["range"]``. Values outside this interval contribute
    ``-jnp.inf``.
    """
    logp = 0.0
    for idx, name in zip(group_indices, group_names):
        val = theta[idx]
        info = priors[name]
        low, high = info["range"]
        ptype = info["type"]

        if ptype == "uniform":
            logp_i = jnp.where(
                (val >= low) & (val <= high),
                -jnp.log(high - low),
                -jnp.inf,
            )
        else:
            raise ValueError(f"Unknown prior type '{ptype}'")

        logp += logp_i

    return logp


def inference_loop(initial_state, kernel, num_samples, rng_key, return_info=False):
    """
    Draw posterior samples using a BlackJAX transition kernel.

    Parameters
    ----------
    initial_state : blackjax state
        Initial sampler state from which the Markov chain is started.
    kernel : callable
        BlackJAX transition kernel. It must accept a random key and sampler
        state and return the updated state together with sampler information.
    num_samples : int
        Number of MCMC samples to generate.
    rng_key : jax.Array
        JAX pseudo-random number generator key.
    return_info : bool, optional
        When True, additionally stack the per-step diagnostic fields listed in
        ``NUTS_DIAG_FIELDS`` (``is_divergent``, ``acceptance_rate``,
        ``num_integration_steps``, ``energy``) into a dict of arrays with
        leading dimension ``num_samples``. The flag is a Python bool resolved
        at trace time, so the ``lax.scan`` output structure stays static.
        Default False.

    Returns
    -------
    rng_key : jax.Array
        Updated JAX random key after generating the sample keys.
    positions : jax.Array
        Sampled parameter positions collected along the MCMC chain. The
        leading dimension has length `num_samples`.
    info : dict of jax.Array, only when ``return_info=True``
        Third return value: ``{field: array}`` for each field in
        ``NUTS_DIAG_FIELDS``, stacked over the ``num_samples`` steps.
    """
    # No inner @jax.jit: lax.scan already compiles the loop body once per
    # call, and a freshly-created closure would never hit the jit cache.
    def one_step(state, rng_key):
        state, info = kernel(rng_key, state)
        if return_info:
            diag = {f: getattr(info, f) for f in NUTS_DIAG_FIELDS}
            return state, (state.position, diag)
        return state, state.position
    
    rng_key, sample_key = jax.random.split(rng_key)
    keys = jax.random.split(sample_key, num_samples)
    _, out = jax.lax.scan(one_step, initial_state, keys)

    if return_info:
        positions, info = out
        return rng_key, positions, info
    return rng_key, out

def log_prob_single_group(
    theta_visible,
    model,
    xi,
    theta,
    priors,
    group_names,
    group_indices,
):
    """
    Evaluate the group-specific neural likelihood ratio and prior.

    Parameters
    ----------
    theta_visible : jax.Array
        Parameters visible to the current group, including the parameters
        belonging to the group and any parameters from preceding groups.
        Expected to be compatible with the model input shape.
    model : callable
        Neural network model for the current parameter group. The model
        receives the concatenation of `xi` and `theta_visible` and returns
        a scalar logit.
    xi : jax.Array
        Simulation summary or observation features supplied to the neural
        network.
    theta : jax.Array
        Full parameter vector used to evaluate the group prior.
    priors : dict
        Dictionary containing the prior specification for each parameter.
    group_names : list
        Names of the parameters belonging to the current group.
    group_indices : array-like
        Indices into `theta` corresponding to `group_names`.

    Returns
    -------
    log_prob : jax.Array
        Sum of the neural-network output logit and the log-prior probability
        of the current parameter group.

    Notes
    -----
    The likelihood-trick and the output sigmoid are inverse function of each other. They cancel and we can directly use the logits.
    """
    input_g = jnp.concatenate([xi, theta_visible], axis=-1)
    logits = model(input_g).squeeze()

    # prob = jax.nn.sigmoid(logits)
    # log_r = jnp.log(prob) - jnp.log1p(-prob)

    log_p = log_group_prior(theta, priors, group_names, group_indices)

    return logits + log_p #+ log_r 

def log_prob_fn_groups(
    theta,
    models_per_group,
    xi,
    priors,
    visible_indices,
    group_indices,
    group_names_list,
):
    """
    Evaluate the joint log-probability across all parameter groups.

    Parameters
    ----------
    theta : jax.Array
        Full parameter vector at which the joint log-probability is evaluated.
    models_per_group : sequence of callable
        Neural network model associated with each parameter group.
    xi : jax.Array
        Simulation summary or observation features supplied to each group
        model.
    priors : dict
        Dictionary containing the prior specification for each parameter.
    visible_indices : sequence of array-like
        Indices defining the parameters visible to each group.
    group_indices : sequence of array-like
        Indices defining the parameters belonging to each group.
    group_names_list : sequence of list
        Parameter names associated with each group.

    Returns
    -------
    log_sum : jax.Array
        Joint log-probability obtained by summing the group-specific neural
        network contributions and log-prior terms.
    """
    xi = xi.reshape(1, -1)
    log_sum = 0.0

    for v_idx, g_idx, group_names, model in zip(
        visible_indices, group_indices, group_names_list, models_per_group
    ):
        theta_visible = theta[v_idx].reshape(1, -1)

        log_prob = log_prob_single_group(
            theta_visible,
            model,
            xi,
            theta,
            priors,
            group_names,
            g_idx
        )

        log_sum += log_prob

    return log_sum


def build_kernel(log_prob, init_position, n_warmup, rng_key):
    """
    Adapt and construct a BlackJAX NUTS transition kernel.

    Parameters
    ----------
    log_prob : callable
        Function returning the log-probability for a given parameter
        position.
    init_position : jax.Array
        Initial parameter position used to initialize the warmup procedure.
    n_warmup : int
        Number of warmup steps used for BlackJAX window adaptation.
    rng_key : jax.Array
        JAX pseudo-random number generator key.

    Returns
    -------
    rng_key : jax.Array
        Updated JAX random key after the warmup key has been consumed.
    kernel : callable
        Adapted BlackJAX NUTS transition kernel.
    warmup_state : blackjax state
        Final sampler state produced by the warmup procedure, suitable for
        starting posterior sampling.
    """
    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)
    rng_key, warmup_key = jax.random.split(rng_key)
    (warmup_state, params), _ = warmup.run(warmup_key, init_position, num_steps=n_warmup)
    kernel = blackjax.nuts(log_prob, **params).step
    return rng_key, kernel, warmup_state

def sample_posterior(log_prob, n_warmup, n_samples, init_position, rng_key,
                     return_info=False):
    """
    Adapt a NUTS sampler and draw posterior samples.

    Parameters
    ----------
    log_prob : callable
        Function returning the log-probability of a parameter position.
    n_warmup : int
        Number of warmup steps used for NUTS adaptation.
    n_samples : int
        Number of posterior samples to generate after warmup.
    init_position : jax.Array
        Initial parameter position for the warmup and sampling procedure.
    rng_key : jax.Array
        JAX pseudo-random number generator key.
    return_info : bool, optional
        When True, also return the stacked per-step diagnostic fields from
        :func:`inference_loop` (see ``NUTS_DIAG_FIELDS``) as a third return
        value. Default False.

    Returns
    -------
    rng_key : jax.Array
        Updated JAX random key after warmup and posterior sampling.
    positions : jax.Array
        Posterior parameter samples with leading dimension `n_samples`.
    info : dict of jax.Array, only when ``return_info=True``
        Third return value: ``{field: array}`` for each field in
        ``NUTS_DIAG_FIELDS``, stacked over the ``n_samples`` sampling steps.
    """
    rng_key, kernel, warmup_state = build_kernel(log_prob, init_position, n_warmup, rng_key)
    if return_info:
        return inference_loop(warmup_state, kernel, n_samples, rng_key, return_info=True)
    rng_key, positions = inference_loop(warmup_state, kernel, n_samples, rng_key)
    return rng_key, positions