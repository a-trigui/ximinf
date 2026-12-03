# ximinf

**Simulation-Based Inference of Cosmological Parameters in JAX using Type Ia Supernovae.**

`ximinf` is a Python package for performing simulation-based inference (SBI) on cosmological parameters using type Ia supernova (SN Ia) data, built on top of JAX for fast, differentiable, and GPU/TPU-accelerated computation.

[![PyPI](https://img.shields.io/pypi/v/ximinf)](https://pypi.org/project/ximinf/)
[![Documentation](https://img.shields.io/badge/docs-readthedocs-blue)](https://ximinf.readthedocs.io)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

## Installation

```bash
pip install ximinf
```

Requires Python >= 3.11. To reproduce the exact verified dependency stack, clone the repo and install with `pip install -c constraints.txt ximinf` (or `pip install -c constraints.txt -e ".[test]"` for development).

## Quickstart

```python
# ximinf/__init__.py exports nothing: import the submodules you need explicitly
from ximinf import generate_sim, data_helper, nn_train, nn_io, nn_inference, nn_test
```

See the [documentation](https://ximinf.readthedocs.io) for full usage examples covering simulation, training, and inference. A complete pipeline is also provided as notebooks in the [`notebooks/`](notebooks/) directory, to be run in order from `notebooks/`.

## Features

`ximinf` is organized into eight modules:

- **`ximinf.generate_sim`** — Generates simulated SN Ia datasets: Latin Hypercube Sampling of parameters under uniform priors (`scan_params`, the only supported prior type), per-dataset simulation via `skysurvey` (`simulate_one`), and parallel multi-survey runs (`run_simulations`).
- **`ximinf.data_helper`** — Preprocessing and I/O: z-score normalization helpers, HDF5 save/load of simulations, quality filtering + zero-padding (`filter_and_pad`), cosmology removal from magnitudes (`remove_cosmology`), and construction of the flattened network input (`build_inputs_infer`, orchestrated by `process_simulation_results`).
- **`ximinf.cosmo_helper`** — Single canonical cosmology dictionary (`get_canonical`, PlanckBAO18 preset, validated as LambdaCDM) with translators to astropy/cosmologix (`to_astropy`, `to_cosmologix`) and a unified distance modulus (`distmod`).
- **`ximinf.nn_train`** — Training of the per-group neural ratio classifiers (Flax NNX): BCE loss, train/val loops with early stopping and stochastic weight averaging (`train_loop`, `train_all_groups`), and JAX device helpers.
- **`ximinf.nn_io`** — Checkpointing of the autoregressive model stack (`save_autoregressive_nn` / `load_autoregressive_nn`, with shape/dtype validation on load) and run archiving (`save_run`, `build_run_name`).
- **`ximinf.nn_inference`** — Neural posterior inference: autoregressive log-posterior combining NN logits with analytic uniform log-priors (`log_prob_fn_groups`), sampled with BlackJAX NUTS (`build_kernel`, `sample_posterior`, `inference_loop`).
- **`ximinf.nn_test`** — Validation diagnostics: TARP coverage / ECP (`run_tarp_from_samples`, `ecp_from_f`) with a KS uniformity test (`tarp_ks_pvalue`), plus batched posterior sampling (`sample_nn_posteriors`) and Gaussian (cosmologix) baseline fits.
- **`ximinf.plots`** — All figures: Hubble diagram (`plot_HD`), corner comparisons (`plot_corner_comparison`), ECP curves (`plot_ecp`), posterior traces, bias histograms/summaries, and covariance ratios.

## Typical workflow

1. **Simulate** — Draw parameter sets with `generate_sim.scan_params` and generate mock SN Ia samples with `generate_sim.simulate_one` (or `generate_sim.run_simulations` for parallel multi-survey runs); save them with `data_helper.save_simulation`.
2. **Preprocess** — Build the flattened network inputs with `data_helper.process_simulation_results`.
3. **Train** — Train the per-group classifiers with `nn_train.train_all_groups` (which uses `nn_train.train_loop`) and checkpoint the run with `nn_io.save_run`.
4. **Infer** — Sample the posterior over the parameters with `nn_inference.sample_posterior` / `nn_inference.inference_loop` (NUTS over `nn_inference.log_prob_fn_groups`), batched over observations with `nn_test.sample_nn_posteriors`.
5. **Validate** — Check calibration of the posteriors with `nn_test.run_tarp_from_samples` (ECP curve plus `nn_test.tarp_ks_pvalue`), and plot it with `plots.plot_ecp`.

## License

This project is licensed under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE) for details.

## Author

**Adam Trigui** — a.trigui@ip2i.in2p3.fr
IP2I Lyon

<!-- ## Citing

If you use `ximinf` in your research, please cite the repository and/or associated publication. -->