import pickle

import numpy as np
import pytest
import jax.numpy as jnp
from flax import nnx

from ximinf import nn_io


class TinyModel(nnx.Module):
    """Minimal model with the constructor signature load_autoregressive_nn uses."""

    def __init__(self, phi_drop_rate, rho_drop_rate, Nsize_p, Nsize_r,
                 depth_r, depth_p, n_cols, n_params, rngs):
        self.lin = nnx.Linear(n_cols + n_params, 1, rngs=rngs)

    def __call__(self, x):
        return self.lin(x)


def _config(n_params_visible=2, n_cols=2):
    return {
        "shared": {
            "phi_dropout_rate": 0.0, "rho_dropout_rate": 0.0,
            "Nsize_p": 8, "Nsize_r": 8, "depth_r": 1, "depth_p": 1,
            "columns": ["c"] * n_cols,
        },
        "groups": [{"group_id": 0, "n_params_visible": n_params_visible}],
    }


def _model(n_cols=2, n_params=2, seed=0):
    return TinyModel(0.0, 0.0, 8, 8, 1, 1, n_cols=n_cols, n_params=n_params,
                     rngs=nnx.Rngs(seed))


def test_save_load_roundtrip(tmp_path):
    model = _model()
    nn_io.save_autoregressive_nn([model], tmp_path / "run", _config())

    loaded, cfg = nn_io.load_autoregressive_nn(tmp_path / "run", TinyModel)

    assert cfg["groups"][0]["group_id"] == 0
    np.testing.assert_allclose(np.asarray(loaded[0].lin.kernel),
                               np.asarray(model.lin.kernel))
    np.testing.assert_allclose(np.asarray(loaded[0].lin.bias),
                               np.asarray(model.lin.bias))
    x = jnp.ones((1, 4))
    np.testing.assert_allclose(np.asarray(loaded[0](x)), np.asarray(model(x)))


def test_save_refuses_to_overwrite_by_default(tmp_path):
    model = _model()
    p = tmp_path / "run"
    nn_io.save_autoregressive_nn([model], p, _config())

    with pytest.raises(FileExistsError, match="overwrite=True"):
        nn_io.save_autoregressive_nn([model], p, _config())

    nn_io.save_autoregressive_nn([model], p, _config(), overwrite=True)
    assert (p / "config.pkl").exists()
    assert (p / "state_group_0.pkl").exists()


def test_save_model_config_count_mismatch(tmp_path):
    with pytest.raises(ValueError, match="models but"):
        nn_io.save_autoregressive_nn([_model(), _model(seed=1)],
                                     tmp_path / "run", _config())


def test_load_state_mismatch_raises(tmp_path):
    p = tmp_path / "run"
    nn_io.save_autoregressive_nn([_model(n_params=2)], p, _config(n_params_visible=2))

    # tamper with the stored config: claim a different architecture
    with open(p / "config.pkl", "rb") as f:
        cfg = pickle.load(f)
    cfg["groups"][0]["n_params_visible"] = 5
    with open(p / "config.pkl", "wb") as f:
        pickle.dump(cfg, f)

    with pytest.raises(ValueError, match="does not match"):
        nn_io.load_autoregressive_nn(p, TinyModel)


def test_load_missing_checkpoint_raises(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        nn_io.load_autoregressive_nn(tmp_path / "nope", TinyModel)


def test_load_missing_state_file_raises(tmp_path):
    p = tmp_path / "run"
    nn_io.save_autoregressive_nn([_model()], p, _config())
    (p / "state_group_0.pkl").unlink()
    with pytest.raises(ValueError, match="State file"):
        nn_io.load_autoregressive_nn(p, TinyModel)
