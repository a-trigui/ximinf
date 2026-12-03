import numpy as np
import pandas as pd
import pytest

from ximinf import generate_sim as gs
from ximinf.cosmo_helper import get_canonical

# ------------------------------------------------------------ simulate_one
class _FakeSNe:
    def __init__(self, df):
        self.data = df


@pytest.fixture
def draw(monkeypatch):
    """Replace skysurvey.SNeIa.from_draw and record what it receives."""
    captured = {}
    df = pd.DataFrame({
        "magobs": np.linspace(18.0, 22.0, 50),
        "z": np.linspace(0.01, 0.3, 50),
        "x1": np.zeros(50),
    })

    def fake_from_draw(size, zmax, model, **kwargs):
        captured.update(size=size, zmax=zmax, model=model)
        return _FakeSNe(df.copy())

    monkeypatch.setattr(gs.skysurvey.SNeIa, "from_draw", staticmethod(fake_from_draw))
    return captured


@pytest.fixture
def defaults():
    return {"sigma_int": 0.1, "mabs": -19.3, "alpha": 0.14, "beta": 3.1,
            "gamma": 0.05, "x1_ref": 0.5,
            "cut_loc_X": 100.0, "cut_scale_X": 10.0}


def _model(**extra_kwargs):
    return {"magabs": {"kwargs": dict(extra_kwargs)}}

def test_simulate_one_output_formats(draw, defaults):
    cosmo = get_canonical()
    out = gs.simulate_one({}, 0.3, 50, defaults, _model(), cosmo,
                          cols=["magobs", "nope"])
    assert set(out) == {"magobs"}                     # unknown columns ignored
    assert isinstance(out["magobs"], np.ndarray)

    assert set(gs.simulate_one({}, 0.3, 50, defaults, _model(), cosmo)) == {
        "magobs", "z", "x1"}

    df = gs.simulate_one({}, 0.3, 50, defaults, _model(), cosmo,
                         cols=["z"], out_df=True)
    assert list(df.columns) == ["z"]
    assert isinstance(gs.simulate_one({}, 0.3, 50, defaults, _model(), cosmo,
                                      out_df=True), pd.DataFrame)


def test_simulate_one_requires_cosmology(draw, defaults):
    with pytest.raises(ValueError, match="cosmology is required"):
        gs.simulate_one({}, 0.3, 50, defaults, _model(), None, cols=["magobs"])
    assert "size" not in draw  # skysurvey.from_draw was never reached


def test_get_stretch_mode_simple():
    x1 = np.array([1.5, -0.5, 0.0])
    x1ref = np.array([0.0, 0.0, 0.0])
    mode = gs.get_stretch_mode_simple(x1, x1ref)
    assert np.array_equal(mode, [True, False, False])


def test_scan_params_uniform():
    priors = {"H0": {"range": (60.0, 80.0), "type": "uniform"}}
    params = gs.scan_params(priors, N=20, n_realisation=1)

    assert "H0" in params
    assert params["H0"].shape == (20,)
    assert np.all(params["H0"] >= 60.0)
    assert np.all(params["H0"] <= 80.0)


def test_scan_params_multiple_realisations():
    priors = {"H0": {"range": (60.0, 80.0), "type": "uniform"}}
    params = gs.scan_params(priors, N=5, n_realisation=3)

    assert params["H0"].shape == (15,)


def test_scan_params_unknown_prior():
    priors = {"x": {"range": (0.0, 1.0), "type": "unknown_distribution"}}
    with pytest.raises(ValueError, match="Unknown prior type"):
        gs.scan_params(priors, N=10)


def test_scan_params_reversed_range():
    priors = {"H0": {"range": (80.0, 60.0), "type": "uniform"}}
    with pytest.raises(ValueError, match="Invalid range"):
        gs.scan_params(priors, N=10)
