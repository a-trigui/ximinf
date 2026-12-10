"""ximinf: simulation-based inference of cosmological parameters from Type Ia supernovae.

Public API
----------
The submodules listed in ``__all__``. They are exposed lazily (PEP 562) so
that ``import ximinf`` stays cheap: several submodules pull in heavy
dependencies (jax/flax, skysurvey, blackjax, matplotlib).

Usage
-----
Import submodules explicitly::

    from ximinf import generate_sim as gs
    import ximinf.data_helper as dh
    from ximinf.cosmo_helper import get_canonical
"""

import importlib

__all__ = [
    "cosmo_helper",
    "data_helper",
    "generate_sim",
    "nn_inference",
    "nn_io",
    "nn_test",
    "nn_train",
    "plots",
]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
