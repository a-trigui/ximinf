Ximinf Documentation
====================

**ximinf** is a JAX-based framework for simulation-based inference of
cosmological parameters from type Ia supernovae.

The documentation provides an overview of the package, installation
instructions, usage examples, and the API reference.

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: "Documentation"

Installation
------------

Install **ximinf** with pip:

.. code-block:: bash

   pip install ximinf

The top-level ``ximinf`` package exports nothing, so import the submodules
you need explicitly:

.. code-block:: python

   from ximinf import generate_sim, data_helper, nn_train, nn_io, nn_inference, nn_test

Examples
--------

A complete pipeline can be found in the ``notebooks/`` folder, to be run in
order from the ``notebooks/`` directory.


API Reference
-------------

.. automodule:: ximinf.generate_sim
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.data_helper
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.cosmo_helper
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.nn_train
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.nn_io
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.nn_inference
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.nn_test
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: ximinf.plots
    :members:
    :undoc-members:
    :show-inheritance:
