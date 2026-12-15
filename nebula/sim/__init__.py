"""Evaluation layer: turn a sizing vector into a :class:`nebula.metrics.Metrics`.

Backends
--------
``surrogate``  closed-form small-signal + PDA.  ~0.3 ms per corner.
``ngspice``    real SPICE (.op/.ac/.noise/.tran) against a vendor PDK.
``hybrid``     surrogate in the RL inner loop, SPICE for periodic re-anchoring
               and for every sign-off, with a running residual correction.

Everything above this layer is backend agnostic.
"""

from .base import EvalContext, SimBackend, make_backend  # noqa: F401
