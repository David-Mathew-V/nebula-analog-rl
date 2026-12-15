"""Nebula: RL-driven automated design of an analog equalizer (CTLE + 1-tap DFE).

Target application: PCIe Gen2 (5.0 Gb/s NRZ) receiver front end in a 130 nm PDK.

The package is organised in four layers:

    physics   device.py, channel.py, pda.py, netlist.py
    evaluation sim/  (surrogate + ngspice backends, cache, corner orchestration)
    learning  env.py, reward.py, train.py, optimize.py
    delivery  signoff.py, schematic.py, report.py, llm.py, cli.py

Nothing above the ``sim`` layer knows whether a number came from a closed-form
model or from a SPICE run, which is what makes the surrogate/SPICE curriculum
possible.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
