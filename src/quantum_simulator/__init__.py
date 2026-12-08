"""quantum_simulator — simulateur classique de circuits quantiques.

Projet indépendant (note de cadrage Quantum Accel). V1 : vecteur d'état,
portes usuelles, mesures par shots. Ce n'est pas un QPU physique.
"""

from __future__ import annotations

from .circuit import CIRCUIT_IR_VERSION, Circuit, Operation
from .density_matrix import (
    DensityMatrix,
    amplitude_damping_kraus,
    bit_flip_kraus,
    depolarizing_kraus,
    phase_flip_kraus,
)
from .state import StateVector, gpu_available
from .tensor_network import MPS
from .variational import (
    VariationalResult,
    brute_force_max_cut,
    expectation,
    run_qaoa,
    run_vqe,
)

__version__ = "0.1.0"

__all__ = [
    "CIRCUIT_IR_VERSION",
    "Circuit",
    "DensityMatrix",
    "MPS",
    "Operation",
    "StateVector",
    "VariationalResult",
    "amplitude_damping_kraus",
    "bit_flip_kraus",
    "brute_force_max_cut",
    "depolarizing_kraus",
    "expectation",
    "gpu_available",
    "phase_flip_kraus",
    "run_qaoa",
    "run_vqe",
    "__version__",
]
