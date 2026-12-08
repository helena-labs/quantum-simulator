"""Tests de référence du simulateur (S1 de la note de cadrage).

Couvre : initialisation, porte X, superposition H, ordre des qubits, Bell,
GHZ et normalisation. Ce sont les cas analytiques demandés par la note.
"""

from __future__ import annotations

import numpy as np

from quantum_simulator import Circuit, StateVector


def test_initial_state_is_zero() -> None:
    sv = StateVector(2)
    np.testing.assert_allclose(sv.state, [1, 0, 0, 0], atol=1e-12)


def test_x_flips_qubit_deterministically() -> None:
    counts = Circuit(1).x(0).measure(shots=100, seed=0)
    assert counts == {"1": 100}


def test_hadamard_superposition_is_balanced() -> None:
    shots = 20000
    counts = Circuit(1).h(0).measure(shots=shots, seed=42)
    assert set(counts) <= {"0", "1"}
    # Tolérance statistique large (3 sigma environ).
    assert abs(counts["0"] - shots / 2) < shots * 0.03


def test_qubit_ordering() -> None:
    # x(0) -> bitstring "10" (qubit 0 = bit de poids fort).
    assert Circuit(2).x(0).measure(shots=10, seed=0) == {"10": 10}


def test_cnot_ordering_control_first() -> None:
    # x(0) puis CNOT(control=0, target=1) -> "11".
    assert Circuit(2).x(0).cnot(0, 1).measure(shots=10, seed=0) == {"11": 10}


def test_swap_exchanges_qubits() -> None:
    # |10> puis SWAP(0,1) -> |01>.
    assert Circuit(2).x(0).swap(0, 1).measure(shots=10, seed=0) == {"01": 10}


def test_bell_state_correlations() -> None:
    shots = 5000
    counts = Circuit(2).h(0).cnot(0, 1).measure(shots=shots, seed=7)
    assert set(counts) <= {"00", "11"}
    assert counts.get("01", 0) == 0
    assert counts.get("10", 0) == 0
    assert counts["00"] + counts["11"] == shots


def test_ghz_state_correlations() -> None:
    shots = 5000
    circuit = Circuit(3).h(0).cnot(0, 1).cnot(1, 2)
    counts = circuit.measure(shots=shots, seed=11)
    assert set(counts) <= {"000", "111"}
    assert counts["000"] + counts["111"] == shots


def test_normalization_preserved() -> None:
    circuit = Circuit(3).h(0).cnot(0, 1).cnot(1, 2).rx(2, 0.7)
    assert abs(circuit.run().norm() - 1.0) < 1e-12


def test_measurement_reproducible_with_seed() -> None:
    c = Circuit(2).h(0).h(1)
    assert c.measure(shots=500, seed=123) == c.measure(shots=500, seed=123)


def test_inverse_rotations_restore_state() -> None:
    circuit = Circuit(1).rx(0, 0.9).rx(0, -0.9)
    np.testing.assert_allclose(circuit.run().state, [1, 0], atol=1e-12)
