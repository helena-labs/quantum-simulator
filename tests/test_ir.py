"""Tests de l'IR JSON du circuit (S2)."""

from __future__ import annotations

import json

import pytest

from quantum_simulator import Circuit
from quantum_simulator.circuit import CIRCUIT_IR_VERSION


def _build() -> Circuit:
    return Circuit(3).h(0).cnot(0, 1).rx(2, 0.5).swap(0, 2).rz(1, -0.3)


def test_to_dict_is_versioned() -> None:
    data = Circuit(1).x(0).to_dict()
    assert data["version"] == CIRCUIT_IR_VERSION
    assert data["n_qubits"] == 1
    assert data["operations"] == [{"name": "x", "targets": [0], "params": []}]


def test_round_trip_dict() -> None:
    circuit = _build()
    data = circuit.to_dict()
    rebuilt = Circuit.from_dict(data)
    assert rebuilt.to_dict() == data
    # Même exécution -> mêmes mesures avec la même graine.
    assert rebuilt.measure(shots=300, seed=5) == circuit.measure(shots=300, seed=5)


def test_round_trip_json() -> None:
    circuit = _build()
    rebuilt = Circuit.from_json(circuit.to_json())
    assert rebuilt.to_dict() == circuit.to_dict()


@pytest.mark.parametrize(
    "data",
    [
        {"version": 99, "n_qubits": 1, "operations": []},
        {"version": 1, "n_qubits": 0, "operations": []},
        {"version": 1, "n_qubits": -2, "operations": []},
        {"version": 1, "n_qubits": "3", "operations": []},
        {"version": 1, "n_qubits": 1, "operations": "not-a-list"},
        {"version": 1, "n_qubits": 1, "operations": [{"name": "foo", "targets": [0]}]},
        {"version": 1, "n_qubits": 1, "operations": [{"name": "x", "targets": [2]}]},
        {"version": 1, "n_qubits": 2, "operations": [{"name": "cnot", "targets": [0]}]},
        {"version": 1, "n_qubits": 2, "operations": [{"name": "cnot", "targets": [0, 0]}]},
        {"version": 1, "n_qubits": 1, "operations": [{"name": "x", "targets": [0], "params": [1.0]}]},
        {"version": 1, "n_qubits": 1, "operations": [{"name": "rx", "targets": [0]}]},
        {"version": 1, "n_qubits": 1, "operations": [{"name": "x", "targets": [0], "params": ["abc"]}]},
        "not-a-dict",
    ],
)
def test_invalid_ir_rejected(data: object) -> None:
    with pytest.raises(ValueError):
        Circuit.from_dict(data)


def test_invalid_json_rejected() -> None:
    with pytest.raises(ValueError):
        Circuit.from_json("{not json")


def test_append_time_validation() -> None:
    with pytest.raises(ValueError):
        Circuit(1).cnot(0, 1)  # cible hors bornes
    with pytest.raises(ValueError):
        Circuit(2).cnot(0, 0)  # cibles dupliquées
    with pytest.raises(ValueError):
        Circuit(1)._append("x", [0], (1.0,))  # paramètre interdit
