"""Tests du simulateur MPS (réseaux de tenseurs)."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_simulator import (
    Circuit,
    MPS,
    StateVector,
    gpu_available,
)
from quantum_simulator import gates


def _build_product_mps(n: int) -> MPS:
    mps = MPS(n)
    for q in range(n):
        mps.apply_1q(gates.H, q)
    return mps


def _build_product_sv(n: int) -> StateVector:
    sv = StateVector(n)
    for q in range(n):
        sv.apply_gate(gates.H, [q])
    return sv


def _build_ghz_mps(n: int, max_bond=None) -> MPS:
    mps = MPS(n, max_bond=max_bond)
    mps.apply_1q(gates.H, 0)
    for q in range(n - 1):
        mps.apply_2q(gates.CNOT, q, q + 1)
    return mps


def test_product_state_matches_statevector() -> None:
    n = 6
    mps = _build_product_mps(n)
    sv = _build_product_sv(n)
    np.testing.assert_allclose(mps.to_numpy(), sv.state, atol=1e-12)
    assert mps.bond_dims() == [1] * (n - 1)


def test_product_state_memory_below_statevector() -> None:
    n = 10
    mps = _build_product_mps(n)
    assert mps.num_parameters() == 2 * n
    assert mps.num_parameters() < 2 ** n


def test_ghz_matches_statevector() -> None:
    n = 6
    mps = _build_ghz_mps(n, max_bond=2)
    circuit = Circuit(n).h(0)
    for q in range(n - 1):
        circuit.cnot(q, q + 1)
    sv = circuit.run()
    np.testing.assert_allclose(mps.to_numpy(), sv.state, atol=1e-10)
    assert mps.norm() == pytest.approx(1.0, abs=1e-10)
    assert all(bd <= 2 for bd in mps.bond_dims())


def test_truncation_reduces_norm() -> None:
    # GHZ exige un lien chi=2 ; le borner a 1 tronque l'état (norme < 1).
    mps = _build_ghz_mps(6, max_bond=1)
    assert mps.norm() < 0.99


def test_ghz_measurement_only_all_zeros_or_ones() -> None:
    mps = _build_ghz_mps(4, max_bond=2)
    counts = mps.measure(shots=300, seed=3)
    assert set(counts) <= {"0000", "1111"}
    assert counts.get("0000", 0) + counts.get("1111", 0) == 300


def test_non_adjacent_two_qubit_rejected() -> None:
    mps = MPS(4)
    with pytest.raises(NotImplementedError):
        mps.apply_2q(gates.CNOT, 0, 2)


def test_from_circuit_adjacent_ghz() -> None:
    n = 5
    circuit = Circuit(n).h(0)
    for q in range(n - 1):
        circuit.cnot(q, q + 1)
    mps = MPS.from_circuit(circuit, max_bond=2)
    np.testing.assert_allclose(mps.to_numpy(), circuit.run().state, atol=1e-10)


@pytest.mark.skipif(not gpu_available(), reason="CuPy/GPU indisponible")
def test_mps_gpu_matches_cpu() -> None:
    cpu = _build_ghz_mps(5, max_bond=2)
    gpu = MPS(5, max_bond=2, backend="gpu")
    gpu.apply_1q(gates.H, 0)
    for q in range(4):
        gpu.apply_2q(gates.CNOT, q, q + 1)
    np.testing.assert_allclose(gpu.to_numpy(), cpu.to_numpy(), atol=1e-9)
