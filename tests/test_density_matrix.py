"""Tests des états mixtes et canaux de bruit (matrice densité)."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_simulator import (
    Circuit,
    DensityMatrix,
    StateVector,
    amplitude_damping_kraus,
    bit_flip_kraus,
    depolarizing_kraus,
    gpu_available,
    phase_flip_kraus,
)
from quantum_simulator import gates


def test_pure_state_has_unit_purity() -> None:
    sv = Circuit(2).h(0).cnot(0, 1).run()
    dm = DensityMatrix.from_statevector(sv)
    assert dm.trace() == pytest.approx(1.0)
    assert dm.purity() == pytest.approx(1.0, abs=1e-9)


def test_x_gate_on_ket() -> None:
    dm = DensityMatrix(1)
    dm.apply_gate(gates.X, [0])
    assert dm.measure(shots=50, seed=0) == {"1": 50}
    assert dm.purity() == pytest.approx(1.0)


def test_bit_flip_mixes_state() -> None:
    dm = DensityMatrix(1)
    dm.apply_kraus(bit_flip_kraus(0.5), [0])
    probs = dm.probabilities()
    assert float(probs[0]) == pytest.approx(0.5, abs=1e-9)
    assert float(probs[1]) == pytest.approx(0.5, abs=1e-9)
    assert dm.purity() == pytest.approx(0.5, abs=1e-9)
    assert dm.trace() == pytest.approx(1.0)


def test_phase_flip_preserves_populations() -> None:
    dm = DensityMatrix.from_statevector(Circuit(1).h(0).run())
    dm.apply_kraus(phase_flip_kraus(1.0), [0])
    probs = dm.probabilities()
    assert float(probs[0]) == pytest.approx(0.5, abs=1e-9)
    assert float(probs[1]) == pytest.approx(0.5, abs=1e-9)


def test_amplitude_damping_gamma_one_decays_to_zero() -> None:
    dm = DensityMatrix(1)
    dm.apply_gate(gates.X, [0])  # |1>
    dm.apply_kraus(amplitude_damping_kraus(1.0), [0])
    assert dm.measure(shots=100, seed=1) == {"0": 100}


def test_depolarizing_pauli_distribution() -> None:
    dm = DensityMatrix(1)
    dm.apply_kraus(depolarizing_kraus(1.0), [0])
    probs = dm.probabilities()
    assert float(probs[0]) == pytest.approx(1 / 3, abs=1e-9)
    assert float(probs[1]) == pytest.approx(2 / 3, abs=1e-9)


def test_unitary_matches_statevector_on_entangled_state() -> None:
    sv = Circuit(2).h(0).cnot(0, 1).run()
    sv2 = sv.copy()
    sv2.apply_gate(gates.CZ, [0, 1])

    dm = DensityMatrix.from_statevector(sv)
    dm.apply_gate(gates.CZ, [0, 1])

    expected = np.outer(sv2.to_numpy(), np.conj(sv2.to_numpy()))
    np.testing.assert_allclose(dm.to_numpy(), expected, atol=1e-12)


def test_measurement_reproducible_with_seed() -> None:
    dm = DensityMatrix(2)
    dm.apply_gate(gates.H, [0])
    a = dm.measure(shots=500, seed=7)
    b = dm.measure(shots=500, seed=7)
    assert a == b


@pytest.mark.skipif(not gpu_available(), reason="CuPy/GPU indisponible")
def test_density_matrix_gpu_matches_cpu() -> None:
    cpu = DensityMatrix(2)
    gpu = DensityMatrix(2, backend="gpu")
    for dm in (cpu, gpu):
        dm.apply_gate(gates.X, [0])
        dm.apply_gate(gates.H, [1])
        dm.apply_kraus(bit_flip_kraus(0.3), [0])
    np.testing.assert_allclose(gpu.to_numpy(), cpu.to_numpy(), atol=1e-10)
