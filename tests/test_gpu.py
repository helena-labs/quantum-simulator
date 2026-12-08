"""S3 — tests différentiels CPU vs GPU et gestion des backends.

Les tests GPU sont ignorés proprement si CuPy / un périphérique CUDA sont
indisponibles ; les chemins de validation (backend inconnu, GPU absent)
restent toujours testés.
"""

from __future__ import annotations

import numpy as np
import pytest

from quantum_simulator import Circuit, gpu_available

gpu = pytest.mark.skipif(not gpu_available(), reason="CuPy/GPU indisponible")


def _circuits() -> list[Circuit]:
    return [
        Circuit(2).h(0).cnot(0, 1),
        Circuit(3).h(0).cnot(0, 1).cnot(1, 2),
        Circuit(3).rx(0, 0.3).ry(1, -0.7).rz(2, 1.1).h(0).cnot(0, 2),
    ]


def test_gpu_available_returns_bool() -> None:
    assert isinstance(gpu_available(), bool)


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError):
        Circuit(1).run(backend="tpu")


@pytest.mark.skipif(
    gpu_available(), reason="GPU disponible : le cas 'indisponible' ne s'applique pas"
)
def test_gpu_without_cupy_raises() -> None:
    with pytest.raises(RuntimeError):
        Circuit(1).run(backend="gpu")


@gpu
@pytest.mark.parametrize("index", range(3))
def test_statevector_matches_cpu(index: int) -> None:
    circuit = _circuits()[index]
    cpu = circuit.run(backend="cpu").to_numpy()
    gpu_state = circuit.run(backend="gpu").to_numpy()
    np.testing.assert_allclose(gpu_state, cpu, atol=1e-10)


@gpu
@pytest.mark.parametrize("index", range(3))
def test_norm_matches_cpu(index: int) -> None:
    circuit = _circuits()[index]
    assert circuit.run(backend="gpu").norm() == pytest.approx(
        circuit.run(backend="cpu").norm(), abs=1e-10
    )


@gpu
def test_measure_reproducible_across_backends() -> None:
    circuit = Circuit(2).h(0).cnot(0, 1)
    cpu = circuit.measure(shots=2000, seed=9, backend="cpu")
    gpu_counts = circuit.measure(shots=2000, seed=9, backend="gpu")
    assert gpu_counts == cpu
    assert set(gpu_counts) <= {"00", "11"}
