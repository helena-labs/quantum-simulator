"""S4 — validation des chemins rapides du noyau vs la référence générique.

Le chemin générique (transposition + matmul) est déjà validé par les tests
Bell/GHZ/ordre des qubits. On vérifie ici que les chemins spécialisés 1-qubit et
2-qubit (reshape + blocs) produisent exactement le même état, pour des cibles
adjacentes et non adjacentes, dans les deux ordres.
"""

from __future__ import annotations

import numpy as np
import pytest

from quantum_simulator import Circuit
from quantum_simulator.state import StateVector


def _random_state(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(2 ** n) + 1j * rng.standard_normal(2 ** n)
    return v / np.linalg.norm(v)


def _sv(n: int, v: np.ndarray) -> StateVector:
    sv = StateVector(n)
    sv.state = np.array(v, dtype=np.complex128, copy=True)
    return sv


def _random_unitary(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(a)
    return q


@pytest.mark.parametrize("q", [0, 1, 2, 3])
def test_1q_matches_generic(q: int) -> None:
    n = 4
    v = _random_state(n, seed=q + 1)
    u = _random_unitary(2, seed=100 + q)

    fast = _sv(n, v)
    fast._apply_1q(np.asarray(u, dtype=np.complex128), q)
    ref = _sv(n, v)
    ref._apply_gate_generic(np.asarray(u, dtype=np.complex128), [q])

    np.testing.assert_allclose(fast.state, ref.state, atol=1e-12)


@pytest.mark.parametrize(
    "targets",
    [(0, 1), (1, 0), (0, 3), (3, 0), (1, 3), (3, 1), (2, 0), (0, 2), (1, 2)],
)
def test_2q_matches_generic(targets: tuple[int, int]) -> None:
    n = 4
    q1, q2 = targets
    v = _random_state(n, seed=q1 * 10 + q2 + 1)
    u = _random_unitary(4, seed=q1 * 10 + q2 + 7)

    fast = _sv(n, v)
    fast._apply_2q(np.asarray(u, dtype=np.complex128), q1, q2)
    ref = _sv(n, v)
    ref._apply_gate_generic(np.asarray(u, dtype=np.complex128), [q1, q2])

    np.testing.assert_allclose(fast.state, ref.state, atol=1e-11)


def test_cnot_non_adjacent_is_correct() -> None:
    # qubit 0 = MSB ; x(0) -> |1000>, CNOT(0,3) -> |1001>.
    counts = Circuit(4).x(0).cnot(0, 3).measure(shots=10, seed=0)
    assert counts == {"1001": 10}


def test_2q_fast_path_cnot_non_adjacent() -> None:
    # Chemin rapide (blocs) appliqué directement à l'état de base |1000>.
    from quantum_simulator import gates

    n = 4
    v = np.zeros(2 ** n, dtype=np.complex128)
    v[0b1000] = 1.0
    sv = _sv(n, v)
    sv._apply_2q(np.asarray(gates.CNOT), 0, 3)
    assert np.argmax(np.abs(sv.state)) == 0b1001


def test_cnot_reversed_control_is_correct() -> None:
    # x(3) -> |0001>, CNOT(3,0) -> |1001>.
    counts = Circuit(4).x(3).cnot(3, 0).measure(shots=10, seed=0)
    assert counts == {"1001": 10}


def test_complex64_supported() -> None:
    sv = Circuit(2).h(0).cnot(0, 1).run(dtype="complex64")
    assert sv.dtype.name == "complex64"
    assert abs(sv.norm() - 1.0) < 1e-5


def test_complex64_matches_complex128_within_tolerance() -> None:
    c = Circuit(3).h(0).cnot(0, 1).rx(2, 0.7).cnot(2, 0)
    a = c.run(dtype="complex128").to_numpy()
    b = c.run(dtype="complex64").to_numpy()
    np.testing.assert_allclose(b, a, atol=1e-5)
