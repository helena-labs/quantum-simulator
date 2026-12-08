"""S6/V2 — tests des bancs d'essai variationnels (VQE, QAOA)."""

from __future__ import annotations

import numpy as np

from quantum_simulator import Circuit, run_qaoa, run_vqe
from quantum_simulator.variational import (
    brute_force_max_cut,
    build_qaoa_circuit,
    build_vqe_ansatz,
    cut_value,
    expectation,
    maxcut_hamiltonian,
)


# --- Valeur moyenne -------------------------------------------------------
def test_expectation_z_on_basis_states() -> None:
    zero = Circuit(1).run()
    one = Circuit(1).x(0).run()
    h_z = [(1.0, ((0, "Z"),))]
    assert expectation(zero, h_z) == 1.0
    assert expectation(one, h_z) == -1.0


def test_expectation_identity_term() -> None:
    state = Circuit(2).h(0).run()
    assert expectation(state, [(2.5, ())]) == 2.5


# --- VQE ------------------------------------------------------------------
def test_vqe_single_qubit_reaches_ground_state() -> None:
    # H = Z : énergie fondamentale -1 (état |1>).
    result = run_vqe([(1.0, ((0, "Z"),))], n_qubits=1, layers=1, restarts=2, max_iter=200)
    assert abs(result.energy - (-1.0)) < 1e-2
    assert result.state_bitstring == "1"


def test_vqe_two_qubit_zz() -> None:
    # H = Z0 Z1 : fondamentale -1 (états |01> ou |10>).
    result = run_vqe(
        [(1.0, ((0, "Z"), (1, "Z")))], n_qubits=2, layers=2, restarts=3, max_iter=250
    )
    assert abs(result.energy - (-1.0)) < 1e-2
    assert cut_value(result.state_bitstring, [(0, 1)]) == 1


def test_vqe_ansatz_param_count() -> None:
    import pytest

    with pytest.raises(ValueError):
        build_vqe_ansatz(2, [0.1, 0.2, 0.3], layers=2)


# --- QAOA -----------------------------------------------------------------
def test_cut_value_and_brute_force() -> None:
    edges = [(0, 1), (1, 2), (2, 0)]  # triangle : max cut = 2
    assert cut_value("010", edges) == 2
    best, bits = brute_force_max_cut(3, edges)
    assert best == 2
    assert cut_value(bits, edges) == 2


def test_qaoa_single_edge_perfect_cut() -> None:
    edges = [(0, 1)]
    result = run_qaoa(2, edges, p=1, restarts=4, max_iter=200)
    assert result.extra is not None
    assert result.extra["cut"] == 1
    assert result.energy < 0.0  # énergie = -cut espérée


def test_qaoa_four_cycle_matches_brute_force() -> None:
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]  # 4-cycle bipartite : max cut = 4
    best, _ = brute_force_max_cut(4, edges)
    result = run_qaoa(4, edges, p=2, restarts=5, max_iter=250)
    assert result.extra is not None
    assert result.extra["cut"] <= best
    assert result.extra["cut"] >= 3  # tolérant : p=2 doit approcher l'optimum


def test_qaoa_param_count() -> None:
    import pytest

    with pytest.raises(ValueError):
        build_qaoa_circuit(2, [(0, 1)], [0.1], p=1)


def test_maxcut_hamiltonian_is_negative_cut() -> None:
    # Sur un bitstring de base, <H> doit valoir -cut.
    edges = [(0, 1), (1, 2)]
    ham = maxcut_hamiltonian(edges)
    for bits in ("000", "010", "011", "101"):
        circuit = Circuit(3)
        # prépare l'état de base |bits>
        for q, b in enumerate(bits):
            if b == "1":
                circuit.x(q)
        assert expectation(circuit.run(), ham) == -cut_value(bits, edges)
