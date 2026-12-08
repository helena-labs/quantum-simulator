"""S6/V2 — algorithmes variationnels (VQE, QAOA) comme bancs d'essai.

Ces routines utilisent le simulateur à vecteur d'état pour évaluer des valeurs
moyennes d'Hamiltoniens et optimiser des paramètres classiquement. Ce sont des
*bancs d'essai pédagogiques* sur petits circuits (n petit), pas des revendications
de supériorité quantique.

Convention : l'Hamiltonien est une liste de termes ``(coeff, pauli)`` où
``pauli`` est un tuple de ``(qubit, axe)`` avec ``axe`` ∈ {"X","Y","Z"} ; un
terme vide ``()`` représente l'identité.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import gates
from .circuit import Circuit
from .state import StateVector

_PAULI = {"X": gates.X, "Y": gates.Y, "Z": gates.Z}


# --- Valeur moyenne d'un Hamiltonien -------------------------------------
def _pauli_expectation(state: StateVector, term: tuple) -> float:
    if not term:
        return 1.0
    psi = state.copy()
    for qubit, axis in term:
        psi.apply_gate(_PAULI[axis], [qubit])
    return float(state.xp.vdot(state.state, psi.state).real)


def expectation(state: StateVector, hamiltonian) -> float:
    """``<H>`` pour un Hamiltonien en somme de chaînes de Pauli."""
    total = 0.0
    for coeff, term in hamiltonian:
        total += float(coeff) * _pauli_expectation(state, tuple(term))
    return float(total)


# --- Optimiseur classique (Nelder-Mead, numpy pur) -----------------------
def nelder_mead(func, x0, max_iter: int = 300, tol: float = 1e-8):
    """Minimise ``func`` par simplexe de Nelder-Mead. Retourne (x, f(x), iters)."""
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    if n == 0:
        return x0, float(func(x0)), 0

    simplex = [x0.copy()]
    for i in range(n):
        x = x0.copy()
        x[i] = x[i] + (0.05 if x[i] == 0.0 else 0.05 * abs(x[i]) + 0.00025)
        simplex.append(x)
    fvals = [float(func(x)) for x in simplex]

    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    iters = 0
    for iters in range(1, max_iter + 1):
        order = np.argsort(fvals)
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]
        if abs(fvals[-1] - fvals[0]) <= tol * (abs(fvals[0]) + abs(fvals[-1]) + 1e-12):
            break

        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + alpha * (centroid - simplex[-1])
        fr = float(func(xr))
        if fr < fvals[0]:
            xe = centroid + gamma * (centroid - simplex[-1])
            fe = float(func(xe))
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        else:
            xc = centroid + rho * (simplex[-1] - centroid)
            fc = float(func(xc))
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                best = simplex[0]
                simplex = [best + sigma * (x - best) for x in simplex]
                fvals = [float(func(x)) for x in simplex]

    idx = int(np.argmin(fvals))
    return simplex[idx], float(fvals[idx]), iters


# --- Résultat commun ------------------------------------------------------
@dataclass
class VariationalResult:
    energy: float
    params: np.ndarray
    iterations: int
    state_bitstring: str | None = None
    extra: dict | None = None


# --- VQE ------------------------------------------------------------------
def build_vqe_ansatz(n_qubits: int, params, layers: int) -> Circuit:
    """Ansatz matériel : Ry par qubit puis CNOT en anneau, répété ``layers`` fois."""
    params = np.asarray(params, dtype=float)
    expected = layers * n_qubits
    if params.size != expected:
        raise ValueError(f"attendu {expected} paramètres, reçu {params.size}")
    circuit = Circuit(n_qubits)
    k = 0
    for _ in range(layers):
        for q in range(n_qubits):
            circuit.ry(q, float(params[k]))
            k += 1
        if n_qubits > 1:
            for q in range(n_qubits):
                circuit.cnot(q, (q + 1) % n_qubits)
    return circuit


def vqe_energy(params, hamiltonian, n_qubits: int, layers: int, backend="cpu", dtype="complex128") -> float:
    circuit = build_vqe_ansatz(n_qubits, params, layers)
    return expectation(circuit.run(backend=backend, dtype=dtype), hamiltonian)


def run_vqe(
    hamiltonian,
    n_qubits: int,
    layers: int = 2,
    initial_params=None,
    backend: str = "cpu",
    dtype: str = "complex128",
    max_iter: int = 300,
    restarts: int = 3,
    seed: int = 0,
) -> VariationalResult:
    """Minimise ``<H>`` sur l'ansatz VQE (plusieurs départs aléatoires)."""
    rng = np.random.default_rng(seed)
    n_params = layers * n_qubits
    best: VariationalResult | None = None

    starts = 1 if initial_params is not None else max(1, restarts)
    for _ in range(starts):
        if initial_params is not None:
            x0 = np.asarray(initial_params, dtype=float)
        else:
            x0 = rng.uniform(-np.pi, np.pi, n_params)

        def energy_fn(params, _x0=x0):
            return vqe_energy(params, hamiltonian, n_qubits, layers, backend, dtype)

        params, energy, iters = nelder_mead(energy_fn, x0, max_iter=max_iter)
        if best is None or energy < best.energy:
            best = VariationalResult(energy=energy, params=params, iterations=iters)

    circuit = build_vqe_ansatz(n_qubits, best.params, layers)
    state = circuit.run(backend=backend, dtype=dtype)
    probs = state.probabilities()
    if state.backend != "cpu":
        probs = state.xp.asnumpy(probs)
    best.state_bitstring = state.bitstring(int(np.argmax(np.asarray(probs))))
    return best


# --- QAOA (MaxCut) --------------------------------------------------------
def cut_value(bitstring: str, edges) -> int:
    """Nombre d'arêtes coupées pour un bitstring (qubit 0 = bit de poids fort)."""
    bits = [int(c) for c in bitstring]
    return sum(1 for i, j in edges if bits[i] != bits[j])


def maxcut_hamiltonian(edges) -> list:
    """Hamiltonien à minimiser = -cut = Σ (-1/2 + 1/2 ZiZj)."""
    ham: list = []
    for i, j in edges:
        ham.append((0.5, ((i, "Z"), (j, "Z"))))
        ham.append((-0.5, ()))
    return ham


def build_qaoa_circuit(n_qubits: int, edges, params, p: int) -> Circuit:
    """Circuit QAOA : |+>^n puis p couches (RZZ sur arêtes + RX mélangeur)."""
    params = np.asarray(params, dtype=float)
    if params.size != 2 * p:
        raise ValueError(f"attendu {2 * p} paramètres, reçu {params.size}")
    betas, gammas = params[:p], params[p:]

    circuit = Circuit(n_qubits)
    for q in range(n_qubits):
        circuit.h(q)
    for layer in range(p):
        g = float(gammas[layer])
        b = float(betas[layer])
        for i, j in edges:
            # RZZ(theta) = CNOT(i,j) · RZ(theta) · CNOT(i,j)
            circuit.cnot(i, j)
            circuit.rz(j, 2 * g)
            circuit.cnot(i, j)
        for q in range(n_qubits):
            circuit.rx(q, 2 * b)
    return circuit


def qaoa_energy(params, n_qubits: int, edges, p: int, backend="cpu", dtype="complex128") -> float:
    circuit = build_qaoa_circuit(n_qubits, edges, params, p)
    return expectation(circuit.run(backend=backend, dtype=dtype), maxcut_hamiltonian(edges))


def run_qaoa(
    n_qubits: int,
    edges,
    p: int = 1,
    backend: str = "cpu",
    dtype: str = "complex128",
    max_iter: int = 300,
    restarts: int = 4,
    seed: int = 0,
) -> VariationalResult:
    """Optimise les angles QAOA pour MaxCut et retourne le meilleur état."""
    rng = np.random.default_rng(seed)
    best: VariationalResult | None = None
    for _ in range(max(1, restarts)):
        x0 = rng.uniform(0.0, np.pi, 2 * p)

        def energy_fn(params):
            return qaoa_energy(params, n_qubits, edges, p, backend, dtype)

        params, energy, iters = nelder_mead(energy_fn, x0, max_iter=max_iter)
        if best is None or energy < best.energy:
            best = VariationalResult(energy=energy, params=params, iterations=iters)

    circuit = build_qaoa_circuit(n_qubits, edges, best.params, p)
    state = circuit.run(backend=backend, dtype=dtype)
    probs = state.probabilities()
    if state.backend != "cpu":
        probs = state.xp.asnumpy(probs)
    bitstring = state.bitstring(int(np.argmax(np.asarray(probs))))
    best.state_bitstring = bitstring
    best.extra = {"cut": cut_value(bitstring, edges)}
    return best


def brute_force_max_cut(n_qubits: int, edges) -> tuple[int, str]:
    """Optimum MaxCut par énumération (qubit 0 = bit de poids fort)."""
    best_cut = -1
    best_bits = "0" * n_qubits
    for index in range(2 ** n_qubits):
        bits = "".join(
            str((index >> (n_qubits - 1 - q)) & 1) for q in range(n_qubits)
        )
        cut = cut_value(bits, edges)
        if cut > best_cut:
            best_cut = cut
            best_bits = bits
    return best_cut, best_bits
