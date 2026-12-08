"""Réseaux de tenseurs — MPS (Matrix Product State) à lien borné.

But : représenter un état quantique en ``O(n · χ^2)`` au lieu de ``O(2^n)``.
Pour des états peu intriqués (produit, GHZ, circuits peu profonds), c'est exact
avec un ``χ`` petit ; pour des états très intriqués il faut ``χ`` grand (jusqu'à
``2^(n/2)``) — la méthode ne « bat » pas toujours le vecteur d'état.

Implémentation de démonstration :
- portes à 1 qubit : contraction directe (pas de croissance de lien) ;
- portes à 2 qubits **adjacentes** : contraction + SVD + troncature à ``max_bond`` ;
- portes 2 qubits non adjacentes : non gérées ici (insérer des SWAP ou utiliser
  le simulateur à vecteur d'état).

Convention : qubit 0 = bit de poids fort.
"""

from __future__ import annotations

import numpy as _np

from . import gates
from .state import resolve_backend


def _xp_for(backend: str):
    if backend == "cpu":
        return _np
    import cupy

    return cupy


class MPS:
    """État produit initial ``|0...0>`` sous forme de liste de tenseurs de site."""

    def __init__(
        self,
        n_qubits: int,
        max_bond: int | None = None,
        dtype: type = "complex128",
        backend: str = "cpu",
    ) -> None:
        if n_qubits <= 0:
            raise ValueError("n_qubits doit être > 0")
        if max_bond is not None and max_bond < 1:
            raise ValueError("max_bond doit être >= 1 ou None")
        self.n_qubits = int(n_qubits)
        self.max_bond = None if max_bond is None else int(max_bond)
        self.backend = resolve_backend(backend)
        self.xp = _xp_for(self.backend)
        self.dtype = _np.dtype(dtype)
        self.tensors: list = []
        for _ in range(self.n_qubits):
            t = self.xp.zeros((1, 2, 1), dtype=self.dtype)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)

    # --- Diagnostics ------------------------------------------------------
    def bond_dims(self) -> list[int]:
        return [int(self.tensors[i].shape[2]) for i in range(self.n_qubits - 1)]

    def num_parameters(self) -> int:
        return int(sum(int(t.size) for t in self.tensors))

    # --- Application de portes -------------------------------------------
    def apply_1q(self, matrix, q: int) -> None:
        m = self.xp.asarray(matrix, dtype=self.dtype)
        if m.shape != (2, 2):
            raise ValueError("porte 1 qubit attendue (2x2)")
        if q < 0 or q >= self.n_qubits:
            raise ValueError(f"qubit {q} hors bornes")
        a = self.tensors[q]  # (chiL, 2, chiR)
        # new[a, o, b] = sum_i U[o, i] * A[a, i, b]
        self.tensors[q] = self.xp.einsum("aib,oi->aob", a, m)

    def _apply_adjacent(self, g, left: int) -> None:
        a = self.tensors[left]
        b = self.tensors[left + 1]
        chi_l, chi_r = int(a.shape[0]), int(b.shape[2])
        g4 = g.reshape(2, 2, 2, 2)  # [out0, out1, in0, in1]
        # theta[a, out0, out1, b]
        theta = self.xp.einsum("apm,mqb,rspq->arsb", a, b, g4)
        matrix = theta.reshape(chi_l * 2, 2 * chi_r)
        u, s, vh = self.xp.linalg.svd(matrix, full_matrices=False)
        chi = len(s) if self.max_bond is None else min(self.max_bond, len(s))
        u = u[:, :chi]
        s = s[:chi]
        vh = vh[:chi, :]
        sqrt_s = self.xp.sqrt(s)
        self.tensors[left] = (u * sqrt_s[None, :]).reshape(chi_l, 2, chi)
        self.tensors[left + 1] = (sqrt_s[:, None] * vh).reshape(chi, 2, chi_r)

    def apply_2q(self, matrix, q1: int, q2: int) -> None:
        r"""Porte 2 qubits ; ``q1``/``q2`` doivent être adjacents."""
        if abs(q1 - q2) != 1:
            raise NotImplementedError(
                "MPS : portes 2 qubits adjacentes uniquement "
                "(insérer des SWAP ou utiliser StateVector)"
            )
        g = self.xp.asarray(matrix, dtype=self.dtype)
        if g.shape != (4, 4):
            raise ValueError("porte 2 qubits attendue (4x4)")
        if q1 < q2:
            self._apply_adjacent(g, q1)
        else:
            # Ré-exprime la matrice dans l'ordre (q2, q1) puis applique.
            perm = self.xp.asarray([0, 2, 1, 3])
            self._apply_adjacent(g[perm][:, perm], q2)

    def apply_gate(self, matrix, targets) -> None:
        targets = [int(t) for t in targets]
        if len(targets) == 1:
            self.apply_1q(matrix, targets[0])
        elif len(targets) == 2:
            self.apply_2q(matrix, targets[0], targets[1])
        else:
            raise NotImplementedError("MPS : portes 1 ou 2 qubits uniquement")

    @classmethod
    def from_circuit(
        cls,
        circuit,
        max_bond: int | None = None,
        dtype: str = "complex128",
        backend: str = "cpu",
    ) -> "MPS":
        mps = cls(circuit.n_qubits, max_bond=max_bond, dtype=dtype, backend=backend)
        for op in circuit.operations:
            mps.apply_gate(gates.matrix_for(op.name, op.params), list(op.targets))
        return mps

    # --- Reconstruction / mesure -----------------------------------------
    def to_statevector(self):
        """Contraction complète en vecteur d'état (coût exponentiel, petits n)."""
        psi = self.tensors[0]
        for site in self.tensors[1:]:
            psi = self.xp.tensordot(psi, site, axes=([-1], [0]))
        return psi.reshape(-1)

    def to_numpy(self) -> _np.ndarray:
        psi = self.to_statevector()
        if self.backend == "cpu":
            return _np.asarray(psi)
        return self.xp.asnumpy(psi)

    def norm(self) -> float:
        psi = self.to_statevector()
        return float(self.xp.vdot(psi, psi).real)

    def probabilities(self):
        psi = self.to_statevector()
        probs = self.xp.abs(psi) ** 2
        total = float(probs.sum())
        if total == 0.0:
            raise ValueError("norme nulle")
        return probs / total

    def measure(self, shots: int = 1024, seed: int | None = None) -> dict[str, int]:
        if shots <= 0:
            raise ValueError("shots doit être > 0")
        probs = self.probabilities()
        if self.backend != "cpu":
            probs = self.xp.asnumpy(probs)
        probs = _np.asarray(probs, dtype=_np.float64)
        probs = probs / probs.sum()
        rng = _np.random.default_rng(seed)
        outcomes = rng.choice(len(probs), size=shots, p=probs)
        counts: dict[str, int] = {}
        for index in outcomes:
            key = format(int(index), f"0{self.n_qubits}b")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))
