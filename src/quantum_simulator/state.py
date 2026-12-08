"""Vecteur d'état backend-agnostique (numpy ``cpu`` ou cupy ``gpu``).

Le même code tourne sur le namespace de tableaux choisi. Le choix du noyau
dépend du backend :

- **GPU** : application par blocs (reshape + combinaison de sous-blocs), sans
  transposition pleine taille ni cuBLAS — nettement plus rapide sur GPU ;
- **CPU** : transposition + matmul (BLAS), plus efficace que les blocs sur CPU.

La mesure reste échantillonnée côté CPU pour garantir une reproductibilité
identique quel que soit le backend de calcul.
"""

from __future__ import annotations

import numpy as _np

from . import gates

_BACKEND_ALIASES = {
    "cpu": "cpu",
    "numpy": "cpu",
    None: "cpu",
    "gpu": "gpu",
    "cupy": "gpu",
}


def resolve_backend(backend: str | None) -> str:
    """Normalise un nom de backend et vérifie sa disponibilité."""
    if backend not in _BACKEND_ALIASES:
        raise ValueError(f"backend inconnu: {backend!r} (attendu 'cpu' ou 'gpu')")
    canonical = _BACKEND_ALIASES[backend]
    if canonical == "gpu":
        _import_cupy()
    return canonical


def _import_cupy():
    try:
        import cupy as cp  # noqa: F401
    except Exception as exc:  # ImportError, mais aussi erreurs CUDA/driver
        raise RuntimeError(
            "backend GPU indisponible: CuPy/CUDA non disponible "
            "(installe 'cupy-cudaXX' compatible avec ton pilote)"
        ) from exc
    return cp


def gpu_available() -> bool:
    """True si CuPy et un périphérique CUDA sont utilisables."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _xp_for(backend: str):
    if backend == "cpu":
        return _np
    return _import_cupy()


class StateVector:
    """État pur de ``n_qubits`` qubits, initialisé à ``|0...0>``."""

    def __init__(self, n_qubits: int, dtype: type = gates.DTYPE, backend: str = "cpu") -> None:
        if n_qubits < 0:
            raise ValueError("n_qubits doit être >= 0")
        self.backend = resolve_backend(backend)
        self.xp = _xp_for(self.backend)
        self.n_qubits = int(n_qubits)
        self.dtype = _np.dtype(dtype)
        self.state = self.xp.zeros(2 ** self.n_qubits, dtype=self.dtype)
        self.state[0] = 1.0

    # --- Application de portes --------------------------------------------
    def apply_gate(self, matrix, targets: list[int]) -> None:
        """Applique une porte ``2**k x 2**k`` sur les qubits ``targets``."""
        targets = [int(t) for t in targets]
        k = len(targets)
        matrix = self.xp.asarray(matrix, dtype=self.dtype)
        if matrix.shape != (2 ** k, 2 ** k):
            raise ValueError(
                f"matrice de forme {matrix.shape} incompatible avec {k} qubit(s)"
            )
        if len(set(targets)) != k:
            raise ValueError(f"targets doivent être distincts: {targets}")
        if any(t < 0 or t >= self.n_qubits for t in targets):
            raise ValueError(f"targets hors bornes pour {self.n_qubits} qubits")

        if self.backend == "gpu" and k == 1:
            self._apply_1q(matrix, targets[0])
        elif self.backend == "gpu" and k == 2:
            self._apply_2q(matrix, targets[0], targets[1])
        else:
            # CPU (BLAS) et k > 2 : transposition + matmul.
            self._apply_gate_generic(matrix, targets)

    def _apply_1q(self, u, q: int) -> None:
        n = self.n_qubits
        left = 2 ** q
        right = 2 ** (n - q - 1)
        t = self.state.reshape(left, 2, right)
        a = t[:, 0, :]
        b = t[:, 1, :]
        n0 = u[0, 0] * a + u[0, 1] * b
        n1 = u[1, 0] * a + u[1, 1] * b
        t[:, 0, :] = n0
        t[:, 1, :] = n1
        self.state = t.reshape(-1)

    def _apply_2q(self, u, q1: int, q2: int) -> None:
        p = min(q1, q2)
        q = max(q1, q2)
        if q1 != p:
            # La matrice est exprimée dans l'ordre (q1, q2) ; on la permute
            # pour l'exprimer dans l'ordre (p, q) = (bit haut, bit bas).
            perm = [0, 2, 1, 3]
            u = u[self.xp.asarray(perm)][:, self.xp.asarray(perm)]

        left = 2 ** p
        mid = 2 ** (q - p - 1)
        right = 2 ** (self.n_qubits - q - 1)
        t = self.state.reshape(left, 2, mid, 2, right)

        b00 = t[:, 0, :, 0, :]
        b01 = t[:, 0, :, 1, :]
        b10 = t[:, 1, :, 0, :]
        b11 = t[:, 1, :, 1, :]

        n00 = u[0, 0] * b00 + u[0, 1] * b01 + u[0, 2] * b10 + u[0, 3] * b11
        n01 = u[1, 0] * b00 + u[1, 1] * b01 + u[1, 2] * b10 + u[1, 3] * b11
        n10 = u[2, 0] * b00 + u[2, 1] * b01 + u[2, 2] * b10 + u[2, 3] * b11
        n11 = u[3, 0] * b00 + u[3, 1] * b01 + u[3, 2] * b10 + u[3, 3] * b11

        t[:, 0, :, 0, :] = n00
        t[:, 0, :, 1, :] = n01
        t[:, 1, :, 0, :] = n10
        t[:, 1, :, 1, :] = n11
        self.state = t.reshape(-1)

    def _apply_gate_generic(self, matrix, targets: list[int]) -> None:
        """Chemin générique (k quelconque) : transposition + matmul."""
        n = self.n_qubits
        k = len(targets)
        tensor = self.state.reshape((2,) * n)
        rest = [q for q in range(n) if q not in targets]
        permutation = targets + rest
        tensor = self.xp.transpose(tensor, permutation)
        tensor = matrix @ tensor.reshape((2 ** k, -1))
        tensor = tensor.reshape((2,) * n)
        tensor = self.xp.transpose(tensor, _np.argsort(permutation).tolist())
        self.state = tensor.reshape(-1)

    # --- Mesures / inspection --------------------------------------------
    def norm(self) -> float:
        """Carré de la norme (doit rester proche de 1)."""
        return float(self.xp.vdot(self.state, self.state).real)

    def probabilities(self):
        """Probabilités de mesure par état de base (namespace du backend)."""
        probs = self.xp.abs(self.state) ** 2
        total = float(probs.sum())
        if total == 0.0:
            raise ValueError("vecteur d'état nul: impossible de mesurer")
        return probs / total

    def to_numpy(self) -> _np.ndarray:
        """Copie du vecteur d'état côté CPU (numpy)."""
        if self.backend == "cpu":
            return _np.asarray(self.state)
        return self.xp.asnumpy(self.state)

    def bitstring(self, index: int) -> str:
        """Bitstring de l'état de base ``index`` (qubit 0 = bit de poids fort)."""
        return format(int(index), f"0{self.n_qubits}b")

    def copy(self) -> "StateVector":
        other = StateVector(self.n_qubits, self.dtype, backend=self.backend)
        other.state = self.state.copy()
        return other
