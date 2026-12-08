"""États mixtes (matrice densité) et canaux quantiques (Kraus).

``rho`` est une matrice ``2**n x 2**n``. Opérations :

- porte unitaire : ``rho -> U rho U†`` ;
- canal de bruit : ``rho -> Σ_i K_i rho K_i†`` (opérateurs de Kraus) ;
- mesure statistique, trace, pureté.

Backend ``cpu`` (numpy) ou ``gpu`` (cupy), précision ``complex128``/``complex64``.
Convention identique au vecteur d'état : qubit 0 = bit de poids fort.
La mémoire croît en ``4**n`` : réservé à de petits ``n``.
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


class DensityMatrix:
    """État mixte de ``n_qubits`` qubits, initialisé à ``|0...0><0...0|``."""

    def __init__(self, n_qubits: int, dtype: type = gates.DTYPE, backend: str = "cpu") -> None:
        if n_qubits <= 0:
            raise ValueError("n_qubits doit être > 0")
        self.n_qubits = int(n_qubits)
        self.backend = resolve_backend(backend)
        self.xp = _xp_for(self.backend)
        self.dtype = _np.dtype(dtype)
        dim = 2 ** self.n_qubits
        self.rho = self.xp.zeros((dim, dim), dtype=self.dtype)
        self.rho[0, 0] = 1.0

    @classmethod
    def from_statevector(cls, state) -> "DensityMatrix":
        """Construit ``|psi><psi|`` depuis un ``StateVector``."""
        dm = cls(state.n_qubits, state.dtype, backend=state.backend)
        psi = state.state
        dm.rho = state.xp.outer(psi, state.xp.conj(psi))
        return dm

    # --- Application d'opérateurs ----------------------------------------
    def _apply_operator_axis(self, array, matrix, axes: list[int]):
        """Applique ``matrix`` sur les axes ``axes`` (indices de tenseur 2n)."""
        total = 2 * self.n_qubits
        k = len(axes)
        tensor = array.reshape((2,) * total)
        perm = list(axes) + [i for i in range(total) if i not in axes]
        tensor = self.xp.transpose(tensor, perm)
        tensor = matrix @ tensor.reshape((2 ** k, -1))
        tensor = tensor.reshape((2,) * total)
        tensor = self.xp.transpose(tensor, _np.argsort(perm).tolist())
        return tensor.reshape(array.shape)

    def _validate(self, matrix, targets) -> tuple:
        targets = [int(t) for t in targets]
        k = len(targets)
        m = self.xp.asarray(matrix, dtype=self.dtype)
        if m.shape != (2 ** k, 2 ** k):
            raise ValueError(f"matrice {m.shape} incompatible avec {k} qubit(s)")
        if len(set(targets)) != k:
            raise ValueError(f"targets doivent être distincts: {targets}")
        if any(t < 0 or t >= self.n_qubits for t in targets):
            raise ValueError(f"targets hors bornes pour {self.n_qubits} qubits")
        return m, targets

    def apply_gate(self, matrix, targets) -> None:
        """Applique une porte unitaire : ``rho -> U rho U†``."""
        m, targets = self._validate(matrix, targets)
        rho = self._apply_operator_axis(self.rho, m, targets)
        bra_axes = [self.n_qubits + t for t in targets]
        rho = self._apply_operator_axis(rho, self.xp.conj(m), bra_axes)
        self.rho = rho

    def apply_kraus(self, kraus_ops, targets) -> None:
        """Applique un canal de bruit défini par ses opérateurs de Kraus."""
        acc = None
        for k_op in kraus_ops:
            m, _ = self._validate(k_op, targets)
            rho = self._apply_operator_axis(self.rho, m, list(targets))
            bra_axes = [self.n_qubits + int(t) for t in targets]
            rho = self._apply_operator_axis(rho, self.xp.conj(m), bra_axes)
            acc = rho if acc is None else acc + rho
        self.rho = acc

    # --- Mesures / diagnostics -------------------------------------------
    def trace(self) -> float:
        return float(self.xp.trace(self.rho).real)

    def purity(self) -> float:
        """``Tr(rho^2)`` : 1 pour un état pur, < 1 sinon."""
        return float(self.xp.trace(self.rho @ self.rho).real)

    def probabilities(self):
        diag = self.xp.clip(self.xp.real(self.xp.diag(self.rho)), 0.0, None)
        total = float(diag.sum())
        if total == 0.0:
            raise ValueError("trace nulle: impossible de mesurer")
        return diag / total

    def to_numpy(self) -> _np.ndarray:
        if self.backend == "cpu":
            return _np.asarray(self.rho)
        return self.xp.asnumpy(self.rho)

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


# --- Canaux de bruit usuels (opérateurs de Kraus 2x2) --------------------
def bit_flip_kraus(p: float) -> list:
    return [_np.sqrt(1 - p) * gates.I, _np.sqrt(p) * gates.X]


def phase_flip_kraus(p: float) -> list:
    return [_np.sqrt(1 - p) * gates.I, _np.sqrt(p) * gates.Z]


def depolarizing_kraus(p: float) -> list:
    """Canal dépolarisant de Pauli : probabilité ``p`` d'un X/Y/Z uniforme."""
    return [
        _np.sqrt(1 - p) * gates.I,
        _np.sqrt(p / 3) * gates.X,
        _np.sqrt(p / 3) * gates.Y,
        _np.sqrt(p / 3) * gates.Z,
    ]


def amplitude_damping_kraus(gamma: float) -> list:
    """Amortissement d'amplitude : ``|1> -> |0>`` avec probabilité ``gamma``."""
    return [
        _np.array([[1, 0], [0, _np.sqrt(1 - gamma)]], dtype=gates.DTYPE),
        _np.array([[0, _np.sqrt(gamma)], [0, 0]], dtype=gates.DTYPE),
    ]
