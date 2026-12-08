"""Matrices de portes quantiques.

Convention : formes matricielles en base computationnelle, ``complex128`` par
défaut. Pour les portes à deux qubits contrôlées, l'ordre des ``targets`` passé
au simulateur suit l'ordre des bits de la matrice (le premier target est le bit
le plus significatif du sous-espace).
"""

from __future__ import annotations

import numpy as np

DTYPE = np.complex128

# --- Portes à un qubit -------------------------------------------------------
I = np.eye(2, dtype=DTYPE)
X = np.array([[0, 1], [1, 0]], dtype=DTYPE)
Y = np.array([[0, -1j], [1j, 0]], dtype=DTYPE)
Z = np.array([[1, 0], [0, -1]], dtype=DTYPE)
H = np.array([[1, 1], [1, -1]], dtype=DTYPE) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=DTYPE)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=DTYPE)


def rx(theta: float) -> np.ndarray:
    """Rotation autour de X."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=DTYPE)


def ry(theta: float) -> np.ndarray:
    """Rotation autour de Y."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=DTYPE)


def rz(theta: float) -> np.ndarray:
    """Rotation autour de Z."""
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
        dtype=DTYPE,
    )


# --- Portes à deux qubits ----------------------------------------------------
# CNOT : contrôle = premier qubit, cible = second qubit.
CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    dtype=DTYPE,
)
CZ = np.diag([1, 1, 1, -1]).astype(DTYPE)
SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=DTYPE,
)

# Registre des portes fixes (hors rotations paramétrées).
STATIC_GATES: dict[str, np.ndarray] = {
    "i": I,
    "x": X,
    "y": Y,
    "z": Z,
    "h": H,
    "s": S,
    "t": T,
    "cnot": CNOT,
    "cz": CZ,
    "swap": SWAP,
}

ROTATIONS = {"rx": rx, "ry": ry, "rz": rz}

# --- Métadonnées & résolution ------------------------------------------------
# Nombre de qubits cibles attendu par porte.
GATE_ARITY: dict[str, int] = {
    **{name: 1 for name in ("i", "x", "y", "z", "h", "s", "t", "rx", "ry", "rz")},
    **{name: 2 for name in ("cnot", "cz", "swap")},
}


def validate(name: str, params: tuple[float, ...] = ()) -> None:
    """Vérifie qu'une porte existe et que ses paramètres sont cohérents."""
    if name in STATIC_GATES:
        if params:
            raise ValueError(f"la porte '{name}' n'accepte pas de paramètres")
        return
    if name in ROTATIONS:
        if len(params) != 1:
            raise ValueError(f"la porte '{name}' attend exactement 1 paramètre")
        return
    raise ValueError(f"porte inconnue: {name!r}")


def matrix_for(name: str, params: tuple[float, ...] = ()) -> np.ndarray:
    """Construit la matrice d'une porte à partir de son nom et de ses paramètres."""
    validate(name, params)
    if name in STATIC_GATES:
        return STATIC_GATES[name]
    return ROTATIONS[name](float(params[0]))
