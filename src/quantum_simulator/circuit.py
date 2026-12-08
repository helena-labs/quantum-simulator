"""Circuit quantique : composition de portes, exécution, mesure et IR JSON.

Le circuit est décrit *sémantiquement* (nom de porte, qubits cibles,
paramètres). Les matrices sont résolues à l'exécution, ce qui rend la
sérialisation JSON directe et versionnée.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import gates
from .state import StateVector

CIRCUIT_IR_VERSION = 1


@dataclass(frozen=True)
class Operation:
    """Une opération appliquée à un ou plusieurs qubits."""

    name: str
    targets: tuple[int, ...]
    params: tuple[float, ...] = ()


class Circuit:
    """Circuit sur ``n_qubits`` qubits, indépendant de tout backend."""

    def __init__(self, n_qubits: int) -> None:
        if not isinstance(n_qubits, int) or isinstance(n_qubits, bool) or n_qubits <= 0:
            raise ValueError("n_qubits doit être un entier > 0")
        self.n_qubits = int(n_qubits)
        self.operations: list[Operation] = []

    # --- Construction ------------------------------------------------------
    def _append(
        self,
        name: str,
        targets: list[int],
        params: tuple[float, ...] = (),
    ) -> "Circuit":
        try:
            params = tuple(float(p) for p in params)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"paramètres non numériques pour '{name}': {params}") from exc

        try:
            target_list = [int(t) for t in targets]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cibles non entières pour '{name}': {targets}") from exc

        gates.validate(name, params)

        expected = gates.GATE_ARITY[name]
        if len(target_list) != expected:
            raise ValueError(
                f"la porte '{name}' attend {expected} cible(s), reçu {len(target_list)}"
            )
        if len(set(target_list)) != len(target_list):
            raise ValueError(f"cibles dupliquées pour '{name}': {target_list}")
        for t in target_list:
            if t < 0 or t >= self.n_qubits:
                raise ValueError(
                    f"cible {t} hors bornes pour {self.n_qubits} qubit(s)"
                )

        self.operations.append(
            Operation(name=name, targets=tuple(target_list), params=params)
        )
        return self

    def x(self, q: int) -> "Circuit":
        return self._append("x", [q])

    def y(self, q: int) -> "Circuit":
        return self._append("y", [q])

    def z(self, q: int) -> "Circuit":
        return self._append("z", [q])

    def h(self, q: int) -> "Circuit":
        return self._append("h", [q])

    def s(self, q: int) -> "Circuit":
        return self._append("s", [q])

    def t(self, q: int) -> "Circuit":
        return self._append("t", [q])

    def rx(self, q: int, theta: float) -> "Circuit":
        return self._append("rx", [q], (theta,))

    def ry(self, q: int, theta: float) -> "Circuit":
        return self._append("ry", [q], (theta,))

    def rz(self, q: int, theta: float) -> "Circuit":
        return self._append("rz", [q], (theta,))

    def cnot(self, control: int, target: int) -> "Circuit":
        return self._append("cnot", [control, target])

    def cz(self, a: int, b: int) -> "Circuit":
        return self._append("cz", [a, b])

    def swap(self, a: int, b: int) -> "Circuit":
        return self._append("swap", [a, b])

    def __len__(self) -> int:
        return len(self.operations)

    # --- Exécution ---------------------------------------------------------
    def run(
        self, backend: str = "cpu", dtype: str = "complex128"
    ) -> StateVector:
        """Exécute le circuit sur ``backend`` (précision ``dtype``) et retourne l'état."""
        sv = StateVector(self.n_qubits, dtype=dtype, backend=backend)
        for op in self.operations:
            sv.apply_gate(gates.matrix_for(op.name, op.params), list(op.targets))
        return sv

    def measure(
        self,
        shots: int = 1024,
        seed: int | None = None,
        backend: str = "cpu",
        dtype: str = "complex128",
    ) -> dict[str, int]:
        """Échantillonne ``shots`` mesures en base computationnelle.

        Le tirage se fait toujours côté CPU (numpy) à partir des probabilités,
        ce qui garantit la reproductibilité quel que soit le backend de calcul.
        """
        if shots <= 0:
            raise ValueError("shots doit être > 0")
        sv = self.run(backend=backend, dtype=dtype)
        probs = sv.probabilities()
        if sv.backend != "cpu":
            probs = sv.xp.asnumpy(probs)
        probs = np.asarray(probs, dtype=np.float64)
        probs = probs / probs.sum()
        rng = np.random.default_rng(seed)
        outcomes = rng.choice(len(probs), size=shots, p=probs)
        counts: dict[str, int] = {}
        for index in outcomes:
            key = format(int(index), f"0{self.n_qubits}b")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    # --- IR / sérialisation ------------------------------------------------
    def to_dict(self) -> dict:
        """Représentation JSON-sérialisable, versionnée."""
        return {
            "version": CIRCUIT_IR_VERSION,
            "n_qubits": self.n_qubits,
            "operations": [
                {
                    "name": op.name,
                    "targets": list(op.targets),
                    "params": list(op.params),
                }
                for op in self.operations
            ],
        }

    @classmethod
    def from_dict(cls, data: object) -> "Circuit":
        """Reconstruit un circuit depuis un dict IR, avec validation."""
        if not isinstance(data, dict):
            raise ValueError("le circuit IR doit être un objet JSON")

        version = data.get("version", CIRCUIT_IR_VERSION)
        if version != CIRCUIT_IR_VERSION:
            raise ValueError(
                f"version IR non supportée: {version!r} "
                f"(attendu {CIRCUIT_IR_VERSION})"
            )

        n_qubits = data.get("n_qubits")
        if (
            not isinstance(n_qubits, int)
            or isinstance(n_qubits, bool)
            or n_qubits <= 0
        ):
            raise ValueError(f"n_qubits invalide: {n_qubits!r}")

        operations = data.get("operations", [])
        if not isinstance(operations, list):
            raise ValueError("le champ 'operations' doit être une liste")

        circuit = cls(n_qubits)
        for index, raw in enumerate(operations):
            if not isinstance(raw, dict):
                raise ValueError(f"opération #{index} invalide: objet attendu")
            name = raw.get("name")
            targets = raw.get("targets", [])
            params = raw.get("params", [])
            if not isinstance(targets, list):
                raise ValueError(f"opération #{index}: 'targets' doit être une liste")
            if not isinstance(params, list):
                raise ValueError(f"opération #{index}: 'params' doit être une liste")
            try:
                circuit._append(name, targets, tuple(params))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"opération #{index} invalide: {exc}") from exc
        return circuit

    def to_json(self, indent: int = 2) -> str:
        """Sérialise le circuit en JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Circuit":
        """Charge un circuit depuis une chaîne JSON."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON invalide: {exc}") from exc
        return cls.from_dict(data)
