"""S4 — benchmarks CPU reproductibles (temps, mémoire, précision).

Objectifs (note de cadrage) :
- temps par circuit / porte, avec répétitions et séparation build vs run ;
- mémoire théorique du vecteur d'état (facteur bloquant) ;
- erreur de normalisation (contrôle numérique) ;
- sortie JSON/CSV reproductible + métadonnées d'environnement.

Ce harnais s'exécute sur le backend CPU de référence. Il fournit la baseline
à laquelle comparer un futur backend GPU.
"""

from __future__ import annotations

import csv
import io
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

import numpy as np

from .circuit import Circuit

# complex128 = 16 octets par amplitude.
DTYPE_BYTES = 16


def statevector_bytes(n_qubits: int, dtype_bytes: int = DTYPE_BYTES) -> int:
    """Mémoire théorique du seul vecteur d'état."""
    return (2 ** int(n_qubits)) * dtype_bytes


# --- Générateurs de circuits ------------------------------------------------
def build_h_all(n: int) -> Circuit:
    """H sur chaque qubit (profondeur n)."""
    circuit = Circuit(n)
    for q in range(n):
        circuit.h(q)
    return circuit


def build_ghz(n: int) -> Circuit:
    """GHZ : H(0) puis chaîne de CNOT."""
    circuit = Circuit(n)
    circuit.h(0)
    for q in range(n - 1):
        circuit.cnot(q, q + 1)
    return circuit


def build_rotations(n: int) -> Circuit:
    """RX paramétrées sur chaque qubit (portes paramétriques)."""
    circuit = Circuit(n)
    for q in range(n):
        circuit.rx(q, 0.1 * (q + 1))
    return circuit


SUITES = {
    "h_all": build_h_all,
    "ghz": build_ghz,
    "rotations": build_rotations,
}


def _time_callable(fn, reps: int, warmup: int, sync=None) -> dict:
    """Exécute ``fn`` et retourne des statistiques de durée (secondes).

    ``sync`` (ex. synchronisation CUDA) est appelé avant/après chaque mesure
    pour ne pas mesurer un lancement asynchrone non terminé.
    """
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    samples: list[float] = []
    for _ in range(reps):
        if sync is not None:
            sync()
        start = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        samples.append(time.perf_counter() - start)
    return {
        "reps": reps,
        "min": min(samples),
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "max": max(samples),
    }


def _make_sync(backend: str):
    """Retourne une fonction de synchronisation pour le backend donné."""
    from .state import resolve_backend

    canonical = resolve_backend(backend)
    if canonical == "cpu":
        return None
    import cupy

    return cupy.cuda.Device().synchronize


def run_benchmarks(
    max_qubits: int = 12,
    min_qubits: int = 1,
    suites: list[str] | None = None,
    reps: int = 5,
    warmup: int = 1,
    shots: int = 1024,
    seed: int = 0,
    max_bytes: int = 512 * 1024 * 1024,
    backend: str = "cpu",
    dtype: str = "complex128",
) -> dict:
    """Exécute les benchmarks et retourne un rapport structuré.

    Les tailles dont le vecteur d'état dépasse ``max_bytes`` sont ignorées
    (consignées dans ``skipped``) pour éviter toute allocation surprise.
    """
    if not 1 <= min_qubits <= max_qubits:
        raise ValueError("attendu: 1 <= min_qubits <= max_qubits")
    if reps < 1:
        raise ValueError("reps doit être >= 1")
    if warmup < 0:
        raise ValueError("warmup doit être >= 0")
    if shots < 0:
        raise ValueError("shots doit être >= 0")

    from .state import resolve_backend

    backend_norm = resolve_backend(backend)
    sync = _make_sync(backend_norm)
    dtype_name = np.dtype(dtype).name
    dtype_bytes = np.dtype(dtype).itemsize

    selected = list(SUITES) if suites is None else list(suites)
    unknown = [s for s in selected if s not in SUITES]
    if unknown:
        raise ValueError(f"suites inconnues: {unknown} (disponibles: {list(SUITES)})")

    rows: list[dict] = []
    skipped: list[dict] = []

    for n in range(min_qubits, max_qubits + 1):
        sv_bytes = statevector_bytes(n, dtype_bytes)
        if sv_bytes > max_bytes:
            skipped.append(
                {
                    "n_qubits": n,
                    "statevector_bytes": sv_bytes,
                    "reason": f"statevector {sv_bytes} B > cap {max_bytes} B",
                }
            )
            continue

        for suite in selected:
            builder = SUITES[suite]
            build_stats = _time_callable(lambda: builder(n), reps=reps, warmup=warmup)
            circuit = builder(n)
            run_stats = _time_callable(
                lambda: circuit.run(backend=backend_norm, dtype=dtype_name),
                reps=reps,
                warmup=warmup,
                sync=sync,
            )

            sv = circuit.run(backend=backend_norm, dtype=dtype_name)
            norm_error = abs(sv.norm() - 1.0)

            measure_stats = None
            if shots > 0:
                measure_stats = _time_callable(
                    lambda: circuit.measure(
                        shots=shots,
                        seed=seed,
                        backend=backend_norm,
                        dtype=dtype_name,
                    ),
                    reps=max(1, reps // 2),
                    warmup=0,
                    sync=sync,
                )

            rows.append(
                {
                    "suite": suite,
                    "n_qubits": n,
                    "gate_count": len(circuit),
                    "statevector_bytes": sv_bytes,
                    "build_seconds": build_stats,
                    "run_seconds": run_stats,
                    "measure_seconds": measure_stats,
                    "normalization_error": norm_error,
                }
            )

    return {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "dtype": dtype_name,
            "dtype_bytes": dtype_bytes,
            "backend": backend_norm,
            "config": {
                "min_qubits": min_qubits,
                "max_qubits": max_qubits,
                "suites": selected,
                "reps": reps,
                "warmup": warmup,
                "shots": shots,
                "seed": seed,
                "max_bytes": max_bytes,
            },
        },
        "results": rows,
        "skipped": skipped,
    }


_CSV_FIELDS = [
    "suite",
    "n_qubits",
    "gate_count",
    "statevector_bytes",
    "build_median_s",
    "run_min_s",
    "run_median_s",
    "run_mean_s",
    "measure_median_s",
    "normalization_error",
]


def _flatten_row(row: dict) -> dict:
    measure = row.get("measure_seconds")
    return {
        "suite": row["suite"],
        "n_qubits": row["n_qubits"],
        "gate_count": row["gate_count"],
        "statevector_bytes": row["statevector_bytes"],
        "build_median_s": row["build_seconds"]["median"],
        "run_min_s": row["run_seconds"]["min"],
        "run_median_s": row["run_seconds"]["median"],
        "run_mean_s": row["run_seconds"]["mean"],
        "measure_median_s": measure["median"] if measure else "",
        "normalization_error": row["normalization_error"],
    }


def to_csv(report: dict) -> str:
    """Sérialise la section ``results`` d'un rapport en CSV."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    for row in report.get("results", []):
        writer.writerow(_flatten_row(row))
    return buffer.getvalue()
