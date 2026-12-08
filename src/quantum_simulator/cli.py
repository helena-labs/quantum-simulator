"""Interface en ligne de commande du simulateur.

Actions :
  simulate   — exécute un circuit et échantillonne des mesures.
  state      — affiche le vecteur d'état final et les probabilités.
  validate   — valide un fichier de circuit JSON.
  benchmark  — baseline reproductible (temps, mémoire, précision).

Backend : ``cpu`` (numpy) ou ``gpu`` (cupy). Aucune dépendance externe hors numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import run_benchmarks, to_csv
from .circuit import Circuit


def _load(path: str) -> Circuit:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"erreur: impossible de lire '{path}': {exc}") from exc
    try:
        return Circuit.from_json(text)
    except ValueError as exc:
        raise SystemExit(f"erreur: circuit invalide: {exc}") from exc


def _add_backend(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=["cpu", "gpu"],
        default="cpu",
        help="backend de calcul (défaut: cpu)",
    )


def _add_dtype(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dtype",
        choices=["complex64", "complex128"],
        default="complex128",
        help="précision des amplitudes (défaut: complex128)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum_simulator",
        description="Simulateur classique de circuits quantiques (vecteur d'état).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser(
        "simulate", help="exécute un circuit et échantillonne des mesures"
    )
    p_sim.add_argument("circuit", help="fichier JSON du circuit")
    p_sim.add_argument("--shots", type=int, default=1024, help="nombre de mesures")
    p_sim.add_argument("--seed", type=int, default=None, help="graine aléatoire")
    p_sim.add_argument("-o", "--output", help="écrit le résultat JSON dans ce fichier")
    _add_backend(p_sim)
    _add_dtype(p_sim)

    p_state = sub.add_parser(
        "state", help="affiche le vecteur d'état final et les probabilités"
    )
    p_state.add_argument("circuit", help="fichier JSON du circuit")
    p_state.add_argument("-o", "--output", help="écrit le résultat JSON dans ce fichier")
    _add_backend(p_state)
    _add_dtype(p_state)

    p_val = sub.add_parser("validate", help="valide un fichier de circuit JSON")
    p_val.add_argument("circuit", help="fichier JSON du circuit")

    p_bench = sub.add_parser(
        "benchmark", help="baseline reproductible (temps, mémoire, précision)"
    )
    p_bench.add_argument("--min-qubits", type=int, default=1)
    p_bench.add_argument("--max-qubits", type=int, default=12)
    p_bench.add_argument("--reps", type=int, default=5)
    p_bench.add_argument("--shots", type=int, default=1024)
    p_bench.add_argument(
        "--suites",
        default=None,
        help="liste séparée par des virgules (défaut: toutes) : h_all,ghz,rotations",
    )
    p_bench.add_argument("--format", choices=["json", "csv"], default="json")
    p_bench.add_argument("-o", "--output", help="écrit le rapport dans ce fichier")
    _add_backend(p_bench)
    _add_dtype(p_bench)

    return parser


def _write_text(text: str, output: str | None) -> None:
    if output:
        try:
            Path(output).write_text(
                text + ("" if text.endswith("\n") else "\n"), encoding="utf-8"
            )
        except OSError as exc:
            raise SystemExit(f"erreur: impossible d'écrire '{output}': {exc}") from exc
        print(f"écrit: {output}")
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def _state_payload(circuit: Circuit, backend: str, dtype: str) -> dict:
    sv = circuit.run(backend=backend, dtype=dtype)
    probs = sv.probabilities()
    if sv.backend != "cpu":
        probs = sv.xp.asnumpy(probs)
    return {
        "n_qubits": circuit.n_qubits,
        "backend": sv.backend,
        "dtype": sv.dtype.name,
        "norm": round(sv.norm(), 12),
        "state": [
            [round(float(a.real), 12), round(float(a.imag), 12)]
            for a in sv.to_numpy()
        ],
        "probabilities": {
            sv.bitstring(i): round(float(p), 12) for i, p in enumerate(probs)
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        circuit = _load(args.circuit)
        print(f"OK: {circuit.n_qubits} qubits, {len(circuit)} opération(s)")
        return 0

    if args.command == "benchmark":
        suites = args.suites.split(",") if args.suites else None
        try:
            report = run_benchmarks(
                max_qubits=args.max_qubits,
                min_qubits=args.min_qubits,
                suites=suites,
                reps=args.reps,
                shots=args.shots,
                backend=args.backend,
                dtype=args.dtype,
            )
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"erreur: {exc}") from exc
        text = (
            to_csv(report)
            if args.format == "csv"
            else json.dumps(report, indent=2, ensure_ascii=False)
        )
        _write_text(text, args.output)
        return 0

    circuit = _load(args.circuit)

    if args.command == "simulate":
        if args.shots <= 0:
            parser.error("--shots doit être > 0")
        try:
            counts = circuit.measure(
                shots=args.shots, seed=args.seed, backend=args.backend, dtype=args.dtype
            )
        except RuntimeError as exc:
            raise SystemExit(f"erreur: {exc}") from exc
        payload = {
            "backend": args.backend,
            "dtype": args.dtype,
            "shots": args.shots,
            "seed": args.seed,
            "counts": counts,
        }
    else:  # state
        try:
            payload = _state_payload(circuit, args.backend, args.dtype)
        except RuntimeError as exc:
            raise SystemExit(f"erreur: {exc}") from exc

    _write_text(json.dumps(payload, indent=2, ensure_ascii=False), args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
