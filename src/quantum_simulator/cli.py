"""Command-line interface for the simulator.

Actions:
  simulate   — run a circuit and sample measurements.
  state      — print the final state vector and probabilities.
  validate   — validate a circuit JSON file.
  benchmark  — reproducible baseline (time, memory, accuracy).

Backend: ``cpu`` (numpy) or ``gpu`` (cupy). No dependency beyond numpy.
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
        raise SystemExit(f"error: cannot read '{path}': {exc}") from exc
    try:
        return Circuit.from_json(text)
    except ValueError as exc:
        raise SystemExit(f"error: invalid circuit: {exc}") from exc


def _add_backend(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=["cpu", "gpu"],
        default="cpu",
        help="compute backend (default: cpu)",
    )


def _add_dtype(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dtype",
        choices=["complex64", "complex128"],
        default="complex128",
        help="amplitude precision (default: complex128)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum_simulator",
        description="Classical quantum circuit simulator (state vector).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser(
        "simulate", help="run a circuit and sample measurements"
    )
    p_sim.add_argument("circuit", help="circuit JSON file")
    p_sim.add_argument("--shots", type=int, default=1024, help="number of shots")
    p_sim.add_argument("--seed", type=int, default=None, help="random seed")
    p_sim.add_argument("-o", "--output", help="write the JSON result to this file")
    _add_backend(p_sim)
    _add_dtype(p_sim)

    p_state = sub.add_parser(
        "state", help="print the final state vector and probabilities"
    )
    p_state.add_argument("circuit", help="circuit JSON file")
    p_state.add_argument("-o", "--output", help="write the JSON result to this file")
    _add_backend(p_state)
    _add_dtype(p_state)

    p_val = sub.add_parser("validate", help="validate a circuit JSON file")
    p_val.add_argument("circuit", help="circuit JSON file")

    p_bench = sub.add_parser(
        "benchmark", help="reproducible baseline (time, memory, accuracy)"
    )
    p_bench.add_argument("--min-qubits", type=int, default=1)
    p_bench.add_argument("--max-qubits", type=int, default=12)
    p_bench.add_argument("--reps", type=int, default=5)
    p_bench.add_argument("--shots", type=int, default=1024)
    p_bench.add_argument(
        "--suites",
        default=None,
        help="comma-separated list (default: all): h_all,ghz,rotations",
    )
    p_bench.add_argument("--format", choices=["json", "csv"], default="json")
    p_bench.add_argument("-o", "--output", help="write the report to this file")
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
            raise SystemExit(f"error: cannot write '{output}': {exc}") from exc
        print(f"wrote: {output}")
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
        print(f"OK: {circuit.n_qubits} qubits, {len(circuit)} operation(s)")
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
            raise SystemExit(f"error: {exc}") from exc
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
            parser.error("--shots must be > 0")
        try:
            counts = circuit.measure(
                shots=args.shots, seed=args.seed, backend=args.backend, dtype=args.dtype
            )
        except RuntimeError as exc:
            raise SystemExit(f"error: {exc}") from exc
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
            raise SystemExit(f"error: {exc}") from exc

    _write_text(json.dumps(payload, indent=2, ensure_ascii=False), args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
