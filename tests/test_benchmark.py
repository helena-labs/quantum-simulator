"""Tests du harnais de benchmark (S4)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from quantum_simulator.benchmark import (
    SUITES,
    run_benchmarks,
    statevector_bytes,
    to_csv,
)
from quantum_simulator.cli import main


def test_statevector_bytes() -> None:
    assert statevector_bytes(1) == 32
    assert statevector_bytes(10) == 1024 * 16


def test_run_benchmarks_structure() -> None:
    report = run_benchmarks(max_qubits=3, reps=2, shots=100)
    assert set(report) == {"metadata", "results", "skipped"}
    assert report["results"]
    assert report["metadata"]["backend"] == "cpu"
    assert report["metadata"]["config"]["max_qubits"] == 3

    for row in report["results"]:
        assert row["suite"] in SUITES
        assert 1 <= row["n_qubits"] <= 3
        assert row["gate_count"] >= 1
        assert row["statevector_bytes"] == statevector_bytes(row["n_qubits"])
        assert row["run_seconds"]["reps"] == 2
        assert row["normalization_error"] < 1e-9


def test_memory_cap_skips_large() -> None:
    cap = statevector_bytes(2)  # 64 octets : n=3 est exclu
    report = run_benchmarks(min_qubits=1, max_qubits=3, reps=1, shots=0, max_bytes=cap)
    assert all(row["n_qubits"] <= 2 for row in report["results"])
    assert [s["n_qubits"] for s in report["skipped"]] == [3]


def test_suite_selection() -> None:
    report = run_benchmarks(max_qubits=2, reps=1, shots=0, suites=["ghz"])
    assert report["results"]
    assert {row["suite"] for row in report["results"]} == {"ghz"}


def test_unknown_suite_rejected() -> None:
    with pytest.raises(ValueError):
        run_benchmarks(max_qubits=2, suites=["nope"])


def test_invalid_bounds_rejected() -> None:
    with pytest.raises(ValueError):
        run_benchmarks(min_qubits=5, max_qubits=2)
    with pytest.raises(ValueError):
        run_benchmarks(max_qubits=2, reps=0)


def test_csv_export() -> None:
    report = run_benchmarks(max_qubits=2, reps=1, shots=50)
    text = to_csv(report)
    rows = list(csv.DictReader(io.StringIO(text)))
    assert rows
    assert rows[0]["suite"] in SUITES
    assert "suite" in text.splitlines()[0]


def test_cli_benchmark_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["benchmark", "--max-qubits", "3", "--reps", "2", "--shots", "100"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["results"]
    assert out["metadata"]["config"]["max_qubits"] == 3


def test_cli_benchmark_csv_file(tmp_path: Path) -> None:
    outfile = tmp_path / "bench.csv"
    rc = main(
        [
            "benchmark",
            "--max-qubits",
            "2",
            "--reps",
            "1",
            "--shots",
            "0",
            "--format",
            "csv",
            "-o",
            str(outfile),
        ]
    )
    assert rc == 0
    text = outfile.read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("suite,n_qubits")
