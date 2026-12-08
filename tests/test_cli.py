"""Tests de la CLI (S2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantum_simulator.cli import main


def _write_circuit(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "circuit.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


BELL = {
    "version": 1,
    "n_qubits": 2,
    "operations": [
        {"name": "h", "targets": [0], "params": []},
        {"name": "cnot", "targets": [0, 1], "params": []},
    ],
}


def test_simulate_bell(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_circuit(tmp_path, BELL)
    rc = main(["simulate", str(path), "--shots", "1000", "--seed", "1"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert set(out["counts"]) <= {"00", "11"}
    assert out["counts"].get("00", 0) + out["counts"].get("11", 0) == 1000


def test_simulate_writes_output_file(tmp_path: Path) -> None:
    path = _write_circuit(tmp_path, BELL)
    outfile = tmp_path / "out.json"
    main(["simulate", str(path), "--shots", "100", "--seed", "2", "-o", str(outfile)])
    data = json.loads(outfile.read_text(encoding="utf-8"))
    assert data["shots"] == 100
    assert data["seed"] == 2


def test_state_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_circuit(
        tmp_path,
        {"version": 1, "n_qubits": 1, "operations": [{"name": "x", "targets": [0]}]},
    )
    rc = main(["state", str(path)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["n_qubits"] == 1
    assert abs(out["norm"] - 1.0) < 1e-9
    assert out["probabilities"]["1"] == pytest.approx(1.0)


def test_validate_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_circuit(tmp_path, BELL)
    rc = main(["validate", str(path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("OK:")


def test_invalid_circuit_exits(tmp_path: Path) -> None:
    path = _write_circuit(
        tmp_path,
        {"version": 1, "n_qubits": 1, "operations": [{"name": "foo", "targets": [0]}]},
    )
    with pytest.raises(SystemExit):
        main(["simulate", str(path)])


def test_missing_file_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", str(tmp_path / "does-not-exist.json")])


def test_invalid_shots_exits(tmp_path: Path) -> None:
    path = _write_circuit(tmp_path, BELL)
    with pytest.raises(SystemExit):
        main(["simulate", str(path), "--shots", "0"])
