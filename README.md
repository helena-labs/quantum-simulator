# quantum-simulator

[![tests](https://github.com/helena-labs/quantum-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/helena-labs/quantum-simulator/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

A classical **state-vector simulator** for quantum circuits, written in pure
NumPy with an optional CuPy backend.

It reproduces the mathematics of a quantum system evolving under a gate-based
circuit. It does **not** produce physical qubits, and it is not a QPU.

---

## Features

- **State vector** in `complex128` (or `complex64`) for pure states, of size
  `2 ** n_qubits`.
- **Gates** — one-qubit: `i`, `x`, `y`, `z`, `h`, `s`, `t`, `rx`, `ry`, `rz`;
  two-qubit: `cnot`, `cz`, `swap`.
- **Circuit composition**, execution, and measurement in the computational basis
  with a configurable number of shots.
- **Explicit seeding** for every randomised path, so runs are reproducible.
- **CPU and GPU backends** sharing one code path (`numpy` / `cupy`), selected
  explicitly — never a silent fallback.
- **Versioned JSON IR** to serialise and validate circuits.
- **CLI** for simulation, state inspection, validation, and benchmarks.
- **VQE and QAOA** with a dependency-free Nelder–Mead optimiser.
- **Density matrices** with Kraus channels for noisy, mixed-state simulation.
- **Matrix product states** (MPS) with a bounded bond dimension.
- **Reference test suite** checked against closed-form results.

---

## Install

Requires Python 3.10+.

```bash
pip install -e .          # core, NumPy only
pip install -e ".[test]"  # adds pytest
pip install -e ".[gpu]"   # adds CuPy (see the GPU section below)
```

The development environment is pinned with `uv`:

```bash
uv sync --extra test
uv run pytest -q
```

---

## Quick start

```python
from quantum_simulator import Circuit

# Bell state (|00> + |11>) / sqrt(2)
circuit = Circuit(2).h(0).cnot(0, 1)
print(circuit.measure(shots=1000, seed=1))
# -> {'00': ~500, '11': ~500}
```

`Circuit` methods are chainable and return the circuit itself. Execution is
explicit:

```python
state = circuit.run()                       # StateVector, CPU
counts = circuit.measure(shots=1024, seed=42)
```

---

## Circuit IR

Circuits serialise to a stable, versioned JSON document (`version: 1`):

```json
{
  "version": 1,
  "n_qubits": 2,
  "operations": [
    {"name": "h",    "targets": [0],    "params": []},
    {"name": "cnot", "targets": [0, 1], "params": []},
    {"name": "rx",   "targets": [1],    "params": [0.5]}
  ]
}
```

- `Circuit.to_dict()` / `to_json()` export.
- `Circuit.from_dict()` / `from_json()` import, with strict validation: version,
  `n_qubits`, known gate, arity, distinct in-range targets, numeric and
  consistent parameters.

---

## CLI

```bash
# Measurement counts
python -m quantum_simulator simulate circuit.json --shots 2048 --seed 42
python -m quantum_simulator simulate circuit.json -o counts.json

# Final state vector and probabilities
python -m quantum_simulator state circuit.json

# Validate a circuit file
python -m quantum_simulator validate circuit.json
```

Installed via `pip`, the entry point is `quantum-simulator ...`. Every
subcommand accepts `--backend cpu|gpu` and `--dtype complex64|complex128`
where relevant.

---

## Benchmarks

```bash
# Defaults: 1..12 qubits, 5 repetitions, all suites
python -m quantum_simulator benchmark

# Larger run, exported to CSV
python -m quantum_simulator benchmark --max-qubits 16 --reps 7 --format csv -o bench.csv
```

The report contains:

- `metadata` — versions (`python`, `numpy`), platform, dtype, config, timestamp;
- `results` — per `(suite, n_qubits)`: build / run / measure timings (`min`,
  `median`, `mean`, `max`), the theoretical state-vector size, and the
  normalisation error;
- `skipped` — sizes above the `max_bytes` cap (512 MiB by default), so no
  allocation is ever a surprise.

Suites: `h_all`, `ghz`, `rotations`. The same harness runs with `--backend gpu`
to compare against the CPU on identical circuits and seeds.

---

## Backends: CPU and GPU

The same simulation code runs on two array namespaces: `numpy` (CPU) or `cupy`
(GPU). The backend is always explicit.

```python
Circuit(2).h(0).cnot(0, 1).run(backend="gpu")
Circuit(2).h(0).cnot(0, 1).measure(shots=1000, seed=1, backend="gpu")
```

- **Gate application** is delegated to the backend.
- **Measurement** is always sampled on the CPU from the probabilities, which
  keeps results reproducible (same seed, same counts).
- `StateVector.to_numpy()` brings the state back to the CPU for inspection.
- CPU/GPU differential tests (states, norm, counts) run only when CuPy and a GPU
  are available, and are skipped otherwise.

Install the CuPy wheel matching your CUDA driver (`pip install -e ".[gpu]"`,
which defaults to `cupy-cuda13x`; use `cupy-cuda12x` for a CUDA 12 driver).
On Windows, a `cuda12x` wheel against a CUDA 13 driver fails with a `cublas`
error — pick the wheel for the correct major version.

### Measured results (RTX 5070 Laptop, 8 GB) — median `run`, ms

Two kernels: CPU = transpose + BLAS; GPU = blockwise application (no cuBLAS, no
full-size transpose).

| n | h_all CPU → GPU | ghz CPU → GPU |
|--:|:--|:--|
| 12 | 0.17 → 4.14 | 0.28 → 12.1 |
| 15 | 5.36 → 1.88 | 7.80 → 5.62 |
| 18 | 77.8 → 2.55 | 77.7 → 6.75 |
| 20 | 294 → 7.4 | 279 → 12.9 |

How to read this:

- for **n ≤ 14** the GPU is **slower** (per-run launch and allocation overhead);
- the crossover is around **n = 14–15**, after which the GPU wins clearly;
- at **n = 20** the gain is **×22 to ×40** depending on the circuit (h_all ≈ ×40,
  ghz ≈ ×22, rotations ≈ ×36).

The blockwise GPU kernel — which removes cuBLAS and full-size transposes — moved
the gain from ~×4–6 (naive kernel) to ~×20–40. `complex64` shows no clear benefit
at these sizes (the limit is memory bandwidth); worth revisiting at larger `n`.
These numbers were **measured** on that machine.

---

## Variational algorithms

VQE and QAOA as test benches on small circuits, with a Nelder–Mead optimiser
written in pure NumPy — no SciPy dependency.

```python
from quantum_simulator import run_vqe, run_qaoa

# VQE: ground state of H = Z (expected -1)
r = run_vqe([(1.0, ((0, "Z"),))], n_qubits=1, layers=1)
print(r.energy, r.state_bitstring)        # ~ -1.0, '1'

# QAOA: MaxCut on a 4-cycle (optimum = 4)
r = run_qaoa(4, [(0, 1), (1, 2), (2, 3), (3, 0)], p=2)
print(r.extra["cut"])                     # 4
```

- A Hamiltonian is a list of `(coeff, ((qubit, "X"|"Y"|"Z"), ...))` terms; a term
  of `()` is the identity.
- `run_vqe` and `run_qaoa` accept `backend="cpu"|"gpu"` and a `dtype`.
- `brute_force_max_cut(n, edges)` gives the reference optimum for small graphs.

---

## Mixed states and noise

`DensityMatrix` represents `rho` (`2^n × 2^n`) and applies channels through Kraus
operators.

```python
from quantum_simulator import Circuit, DensityMatrix, bit_flip_kraus

dm = DensityMatrix.from_statevector(Circuit(1).run())   # |0>
dm.apply_kraus(bit_flip_kraus(0.5), [0])
print(dm.probabilities(), dm.purity())   # ~[0.5, 0.5], ~0.5
```

Channels: `bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`.
`trace()` and `purity()` help diagnose the state, and measurement by shots is
reproducible. Memory grows as `4^n`, so this is reserved for small `n`. CPU and
GPU backends are both supported.

---

## Tensor networks (MPS)

`MPS` stores the state in `O(n · χ²)` instead of `O(2^n)`. Two-qubit gates on
**adjacent** qubits are applied by SVD with truncation at `max_bond = χ`.

```python
from quantum_simulator import Circuit, MPS

circuit = Circuit(6).h(0)
for q in range(5):
    circuit.cnot(q, q + 1)          # GHZ, adjacent gates
mps = MPS.from_circuit(circuit, max_bond=2)
print(mps.bond_dims(), mps.num_parameters())   # [2,2,2,2,2], small
```

- Product states: `χ = 1`, linear memory. GHZ: `χ = 2`, **exact**.
- A `max_bond` that is too small truncates the state (norm < 1): the
  accuracy/memory trade-off.
- `to_numpy()` reconstructs the state vector (exponential cost, for verification).
- Limitation: non-adjacent two-qubit gates are not supported (insert `swap`
  gates or use `StateVector`), and a highly entangled state requires a large `χ`.
  There is no free lunch.

---

## Memory limits

| n qubits | Amplitudes | complex64 | complex128 |
|---------:|-----------:|----------:|-----------:|
| 20 | 1 048 576 | 8 MiB | 16 MiB |
| 25 | 33 554 432 | 256 MiB | 512 MiB |
| 28 | 268 435 456 | 2 GiB | 4 GiB |
| 30 | 1 073 741 824 | 8 GiB | 16 GiB |

A GPU accelerator shortens the runtime but does not lift the exponential growth
in memory.

---

## Project layout

```
quantum-simulator/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── .github/workflows/tests.yml
├── examples/
│   ├── bell.json
│   └── ghz.json
├── src/
│   └── quantum_simulator/
│       ├── __init__.py
│       ├── __main__.py       # python -m quantum_simulator
│       ├── gates.py          # gate matrices, name -> matrix resolution
│       ├── state.py          # backend-agnostic StateVector (numpy/cupy)
│       ├── circuit.py        # Circuit, execution, measurement/shots, JSON IR
│       ├── benchmark.py      # timings, memory, accuracy
│       ├── variational.py    # VQE, QAOA, Nelder-Mead
│       ├── density_matrix.py # mixed states, Kraus channels
│       ├── tensor_network.py # MPS with bounded bond dimension
│       └── cli.py            # argparse CLI
└── tests/
    ├── conftest.py
    ├── test_simulator.py    # Bell, GHZ, qubit ordering, normalisation
    ├── test_ir.py           # IR round-trip and validation
    ├── test_cli.py          # CLI end-to-end
    ├── test_benchmark.py    # harness and benchmark CLI
    ├── test_kernel.py       # fast paths vs reference implementation
    ├── test_gpu.py          # CPU/GPU differential (skipped without CuPy)
    ├── test_variational.py  # VQE, QAOA
    ├── test_density_matrix.py
    └── test_tensor_network.py
```

---

## Tests and CI

```bash
uv sync --extra test
uv run pytest -q
```

Analytical reference tests cover `|0>`, `x`, `h`, qubit ordering, `Bell`, `GHZ`,
normalisation, inverse rotations, and reproducibility. GPU tests are skipped when
CuPy is unavailable.

CI (`.github/workflows/tests.yml`) runs the same suite on Ubuntu and Windows for
Python 3.10 and 3.13.

---

## Roadmap

1. **Remote QPU** — a connector to a QPU service, to compare simulation against
   real hardware when access is available.
2. **Hardening** — versioned benchmark reports (CSV/JSON), API documentation.

---

## License

MIT — see [LICENSE](LICENSE).
