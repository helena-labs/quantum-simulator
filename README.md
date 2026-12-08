# quantum_simulator — Projet 2

[![tests](https://github.com/helena-labs/quantum-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/helena-labs/quantum-simulator/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Simulateur **classique** de circuits quantiques par **vecteur d'état**, issu de
la note de cadrage `docs/Note_de_cadrage_Quantum_Accel.pdf`.

> Statut : **V1 + V2 (GPU, VQE/QAOA, états mixtes, MPS)**
> Nature : simulation numérique d'un système quantique modélisé — **pas** un QPU physique.

Ce projet est **indépendant**. Il n'importe rien du projet 1 (l'optimiseur
heuristique appliqué à la z-matrix). Il peut être déplacé tel quel vers un
module Helena dédié (`helena/modules/QUANTUM_SIMULATOR/`) sans adaptation.

---

## Périmètre V1 (extrait de la note)

- Vecteur d'état `complex128` pour états purs (dimension `2 ** n_qubits`).
- Portes à un qubit : `I, X, Y, Z, H, S, T, RX, RY, RZ`.
- Portes à deux qubits : `CNOT, CZ, SWAP`.
- Composition de circuit, exécution, mesure en base computationnelle par shots.
- Gestion explicite de la graine aléatoire (reproductibilité).
- Tests de référence analytiques : `|0>`, `X`, `H`, ordre des qubits, `Bell`,
  `GHZ`, normalisation, rotations inverses, reproductibilité.

Hors périmètre V1 : QPU physique, correction d'erreurs, états mixtes/bruit,
tensor networks. (Le backend GPU, les benchmarks et les algorithmes
variationnels ont depuis été ajoutés — voir les sections dédiées.)

---

## Structure

```
quantum_simulator/
├── README.md
├── pyproject.toml
├── docs/
│   └── Note_de_cadrage_Quantum_Accel.pdf
├── examples/
│   ├── bell.json
│   └── ghz.json
├── src/
│   └── quantum_simulator/
│       ├── __init__.py
│       ├── __main__.py   # python -m quantum_simulator
│       ├── gates.py      # matrices + résolution nom -> matrice
│       ├── state.py      # StateVector backend-agnostique (numpy/cupy)
│       ├── circuit.py    # Circuit + exécution + mesure/shots + IR JSON
│       ├── benchmark.py  # S4 : temps, mémoire, précision
│       ├── variational.py    # S6/V2 : VQE, QAOA, Nelder-Mead
│       ├── density_matrix.py # V2 : états mixtes, canaux de Kraus
│       ├── tensor_network.py # V2 : MPS à lien borné
│       └── cli.py        # CLI argparse (simulate / state / validate / benchmark)
└── tests/
    ├── conftest.py
    ├── test_simulator.py # S1 : Bell, GHZ, ordre qubits...
    ├── test_ir.py        # S2 : round-trip + validation IR
    ├── test_cli.py       # S2 : CLI end-to-end
    ├── test_benchmark.py # S4 : harnais + CLI benchmark
    ├── test_kernel.py    # S4 : chemins rapides vs référence
    ├── test_gpu.py       # S3 : différentiel CPU/GPU (skip si absent)
    ├── test_variational.py    # S6/V2 : VQE, QAOA
    ├── test_density_matrix.py # V2 : états mixtes, canaux
    └── test_tensor_network.py # V2 : MPS
```

---

## Installation & tests

```bash
# Environnement :
cd quantum_simulator
uv run --with numpy --with pytest python -m pytest -q
```

Ou avec un environnement déjà provisionné en `numpy`/`pytest` :

```bash
python -m pytest quantum_simulator/tests -q
```

Backend GPU (optionnel) : installer le wheel CuPy **aligné sur ton pilote CUDA**
(`pip install -e ".[gpu]"`, par défaut `cupy-cuda13x` ; pour un pilote CUDA 12,
utiliser `cupy-cuda12x`). Sans CuPy/GPU, les tests différentiels sont **ignorés**
et `--backend gpu` échoue proprement. Sur Windows, un wheel `cuda12x` avec un
pilote CUDA 13 provoque une erreur `cublas` : choisir le wheel de la bonne
version majeure.

---

## Exemple

```python
from quantum_simulator import Circuit

# État de Bell (|00> + |11>) / sqrt(2)
circuit = Circuit(2).h(0).cnot(0, 1)
print(circuit.measure(shots=1000, seed=1))
# -> {'00': ~500, '11': ~500}
```

---

## Format IR (JSON versionné)

Un circuit se sérialise en JSON de façon stable (`version: 1`) :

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

- `Circuit.to_dict()` / `to_json()` pour exporter.
- `Circuit.from_dict()` / `from_json()` pour importer (validation stricte :
  version, `n_qubits`, porte connue, arité, cibles distinctes et dans les bornes,
  paramètres numériques et cohérents).

---

## CLI

```bash
# Mesures (compteurs) :
python -m quantum_simulator simulate circuit.json --shots 2048 --seed 42
python -m quantum_simulator simulate circuit.json -o resultats.json

# Vecteur d'état + probabilités :
python -m quantum_simulator state circuit.json

# Validation d'un fichier :
python -m quantum_simulator validate circuit.json
```

Installé via `pip`, la commande devient `quantum-simulator ...`.

---

## Benchmarks (S4 — baseline CPU)

```bash
# Réglages par défaut (1..12 qubits, 5 répétitions) :
python -m quantum_simulator benchmark

# Exemple : jusqu'à 16 qubits, export CSV :
python -m quantum_simulator benchmark --max-qubits 16 --reps 7 --format csv -o bench.csv
```

Le rapport contient :
- `metadata` : versions (`python`, `numpy`), plateforme, dtype, config, horodatage ;
- `results` : par `(suite, n_qubits)` → temps de build / run / mesure
  (`min`, `median`, `mean`, `max`), mémoire théorique du vecteur d'état et
  erreur de normalisation ;
- `skipped` : tailles dépassant le plafond `max_bytes` (512 Mio par défaut).

Suites : `h_all`, `ghz`, `rotations`. Le même harnais s'exécute avec
`--backend gpu` pour comparer au CPU (mêmes circuits, mêmes graines).

---

## Backends CPU / GPU (S3)

Le même code de simulation tourne sur deux namespaces de tableaux :
`numpy` (CPU) ou `cupy` (GPU). Sélection explicite, pas de repli silencieux.

```python
Circuit(2).h(0).cnot(0, 1).run(backend="gpu")      # vecteur d'état GPU
Circuit(2).h(0).cnot(0, 1).measure(shots=1000, seed=1, backend="gpu")
```

En CLI : `--backend gpu` sur `simulate`, `state` et `benchmark`.

- Le **calcul** (application des portes) est délégué au backend ;
- la **mesure** est toujours échantillonnée côté CPU à partir des probabilités,
  ce qui garantit la reproductibilité (mêmes graines → mêmes compteurs) ;
- `StateVector.to_numpy()` rapatrie l'état côté CPU pour l'affichage/les tests ;
- tests différentiels CPU/GPU (états, norme, mesures) exécutés **seulement** si
  CuPy + GPU sont disponibles, sinon ignorés.

> La pile GPU a été validée sur une RTX 5070 Laptop (8 Go), CUDA 13.1, CuPy 14.2.0 :
> tests différentiels CPU/GPU verts (états, norme, mesures).

### Résultats mesurés (RTX 5070 Laptop, 8 Go) — `run` médian, ms

Deux noyaux : CPU = transposition + BLAS ; GPU = application par blocs (sans
cuBLAS ni transposition pleine taille).

| n | h_all CPU → GPU | ghz CPU → GPU |
|--:|:--|:--|
| 12 | 0.17 → 4.14 | 0.28 → 12.1 |
| 15 | 5.36 → 1.88 | 7.80 → 5.62 |
| 18 | 77.8 → 2.55 | 77.7 → 6.75 |
| 20 | 294 → 7.4 | 279 → 12.9 |

Lecture honnête :
- **n ≤ 14** : le GPU est **plus lent** (surcoût de lancement/allocation par run) ;
- **crossover ≈ n 14–15**, puis gain GPU fort ;
- à **n = 20** : **×22 à ×40** selon le circuit (h_all ≈ ×40, ghz ≈ ×22,
  rotations ≈ ×36).

Le noyau GPU par blocs (supprime cuBLAS et les transpositions pleine taille) a
fait passer le gain de ~×4–6 (noyau naïf) à ~×20–40. `complex64` ne montre pas de
gain net à ces tailles (limité par la bande mémoire) ; à réévaluer sur de plus
grands `n`. Ces chiffres sont **mesurés** sur cette machine, pas des promesses.

---

## Algorithmes variationnels (S6/V2)

VQE et QAOA comme bancs d'essai sur petits circuits, avec un optimiseur
Nelder-Mead en numpy pur (aucune dépendance scipy).

```python
from quantum_simulator import run_vqe, run_qaoa

# VQE : fondamentale de H = Z (attendu -1)
r = run_vqe([(1.0, ((0, "Z"),))], n_qubits=1, layers=1)
print(r.energy, r.state_bitstring)        # ~ -1.0, '1'

# QAOA : MaxCut sur un 4-cycle (optimum = 4)
r = run_qaoa(4, [(0, 1), (1, 2), (2, 3), (3, 0)], p=2)
print(r.extra["cut"])                     # 4
```

- Hamiltonien = liste de `(coeff, ((qubit, "X"|"Y"|"Z"), ...))` ; terme `()` = identité.
- `run_vqe` / `run_qaoa` acceptent `backend="cpu"|"gpu"` et une précision `dtype`.
- `brute_force_max_cut(n, edges)` fournit l'optimum de référence (petits graphes).

---

## États mixtes & bruit (V2)

`DensityMatrix` représente `rho` (`2^n × 2^n`) et applique des canaux via
opérateurs de Kraus.

```python
from quantum_simulator import Circuit, DensityMatrix, bit_flip_kraus

dm = DensityMatrix.from_statevector(Circuit(1).h(0).run())
dm.apply_kraus(bit_flip_kraus(0.5), [0])
print(dm.probabilities(), dm.purity())   # ~[0.5, 0.5], ~0.5
```

Canaux fournis : `bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`.
`trace()` et `purity()` pour diagnostiquer ; mesure par shots reproductible.
Mémoire en `4^n` → réservé aux petits `n`. Backend CPU/GPU.

## Réseaux de tenseurs (V2 — MPS)

`MPS` stocke l'état en `O(n · χ²)` au lieu de `O(2^n)`. Les portes 2 qubits
**adjacentes** sont appliquées par SVD avec troncature à `max_bond = χ`.

```python
from quantum_simulator import Circuit, MPS

circuit = Circuit(6).h(0)
for q in range(5):
    circuit.cnot(q, q + 1)          # GHZ, portes adjacentes
mps = MPS.from_circuit(circuit, max_bond=2)
print(mps.bond_dims(), mps.num_parameters())   # [2,2,2,2,2], petit
```

- États produit : `χ = 1`, mémoire linéaire ; GHZ : `χ = 2`, **exact**.
- `max_bond` trop petit → troncature (norme < 1) : compromis précision/mémoire.
- `to_numpy()` reconstruit le vecteur d'état (coût exponentiel, pour vérification).
- Limite : portes 2 qubits non adjacentes non gérées (insérer des SWAP ou
  utiliser `StateVector`) ; un état très intriqué exige `χ` grand (pas de miracle).

---

## Limites (à garder visibles)

| n qubits | Amplitudes | complex64 | complex128 |
|---------:|-----------:|----------:|-----------:|
| 20 | 1 048 576 | 8 Mio | 16 Mio |
| 25 | 33 554 432 | 256 Mio | 512 Mio |
| 28 | 268 435 456 | 2 Gio | 4 Gio |
| 30 | 1 073 741 824 | 8 Gio | 16 Gio |

La simulation reproduit mathématiquement l'évolution d'un système quantique ;
elle ne produit ni qubits ni intrication physiques. Un accélérateur GPU
réduirait le temps de calcul mais pas la croissance exponentielle en mémoire.

---

## Prochaines étapes (note de cadrage)

1. **QPU distant** — connecteur vers un service de QPU pour comparer simulation
   et matériel réel (S6), si accès disponible.
2. **Durcissement** — rapport de benchmark versionné (CSV/JSON), CI, doc d'API.

---

## Licence

MIT — voir [`LICENSE`](LICENSE).
