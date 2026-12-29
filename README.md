<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# gpu-rootba

Bundle adjustment on consumer GPUs without FP64 device code. It refines cameras and points from
UW BAL files, COLMAP models and Nerfstudio / gsplat `transforms.json` files, with a Huber or an L2
loss, and judges every result with an FP64 oracle on the host. MIT license.

## Architecture

- **Float2 state.** ABI v2 takes and returns FP64 arrays; the device holds the state in Float2
  (double-single: the sum of two FP32 numbers).
- **Clean device code.** All 38/38 `sm_86` kernels compile to 0 `.f64` PTX instructions, 0 B of
  stack and 0 B of register spills. `benchmarks/verify_package_regression.py` checks this.
- **Hybrid Schur complement.** Up to 512 cameras (C <= 512) the reduced camera matrix S is dense
  and explicit; for C > 512 it is applied matrix-free.
- **Host fallback.** A C++ library with the same ABI runs without a GPU. Its timings say nothing
  about a GPU.

## Install

You need Python 3.12 or later, NumPy 2 and a C++20 compiler (`g++`). The CUDA toolkit is optional.
In a checkout:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install .
python -m gpu_rootba.pkg_cli doctor   # reports compiler, toolkit, GPU and ABI
```

Wheels and source distributions carry the C++ and CUDA sources, not compiled libraries. Each solver
command compiles the library that it needs, so the compiler must be present where you run it:

- `--backend host`, the default, uses `g++` and runs without a GPU.
- `--backend cuda` **solves on the GPU**. It uses `nvcc`, from `PATH` or `/usr/local/cuda/bin`,
  which must support `sm_86`, `sm_89` and `sm_120`.

To compile only once, build the libraries with CMake and pass one with `--library`, which then
determines the backend:

```bash
cmake -S native/rootba_cuda -B build -DROOTBA_OPT_LEVEL=2   # an integer from 0 to 3
cmake --build build --parallel
```

This gives `build/librootba_host_v2.so` and, if CMake finds a CUDA compiler,
`build/librootba_cuda_v4.so`.

## Quickstart

### UW BAL

```bash
python -m gpu_rootba.pkg_cli solve-bal problem.txt --output-state refined.txt \
    --loss huber --backend cuda --max-lm-steps 60 --pcg-tolerance 0.01
```

`--sanitize-mode filter_invalid_cameras` drops corrupted cameras instead of failing.

All solver commands take these options:

- `--backend host` or `cuda`, as above.
- `--max-lm-steps`: the limit on Levenberg-Marquardt steps, 60 by default.
- `--pcg-tolerance`: the tolerance of the inner PCG solver, below 1 and 0.01 by default.
- `--initial-damping`: 0.001 by default.

### COLMAP, binary or text

```bash
python -m gpu_rootba.pkg_cli solve-colmap sparse/0 --output-dir refined \
    --output-format binary
```

The input format is detected; `--output-format text` writes text.

### Nerfstudio / gsplat `transforms.json`

A `transforms.json` has poses but **no 3D tracks, and bundle adjustment needs them**. Give either
the COLMAP model of the same images or a JSON file with the arrays `points`, `observations`,
`camera_index` and `point_index`:

```bash
python -m gpu_rootba.pkg_cli solve-nerfstudio transforms.json \
    --colmap-model sparse/0 --output-transforms refined.json     # or --tracks-json tracks.json
```

## Reproduce and verify

In a checkout, after `pip install . "pytest>=8.0"`:

```bash
python benchmarks/repro_bal_vs_ceres.py                              # smoke test on the host
python benchmarks/repro_bal_vs_ceres.py --backend cuda problem.txt   # your BAL files, your GPU
python benchmarks/verify_package_regression.py                       # PTX, spills, FP64 parity
python -B -m pytest -p no:cacheprovider                              # the test suite
```

Neither script downloads anything or runs Ceres. The first names the backend of each timing and
prints the recorded table separately. The second exits with 0 for a pass, 1 for a violation, 2 for
an error and 3 (`TOOLKIT_ABSENT`) without `nvcc`, as the device code is then unchecked.

## Recorded results: RTX 3090 against Ceres 2.2.0

Measured on an RTX 3090 (`sm_86`) with driver 580.82.09 and nvcc 13.0.88. The table
is the output of `render_markdown_summary()`. F is the objective, `0.5 * sum(rho(|r|^2))`, from the
host FP64 oracle. A negative gap means that the engine reached the lower F.

| Scene | Cameras/points/observations | Loss | Engine total / solve (ms) | Engine F | Ceres run | Ceres (ms) | Ceres F | Gap to Ceres | Ceres note | GPU peak VRAM (MB) |
| - | - | - | - | - | - | - | - | - | - | - |
| Ladybug-49 | 49/7776/31843 | Huber | 81.8 / 73.3 | 7648.54 | IS | 1836.3 | 7648.58 | -5.2e-06 | within 1e-4 | 11.4 |
| Ladybug-49 | 49/7776/31843 | Huber | 81.8 / 73.3 | 7648.54 | CUDA | 2837.9 | n/a | n/a | not recorded | 11.4 |
| Ladybug-49 | 49/7776/31843 | L2 | 39.0 / 33.8 | 13345.43 | CUDA | 1249.9 | 13344.26 | +8.8e-05 | within 1e-4 | 11.4 |
| Ladybug-138 | 138/19878/85217 | Huber | 159.2 / 143.4 | 33170.61 | CUDA | 4321.6 | 33276.18 | -3.2e-03 | higher † | 35.1 |
| Ladybug-138 | 138/19878/85217 | L2 | 73.9 / 63.1 | 59375.31 | CUDA | 5103.0 | 59526.20 | -2.5e-03 | higher † | 35.1 |
| Trafalgar-257 | 257/65132/225911 | Huber | 1309.6 / 1287.8 | 66211.59 | CUDA | 5049.4 | 66898.62 | -1.0e-02 | higher † | 96.9 |
| Trafalgar-257 | 257/65132/225911 | L2 | 999.7 / 974.7 | 96474.18 | CUDA | 17368.3 | 96656.05 | -1.9e-03 | higher † | 96.9 |
| Dubrovnik-356 | 356/226730/1255268 | Huber | 1159.6 / 959.2 | 347426.9 | CUDA | 130860.3 | 347746.8 | -9.2e-04 | higher † | 482.9 |
| Dubrovnik-356 | 356/226730/1255268 | L2 | 1580.5 / 1377.4 | 492224.7 | CUDA | 56917.7 | 493929.8 | -3.5e-03 | higher † | 482.9 |
| Ladybug-1723 | 1723/156502/678718 | Huber | 1029.5 / 984.6 | 258380.6 | IS | 107904.1 | 258973.9 | -2.3e-03 | higher † | 130.1 |
| Ladybug-1723 | 1723/156502/678718 | L2 | 330.5 / 287.8 | 381395.4 | IS | 48814.9 | 381705.9 | -8.1e-04 | higher † | 130.1 |
| Venice-1778-sanitized | 1774/991839/4990556 | Huber | 4829.6 / 4484.4 | 1156710 | IS | 227494.1 | 1216650 | -4.9e-02 | higher † | 934.6 |
| Venice-1778-sanitized | 1774/991839/4990556 | L2 | 11726.5 / 11414.6 | 1568687 | IS | 221145.0 | 9577844 | -8.4e-01 | higher † | 934.6 |

The Ceres runs were bounded in time and iterations, and several ended in NO_CONVERGENCE or at their iteration limit (30-51 iterations). The record does not say which; runs marked † stopped more than 1e-4 above the engine. Ceres times are times to stop, not to convergence.

"IS" is iterative Schur and "CUDA" is the CUDA backend of Ceres.

## Scope and limits

- **Parity is a tolerance.** Results are held to within 1e-4 relative of the host FP64 oracle; they
  are not bit-identical to FP64. On Ladybug-49 with L2, the engine ends 8.8e-5 relative *above*
  Ceres.
- **Lower is not optimal.** Where Ceres stopped higher, the table does not show what a longer Ceres
  run would reach, so do not read the times as speedups to equal quality.
- **Memory.** GPU peak VRAM was 11.4-934.6 MB. Ceres uses host memory (RSS), a different
  quantity that this record does not contain; no ratio of the two is claimed.
- **Coverage.** Recorded measurements cover 6 canonical UW BAL scenes out of the full 97-scene BAL corpus.
- **Venice-1778** was solved without 4 corrupted cameras (|f| > 2e11), which leaves 1774.
