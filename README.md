# Introduction to Kokkos — Hands-on Course

Interactive Jupyter notebooks that teach Kokkos by **running real C++ on a GPU**
from inside the notebook. Built from the "Introduction to Kokkos" slides
(S. Azizi, LRZ).

Each `%%kokkos` cell is compiled and executed on a GPU; the output streams back
under the cell. The same notebooks run on two machines without changing any C++ —
that is Kokkos' performance-portability story, demonstrated live.

One **day** (~3–4 h), one notebook per module.

## Modules

| Notebook | Topic |
|---|---|
| `00_welcome_and_programming_model.ipynb` | Motivation, host/device model, the 4 abstractions (concepts only) |
| `01_install_and_first_program.ipynb` | Build & install **Kokkos**, then Hello World |
| `02_kokkos_views.ipynb` | Views, memory spaces, mirrors & `deep_copy` |
| `03_execution_patterns.ipynb` | `parallel_for`/`reduce`, Range/MDRange/Team policies, matvec ×2 |
| `04_performance_and_profiling.ipynb` | When the GPU helps; install & use **Kokkos Tools** |
| `05_kokkos_kernels.ipynb` | Install & use **Kokkos Kernels** (AXPY, GEMV, dot) |

> **Staged installs** (each library in the module that needs it, all into
> `kokkos_course/libs`): **Kokkos** in M1, **Kokkos Tools** in M4, **Kokkos
> Kernels** in M5. On Alex there is no preinstalled Kokkos — participants build it
> live. The magic links Kokkos Kernels only for cells that use it, so M1–M4 build
> against Kokkos core alone.

## Profiling

Profile any `%%kokkos` cell by naming a Kokkos Tools library:
```
%%kokkos --profile space_time_stack     # per-kernel time + memory breakdown
%%kokkos --profile kernel_timer         # per-kernel total/avg time
```
(Requires Module 4's Kokkos Tools install.)

## How the `%%kokkos` magic works

`backends/kokkos_magic.py` defines the magic and has **three interchangeable backends**,
**auto-detected** (override with `KOKKOS_COURSE_BACKEND`):

| Backend | Used for | Builds with | Runs on |
|---|---|---|---|
| `cuda_local`| **presenting on Alex** | `nvcc_wrapper` (CUDA) locally | NHR@FAU `Alex` NVIDIA A40 |
| `sycl_ssh` | **developing/testing** from a laptop | `icpx` (SYCL) over SSH | LRZ Intel-GPU nodes `sng22` / `sng21` |
| `cpu_local` | **laptop / no GPU fallback** | system `c++` (OpenMP, or Serial) | any CPU — no GPU, no cluster |

Auto-detection: NVIDIA `nvcc` present → `cuda_local`; else a live tunnel to sng →
`sycl_ssh`; else → `cpu_local`. The **install cells adapt too** (Module 1 builds the
CUDA backend if `nvcc` is found, otherwise the CPU backend), so the *same notebooks*
run unchanged on a laptop — slower (CPU), but every exercise works.

Pick the backend with the `KOKKOS_COURSE_BACKEND` environment variable
(default `sycl_ssh`), so no notebook edits are needed to switch machines.

## Running it (development — Intel GPU via SSH)

1. Open an authenticated SSH master tunnel **once** (≈8 h), entering your OTP:
   ```bash
   ssh -fNM sng22      # or: ssh -fNM sng21
   ```
2. Start Jupyter **in this directory** (so `backends/` is importable):
   ```bash
   cd kokkos_course
   jupyter lab
   ```
3. Open `00_*.ipynb`, run the setup cell (it auto-selects whichever of
   `sng22`/`sng21` has a live tunnel), then run/edit the `%%kokkos` cells.

## Running it (presentation — Alex / CUDA)

On the Alex GPU box (Jupyter running there), select the CUDA backend before
launching, then start Jupyter in this directory:
```bash
export KOKKOS_COURSE_BACKEND=cuda_local
cd kokkos_course && jupyter lab
```
**No pre-installed Kokkos is required** — participants build it *during* the
course: Kokkos in Module 1, Kokkos Tools in Module 4, Kokkos Kernels in Module 5,
all into `kokkos_course/libs/`. The only prerequisites are the toolchain (CUDA `nvcc`,
`nvc++`, `cmake`, `git`). The magic links Kokkos Kernels **only for cells that use
it**, so the early modules build against Kokkos core alone. Adjust paths in
`backends/kokkos_magic.py` (`CUDA_LOCAL`) if your install layout differs.

## For participants

- Run the **setup cell** at the top of each notebook first.
- Work top to bottom; **run every code cell**.
- Do the 🧪 **exercises** — edit the cell and re-run. Solutions are in collapsible
  `▸ Show solution` blocks.
- Output order from parallel kernels is **not** deterministic — that's expected.

## Layout

```
kokkos_course/
├── README.md
├── 00_welcome_and_first_program.ipynb
└── backends/
    └── kokkos_magic.py      # the %%kokkos magic + both backends
```
