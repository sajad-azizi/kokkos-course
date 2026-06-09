"""
kokkos_magic.py  —  the %%kokkos cell magic for the "Introduction to Kokkos" course.

Write Kokkos C++ in a notebook cell starting with `%%kokkos`; this module
compiles it and runs it on a GPU, streaming the output back under the cell.

It supports two interchangeable backends — the C++ in your cells is identical
for both (that is the whole point of Kokkos: performance portability):

  * "sycl_ssh"   — used while DEVELOPING the course on a laptop. Builds and runs
                   on the LRZ Intel-GPU nodes sng22 / sng21 over SSH (SYCL,
                   compiler icpx). Requires an open SSH master tunnel:
                       ssh -fNM sng22      (or sng21)   # enter OTP once
  * "cuda_local" — used when PRESENTING on the NHR@FAU "Alex" cluster. The
                   notebook runs ON the GPU box and builds locally with
                   nvcc_wrapper (CUDA, NVIDIA A40).

Select the backend with the KOKKOS_COURSE_BACKEND environment variable, or by
passing it to load():
       from backends.kokkos_magic import load
       load("sycl_ssh")          # or load("cuda_local"), or just load()
"""
import os
import shlex
import subprocess
from IPython.core.magic import register_cell_magic
from IPython.display import display, Markdown

# ---------------------------------------------------------------------------
# Backend configuration
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

SYCL_SSH = dict(
    name="sycl_ssh",
    hosts=["sng22", "sng21"],                       # auto-pick whichever tunnel is up
    remote_dir="kokkos_course_run",                 # under remote $HOME
    modules="/dss/dsshome1/08/di35ker/load_modules_25.sh",
    kokkos_prefix="/dss/dsshome1/08/di35ker/Project_physics/general_lib/kokkos",
    kk_prefix="/dss/dsshome1/08/di35ker/Project_physics/general_lib/kokkos-kernels",
    tools_prefix="/dss/dsshome1/08/di35ker/Project_physics/general_lib/kokkos-tools",
    device_env="ONEAPI_DEVICE_SELECTOR=level_zero:gpu",
    staging=os.path.join(_THIS_DIR, ".stage_sycl"),  # local scratch on the laptop
)

# Everything for the course is self-contained INSIDE the course folder, so it
# never collides with the participant's other course dirs (openmp/, openacc/, …).
# COURSE_ROOT is derived from this file's location (.../kokkos_course/backends),
# so it's correct no matter where the folder was unpacked or where Jupyter runs.
COURSE_ROOT = os.path.dirname(_THIS_DIR)              # the kokkos_course/ folder
LIBS = os.path.join(COURSE_ROOT, "libs")             # all Kokkos installs go here
# Export so the %%bash install cells write into the same in-folder location.
os.environ["KOKKOS_COURSE_ROOT"] = COURSE_ROOT

CUDA_LOCAL = dict(
    name="cuda_local",
    kokkos_prefix=os.path.join(LIBS, "kokkos"),
    kk_prefix=os.path.join(LIBS, "kokkos-kernels"),
    tools_prefix=os.path.join(LIBS, "kokkos-tools"),
    work=os.path.join(COURSE_ROOT, ".build"),        # build dir, inside the course
    host_compiler="nvc++",                           # nvcc host compiler used to build Kokkos
    device_env="CUDA_VISIBLE_DEVICES=0",
)

# Laptop / no-GPU fallback: build Kokkos with the OpenMP (or Serial) CPU backend
# using the system C++ compiler. Same notebooks, same C++ — runs on any machine
# (no cluster, no GPU). Used automatically when there's no GPU toolchain and no
# tunnel to the LRZ nodes.
CPU_LOCAL = dict(
    name="cpu_local",
    kokkos_prefix=os.path.join(LIBS, "kokkos"),
    kk_prefix=os.path.join(LIBS, "kokkos-kernels"),
    tools_prefix=os.path.join(LIBS, "kokkos-tools"),
    work=os.path.join(COURSE_ROOT, ".build"),
    device_env="OMP_PROC_BIND=spread OMP_PLACES=threads",  # harmless if Serial
)

_ACTIVE = None  # set by load()
_LAST_OUTPUT = {"text": ""}   # stdout of the most recent %%kokkos run


def last_output():
    """Return the captured stdout of the most recent %%kokkos run.
    Handy for parsing CSV a kernel printed, then plotting it in a Python cell."""
    return _LAST_OUTPUT["text"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _stream(cmd, **kw):
    """Run a command, streaming combined stdout/stderr live. Return exit code.
    Also stashes the full output in _LAST_OUTPUT for last_output()."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, **kw)
    _buf = []
    for line in p.stdout:
        print(line, end="")
        _buf.append(line)
    p.wait()
    _LAST_OUTPUT["text"] = "".join(_buf)
    return p.returncode


# A cell "needs kernels" only if it actually uses a Kokkos Kernels API. This lets
# the early modules build against Kokkos core alone — Kokkos Kernels is installed
# later, in its own module, so we must not require it before then.
def _needs_kernels(cell):
    return any(tok in cell for tok in
               ("KokkosBlas", "KokkosSparse", "KokkosGraph", "KokkosKernels"))


def _parse_profile(line):
    """Pull an optional `--profile <tool>` out of the %%kokkos arg line.
    Returns (tool_name_or_None, remaining_program_args)."""
    toks, tool, rest, i = line.split(), None, [], 0
    while i < len(toks):
        if toks[i] == "--profile" and i + 1 < len(toks):
            tool = toks[i + 1]; i += 2
        else:
            rest.append(toks[i]); i += 1
    return tool, " ".join(rest)


def _run_line(cfg, tool, args):
    """Shell snippet that runs ./build/app, optionally under a Kokkos Tools lib
    (KOKKOS_TOOLS_LIBS) selected by name, e.g. --profile space_time_stack."""
    if tool:
        return (f'KP=$(ls "{cfg["tools_prefix"]}"/lib*/libkp_{tool}.so 2>/dev/null | head -1)\n'
                f'[ -z "$KP" ] && echo "[profile] tool \'{tool}\' not found under '
                f'{cfg["tools_prefix"]}" >&2\n'
                f'KOKKOS_TOOLS_LIBS="$KP" {cfg["device_env"]} ./build/app {args}\n')
    return f'{cfg["device_env"]} ./build/app {args}\n'


_SYCL_CORE = """\
cmake_minimum_required(VERSION 3.18)
project(app CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)
set(KOKKOS_PREFIX "{kokkos}")
if(EXISTS "${{KOKKOS_PREFIX}}/lib64")
  set(KOKKOS_LIBDIR "${{KOKKOS_PREFIX}}/lib64")
else()
  set(KOKKOS_LIBDIR "${{KOKKOS_PREFIX}}/lib")
endif()
add_executable(app app.cpp)
target_include_directories(app PRIVATE "${{KOKKOS_PREFIX}}/include")
target_link_directories(app PRIVATE "${{KOKKOS_LIBDIR}}")
target_link_libraries(app PRIVATE kokkoscontainers kokkoscore)
target_compile_options(app PRIVATE -fsycl -O3)
target_link_options(app PRIVATE -fsycl -Wl,-rpath,${{KOKKOS_LIBDIR}})
"""

_SYCL_FULL = """\
cmake_minimum_required(VERSION 3.18)
project(app CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)
set(KOKKOS_PREFIX "{kokkos}")
set(KK_PREFIX "{kk}")
foreach(P KOKKOS KK)
  if(EXISTS "${{${{P}}_PREFIX}}/lib64")
    set(${{P}}_LIBDIR "${{${{P}}_PREFIX}}/lib64")
  else()
    set(${{P}}_LIBDIR "${{${{P}}_PREFIX}}/lib")
  endif()
endforeach()
add_executable(app app.cpp)
target_include_directories(app PRIVATE "${{KOKKOS_PREFIX}}/include" "${{KK_PREFIX}}/include")
target_link_directories(app PRIVATE "${{KOKKOS_LIBDIR}}" "${{KK_LIBDIR}}")
target_link_libraries(app PRIVATE
  kokkoskernels kokkosalgorithms kokkoscontainers kokkoscore kokkossimd)
target_compile_options(app PRIVATE -fsycl -O3)
target_link_options(app PRIVATE -fsycl -Wl,-rpath,${{KOKKOS_LIBDIR}}:${{KK_LIBDIR}})
"""

_CUDA_CORE = """\
cmake_minimum_required(VERSION 3.18)
project(app CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)
find_package(Kokkos REQUIRED)
add_executable(app app.cpp)
target_link_libraries(app Kokkos::kokkos)
"""

_CUDA_FULL = """\
cmake_minimum_required(VERSION 3.18)
project(app CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)
find_package(Kokkos REQUIRED)
find_package(KokkosKernels REQUIRED)
add_executable(app app.cpp)
target_link_libraries(app Kokkos::kokkos Kokkos::kokkoskernels)
"""


# ---------------------------------------------------------------------------
# Backend: sycl_ssh  (build & run on sng22/sng21 over SSH)
# ---------------------------------------------------------------------------
def _pick_host(cfg):
    for h in cfg["hosts"]:
        if subprocess.run(["ssh", "-O", "check", h],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return h
    return None


def _run_sycl_ssh(cfg, cell, args):
    host = _pick_host(cfg)
    if host is None:
        print("❌ No SSH master tunnel to", " or ".join(cfg["hosts"]),
              "\n   Open one first, e.g.:  ssh -fNM", cfg["hosts"][0], " (enter your OTP)")
        return
    stage = cfg["staging"]
    os.makedirs(os.path.join(stage, "src"), exist_ok=True)
    with open(os.path.join(stage, "src", "app.cpp"), "w") as f:
        f.write(cell)
    with open(os.path.join(stage, "src", "CMakeLists.txt"), "w") as f:
        tmpl = _SYCL_FULL if _needs_kernels(cell) else _SYCL_CORE
        f.write(tmpl.format(kokkos=cfg["kokkos_prefix"], kk=cfg["kk_prefix"]))

    rd = cfg["remote_dir"]
    # ensure the remote target exists (macOS rsync has no --mkpath)
    subprocess.run(["ssh", host, f"mkdir -p {rd}/src"], check=True)
    subprocess.run(["rsync", "-az", "--delete",
                    os.path.join(stage, "src") + "/",
                    f"{host}:{rd}/src/"], check=True)
    tool, args = _parse_profile(args)
    remote = (
        "set -e\n"
        f"source {cfg['modules']} >/dev/null 2>&1 || true\n"
        f"cd $HOME/{rd}\n"
        "cmake -B build -S src -DCMAKE_CXX_COMPILER=icpx >/dev/null\n"
        "cmake --build build -j >/dev/null\n"
        'echo ">>> running on $(hostname)  [SYCL / Intel GPU]"\n'
        + _run_line(cfg, tool, args)
    )
    # Pass the whole script as ONE quoted arg, or ssh re-splits it across the
    # remote shell and `bash -lc` ends up running just `set` (dumps the env).
    _stream(["ssh", host, "bash -lc " + shlex.quote(remote)])


# ---------------------------------------------------------------------------
# Backend: cuda_local  (build & run locally on the Alex GPU box)
# ---------------------------------------------------------------------------
def _run_cuda_local(cfg, cell, args):
    work = cfg["work"]
    os.makedirs(os.path.join(work, "src"), exist_ok=True)
    with open(os.path.join(work, "src", "app.cpp"), "w") as f:
        f.write(cell)
    tool, args = _parse_profile(args)
    needs = _needs_kernels(cell)
    with open(os.path.join(work, "src", "CMakeLists.txt"), "w") as f:
        f.write(_CUDA_FULL if needs else _CUDA_CORE)
    nvcc_w = os.path.join(cfg["kokkos_prefix"], "bin", "nvcc_wrapper")
    kk_root = f'-DKokkosKernels_ROOT="{cfg["kk_prefix"]}" ' if needs else ""
    script = (
        "set -e\n"
        f"export NVCC_WRAPPER_DEFAULT_COMPILER={cfg['host_compiler']}\n"
        f'cd "{work}"\n'
        f'cmake -B build -S src -DCMAKE_CXX_COMPILER="{nvcc_w}" '
        f'-DKokkos_ROOT="{cfg["kokkos_prefix"]}" {kk_root}>/dev/null\n'
        "cmake --build build -j 2 >/dev/null\n"
        'echo ">>> running on $(hostname)  [CUDA / NVIDIA GPU]"\n'
        + _run_line(cfg, tool, args)
    )
    _stream(["bash", "-lc", script])


# ---------------------------------------------------------------------------
# Backend: cpu_local  (build & run locally on the CPU — laptop fallback)
# ---------------------------------------------------------------------------
def _run_cpu_local(cfg, cell, args):
    work = cfg["work"]
    os.makedirs(os.path.join(work, "src"), exist_ok=True)
    with open(os.path.join(work, "src", "app.cpp"), "w") as f:
        f.write(cell)
    tool, args = _parse_profile(args)
    needs = _needs_kernels(cell)
    # The CMakeLists is backend-agnostic (find_package(Kokkos)); the installed
    # Kokkos config carries whatever backend it was built with (OpenMP/Serial).
    with open(os.path.join(work, "src", "CMakeLists.txt"), "w") as f:
        f.write(_CUDA_FULL if needs else _CUDA_CORE)
    kk_root = f'-DKokkosKernels_ROOT="{cfg["kk_prefix"]}" ' if needs else ""
    script = (
        "set -e\n"
        f'cd "{work}"\n'
        f'cmake -B build -S src -DKokkos_ROOT="{cfg["kokkos_prefix"]}" {kk_root}>/dev/null\n'
        "cmake --build build -j 4 >/dev/null\n"
        'echo ">>> running on $(hostname)  [CPU / OpenMP-or-Serial]"\n'
        + _run_line(cfg, tool, args)          # device_env is the OMP_* hints (no GPU selector)
    )
    _stream(["bash", "-lc", script])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _auto_backend():
    """Pick a sensible default backend for wherever we're running:
      - NVIDIA GPU / nvcc present  -> cuda_local  (e.g. the Alex box)
      - a live SSH tunnel to the LRZ Intel nodes -> sycl_ssh  (course dev)
      - otherwise -> cpu_local  (any laptop, no GPU / no cluster needed)."""
    import shutil
    if shutil.which("nvcc") or shutil.which("nvidia-smi"):
        return "cuda_local"
    if _pick_host(SYCL_SSH) is not None:
        return "sycl_ssh"
    return "cpu_local"


def load(backend=None):
    """Register the %%kokkos magic for the chosen backend and print status.

    Backend resolution order: explicit arg > $KOKKOS_COURSE_BACKEND > auto-detect.
    """
    global _ACTIVE
    backend = backend or os.environ.get("KOKKOS_COURSE_BACKEND") or _auto_backend()
    _ACTIVE = {"sycl_ssh": SYCL_SSH, "cuda_local": CUDA_LOCAL, "cpu_local": CPU_LOCAL}.get(backend)
    if _ACTIVE is None:
        raise ValueError(f"unknown backend {backend!r}; "
                         "use 'sycl_ssh', 'cuda_local', or 'cpu_local'")

    @register_cell_magic
    def kokkos(line, cell):
        """Compile the cell's Kokkos C++ and run it (GPU or CPU, per backend)."""
        if _ACTIVE["name"] == "sycl_ssh":
            _run_sycl_ssh(_ACTIVE, cell, line)
        elif _ACTIVE["name"] == "cuda_local":
            _run_cuda_local(_ACTIVE, cell, line)
        else:
            _run_cpu_local(_ACTIVE, cell, line)

    # status line
    host = subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip()
    if _ACTIVE["name"] == "sycl_ssh":
        h = _pick_host(_ACTIVE)
        where = f"sng (tunnel up: **{h}**)" if h else \
                "**no tunnel** — run `ssh -fNM sng22` (or sng21) first"
        msg = f"✅ `%%kokkos` ready — backend **sycl_ssh** → {where}"
    elif _ACTIVE["name"] == "cuda_local":
        msg = (f"✅ `%%kokkos` ready — backend **cuda_local** (NVIDIA GPU) → builds on **{host}**  \n"
               f"📁 course libraries install into `{LIBS}`")
    else:
        msg = (f"✅ `%%kokkos` ready — backend **cpu_local** (CPU, OpenMP/Serial) → builds on **{host}**  \n"
               f"💻 no GPU needed; 📁 course libraries install into `{LIBS}`")
    display(Markdown(msg))
