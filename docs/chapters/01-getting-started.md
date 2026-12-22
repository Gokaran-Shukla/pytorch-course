# Chapter 1 — Getting started with PyTorch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Describe what PyTorch is (a tensor library, an automatic-differentiation engine and a neural-network toolkit) and place its core modules and the wider ecosystem on a map.
    2. Install PyTorch correctly for CPU, NVIDIA CUDA, AMD ROCm or Apple MPS, with pip, uv or conda, on a laptop or on a shared cluster, and diagnose the common installation failures.
    3. Verify an installation from Python and write device-agnostic code that runs unchanged on CPU and GPU.
    4. Explain the eager, define-by-run execution model, and roughly what happens between a Python call such as `a @ b` and the machine code that runs.
    5. Build, train, evaluate, save and reload a first model, and explain every line of the canonical training loop.
    6. Read the official documentation and the source code efficiently: signatures, keyword-only arguments, `out=`, in-place conventions, notes and warnings.
    7. Control threads and random seeds so that small CPU experiments are reproducible.

**Prerequisites:** Comfortable Python (functions, classes, lists, dictionaries), basic NumPy, and first-year calculus and linear algebra. No prior deep-learning experience is assumed.

---

## 1.1 What PyTorch is, and why it looks the way it does

PyTorch is three things stacked on top of each other.

1. **A tensor library.** A *tensor* is an $n$-dimensional array of numbers of one type (for example 32-bit floats) living on one device (CPU memory, a CUDA GPU, an Apple GPU...). PyTorch provides hundreds of fast operations on tensors: arithmetic, linear algebra, reductions, FFTs, random sampling, indexing. In this role it is very close to NumPy, with the important addition that the same code can run on accelerators.
2. **An automatic-differentiation (autodiff) engine.** If you mark a tensor with `requires_grad=True`, PyTorch records every operation applied to it and can later compute exact derivatives of any scalar result with respect to it, by the chain rule run backwards (reverse-mode automatic differentiation). This is `torch.autograd`, the subject of [Chapter 4](04-autograd-basics.md) and [Chapter 5](05-autograd-advanced.md).
3. **A deep-learning toolkit.** On top of tensors and autograd sit `torch.nn` (layers, losses, containers), `torch.optim` (optimizers and learning-rate schedules), `torch.utils.data` (datasets and loaders), and the performance and deployment stack (`torch.compile`, `torch.distributed`, `torch.export`, quantization).

A one-line summary that we will refine throughout the course:

$$
\text{PyTorch} \;=\; \underbrace{\text{NumPy-like tensors}}_{\text{on any device}} \;+\; \underbrace{\text{reverse-mode autodiff}}_{\text{recorded on the fly}} \;+\; \underbrace{\text{nn, optim, data, compile, distributed}}_{\text{batteries}}.
$$

### A short history, because it explains the design

- **Torch (2002–2017)** was a scientific-computing framework written in C with a Lua front end. Its tensor library (TH, THC for CUDA) became the low-level core of PyTorch.
- **PyTorch 0.1 (2017)** put a Python front end on that core and, crucially, used a *define-by-run* autodiff design inspired by Chainer and autograd: the computational graph is built while your Python code runs, instead of being declared in advance as in the TensorFlow 1.x "define-and-run" style. Debugging became "add a `print`".
- **PyTorch 1.0 (2018)** merged Caffe2's production backend and introduced TorchScript for deployment. The C++ core was reorganised into **ATen** ("A Tensor library") and **c10** (core abstractions: devices, dtypes, the dispatcher).
- **PyTorch 2.0 (2023)** kept the eager, Pythonic programming model but added `torch.compile`, which captures Python code into graphs (TorchDynamo), and compiles them (TorchInductor, often generating Triton kernels on GPUs). This is the subject of [Chapter 23](23-performance.md). The 2.x series has since added `torch.export`, FSDP2, `torch.library` custom operators, and many numerical improvements.
- Since 2022 PyTorch has been governed by the PyTorch Foundation under the Linux Foundation, with many companies and universities contributing.

The design principles that follow from this history, and that you will meet in every chapter:

- **Python first.** Models are ordinary Python classes; control flow is ordinary Python `if`/`for`/`while`. Nothing needs to be "compiled" before you can run it.
- **Eager by default.** Each operation executes when the Python line executes (on CPU), or is *queued* for execution (on CUDA). You can inspect any intermediate result.
- **Explicit over implicit.** You move data between devices yourself (`x.to("cuda")`), you zero gradients yourself, you write your own training loop. Frameworks built on PyTorch (Lightning, Hugging Face Accelerate, etc.) add automation, but the core stays explicit.
- **Performance through specialization, not magic.** Fast kernels exist for each (operation, device, dtype, layout) combination; the *dispatcher* picks the right one. Compilation (`torch.compile`) is opt-in.

!!! note "Why not just NumPy, JAX or TensorFlow?"
    NumPy has no autodiff and no GPU support. JAX has excellent autodiff and compilation but a *functional* programming model (pure functions, explicit random keys, immutable arrays); PyTorch offers that style too through `torch.func` ([Chapter 5](05-autograd-advanced.md)) but defaults to mutable, object-oriented code. TensorFlow 2 moved to eager execution as well; in research, PyTorch has been the dominant framework in papers for years, which matters because reimplementing papers is a core skill ([Chapter 31](31-research-engineering.md)). Knowing PyTorch deeply makes the others easy to learn.

---

## 1.2 The ecosystem: a map

When people say "PyTorch" they may mean the core `torch` package or the whole ecosystem around it. Here is the map we will use.

### The core package `torch`

| Module | What it contains | Where in this course |
|---|---|---|
| `torch` | Tensor type, creation functions, math, reductions, random numbers | Chapters [2](02-tensors-basics.md), [3](03-tensors-advanced.md), [6](06-numerics-linalg.md) |
| `torch.autograd` | Reverse-mode autodiff engine, `Function`, `grad`, anomaly detection | Chapters [4](04-autograd-basics.md), [5](05-autograd-advanced.md) |
| `torch.func` | Functional transforms: `grad`, `vmap`, `jacrev`, `jacfwd`, `jvp`, `vjp`, `functional_call` | [Chapter 5](05-autograd-advanced.md) |
| `torch.linalg`, `torch.fft`, `torch.special` | Linear algebra, Fourier transforms, special functions | [Chapter 6](06-numerics-linalg.md) |
| `torch.nn` | `Module`, layers (`Linear`, `Conv2d`, `LSTM`, `MultiheadAttention`...), losses, containers, init | Chapters [7](07-nn-module.md), [8](08-losses-optimizers.md), [11](11-init-norm-regularization.md) |
| `torch.nn.functional` (`F`) | Stateless versions of layers and losses (`F.relu`, `F.cross_entropy`, `F.conv2d`...) | throughout |
| `torch.optim` | SGD, Adam, AdamW, ..., and `lr_scheduler` | [Chapter 8](08-losses-optimizers.md) |
| `torch.utils.data` | `Dataset`, `DataLoader`, samplers | [Chapter 9](09-data-pipelines.md) |
| `torch.compile`, `torch._dynamo`, `torch._inductor` | Graph capture and compilation | [Chapter 23](23-performance.md) |
| `torch.amp` | Automatic mixed precision (`autocast`, `GradScaler`) | [Chapter 23](23-performance.md) |
| `torch.distributed` | Process groups, collectives, DDP, FSDP | [Chapter 24](24-distributed-training.md) |
| `torch.library`, `torch.utils.cpp_extension` | Custom operators, C++/CUDA extensions | [Chapter 25](25-custom-ops-extensions.md) |
| `torch.export`, `torch.onnx`, `torch.ao.quantization` | Export and deployment | [Chapter 26](26-deployment.md) |
| `torch.profiler`, `torch.autograd.detect_anomaly` | Profiling and debugging | [Chapter 12](12-debugging-profiling.md) |
| `torch.cuda`, `torch.mps`, `torch.backends` | Device-specific controls and flags | this chapter, [Chapter 23](23-performance.md) |

### Domain and companion libraries

- **torchvision** (images: datasets, transforms, pretrained models such as ResNet and ViT), **torchaudio** (audio). Older `torchtext` is deprecated; text work now usually uses tokenizers from elsewhere or your own ([Chapter 16](16-language-models.md)).
- **Higher-level training frameworks:** PyTorch Lightning, Hugging Face `transformers`/`accelerate`, fastai, Ignite. They wrap the training loop that we write by hand in [Chapter 10](10-training-loop.md).
- **Science:** PyTorch Geometric and DGL (graphs), e3nn (equivariant networks), TorchANI, SchNetPack, NequIP/Allegro, MACE (interatomic potentials), BoTorch/GPyTorch (Bayesian optimization, Gaussian processes), torchdiffeq (neural ODEs), DeepXDE (PINNs), NetKet-style ideas for neural quantum states. In Part V we build simplified versions of several of these in pure PyTorch so that you understand what they do.
- **Performance and deployment:** Triton (GPU kernel language), ONNX Runtime, TensorRT, ExecuTorch (on-device), TorchServe-style servers.

!!! tip "A rule of thumb for this course"
    We use only `torch` itself (plus NumPy/SciPy/Matplotlib) in runnable code. When we mention `torchvision` or other libraries, the code is marked as not executed. This keeps every example runnable on a laptop CPU with no downloads, and it forces us to understand what the libraries do internally.

### Exploring the package from Python

The quickest way to see what is available is to ask Python itself.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

print("version:", torch.__version__.split("+")[0])
# A few core sub-modules and whether they are importable as attributes
for name in ["autograd", "nn", "optim", "linalg", "fft", "special",
             "func", "distributed", "utils", "profiler", "amp"]:
    print(f"torch.{name:12s} present: {hasattr(torch, name)}")

# How many public layer classes does torch.nn expose?
layers = [n for n in dir(nn) if isinstance(getattr(nn, n), type)
          and issubclass(getattr(nn, n), nn.Module)]
print("nn.Module subclasses in torch.nn:", len(layers) > 100)
print("examples:", [n for n in layers if n in ("Linear", "Conv2d", "LSTM", "Transformer")])
print("F.relu is a function:", callable(F.relu), "| nn.ReLU is a class:", isinstance(nn.ReLU, type))
```

**What you should see.** A version string starting with `2.` (we strip any `+cpu`/`+cu...` suffix), `present: True` for every sub-module, `nn.Module subclasses in torch.nn: True` (there are well over a hundred layer classes), the examples `['Conv2d', 'LSTM', 'Linear', 'Transformer']` in alphabetical order (because `dir` sorts names), and `F.relu is a function: True | nn.ReLU is a class: True`. The last line is a first glimpse of a pattern you will see everywhere: almost every layer exists twice, as a stateless *function* in `torch.nn.functional` and as a stateful *module* class in `torch.nn`.

---

## 1.3 Installing PyTorch

Installation is the first place where people lose hours, so we go through it carefully. The authoritative source is always the selector on the "Get Started" page of pytorch.org, which prints the exact command for your platform; what follows explains *why* those commands look the way they do so that you can debug them.

### 1.3.1 The one fact that explains most installation problems

A PyTorch build is compiled against **one accelerator stack**: CPU only, a specific CUDA version (for example CUDA 12.x), a specific ROCm version, or Apple's Metal (MPS, included in the macOS builds). On Linux and Windows the pip "wheels" for CUDA **bundle the CUDA runtime libraries** (cuBLAS, cuDNN, NCCL...) as dependency packages. That means:

- You do **not** need to install the CUDA *toolkit* to *use* PyTorch on an NVIDIA GPU. You need a sufficiently new NVIDIA **driver** only. The driver is backward compatible: a driver that supports CUDA 12.8 runs wheels built for CUDA 12.1 or 12.6.
- You **do** need the CUDA toolkit (`nvcc`) if you compile your own CUDA extensions ([Chapter 25](25-custom-ops-extensions.md)), and then its version should match `torch.version.cuda` closely.
- If you install the wrong wheel (for example the CPU wheel on a GPU machine), everything "works" but `torch.cuda.is_available()` returns `False`.

### 1.3.2 Isolated environments first

Never install into the system Python. Use a virtual environment so that each project has its own PyTorch version.

```bash
# Option 1: the standard library venv
python3 -m venv ~/venvs/torch
source ~/venvs/torch/bin/activate
python -m pip install --upgrade pip

# Option 2: uv (a fast pip/venv replacement)
uv venv ~/venvs/torch && source ~/venvs/torch/bin/activate

# Option 3: conda/mamba environment (useful on clusters and for non-Python deps)
conda create -n torch python=3.12 -y
conda activate torch
```

### 1.3.3 pip (recommended)

PyTorch publishes wheels on its own package index, one index per accelerator variant. The default PyPI package is a CUDA build on Linux and a CPU build on Windows; on macOS it includes MPS support.

```bash
# CPU only (smallest download; laptops, CI machines, login nodes)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU, CUDA 12.x build (pick the variant the selector shows, e.g. cu126, cu128)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# AMD GPU on Linux (ROCm build; variant name like rocm6.x)
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# Apple Silicon (M-series): the default wheel already contains MPS support
pip install torch

# Companion libraries must come from the SAME index / matching version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

!!! warning "Matching versions of companion libraries"
    `torchvision` and `torchaudio` are compiled against a specific `torch` version. Installing `torchvision` later from plain PyPI can silently pull in a *different* `torch` (for example replacing your CUDA build with another one). Install them together, from the same index, or pin exact versions in a `requirements.txt` / lock file.

### 1.3.4 conda

The `pytorch` conda channel stopped receiving new releases in the 2.x series; the official recommendation is now pip (inside a conda environment if you like). Community-maintained builds are available on the `conda-forge` channel. A practical recipe on clusters:

```bash
conda create -n torch python=3.12 -y
conda activate torch
# use conda for the interpreter and non-Python libraries...
conda install -c conda-forge numpy scipy matplotlib jupyterlab -y
# ...and pip for torch itself
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Mixing conda and pip is fine if you follow one rule: install conda packages first, then pip packages, and do not later `conda install` something that depends on `pytorch` (conda would try to install its own copy).

### 1.3.5 Apple Silicon (MPS)

On M-series Macs the GPU is exposed as the `"mps"` device (Metal Performance Shaders). Most operations are supported; a few fall back or raise `NotImplementedError`. Setting the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` makes unsupported operations fall back to the CPU (slow, but it runs). `float64` is not supported on MPS, which matters for scientific code: keep double-precision computations on the CPU.

### 1.3.6 HPC clusters

On a shared Linux cluster with a job scheduler such as SLURM, the recurring issues are:

1. **Compute nodes often have no internet access.** Create the environment on a login node (or build a container image) and make sure it lives on a shared file system visible from compute nodes.
2. **Home quotas are small.** PyTorch CUDA wheels plus their CUDA libraries take several gigabytes. Point `pip`'s cache and the environment to a project or scratch area (`pip install --cache-dir /scratch/$USER/pipcache ...`, or `PIP_CACHE_DIR`).
3. **Login nodes have no GPUs.** `torch.cuda.is_available()` is `False` on a login node even with a correct CUDA build. Test inside an interactive GPU job.
4. **Environment modules.** Clusters provide `module load cuda/...`; for *using* the pip wheels you usually do **not** need it (the wheel bundles CUDA), and loading a mismatched module can even cause library conflicts via `LD_LIBRARY_PATH`. You need it to compile extensions.
5. **Threads.** On a node shared with other jobs, set the number of CPU threads to what you requested (`OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`), or PyTorch will try to use every core it sees.

A minimal job script for checking a GPU allocation:

```bash
#!/bin/bash
#SBATCH --job-name=torch-check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
source ~/venvs/torch/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Clusters, containers and CUDA versions are covered in depth in [Appendix C](../appendices/c-gpu-cluster-setup.md).

### 1.3.7 Common installation failures and their fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is `False` on a GPU machine | CPU wheel installed; or no GPU in this job/node; or driver too old | `print(torch.version.cuda)`: `None` means CPU build, reinstall from a `cu*` index; check `nvidia-smi` |
| `RuntimeError: ... CUDA driver version is insufficient` | Driver older than the wheel's CUDA | Use a wheel for an older CUDA, or update the driver |
| `ImportError: libcudnn...` or symbol errors | `LD_LIBRARY_PATH` points to a conflicting CUDA/cuDNN | Unset or clean `LD_LIBRARY_PATH`; do not `module load` a different cuDNN |
| `No matching distribution found for torch` | Python version too new/old for available wheels, or 32-bit Python | Use a supported Python 3 version (64-bit) |
| `torchvision` import error about operators | `torch` and `torchvision` versions mismatch | Reinstall both together from the same index |
| Disk quota exceeded during install | Wheels plus cache too large for home | Use `--cache-dir` on scratch, `--no-cache-dir`, or install in a project directory |

---

## 1.4 Verifying your installation and choosing a device

After installing, run a short diagnostic. The following block is safe on any machine: it only *queries* availability.

```python
import platform
import torch

print("python  :", platform.python_version().split(".")[0], "(major version)")
print("torch   :", torch.__version__.startswith("2."))
print("cuda build   :", torch.version.cuda is not None)
print("cuda usable  :", torch.cuda.is_available())
mps = getattr(torch.backends, "mps", None)
print("mps usable   :", bool(mps and mps.is_available()))
print("default dtype:", torch.get_default_dtype())

def pick_device() -> torch.device:
    """The standard device-selection idiom."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = pick_device()
x = torch.ones(3, device=device)
print("tensor lives on:", x.device.type, "| sum =", x.sum().item())
```

**What you should see** on the CPU machine used to build this course: `python  : 3 (major version)`, `torch   : True`, `cuda build   : True` (the build happens to be a CUDA build) but `cuda usable  : False` (no GPU visible), `mps usable   : False`, `default dtype: torch.float32`, and `tensor lives on: cpu | sum = 3.0`. On your machine the `cuda` lines may differ, which is exactly the point of the diagnostic: *being a CUDA build* and *having a usable GPU* are two different facts.

A more detailed report comes from `torch.__config__.show()` (compiler, BLAS library, OpenMP, CUDA/cuDNN versions) and `torch.__config__.parallel_info()` (threading). On a GPU machine you would add:

```python
# gpu-only
import torch
print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0))          # memory, SM count, compute capability
print(torch.backends.cudnn.version(), torch.backends.cudnn.is_available())
free, total = torch.cuda.mem_get_info()
print(f"free {free/2**30:.1f} GiB of {total/2**30:.1f} GiB")
```

PyTorch also ships a command-line environment collector that prints everything a bug report needs:

```bash
python -m torch.utils.collect_env
```

### Devices in one paragraph

Every tensor has a `device`. Operations require their tensor inputs to be on the same device (with the exception of zero-dimensional CPU tensors, which may be combined with CUDA tensors). Moving data is explicit: `x.to(device)`, `x.cuda()`, `x.cpu()`. Models are moved with `model.to(device)`, which moves their parameters and buffers in place. Devices are covered in detail in [Chapter 2](02-tensors-basics.md); for now the idiom above is enough: pick a device once, create or move everything onto it.

!!! warning "The classic first error"
    `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` means you moved the model but not the data (or vice versa). The fix is always to move both to the same device. The error is also raised for `mps` and `cpu` mixtures.

---

## 1.5 The mental model: eager execution and define-by-run

### 1.5.1 Eager execution

In PyTorch, writing `c = a @ b` *performs* the matrix product when that line runs (on CPU), and `c` holds the result. There is no separate "graph-building" phase. This is called **eager execution**, and it means:

- You can `print` any intermediate value, set breakpoints with `pdb`/`breakpoint()`, and use Python's normal debugging tools.
- Python control flow just works: a loop that runs a data-dependent number of times, an `if` that depends on a tensor value, recursion over a tree.
- The cost is *Python overhead* per operation (on the order of microseconds). For large tensors this is negligible; for many tiny operations it dominates, which is one reason `torch.compile` exists.

### 1.5.2 Define-by-run autodiff

When a tensor that requires gradients takes part in an operation, PyTorch records, *at the moment the operation runs*, a node in a graph: which function produced the result (`grad_fn`) and which inputs it depends on. The graph therefore reflects exactly the operations that actually executed, including only the branch of an `if` that was taken.

```python
import torch

torch.manual_seed(0)
w = torch.tensor(2.0, requires_grad=True)

def f(x, w):
    # Data-dependent Python control flow: the graph records only what runs.
    y = x
    steps = 0
    while y.abs() < 10:
        y = y * w
        steps += 1
    if y > 0:
        return y.sqrt(), steps
    return -y, steps

out, steps = f(torch.tensor(1.5), w)
print("steps taken:", steps)
print("out =", round(out.item(), 4))
print("out.grad_fn:", type(out.grad_fn).__name__)
out.backward()
print("d out / d w =", round(w.grad.item(), 4))
```

**What you should see.** `steps taken: 3` (because $1.5 \to 3 \to 6 \to 12$ and $12 \ge 10$ stops the loop), `out = 3.4641` ($\sqrt{12}$), `out.grad_fn: SqrtBackward0`, and `d out / d w = 2.5981`. Check the derivative by hand: $\text{out} = \sqrt{1.5\,w^3} = \sqrt{1.5}\,w^{3/2}$, so $\partial\,\text{out}/\partial w = \tfrac{3}{2}\sqrt{1.5}\,w^{1/2} = 1.5 \times 1.2247 \times 1.4142 = 2.598$. The loop ran three times, so the graph contains exactly three multiplications followed by a square root. With a different input the loop might run a different number of times, and the graph would be different. That is define-by-run.

### 1.5.3 Synchronous on CPU, asynchronous on GPU

On the CPU, an operation returns after its result has been computed. On CUDA devices, PyTorch *enqueues* the kernel on a CUDA stream and returns immediately; the GPU works in the background while Python continues. The result tensor is a handle to memory that will be filled. Anything that needs the actual value on the host (`.item()`, `print`, `.cpu()`, `.tolist()`, a Python `if` on a tensor) forces a **synchronization**: Python waits for the GPU. This has two practical consequences:

1. **Timing GPU code naively is wrong.** `time.time()` around a CUDA operation measures only the launch. Call `torch.cuda.synchronize()` before reading the clock, or use `torch.utils.benchmark` ([Chapter 23](23-performance.md)).
2. **Hidden synchronizations slow training.** Calling `loss.item()` every iteration forces a sync each step; log every *N* steps instead.

```python
# gpu-only
import time, torch
a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")
t0 = time.perf_counter(); c = a @ b; t1 = time.perf_counter()
print("launch only:", t1 - t0)                      # tiny: the kernel is only queued
torch.cuda.synchronize(); t2 = time.perf_counter()
print("launch + compute:", t2 - t0)                 # the real time
```

On the CPU the same measurement is honest, because CPU operations are synchronous:

```python
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(2)
n = 512
a, b = torch.randn(n, n), torch.randn(n, n)
_ = a @ b                                  # warm-up (first call can be slower)
reps = 10
t0 = time.perf_counter()
for _ in range(reps):
    c = a @ b
dt = (time.perf_counter() - t0) / reps
gflops = 2 * n**3 / dt / 1e9               # a matmul costs ~2 n^3 floating-point operations
print(f"result shape: {tuple(c.shape)}, dtype: {c.dtype}")
print("GFLOP/s is positive:", gflops > 0)
```

**What you should see.** `result shape: (512, 512), dtype: torch.float32` and `GFLOP/s is positive: True`. We print only a boolean because the actual rate depends on your machine (on a modern laptop core expect tens of GFLOP/s per thread). The formula $2n^3$ counts one multiply and one add for each of the $n^2$ output entries times $n$ terms. Benchmarking is treated properly in [Chapter 23](23-performance.md).

---

## 1.6 Under the hood: from a Python call to a kernel

You do not need to know the internals to use PyTorch, but a rough picture prevents a lot of confusion later (about dtypes, devices, autograd, in-place operations and compilation). When you write `torch.add(a, b)`:

1. **Python binding.** `torch.add` is a C++ function exposed to Python. Its arguments are parsed against a *schema* such as `add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`. Every operator in PyTorch has such a schema; the full list lives in the source file `native_functions.yaml`.
2. **The dispatcher.** The call goes to the **c10 dispatcher**, which looks at the *dispatch keys* of the inputs: is any input on CUDA? Does any input require grad (Autograd key)? Is autocast active? Is a tensor subclass or a functorch transform involved? The keys are processed in priority order. For a CPU tensor that requires grad, the Autograd kernel runs first: it records a `grad_fn` node, then "redispatches" to the next key.
3. **The backend kernel.** Eventually the CPU (or CUDA, or MPS) kernel for `add` runs. On CPU it is typically a vectorized loop (using SIMD instructions) parallelized with OpenMP over threads; linear algebra calls an optimized BLAS library such as MKL or OpenBLAS; convolutions may use oneDNN. On CUDA, it launches a GPU kernel, or calls cuBLAS/cuDNN.
4. **The result** is a new `Tensor` object: a small C++ struct (`TensorImpl`) holding sizes, strides, dtype, device and a pointer to a reference-counted **storage** (the actual bytes). Views share storage ([Chapter 3](03-tensors-advanced.md)).

You can see a little of this from Python:

```python
import torch

a = torch.ones(2, 3, requires_grad=True)
b = torch.full((2, 3), 2.0)
c = torch.add(a, b, alpha=10)          # c = a + 10 * b
print(c)
print("grad_fn:", c.grad_fn.name())
print("schema-like doc line:", torch.add.__doc__.strip().splitlines()[0])
print("aten op:", torch.ops.aten.add.Tensor)
d = torch.ops.aten.add.Tensor(a, b, alpha=10)   # calling the ATen operator directly
print("same result:", torch.equal(c, d))
```

**What you should see.** A tensor of 21s with `grad_fn=<AddBackward0>` in its printout (because `1 + 10*2 = 21` and `a` requires grad), `grad_fn: AddBackward0`, the first line of the docstring `add(input, other, *, alpha=1, out=None) -> Tensor`, the ATen operator overload printed as `aten.add.Tensor`, and `same result: True`. `torch.ops.aten` exposes the raw operator library; you will meet it again when writing custom operators ([Chapter 25](25-custom-ops-extensions.md)) and when reading `torch.compile` graphs ([Chapter 23](23-performance.md)).

!!! note "Why this matters in practice"
    - *dtype and device errors* come from step 2/3: no kernel exists for that combination, or inputs disagree.
    - *Autograd* is "just" a dispatch key that wraps the computation and records `grad_fn`; inside `torch.no_grad()` that key is skipped, which is why inference is cheaper ([Chapter 4](04-autograd-basics.md)).
    - *In-place operations* (`add_`) mutate the storage that other tensors may share, which interacts with autograd's saved tensors ([Chapter 3](03-tensors-advanced.md)).
    - *`torch.compile`* intercepts Python bytecode and records the same ATen operations into a graph, then generates fused kernels ([Chapter 23](23-performance.md)).

---

## 1.7 The three pillars in thirty lines: tensors, autograd, gradient descent

Before using `nn.Module` and `torch.optim`, we fit a model with nothing but tensors and autograd. This exposes the full mechanism that the higher-level tools automate.

**Problem.** Data are generated from $y = 3x - 2 + \varepsilon$ with Gaussian noise $\varepsilon \sim \mathcal{N}(0, 0.1^2)$. We fit $\hat y = w x + b$ by minimizing the mean squared error

$$
L(w, b) = \frac{1}{N}\sum_{i=1}^{N} (w x_i + b - y_i)^2 ,
$$

whose gradient is

$$
\frac{\partial L}{\partial w} = \frac{2}{N}\sum_i (w x_i + b - y_i)\,x_i, \qquad
\frac{\partial L}{\partial b} = \frac{2}{N}\sum_i (w x_i + b - y_i).
$$

Gradient descent updates $w \leftarrow w - \eta\,\partial L/\partial w$ and $b \leftarrow b - \eta\,\partial L/\partial b$ with a learning rate $\eta$.

```python
import torch

torch.manual_seed(0)
N = 200
x = torch.rand(N) * 4 - 2                         # inputs uniform in [-2, 2)
y = 3 * x - 2 + 0.1 * torch.randn(N)              # noisy targets

w = torch.zeros((), requires_grad=True)           # 0-dim tensors (scalars)
b = torch.zeros((), requires_grad=True)
lr = 0.1

for step in range(201):
    y_hat = w * x + b                             # forward: builds a graph
    loss = ((y_hat - y) ** 2).mean()
    loss.backward()                               # fills w.grad and b.grad
    with torch.no_grad():                         # the update itself must not be recorded
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_()                                # gradients ACCUMULATE: reset them
    b.grad.zero_()
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}  w {w.item():.4f}  b {b.item():.4f}")

# Closed-form least squares for comparison
X = torch.stack([x, torch.ones(N)], dim=1)
sol = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze()
print("least squares: w = %.4f, b = %.4f" % (sol[0].item(), sol[1].item()))
```

**What you should see.**

```text
step   0  loss 17.4459  w 0.8500  b -0.4647
step  50  loss 0.0111  w 3.0047  b -2.0079
step 100  loss 0.0111  w 3.0047  b -2.0079
step 150  loss 0.0111  w 3.0047  b -2.0079
step 200  loss 0.0111  w 3.0047  b -2.0079
least squares: w = 3.0047, b = -2.0079
```

The loss falls from about 17 to about 0.0111, which is the noise variance ($0.1^2 = 0.01$) as it should be, and gradient descent converges to the same $(w, b)$ as the closed-form least-squares solution. Note that the printed `w` and `b` at step 0 are *after* the first update (we print after updating).

Read the loop again; every line encodes a rule you must remember:

| Line | Rule |
|---|---|
| `requires_grad=True` | Only tensors marked this way get gradients. Parameters are leaves of the graph. |
| `loss.backward()` | Runs reverse-mode autodiff from a **scalar**; stores $\partial L/\partial w$ in `w.grad`. |
| `with torch.no_grad():` | The parameter update is not part of the model; recording it would grow the graph forever and in-place updates of a leaf that requires grad are forbidden outside `no_grad`. |
| `w -= lr * w.grad` | An *in-place* update keeps `w` the same object (a leaf). `w = w - lr*w.grad` would create a new non-leaf tensor and break the next iteration. |
| `w.grad.zero_()` | `.grad` **accumulates** across `backward` calls (useful for gradient accumulation, [Chapter 10](10-training-loop.md)); you must reset it. |
| `loss.item()` | Converts a one-element tensor to a Python number (and on GPU forces a synchronization). |

!!! warning "The three bugs everybody writes once"
    1. Forgetting to zero gradients: the effective gradient becomes the sum over all past steps and training diverges or behaves strangely.
    2. Updating parameters outside `torch.no_grad()`: `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.`
    3. Writing `w = w - lr * w.grad`: after this line `w` is no longer a leaf, `w.grad` is `None` at the next step (with a warning about accessing `.grad` of a non-leaf), and you get `TypeError`/`AttributeError` errors.

---

## 1.8 Your first real model: `nn.Module`, an optimizer and the training loop

The same pattern scales to any model once we let `torch.nn` hold the parameters and `torch.optim` do the update. We classify points of two interleaved spirals, a classic non-linearly-separable toy problem, with a small multilayer perceptron (MLP).

### 1.8.1 The data

We generate the data with tensor operations (no downloads). Each spiral arm is $r(t) = t$, $\theta(t) = t + \text{offset}$, with a little noise.

### 1.8.2 The model

An MLP with two hidden layers of width 64 and a `Tanh` non-linearity:

$$
\mathbf{h}_1 = \tanh(W_1 \mathbf{x} + \mathbf{b}_1),\quad
\mathbf{h}_2 = \tanh(W_2 \mathbf{h}_1 + \mathbf{b}_2),\quad
\mathbf{z} = W_3 \mathbf{h}_2 + \mathbf{b}_3 \in \mathbb{R}^2 .
$$

The output $\mathbf{z}$ holds two *logits*; the predicted class probabilities are $\mathrm{softmax}(\mathbf{z})$, and the loss is the cross-entropy $-\log \mathrm{softmax}(\mathbf{z})_{y}$, which `nn.CrossEntropyLoss` computes directly from logits in a numerically stable way ([Chapter 8](08-losses-optimizers.md)).

### 1.8.3 The canonical training loop

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)

def make_spirals(n_per_class=300, noise=0.15):
    t = torch.sqrt(torch.rand(n_per_class)) * 3 * math.pi   # radius/angle parameter
    xs, ys = [], []
    for label, offset in enumerate([0.0, math.pi]):
        r = t
        x = torch.stack([r * torch.cos(t + offset), r * torch.sin(t + offset)], dim=1)
        xs.append(x + noise * torch.randn_like(x))
        ys.append(torch.full((n_per_class,), label, dtype=torch.long))
    X, Y = torch.cat(xs), torch.cat(ys)
    perm = torch.randperm(len(X))
    return X[perm] / (3 * math.pi), Y[perm]                 # scale inputs to about [-1, 1]

X, Y = make_spirals()
n_train = 480
X_tr, Y_tr, X_te, Y_te = X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]

class MLP(nn.Module):
    def __init__(self, d_in=2, width=64, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, n_classes),
        )
    def forward(self, x):
        return self.net(x)

model = MLP()
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
print("parameters:", sum(p.numel() for p in model.parameters()))

def accuracy(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()

batch = 64
for epoch in range(201):
    model.train()                                   # training mode (matters for dropout/batchnorm)
    perm = torch.randperm(n_train)
    for i in range(0, n_train, batch):
        idx = perm[i:i + batch]
        logits = model(X_tr[idx])                   # 1. forward
        loss = loss_fn(logits, Y_tr[idx])           # 2. loss
        opt.zero_grad()                             # 3. clear old gradients
        loss.backward()                             # 4. backward
        opt.step()                                  # 5. update
    if epoch % 100 == 0:
        model.eval()                                # evaluation mode
        with torch.no_grad():                       # no graph needed for evaluation
            tr = accuracy(model(X_tr), Y_tr)
            te = accuracy(model(X_te), Y_te)
        print(f"epoch {epoch:3d}  last-batch loss {loss.item():.3f}  train acc {tr:.3f}  test acc {te:.3f}")
```

**What you should see.**

```text
parameters: 4482
epoch   0  last-batch loss 0.677  train acc 0.615  test acc 0.558
epoch 100  last-batch loss 0.004  train acc 1.000  test acc 0.983
epoch 200  last-batch loss 0.002  train acc 1.000  test acc 0.983
```

The parameter count is $(2\cdot64+64) + (64\cdot64+64) + (64\cdot2+2) = 192 + 4160 + 130 = 4482$. After the first epoch the network is barely better than chance; by epoch 100 it separates the spirals almost perfectly on held-out points. The training loss going to essentially zero while test accuracy stays below 1 is a first glimpse of overfitting, which regularization ([Chapter 11](11-init-norm-regularization.md)) addresses.

### 1.8.4 Anatomy of the loop

The five numbered lines are the heart of almost every PyTorch program you will ever read:

1. **Forward.** `model(x)` calls `model.__call__`, which runs registered hooks and then your `forward` method. Never call `model.forward(x)` directly: you would bypass hooks ([Chapter 7](07-nn-module.md)).
2. **Loss.** A scalar tensor that is the root of the graph.
3. **`opt.zero_grad()`.** Resets the `.grad` of every parameter the optimizer manages. By default (since PyTorch 2.0) it sets them to `None` rather than filling with zeros, which saves memory and a kernel launch. Calling it *before* `backward` (as here) or *after* `step` are both correct; calling it between `backward` and `step` is a bug.
4. **`loss.backward()`.** Computes $\partial L/\partial\theta$ for every leaf parameter $\theta$ and *frees the graph* (so you cannot call it twice without `retain_graph=True`, [Chapter 4](04-autograd-basics.md)).
5. **`opt.step()`.** Applies the update rule (here Adam) using each parameter's `.grad`. Optimizers are dissected and written from scratch in [Chapter 8](08-losses-optimizers.md).

Around the loop, `model.train()` / `model.eval()` switch the behaviour of layers such as dropout and batch normalization; they do **not** turn off gradient tracking. `torch.no_grad()` (or the stricter `torch.inference_mode()`) turns off graph recording; it does **not** change layer behaviour. For evaluation you normally want both.

!!! tip "Where the rest of the course picks this up"
    Mini-batching by hand with `randperm` is fine for tensors in memory; `DataLoader` generalises it ([Chapter 9](09-data-pipelines.md)). Logging, checkpointing, early stopping and a reusable `Trainer` class come in [Chapter 10](10-training-loop.md).

---

## 1.9 Saving, loading and a device-agnostic script template

### 1.9.1 Saving and loading weights

The recommended way to persist a model is to save its **`state_dict`** (an ordered dictionary from parameter/buffer names to tensors), not the model object itself. Loading requires constructing the same architecture and calling `load_state_dict`.

```python
import io
import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
sd = model.state_dict()
print("keys:", list(sd.keys()))
print("shapes:", [tuple(v.shape) for v in sd.values()])

buf = io.BytesIO()                       # an in-memory "file"; use a path like "model.pt" in practice
torch.save({"model": sd, "epoch": 7}, buf)
buf.seek(0)
ckpt = torch.load(buf, weights_only=True)    # safe loading: tensors and plain containers only

clone = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))   # same architecture, new random weights
result = clone.load_state_dict(ckpt["model"])
print("load result:", result)
x = torch.randn(3, 4)
print("identical outputs:", torch.equal(model(x), clone(x)), "| epoch:", ckpt["epoch"])
```

**What you should see.** `keys: ['0.weight', '0.bias', '2.weight', '2.bias']` (index 1 is the `ReLU`, which has no parameters), `shapes: [(8, 4), (8,), (1, 8), (1,)]` (a `Linear(in, out)` stores its weight as `(out, in)`), `load result: <All keys matched successfully>`, and `identical outputs: True | epoch: 7`.

!!! warning "`torch.load` and pickle security"
    `torch.save` uses Python's pickle format. Unpickling arbitrary files can execute arbitrary code. Since PyTorch 2.6 `torch.load` defaults to `weights_only=True`, which only allows tensors, primitive types and a whitelist of safe classes. Keep that default; only pass `weights_only=False` for files you created yourself. Never load a checkpoint from an untrusted source with `weights_only=False`.

When loading a checkpoint saved on a GPU into a CPU-only machine, pass `map_location="cpu"`. Full checkpointing (optimizer state, schedulers, RNG states, resuming) is in [Chapter 10](10-training-loop.md); export formats for deployment are in [Chapter 26](26-deployment.md).

### 1.9.2 A device-agnostic script template

The following skeleton is worth memorising. It runs unchanged on a laptop, a GPU workstation, a Mac or a cluster node.

```python
import argparse
import torch
import torch.nn as nn

def get_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = get_device(args.device)

    # data created directly on the target device (avoids a host->device copy)
    x = torch.linspace(-1, 1, 256, device=device).unsqueeze(1)
    y = torch.sin(3 * x)

    model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(args.epochs):
        loss = nn.functional.mse_loss(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print(f"device={device.type} final loss={loss.item():.5f}")

if __name__ == "__main__":
    main(["--epochs", "300"])      # in a real script: main() reads sys.argv
```

**What you should see.** `device=cpu final loss=0.00530` on a CPU-only machine (the last digits can differ slightly between machines and PyTorch builds; more epochs would push the loss lower still). Three habits are encoded here: choose the device once; create data *on* the device (`device=` argument of factory functions) or move it there once; move the model with `.to(device)` **before** constructing the optimizer (the optimizer holds references to the parameter tensors, and `Module.to` moves parameters in place, so the order matters less than it used to, but constructing the optimizer last is the safe convention).

---

## 1.10 How to read the PyTorch documentation (and the source)

The documentation at `pytorch.org/docs` is large. Knowing its structure saves time.

### 1.10.1 The layout of the docs

- **Notes** (e.g. "Autograd mechanics", "Broadcasting semantics", "CUDA semantics", "Reproducibility", "Numerical accuracy", "Serialization semantics"): conceptual pages that explain *behaviour*. Read these; they answer most "why does PyTorch do X" questions.
- **Python API reference**: one page per module (`torch`, `torch.Tensor`, `torch.nn`, `torch.nn.functional`, `torch.optim`...). Each function has a signature, a description, argument list, and usually examples.
- **Tutorials** (a separate site) and **recipes**: task-oriented walkthroughs.
- **Developer notes / the wiki on GitHub**: internals such as the dispatcher and the codegen.
- Docs are **versioned**: the URL contains `stable` or a version number (`/docs/2.5/`). When an example does not work, check that you are reading the docs for your installed version.

### 1.10.2 How to read a signature

Take

```text
torch.sum(input, dim, keepdim=False, *, dtype=None) -> Tensor
```

- `input`, `dim` are positional-or-keyword; `keepdim` has a default.
- The bare `*` means **everything after it is keyword-only**: you must write `dtype=torch.float64`, not pass it positionally.
- Many functions accept `out=`: a pre-allocated tensor to write the result into. It saves an allocation but is incompatible with autograd for inputs requiring gradients, and rarely needed in modern code.
- Many functions exist in three forms: `torch.add(a, b)` (function), `a.add(b)` (method), `a.add_(b)` (**in-place**, trailing underscore). The in-place form mutates `a` and returns it.
- Arguments named `input` in `torch.*` functions become `self` in the method form.

### 1.10.3 Getting docs and source from Python

```python
import inspect
import torch
import torch.nn as nn

print(torch.sum.__doc__.strip().splitlines()[0])                   # first line of the docstring
print("Linear signature:", inspect.signature(nn.Linear.__init__))
src = inspect.getsource(nn.Linear.forward)                          # Python-level source is available
print(src.strip().splitlines()[-1].strip())
print("add_ is in-place method:", hasattr(torch.Tensor, "add_"), "| torch.add_ exists:", hasattr(torch, "add_"))
x = torch.tensor([1.0, 2.0])
y = x.add_(1)
print("x after add_:", x.tolist(), "| y is x:", y is x)
```

**What you should see.**

```text
sum(input, *, dtype=None) -> Tensor
Linear signature: (self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None) -> None
return F.linear(input, self.weight, self.bias)
add_ is in-place method: True | torch.add_ exists: False
x after add_: [2.0, 3.0] | y is x: True
```

The first docstring line shows the overload without `dim`; the docstring continues with the `dim`/`keepdim` overload. `nn.Linear.forward` is a one-liner that calls the functional `F.linear`: many modules are thin wrappers around functions, and reading their Python source is the fastest way to learn what they do. Operators implemented in C++ (`torch.add`) have no Python source; for those, the schema in `native_functions.yaml` and the kernel files in `aten/src/ATen/native/` on GitHub are the reference. Note that in-place variants exist mostly as *methods* (`Tensor.add_`), not as `torch.add_`.

### 1.10.4 A strategy for learning an unfamiliar function

1. Read the docstring and the example.
2. Run it on a tiny input whose answer you can compute by hand.
3. Check shapes, dtype and device of the output, and whether the output shares memory with the input ([Chapter 3](03-tensors-advanced.md)).
4. Check what happens at edge cases: empty tensors, integer dtypes, `NaN`, negative dims.
5. If it is a module, read its `forward` source.
6. Search the GitHub issues for the function name plus the error message.

!!! tip "Deprecation and warnings"
    PyTorch is conservative about breaking changes, but deprecated arguments raise `UserWarning` or `FutureWarning` for a few releases before removal. Treat warnings as bugs during development: run with `python -W error::UserWarning` occasionally, or `warnings.simplefilter("error")` in tests ([Chapter 31](31-research-engineering.md)).

---

## 1.11 Threads, seeds and reproducible small experiments

### 1.11.1 CPU threads

PyTorch parallelizes CPU operations with an intra-op thread pool (OpenMP or its native pool). By default it uses as many threads as physical cores. On shared machines (and when running several experiments at once) you should limit it:

- `torch.set_num_threads(k)` inside Python (intra-op parallelism), or the environment variable `OMP_NUM_THREADS=k` set *before* Python starts.
- `torch.set_num_interop_threads(k)` controls parallelism *between* independent operations (rarely needed; must be called before any parallel work).
- Oversubscription (more threads than cores across all processes) makes everything slower, not faster. In data loaders with worker processes, each worker should use one thread ([Chapter 9](09-data-pipelines.md)).

### 1.11.2 Random seeds

All PyTorch random functions draw from a global generator (one for the CPU and one per GPU). `torch.manual_seed(s)` seeds all of them. For complete reproducibility of a script you usually also seed Python's `random` and NumPy, and on GPUs you may need deterministic algorithms:

```python
import random
import numpy as np
import torch

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)            # CPU and all CUDA devices

seed_everything(42)
a = torch.randn(3)
seed_everything(42)
b = torch.randn(3)
print("same after reseeding:", torch.equal(a, b))

g = torch.Generator().manual_seed(123)  # a private generator: does not disturb the global stream
c = torch.randn(3, generator=g)
g2 = torch.Generator().manual_seed(123)
print("private generators agree:", torch.equal(c, torch.randn(3, generator=g2)))

torch.use_deterministic_algorithms(True)   # raise an error if a nondeterministic kernel would be used
print("deterministic mode:", torch.are_deterministic_algorithms_enabled())
torch.use_deterministic_algorithms(False)
print("threads (intra-op) >= 1:", torch.get_num_threads() >= 1)
```

**What you should see.** `same after reseeding: True`, `private generators agree: True`, `deterministic mode: True`, and `threads (intra-op) >= 1: True`. Bitwise reproducibility across *different* hardware, PyTorch versions or thread counts is **not** guaranteed: floating-point addition is not associative, so a parallel reduction with a different number of threads can round differently. The full story (generators, CUDA determinism flags, `CUBLAS_WORKSPACE_CONFIG`, data loader workers) is in [Chapter 6](06-numerics-linalg.md) and [Chapter 10](10-training-loop.md).

!!! warning "Seeding is not a substitute for statistics"
    A result that holds for seed 0 but not for seeds 1–4 is not a result. Report means and spreads over several seeds ([Chapter 31](31-research-engineering.md)).

### 1.11.3 Where to write PyTorch code

- **Jupyter notebooks** are ideal for exploration and plotting. Restart the kernel often: stale variables (an old model, a tensor that still requires grad) cause confusing bugs.
- **Scripts and packages** are the right home for anything you will run more than twice, on a cluster, or with several seeds. Put reusable code in a package (`src/yourproject/`), experiments in scripts with command-line arguments, and tests in `tests/` ([Chapter 31](31-research-engineering.md)).
- **Debuggers.** `breakpoint()` works in the middle of a forward pass because execution is eager. Inspect `x.shape`, `x.dtype`, `x.device`, `x.requires_grad` and `x.grad_fn` first: most bugs are one of those five.

---

## 1.12 Worked examples

### Worked example 1.1 — Recovering the parameters of a damped oscillator

A physicist's first use of PyTorch is often parameter estimation: we have a model with a few physical parameters and noisy measurements, and we want the parameters. Here a signal follows a damped oscillation

$$
x(t) = A\,e^{-\gamma t}\cos(\omega t),
$$

with true values $A = 1.0$, $\gamma = 0.3$, $\omega = 2.0$. We observe it at 100 times with noise, and fit $(A, \gamma, \omega)$ by minimizing the mean squared error with Adam. Because PyTorch differentiates the model automatically, we never write $\partial x/\partial\omega$ by hand.

```python
import torch

torch.manual_seed(0)
t = torch.linspace(0, 10, 100)
A_true, g_true, w_true = 1.0, 0.3, 2.0
x_obs = A_true * torch.exp(-g_true * t) * torch.cos(w_true * t) + 0.02 * torch.randn(100)

# Parameters, with a reasonable initial guess (frequency close to the truth: see the note below)
params = torch.tensor([0.5, 0.1, 1.8], requires_grad=True)   # A, gamma, omega
opt = torch.optim.Adam([params], lr=0.02)

def model(t, p):
    A, g, w = p
    return A * torch.exp(-g * t) * torch.cos(w * t)

for it in range(1501):
    loss = ((model(t, params) - x_obs) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 500 == 0:
        A, g, w = params.tolist()
        print(f"iter {it:4d}  loss {loss.item():.5f}  A {A:.3f}  gamma {g:.3f}  omega {w:.3f}")
```

**What you should see.**

```text
iter    0  loss 0.03698  A 0.480  gamma 0.120  omega 1.820
iter  500  loss 0.00041  A 0.987  gamma 0.292  omega 2.001
iter 1000  loss 0.00041  A 0.987  gamma 0.292  omega 2.001
iter 1500  loss 0.00041  A 0.987  gamma 0.292  omega 2.001
```

The fit converges to $A \approx 0.987$, $\gamma \approx 0.292$, $\omega \approx 2.001$, within noise of the truth, and the final loss $\approx 4.1\times10^{-4}$ is close to the noise variance $0.02^2 = 4\times10^{-4}$. (The printed parameters at iteration 0 are already after one Adam step of size about `lr` = 0.02 per parameter.)

!!! note "Non-convexity in one line"
    Start the frequency at, say, $\omega = 1.0$ and the fit can lock onto a wrong local minimum: the loss as a function of $\omega$ oscillates. Gradient-based fitting finds *a* local minimum near the initial guess. In practice one initializes from a physically motivated estimate (here, the peak of a Fourier transform, [Chapter 6](06-numerics-linalg.md)) or uses several restarts.

### Worked example 1.2 — Checking autograd against a hand-derived gradient

Trust, but verify. For logistic regression with weights $\mathbf{w}$, inputs $X\in\mathbb{R}^{N\times d}$ and labels $y_i\in\{0,1\}$, the mean binary cross-entropy is

$$
L(\mathbf{w}) = -\frac{1}{N}\sum_i \big[y_i \log\sigma(z_i) + (1-y_i)\log(1-\sigma(z_i))\big],\quad z_i = \mathbf{x}_i^\top\mathbf{w},
$$

and since $\sigma'(z) = \sigma(z)(1-\sigma(z))$, the gradient simplifies to $\nabla L = \frac{1}{N}X^\top(\sigma(X\mathbf{w}) - \mathbf{y})$. We compare this formula with autograd, in double precision so that the comparison is tight.

```python
import torch

torch.manual_seed(1)
N, d = 50, 3
X = torch.randn(N, d, dtype=torch.float64)
y = (torch.rand(N, dtype=torch.float64) < 0.5).to(torch.float64)
w = torch.randn(d, dtype=torch.float64, requires_grad=True)

z = X @ w
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)   # stable version of the formula above
loss.backward()

with torch.no_grad():
    manual = X.T @ (torch.sigmoid(X @ w) - y) / N
print("autograd:", [round(v, 6) for v in w.grad.tolist()])
print("manual  :", [round(v, 6) for v in manual.tolist()])
print("max abs difference:", (w.grad - manual).abs().max().item())
```

**What you should see.** The two gradient vectors agree to all printed digits, (`[0.185638, 0.086845, 0.231583]`), and the maximum absolute difference is at the level of $10^{-17}$ (`2.7755575615628914e-17` on the course machine; the exact tiny number depends on rounding order). This "derive, implement, compare" habit is how you test custom layers; [Chapter 5](05-autograd-advanced.md) automates it with `torch.autograd.gradcheck`.

### Worked example 1.3 — The effect of the learning rate

The learning rate is the single most important hyperparameter of gradient descent. For the quadratic $L(\theta) = \tfrac12 \lambda \theta^2$ the update is $\theta \leftarrow \theta - \eta\lambda\theta = (1-\eta\lambda)\theta$, which converges if and only if $|1-\eta\lambda| < 1$, that is $0 < \eta < 2/\lambda$. For a general loss, $\lambda$ is replaced by the largest eigenvalue of the Hessian (the *sharpness*). We verify the threshold numerically for $\lambda = 4$, where the critical learning rate is $0.5$.

```python
import torch

lam = 4.0
for lr in [0.1, 0.25, 0.45, 0.5, 0.55]:
    theta = torch.tensor(1.0, requires_grad=True)
    for _ in range(50):
        loss = 0.5 * lam * theta ** 2
        loss.backward()
        with torch.no_grad():
            theta -= lr * theta.grad
        theta.grad = None
    print(f"lr={lr:<5} factor |1-lr*lam|={abs(1 - lr*lam):.2f}  theta after 50 steps = {theta.item():.3e}")
```

**What you should see.**

```text
lr=0.1   factor |1-lr*lam|=0.60  theta after 50 steps = 8.083e-12
lr=0.25  factor |1-lr*lam|=0.00  theta after 50 steps = 0.000e+00
lr=0.45  factor |1-lr*lam|=0.80  theta after 50 steps = 1.427e-05
lr=0.5   factor |1-lr*lam|=1.00  theta after 50 steps = 1.000e+00
lr=0.55  factor |1-lr*lam|=1.20  theta after 50 steps = 9.100e+03
```

At $\eta = 1/\lambda = 0.25$ one step lands exactly on the minimum; at $\eta = 0.45$ the iterate oscillates in sign but shrinks by $0.8$ per step ($0.8^{50}\approx1.4\times10^{-5}$); at exactly $0.5$ it oscillates forever between $\pm1$; above it diverges as $1.2^{50}\approx 9100$. Setting `theta.grad = None` instead of `zero_()` is equivalent here and is what `optimizer.zero_grad()` does by default. Learning-rate schedules and adaptive optimizers that cope with unknown curvature are in [Chapter 8](08-losses-optimizers.md).

---

## 1.13 Exercises with full solutions

Difficulty: ★ easy, ★★ medium, ★★★ hard. Try each exercise before opening the solution.

### Exercise 1.1 ★ — An environment report

Write a function `env_report()` that returns a dictionary with the keys `torch_major` (the major version as an `int`), `cuda_build` (bool), `cuda_available` (bool), `mps_available` (bool), `default_dtype` (string) and `threads` (int). Print it.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def env_report() -> dict:
    mps = getattr(torch.backends, "mps", None)
    return {
        "torch_major": int(torch.__version__.split(".")[0]),
        "cuda_build": torch.version.cuda is not None,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(mps is not None and mps.is_available()),
        "default_dtype": str(torch.get_default_dtype()),
        "threads": torch.get_num_threads(),
    }

rep = env_report()
for k, v in rep.items():
    print(f"{k:15s} {v!r}" if k != "threads" else f"{k:15s} >=1: {v >= 1}")
```

Line by line: `torch.__version__` is a string such as `"2.x.y+cpu"`; splitting on `"."` and taking the first piece gives the major version. `torch.version.cuda` is the CUDA version the binary was *compiled* with, or `None` for CPU builds. `torch.cuda.is_available()` checks for a usable driver and device *now*. `torch.backends.mps` exists on all platforms in recent versions, but we use `getattr` defensively. We print the thread count as a boolean because it differs between machines. On the course machine the output is `torch_major 2`, `cuda_build True`, `cuda_available False`, `mps_available False`, `default_dtype 'torch.float32'`, `threads >=1: True`.

</details>

### Exercise 1.2 ★ — Sums with tensors

Using a single tensor expression (no Python loop), compute $\sum_{k=1}^{100} k^2$ and compare it with the formula $n(n+1)(2n+1)/6$. Then do the same in `float16` and explain any discrepancy.

<details markdown="1"><summary>Solution</summary>

```python
import torch

n = 100
k = torch.arange(1, n + 1)                 # int64 tensor 1..100 (end is exclusive)
s = (k ** 2).sum()
print("int64 sum:", s.item(), "| formula:", n * (n + 1) * (2 * n + 1) // 6)

k16 = k.to(torch.float16)
s16 = (k16 ** 2).sum()
print("float16 sum:", s16.item(), "| dtype:", s16.dtype)
print("float16 can represent 338350 exactly?", torch.tensor(338350.0).to(torch.float16).item())
```

`torch.arange(1, n+1)` produces integers $1..n$ (the end point is excluded, as in Python's `range`). With integer arithmetic the result is exactly `338350`, matching the formula. In `float16` the largest finite value is 65504, so the sum overflows to `inf`, and even the conversion of 338350 to `float16` gives `inf`. The output is `float16 sum: inf | dtype: torch.float16`, and the last line prints `inf`. Lesson: dtype matters; half precision has a tiny range and only about 3 decimal digits ([Chapter 2](02-tensors-basics.md), [Chapter 6](06-numerics-linalg.md)).

</details>

### Exercise 1.3 ★ — A derivative with autograd

Compute $f'(2)$ for $f(x) = x^3\sin x$ with autograd and compare with the analytic derivative $f'(x) = 3x^2\sin x + x^3\cos x$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
f = x ** 3 * torch.sin(x)
f.backward()
analytic = 3 * 2.0**2 * torch.sin(torch.tensor(2.0, dtype=torch.float64)) + 2.0**3 * torch.cos(torch.tensor(2.0, dtype=torch.float64))
print(f"autograd {x.grad.item():.12f}")
print(f"analytic {analytic.item():.12f}")
```

We create `x` as a 0-dimensional double tensor with `requires_grad=True`, build $f$ from differentiable operations, and call `backward()` on the scalar `f`. Autograd applies the product rule and chain rule exactly (not by finite differences), so both lines print `7.582394429531` (to 12 decimals). Using `float64` makes the agreement visible to many digits.

</details>

### Exercise 1.4 ★ — Find the bug

The loop below is supposed to fit $y = 2x$ but behaves badly. Explain why, fix it, and show the difference.

```python
# no-check
w = torch.zeros((), requires_grad=True)
for step in range(30):
    loss = ((w * x - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= 0.3 * w.grad
```

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
x = torch.randn(100)
y = 2 * x

def fit(zero_grads: bool) -> float:
    w = torch.zeros((), requires_grad=True)
    for step in range(30):
        loss = ((w * x - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= 0.3 * w.grad
        if zero_grads:
            w.grad.zero_()
    return w.item()

print("without zeroing:", round(fit(False), 4))
print("with zeroing   :", round(fit(True), 4))
```

The gradient is never reset, so at step $k$ the update uses the *sum* of all gradients so far. This acts like a heavy, undamped momentum: `w` overshoots and oscillates instead of settling. The fixed version converges to `2.0`; the buggy version ends far from it (on the course machine `without zeroing: -0.1227` while `with zeroing   : 2.0`). The exact buggy value depends on the data and the step count, because the iterate keeps swinging around the solution instead of converging. The fix is one line: `w.grad.zero_()` (or `w.grad = None`) after each update, or `optimizer.zero_grad()` when using an optimizer.

</details>

### Exercise 1.5 ★★ — Gradient descent on a quadratic form

For a symmetric positive-definite matrix $A$, the minimizer of $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ solves $A\mathbf{x} = \mathbf{b}$. Generate a random $5\times5$ SPD matrix, run gradient descent with autograd using the learning rate $\eta = 1/\lambda_{\max}$, and compare with `torch.linalg.solve`. How many iterations do you need for an error below $10^{-6}$, and how does that relate to the condition number?

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
M = torch.randn(5, 5, dtype=torch.float64)
A = M @ M.T + 0.5 * torch.eye(5, dtype=torch.float64)    # SPD by construction
b = torch.randn(5, dtype=torch.float64)
x_star = torch.linalg.solve(A, b)

evals = torch.linalg.eigvalsh(A)
lr = 1.0 / evals.max()
kappa = (evals.max() / evals.min()).item()

x = torch.zeros(5, dtype=torch.float64, requires_grad=True)
for it in range(1, 100001):
    f = 0.5 * x @ A @ x - b @ x
    f.backward()
    with torch.no_grad():
        x -= lr * x.grad
    x.grad = None
    err = (x.detach() - x_star).norm().item()
    if err < 1e-6:
        break
print(f"condition number {kappa:.1f}; iterations {it}; final error {err:.2e}")
```

`M @ M.T` is positive semi-definite and adding $0.5 I$ makes it strictly positive definite. The gradient of $f$ is $A\mathbf{x} - \mathbf{b}$; autograd computes it from the expression (note `x @ A @ x` is a scalar for a 1-D `x`). With $\eta = 1/\lambda_{\max}$ the error in the eigen-direction $i$ shrinks by $1 - \lambda_i/\lambda_{\max}$ per step, so the slowest direction shrinks by $1 - 1/\kappa$; reaching $10^{-6}$ takes about $\kappa\ln(10^6\,\|\mathbf{x}^*\|)$ iterations. The run prints the condition number, the iteration count, and the final error just below $10^{-6}$: on the course machine `condition number 24.0; iterations 335; final error 9.88e-07`. Ill-conditioning is why plain gradient descent is slow and why momentum and adaptive methods ([Chapter 8](08-losses-optimizers.md)) exist.

</details>

### Exercise 1.6 ★★ — An MLP without `nn.Module`

Rewrite the spiral classifier of Section 1.8 using raw parameter tensors and `torch.nn.functional` only: create $W_1, b_1, W_2, b_2, W_3, b_3$ yourself, write `forward` as a plain function, and train with `torch.optim.Adam`. Use a smaller budget (100 epochs) and report the test accuracy.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
n = 300
t = torch.sqrt(torch.rand(n)) * 3 * math.pi
X = torch.cat([torch.stack([t * torch.cos(t + o), t * torch.sin(t + o)], 1) for o in (0.0, math.pi)])
X = (X + 0.15 * torch.randn_like(X)) / (3 * math.pi)
Y = torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)])
perm = torch.randperm(2 * n)
X, Y = X[perm], Y[perm]
Xtr, Ytr, Xte, Yte = X[:480], Y[:480], X[480:], Y[480:]

def init_linear(d_in, d_out):
    bound = 1 / math.sqrt(d_in)                     # same scheme as nn.Linear's default
    W = torch.empty(d_out, d_in).uniform_(-bound, bound).requires_grad_()
    b = torch.empty(d_out).uniform_(-bound, bound).requires_grad_()
    return W, b

W1, b1 = init_linear(2, 64)
W2, b2 = init_linear(64, 64)
W3, b3 = init_linear(64, 2)
params = [W1, b1, W2, b2, W3, b3]

def forward(x):
    h = torch.tanh(F.linear(x, W1, b1))             # F.linear(x, W, b) = x @ W.T + b
    h = torch.tanh(F.linear(h, W2, b2))
    return F.linear(h, W3, b3)

opt = torch.optim.Adam(params, lr=1e-2)
for epoch in range(100):
    p = torch.randperm(480)
    for i in range(0, 480, 64):
        idx = p[i:i + 64]
        loss = F.cross_entropy(forward(Xtr[idx]), Ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    acc = (forward(Xte).argmax(1) == Yte).float().mean().item()
print(f"parameters: {sum(p.numel() for p in params)}, test accuracy: {acc:.3f}")
```

`init_linear` reproduces `nn.Linear`'s default initialization (uniform in $\pm 1/\sqrt{d_{\text{in}}}$ for this purpose; the real default uses Kaiming-uniform for the weight with the same bound, see [Chapter 11](11-init-norm-regularization.md)). `requires_grad_()` (in-place, trailing underscore) marks the freshly created tensors as leaves that require gradients; doing it *after* `uniform_` matters, because in-place initialization of a leaf that already requires grad would raise an error outside `no_grad`. `F.linear` computes $xW^\top + b$, the same operation as `nn.Linear`. The optimizer accepts any list of leaf tensors. The output is `parameters: 4482, test accuracy: ...` with an accuracy close to 1 (`0.983` on the course machine). The point: `nn.Module` is a convenience for *organizing* parameters, not a requirement.

</details>

### Exercise 1.7 ★★ — Counting parameters per layer

For `nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))`, print each parameter's name, shape and count using `named_parameters()`, verify the total with the formula $\sum_\ell (d_{\ell-1} d_\ell + d_\ell)$, and count how many are weights versus biases.

<details markdown="1"><summary>Solution</summary>

```python
import torch.nn as nn

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
total = 0
for name, p in model.named_parameters():
    print(f"{name:10s} {str(tuple(p.shape)):10s} {p.numel():5d}")
    total += p.numel()
dims = [10, 32, 32, 3]
formula = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
weights = sum(p.numel() for n, p in model.named_parameters() if n.endswith("weight"))
print("total:", total, "| formula:", formula, "| weights:", weights, "| biases:", total - weights)
```

`named_parameters()` yields `(name, tensor)` pairs; names are built from the submodule index in the `Sequential` and the attribute name. The output lists `0.weight (32, 10) 320`, `0.bias (32,) 32`, `2.weight (32, 32) 1024`, `2.bias (32,) 32`, `4.weight (3, 32) 96`, `4.bias (3,) 3`, then `total: 1507 | formula: 1507 | weights: 1440 | biases: 67`. `ReLU` layers (indices 1 and 3) have no parameters and therefore do not appear.

</details>

### Exercise 1.8 ★★ — Checkpoint round trip with `map_location`

Train a tiny regression model for 20 steps, save a checkpoint containing the model `state_dict`, the optimizer `state_dict` and the step number into an in-memory buffer, then load it with `map_location="cpu"` into fresh objects and continue training for one step from both the original and the restored pair. Verify the two continue identically.

<details markdown="1"><summary>Solution</summary>

```python
import io
import torch
import torch.nn as nn

torch.manual_seed(0)
x, y = torch.randn(64, 3), torch.randn(64, 1)

def make():
    m = nn.Linear(3, 1)
    return m, torch.optim.Adam(m.parameters(), lr=1e-2)

model, opt = make()
for step in range(20):
    loss = nn.functional.mse_loss(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()

buf = io.BytesIO()
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": 20}, buf)
buf.seek(0)
ckpt = torch.load(buf, map_location="cpu", weights_only=True)

model2, opt2 = make()                       # fresh random weights
model2.load_state_dict(ckpt["model"])
opt2.load_state_dict(ckpt["opt"])           # restores Adam's moment estimates and step count

for m, o in [(model, opt), (model2, opt2)]:
    loss = nn.functional.mse_loss(m(x), y)
    o.zero_grad(); loss.backward(); o.step()
print("resumed step:", ckpt["step"])
print("identical after one more step:", torch.equal(model.weight, model2.weight) and torch.equal(model.bias, model2.bias))
print("Adam state keys:", sorted(ckpt["opt"]["state"][0].keys()))
```

Saving only the model weights is not enough to *resume* training with Adam: Adam keeps running averages of the gradient and of its square (`exp_avg`, `exp_avg_sq`) and a `step` counter per parameter. Restoring the optimizer state makes the continuation bit-for-bit identical, so the script prints `resumed step: 20`, `identical after one more step: True` and `Adam state keys: ['exp_avg', 'exp_avg_sq', 'step']`. `map_location="cpu"` remaps any CUDA tensors in the file to the CPU, which is what you need when a GPU checkpoint is opened on a laptop. `weights_only=True` works because the checkpoint contains only tensors, numbers, strings and containers.

</details>

### Exercise 1.9 ★★ — How matmul time scales

Measure the time of an $n\times n$ float32 matrix product for $n \in \{64, 128, 256, 512\}$ on the CPU (median of several repetitions), and estimate the exponent $p$ in $T \propto n^p$ from the two largest sizes. Why is it often less than 3 for small $n$?

<details markdown="1"><summary>Solution</summary>

```python
import math
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)               # one thread: cleaner scaling, and polite on shared machines
times = {}
for n in [64, 128, 256, 512]:
    a, b = torch.randn(n, n), torch.randn(n, n)
    a @ b                                # warm-up
    samples = []
    for _ in range(7):
        t0 = time.perf_counter(); a @ b; samples.append(time.perf_counter() - t0)
    times[n] = sorted(samples)[len(samples) // 2]   # median
p = math.log(times[512] / times[256]) / math.log(2)
print("all times positive:", all(t > 0 for t in times.values()))
print("n=512 slower than n=64:", times[512] > times[64])
print("estimated exponent is a finite number:", math.isfinite(p))
```

We fix one thread so that parallel speed-up does not distort the scaling and so that we do not disturb other users. We take the *median* of seven timings to suppress noise. The exponent from $n=256$ to $n=512$ is $\log_2(T_{512}/T_{256})$. The output is `True` for all three checks; print `p` yourself: on a quiet machine the estimate is close to 3, the operation count of the classic algorithm. For small $n$ fixed overheads (Python call, dispatch, memory allocation) and cache effects make the measured exponent smaller; for large $n$ the BLAS library reaches its peak throughput and the cubic law shows. We print booleans because absolute times vary between machines and, on a busy shared machine, other processes can distort individual timings badly enough to push $p$ anywhere between 1 and 4; that is itself a lesson about benchmarking ([Chapter 23](23-performance.md)).

</details>

### Exercise 1.10 ★★ — The in-place convention, by introspection

Using `dir(torch.Tensor)`, count the public methods whose names end in a single underscore (in-place methods), and check for each of `add_`, `mul_`, `clamp_`, `zero_`, `uniform_` whether an out-of-place twin without the underscore exists. Explain the exceptions.

<details markdown="1"><summary>Solution</summary>

```python
import torch

names = [n for n in dir(torch.Tensor) if n.endswith("_") and not n.endswith("__") and not n.startswith("_")]
print("in-place methods: more than 100?", len(names) > 100)
for n in ["add_", "mul_", "clamp_", "zero_", "uniform_"]:
    print(f"{n:9s} out-of-place twin exists: {hasattr(torch.Tensor, n[:-1])}")
```

We keep names that end with `_` but exclude dunder methods (`__add__`) and private ones (`_version`-like). There are well over a hundred in-place methods, so the first line prints `True`. `add`, `mul` and `clamp` have twins (`True`). `zero_` and `uniform_` print `False`: they only make sense as in-place *fill* operations (the out-of-place equivalents are the factory functions `torch.zeros_like` and `torch.rand_like`/`torch.empty(...).uniform_()`). Random fills such as `normal_`, `bernoulli_` and `random_` follow the same pattern.

</details>

### Exercise 1.11 ★★ — Gradient accumulation equals a large batch

Show that the gradient of the mean loss over a batch of 64 equals the sum of the gradients of four micro-batches of 16, each loss divided by 4. Why is the division needed?

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1)).double()
x, y = torch.randn(64, 5, dtype=torch.float64), torch.randn(64, 1, dtype=torch.float64)
loss_fn = nn.MSELoss()                      # mean over the batch

# (a) one big batch
model.zero_grad()
loss_fn(model(x), y).backward()
g_big = [p.grad.clone() for p in model.parameters()]

# (b) four micro-batches, gradients accumulate in .grad
model.zero_grad()
for xb, yb in zip(x.chunk(4), y.chunk(4)):
    (loss_fn(model(xb), yb) / 4).backward()
g_acc = [p.grad for p in model.parameters()]

print("max difference:", max((a - b).abs().max().item() for a, b in zip(g_big, g_acc)) < 1e-14)
```

The mean over 64 samples equals the average of the four micro-batch means: $\frac{1}{64}\sum_{i=1}^{64}\ell_i = \frac14\sum_{k=1}^4 \frac{1}{16}\sum_{i\in B_k}\ell_i$. Because `backward` *adds* into `.grad`, calling it four times on the scaled micro-batch losses produces exactly the large-batch gradient. Without the division by 4 the accumulated gradient would be four times too large, equivalent to multiplying the learning rate by 4. We use `float64` (via `.double()`) so the agreement is within $10^{-14}$; the script prints `max difference: True`. This is the basis of gradient accumulation for large effective batch sizes on small GPUs ([Chapter 10](10-training-loop.md)). Caveat: layers that use batch statistics (BatchNorm) break the equivalence.

</details>

### Exercise 1.12 ★★★ — A scalar reverse-mode autodiff engine in 40 lines

Implement a class `Value` holding a float, its gradient, and a backward closure, supporting `+`, `*`, `tanh` and `backward()` (topological sort, then reverse accumulation). Check it against PyTorch on $f(a,b) = \tanh(a b + a)\cdot b$ at $a = 0.5$, $b = -1.5$.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._backward = parents, lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad            # d(out)/d(self) = 1
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad   # product rule
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        order, seen = [], set()
        def visit(v):                         # depth-first topological sort
            if id(v) not in seen:
                seen.add(id(v))
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):             # outputs before inputs
            v._backward()

a, b = Value(0.5), Value(-1.5)
f = (a * b + a).tanh() * b
f.backward()

ta = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
tb = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
tf = torch.tanh(ta * tb + ta) * tb
tf.backward()
print(f"ours : f={f.data:.10f}  df/da={a.grad:.10f}  df/db={b.grad:.10f}")
print(f"torch: f={tf.item():.10f}  df/da={ta.grad.item():.10f}  df/db={tb.grad.item():.10f}")
```

Every operation creates a new `Value` that remembers its parents and a closure computing the local chain-rule contribution. `backward` first orders nodes so that each node comes after all nodes it depends on, then walks that order in reverse, starting with $\partial f/\partial f = 1$. Gradients are *accumulated* with `+=` because a variable can be used several times (here `a` appears twice and `b` twice). Both lines print `f=0.3673779936`, `df/da=0.7050111366`, `df/db=-0.9499297990`. Check $f$ by hand: $ab + a = -0.75 + 0.5 = -0.25$, $\tanh(-0.25) = -0.2449$, times $b = -1.5$ gives $0.3674$. PyTorch's engine does the same thing in C++ for tensors, with a graph of `grad_fn` nodes, multithreaded execution and memory management for saved tensors ([Chapter 4](04-autograd-basics.md)).

</details>

### Exercise 1.13 ★★★ — Differentiating through a simulator: drag coefficient from a trajectory

A projectile with quadratic drag obeys $\dot{\mathbf{v}} = -g\hat{\mathbf{z}} - k\,|\mathbf{v}|\,\mathbf{v}$. Simulate it with explicit Euler steps ($\Delta t = 0.01$, 150 steps) from $\mathbf{v}_0 = (10, 10)$ with true $k = 0.05$, record positions, then recover $k$ from the noiseless trajectory by gradient descent *through the simulator*, starting from $k = 0.01$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def simulate(k, steps=150, dt=0.01, g=9.81):
    pos = torch.zeros(2, dtype=torch.float64)
    vel = torch.tensor([10.0, 10.0], dtype=torch.float64)
    traj = []
    for _ in range(steps):
        acc = torch.stack([torch.zeros((), dtype=torch.float64), torch.full((), -g, dtype=torch.float64)]) \
              - k * vel.norm() * vel
        vel = vel + dt * acc
        pos = pos + dt * vel
        traj.append(pos)
    return torch.stack(traj)

with torch.no_grad():
    target = simulate(torch.tensor(0.05, dtype=torch.float64))

log_k = torch.log(torch.tensor(0.01, dtype=torch.float64)).requires_grad_()   # optimize log k: keeps k > 0
opt = torch.optim.Adam([log_k], lr=0.1)
for it in range(201):
    loss = ((simulate(log_k.exp()) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 50 == 0:
        print(f"iter {it:3d}  loss {loss.item():.3e}  k {log_k.exp().item():.5f}")
```

The simulator is ordinary Python and tensor code; because each step uses differentiable operations, autograd can backpropagate through all 150 time steps (this is *backpropagation through time*, the same mechanism as in recurrent networks, [Chapter 14](14-rnns.md)). We optimize $\log k$ rather than $k$ so that $k = e^{\log k}$ stays positive and the parameter's scale is uniform. The loss decreases by many orders of magnitude and $k$ approaches `0.05000`; on the course machine the last line is `iter 200  loss 1.173e-09  k 0.05000`. This "differentiable simulation" idea is developed for physics in [Chapter 29](29-quantum-differentiable-physics.md).

</details>

### Exercise 1.14 ★★★ — Reproducibility audit

Write a function `train(seed)` that builds a small MLP, trains it for 50 steps on random data generated inside the function, and returns the final weights flattened into one vector. Show that (a) the same seed gives bitwise identical weights, (b) different seeds give different weights, and (c) using a private `torch.Generator` for data generation makes the data independent of model-initialization randomness.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

def train(seed: int, data_seed=None) -> torch.Tensor:
    torch.manual_seed(seed)                              # controls model init
    g = torch.Generator().manual_seed(data_seed if data_seed is not None else seed)
    x = torch.randn(128, 4, generator=g)                 # data from a private generator
    y = x.sum(dim=1, keepdim=True) ** 2
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    for _ in range(50):
        loss = nn.functional.mse_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])

w1, w2, w3 = train(0), train(0), train(1)
print("(a) same seed identical  :", torch.equal(w1, w2))
print("(b) different seeds equal:", torch.equal(w1, w3))
w4, w5 = train(0, data_seed=7), train(1, data_seed=7)
print("(c) same data, different init -> weights differ:", not torch.equal(w4, w5))
```

`torch.manual_seed` resets the global generator, which `nn.Linear` uses for initialization. Data comes from a private `torch.Generator`, so the number of random draws the model consumes cannot shift the data stream (a common source of "why did my data change when I added a layer?"). The prints are `True`, `False`, `True`. On one machine and one thread setting this training is bitwise deterministic; across machines or thread counts, small floating-point differences may appear ([Chapter 6](06-numerics-linalg.md)).

</details>

---

## 1.14 Projects

!!! example "Project 1.1 — Your personal PyTorch environment, done properly"
    Create a reproducible environment for this course on your own machine (and, if you have access, on a GPU cluster): a virtual environment, a pinned `requirements.txt` or lock file, a `check_env.py` script that prints the diagnostic of Section 1.4 plus `torch.utils.collect_env`, and a SLURM (or other scheduler) job script that runs it on a GPU node. Document the steps in a README so that a colleague can reproduce the environment in under 15 minutes. Stretch: build an Apptainer/Singularity or Docker image and compare start-up times.

!!! example "Project 1.2 — Parameter estimation for a physical model"
    Pick a physical system you know (radioactive decay chains, an RLC circuit, a pendulum with large amplitude, a Lorentzian line shape, a Debye heat-capacity curve). Generate synthetic noisy data, fit the physical parameters with autograd and Adam as in Worked example 1.1, and estimate uncertainties by (a) refitting on bootstrap resamples and (b) inverting the Hessian of the loss at the optimum (compute it with `torch.autograd.functional.hessian`, previewing [Chapter 5](05-autograd-advanced.md)). Compare both with the known noise level. Discuss multiple minima and how you chose initial guesses.

!!! example "Project 1.3 — NumPy to PyTorch port"
    Take a NumPy program you wrote before (a Monte Carlo simulation, a finite-difference solver, a small neural network) and port it to PyTorch. Measure CPU run time for several problem sizes and thread counts, and if a GPU is available, compare GPU times with proper synchronization. Then make one parameter of the program differentiable and compute a sensitivity $\partial(\text{output})/\partial(\text{parameter})$ with autograd, checking it against a finite difference.

---

## 1.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Eager flexibility versus compiled performance: capturing arbitrary Python (dynamic shapes, data-dependent control flow) into optimized graphs without graph breaks | Bytecode-level capture (TorchDynamo), symbolic shapes, guards and recompilation strategies; partial graph compilation | MLSys, ASPLOS, PLDI, OSDI |
| Reproducibility of deep-learning results across hardware and library versions | Deterministic kernels, documented numerical tolerances, seed-variance reporting, containerized environments | NeurIPS Datasets and Benchmarks, ML Reproducibility Challenge, JMLR MLOSS |
| Differentiable scientific simulators at scale (fluid, molecular, quantum) | Writing simulators in autodiff frameworks, adjoint methods, implicit differentiation, custom kernels | Nature Computational Science, J. Comput. Phys., NeurIPS, ICML |
| Portable performance across accelerators (NVIDIA, AMD, Apple, custom chips) | Compiler intermediate representations, Triton-style kernel languages, hardware-agnostic dispatch | MLSys, CGO, SC |
| Energy and carbon cost of training | Measurement tooling, efficient architectures, mixed precision, scheduling | NeurIPS, ACM e-Energy, Joule |

---

## 1.16 Summary

- PyTorch = tensors on any device + define-by-run reverse-mode autodiff + `nn`/`optim`/`data`/compile/distributed tooling. The core is C++ (ATen, c10, dispatcher) with a Python front end.
- Install with pip from the index matching your accelerator; CUDA wheels bundle the CUDA runtime, so only a recent driver is required. Install companion libraries together with `torch`. On clusters, build environments on login nodes, use scratch space, and test on GPU nodes.
- `torch.version.cuda` (build) and `torch.cuda.is_available()` (usable now) answer different questions. Pick a device once and keep model and data on it.
- Execution is eager: each line runs (CPU) or is queued (CUDA) immediately; the autodiff graph is recorded as the code runs, including Python control flow. CUDA calls are asynchronous; `.item()`, `print` and `.cpu()` synchronize.
- The training loop is forward → loss → `zero_grad` → `backward` → `step`; `model.train()/eval()` changes layer behaviour, `torch.no_grad()` turns off graph recording.
- Save `state_dict`s, load with `weights_only=True`; resuming training needs optimizer state too.
- Read the "Notes" in the docs, signatures (`*` = keyword-only), the `_` in-place convention, and module source with `inspect`.
- Seed with `torch.manual_seed`, use private generators for data, limit threads on shared machines; bitwise reproducibility holds only for fixed hardware, software and thread settings.

**Quiz:** [100 questions on this chapter](../quizzes/01-getting-started-quiz.md)

**Further reading:**

- PyTorch documentation, "Get Started" (local installation selector) and the notes "Autograd mechanics", "CUDA semantics", "Reproducibility" and "Serialization semantics" (pytorch.org/docs).
- A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library", NeurIPS 2019.
- J. Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation", ASPLOS 2024.
- A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind, "Automatic Differentiation in Machine Learning: a Survey", JMLR 2018.
- S. Tokui et al., "Chainer: a Next-Generation Open Source Framework for Deep Learning", 2015 (the define-by-run idea).
- E. Z. Yang, "PyTorch internals" (blog post and talk, 2019), for the tensor/storage/dispatcher picture.
