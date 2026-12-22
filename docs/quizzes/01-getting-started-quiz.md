# Chapter 1 quiz — Getting started with PyTorch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 1](../chapters/01-getting-started.md), grouped by concept. Questions marked **(single)** have exactly one correct option; questions marked **(multiple — select all that apply)** have one or more. Answer a whole part before opening the explanations, then read the explanation of *every* option, including the ones you got right: the wrong options are chosen to match real misconceptions. Code in questions is not meant to be run before answering; every output claimed in an explanation was checked on PyTorch 2.x (CPU).

---

## Part A — What PyTorch is and why it is designed that way (Q1–Q10)

**Q1 (single).** Which description of PyTorch is most complete?

- (A) A graph compiler that turns Python into CUDA kernels.
- (B) A tensor library with GPU support, plus a reverse-mode automatic-differentiation engine, plus a toolkit for building and training models.
- (C) A Python wrapper around cuDNN for training convolutional networks.
- (D) A NumPy replacement that only adds GPU support.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `torch.compile` is an opt-in component of PyTorch 2.x, not its definition; the default is eager execution.
- (B) Right: tensors on any device + autograd + `nn`/`optim`/`data`/compile/distributed is the three-layer picture of Section 1.1.
- (C) Wrong: cuDNN is one of many backend libraries PyTorch *can* call on NVIDIA GPUs; PyTorch also runs on CPU, ROCm and MPS and covers far more than convolutions.
- (D) Wrong: it omits automatic differentiation and the neural-network toolkit, which are the reasons most people use PyTorch.

</details>

**Q2 (single).** What does "define-by-run" mean for PyTorch's autograd?

- (A) The graph is compiled once on the first call and reused unchanged on later calls.
- (B) Gradients are computed with finite differences at run time.
- (C) The graph is built while the Python code executes, so it reflects exactly the operations that ran.
- (D) The user must declare the full computational graph before feeding any data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: in eager mode the graph is rebuilt on every forward pass; reusing a compiled graph is what `torch.compile` does with guards, and it is not autograd's definition.
- (B) Wrong: autograd computes exact derivatives with the chain rule; finite differences are only used for *checking* (e.g. `gradcheck`).
- (C) Right: each operation on a tensor that requires grad records a node (`grad_fn`) at the moment it runs; data-dependent branches and loops produce different graphs on different inputs.
- (D) Wrong: that is "define-and-run" (static graphs, as in TensorFlow 1.x).

</details>

**Q3 (multiple — select all that apply).** Which statements about PyTorch's history and governance are correct?

- (A) Its tensor core descends from the Lua-based Torch framework.
- (B) PyTorch 1.0 merged in the Caffe2 production backend and introduced TorchScript.
- (C) PyTorch 2.0 replaced eager execution with mandatory graph compilation.
- (D) The define-by-run idea was pioneered by frameworks such as Chainer.
- (E) Since 2022 PyTorch has been governed by the PyTorch Foundation under the Linux Foundation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: the TH/THC C libraries of Torch7 became the low-level core.
- (B) Right: 1.0 (2018) merged Caffe2 and shipped TorchScript for deployment.
- (C) Wrong: 2.0 *added* `torch.compile` as an opt-in; eager execution remains the default.
- (D) Right: Chainer (2015) and the HIPS `autograd` package popularized define-by-run before PyTorch.
- (E) Right: the PyTorch Foundation was created in 2022 under the Linux Foundation.

</details>

**Q4 (single).** What is a *tensor* in PyTorch?

- (A) An $n$-dimensional array of elements of a single dtype stored on a single device, with shape and strides.
- (B) A NumPy array with a `.grad` attribute added.
- (C) A matrix that always has two dimensions.
- (D) Any Python list of numbers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: one dtype, one device, a shape (and strides describing memory layout; Chapter 3).
- (B) Wrong: a tensor is PyTorch's own type with its own storage; it can share memory with NumPy arrays but is not one.
- (C) Wrong: tensors can have 0, 1, 2 or more dimensions; a 0-dim tensor is a scalar.
- (D) Wrong: a list can be *converted* to a tensor with `torch.tensor`, but lists are heterogeneous Python objects without a dtype or device.

</details>

**Q5 (multiple — select all that apply).** Which are consequences of PyTorch's *eager* execution model?

- (A) You can set a breakpoint inside `forward` and inspect shapes.
- (B) Each operation incurs some Python and dispatch overhead.
- (C) You can `print` an intermediate tensor in the middle of a forward pass.
- (D) Kernels for consecutive element-wise operations are always fused automatically.
- (E) Python `if`/`while` statements that depend on tensor values work inside models.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: `breakpoint()`/`pdb` work because execution is ordinary Python.
- (B) Right: microseconds per op; negligible for big tensors, dominant for many tiny ops; one motivation for `torch.compile`.
- (C) Right: results exist (on CPU) or will exist (on GPU) as soon as the line runs.
- (D) Wrong: in eager mode each op runs its own kernel; fusion is what `torch.compile` (Inductor) adds.
- (E) Right: control flow is ordinary Python; autograd records the branch that was taken.

</details>

**Q6 (single).** Which of these is the best reason to prefer PyTorch's default style over JAX's for a beginner who writes object-oriented Python?

- (A) PyTorch is the only framework that runs on GPUs.
- (B) PyTorch cannot express pure functions.
- (C) JAX has no automatic differentiation.
- (D) PyTorch's default style uses mutable modules and tensors with an implicit global random generator, which maps directly onto ordinary Python classes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: TensorFlow, JAX and others run on GPUs too.
- (B) Wrong: `torch.func` provides a functional, JAX-like style (Chapter 5).
- (C) Wrong: JAX's main feature *is* composable autodiff (`grad`, `vmap`, `jit`).
- (D) Right: the default PyTorch style (stateful `nn.Module`, in-place parameter updates, global RNG) matches how most people already write Python; JAX expects pure functions and explicit PRNG keys.

</details>

**Q7 (single).** What is ATen?

- (A) PyTorch's C++ tensor-operator library ("A Tensor library").
- (B) The PyTorch module for automatic mixed precision.
- (C) A Python package for attention layers.
- (D) The NVIDIA library for convolutions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: ATen implements the operators (`aten::add`, `aten::mm`...) with kernels per device; `torch.ops.aten` exposes them in Python.
- (B) Wrong: mixed precision is `torch.amp`.
- (C) Wrong: attention layers live in `torch.nn`/`torch.nn.functional`.
- (D) Wrong: that is cuDNN.

</details>

**Q8 (multiple — select all that apply).** Which design principles describe core PyTorch?

- (A) Gradients are zeroed automatically after each optimizer step.
- (B) Python first: models are ordinary Python classes.
- (C) Explicit training loops written by the user.
- (D) Implicit device management: tensors migrate automatically to the GPU when one is present.
- (E) Performance through specialized kernels per (operation, device, dtype) chosen by a dispatcher.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, E.**

- (A) Wrong: gradients *accumulate*; you call `zero_grad()` yourself.
- (B) Right: `nn.Module` subclasses with a `forward` method.
- (C) Right: core PyTorch does not hide the loop; higher-level libraries do.
- (D) Wrong: device movement is explicit (`.to(device)`); nothing moves automatically.
- (E) Right: the c10 dispatcher picks the kernel by dispatch keys.

</details>

**Q9 (single).** A colleague says: "PyTorch computes gradients numerically, by perturbing each parameter slightly." What is the best response?

- (A) Incorrect: PyTorch uses symbolic differentiation like a computer-algebra system and simplifies formulas.
- (B) Correct, that is why training is slow.
- (C) Incorrect: PyTorch uses reverse-mode automatic differentiation, applying the exact chain rule to the recorded operations; its cost is a small multiple of the forward pass regardless of the number of parameters.
- (D) Correct for CPUs, incorrect for GPUs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: autodiff works on the *executed operations* with numeric values, not on symbolic expressions, and does no algebraic simplification.
- (B) Wrong: finite differences would need one extra forward pass per parameter (billions for large models) and would be inaccurate.
- (C) Right: reverse mode gives all partial derivatives of a scalar loss in one backward pass costing roughly 2–3 forward passes.
- (D) Wrong: the algorithm is the same on every device.

</details>

**Q10 (multiple — select all that apply).** Which components are part of the core `torch` package (not separate pip packages)?

- (A) `torch.utils.data`
- (B) `torch.nn`
- (C) `torch.optim`
- (D) `torch.func`
- (E) `torchvision`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: `Dataset`, `DataLoader`, samplers.
- (B) Right: layers, losses and `Module` ship with `torch`.
- (C) Right: optimizers and schedulers ship with `torch`.
- (D) Right: functional transforms (`grad`, `vmap`...) are in core since 2.0.
- (E) Wrong: `torchvision` is a separate package (with its own version that must match `torch`).

</details>

---

## Part B — The ecosystem map (Q11–Q20)

**Q11 (single).** You need a stateless ReLU to call inside `forward` without creating a layer object. Which is the idiomatic choice?

- (A) `torch.autograd.relu(x)`
- (B) `torch.nn.ReLU(x)`
- (C) `torch.optim.relu(x)`
- (D) `torch.nn.functional.relu(x)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: no such function; `torch.autograd` holds the differentiation engine.
- (B) Wrong: `nn.ReLU` is a class; `nn.ReLU(x)` would pass `x` as the constructor's `inplace` argument rather than apply ReLU. You would write `nn.ReLU()(x)`.
- (C) Wrong: `torch.optim` contains optimizers only.
- (D) Right: `F.relu` (also `torch.relu` or `x.relu()`) is the stateless function.

</details>

**Q12 (multiple — select all that apply).** Which pairs correctly match a task to the PyTorch module that provides it?

- (A) Fourier transforms — `torch.fft`
- (B) Multi-GPU data parallel training — `torch.linalg`
- (C) Mixed-precision autocasting — `torch.amp`
- (D) Learning-rate schedules — `torch.optim.lr_scheduler`
- (E) Batched data loading with worker processes — `torch.utils.data.DataLoader`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Right: `torch.fft.fft`, `rfft`, `fftn`...
- (B) Wrong: `torch.linalg` is linear algebra; data-parallel training is `torch.distributed` / `torch.nn.parallel.DistributedDataParallel`.
- (C) Right: `torch.amp.autocast` and `torch.amp.GradScaler`.
- (D) Right: `StepLR`, `CosineAnnealingLR`, `OneCycleLR`...
- (E) Right.

</details>

**Q13 (single).** What does this print?

```python
# no-check
import torch.nn as nn, torch.nn.functional as F
print(callable(F.relu), isinstance(nn.ReLU, type))
```

- (A) `False False`
- (B) `True True`
- (C) `True False`
- (D) `False True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `F.relu` is a function, hence callable: `True`.
- `nn.ReLU` is a class, and classes are instances of `type`: `True`.
- (A), (C), (D) each get at least one of these facts wrong. This is the "function in `F`, module class in `nn`" duality used throughout the course.

</details>

**Q14 (multiple — select all that apply).** Which libraries are commonly used for *scientific* machine learning on top of PyTorch?

- (A) torchdiffeq (neural ODEs)
- (B) e3nn (E(3)-equivariant networks)
- (C) PyTorch Geometric (graph neural networks)
- (D) cuBLAS (Python package for physics losses)
- (E) GPyTorch/BoTorch (Gaussian processes, Bayesian optimization)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (C)–(A) Right: all are established PyTorch-based libraries; Part V of the course builds simplified versions of several of them.
- (D) Wrong: cuBLAS is NVIDIA's dense linear-algebra library used internally by PyTorch on GPUs; it is not a Python physics package.

</details>

**Q15 (single).** Why does this course avoid `torchvision` in runnable code?

- (A) To keep every example runnable on a CPU-only machine without downloads or extra packages, and to force understanding of what such libraries do internally.
- (B) torchvision is deprecated.
- (C) torchvision cannot be installed with pip.
- (D) torchvision only works on GPUs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the course policy stated in Section 1.2.
- (B) Wrong: torchvision is actively maintained (it is `torchtext` that is deprecated).
- (C) Wrong: `pip install torchvision` works (from the matching index).
- (D) Wrong: it runs on CPU too.

</details>

**Q16 (single).** Which statement about `torch.nn.Linear(in_features=3, out_features=5)` is correct?

- (A) Its weight has shape `(3, 5)`.
- (B) It has no bias by default.
- (C) It has 15 parameters in total.
- (D) Its weight has shape `(5, 3)` and its bias shape `(5,)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: PyTorch stores `(out_features, in_features)` and computes $xW^\top + b$.
- (B) Wrong: `bias=True` is the default.
- (C) Wrong: $15 + 5 = 20$ parameters with the bias.
- (D) Right: verified, `torch.Size([5, 3])` and `torch.Size([5])`.

</details>

**Q17 (multiple — select all that apply).** Which statements about higher-level training frameworks (Lightning, Hugging Face Accelerate, fastai) are correct?

- (A) They automate parts of the training loop that core PyTorch leaves explicit.
- (B) They are built on top of `torch`.
- (C) They replace PyTorch tensors with their own tensor type.
- (D) Understanding the raw PyTorch loop makes debugging them easier.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: device placement, logging, checkpointing, distributed setup.
- (B) Right.
- (C) Wrong: they use ordinary `torch.Tensor` and `nn.Module`.
- (D) Right: when something goes wrong, you debug the loop they generate (Chapter 10 builds one by hand).

</details>

**Q18 (single).** Which module would you use for the eigendecomposition of a symmetric matrix?

- (A) `torch.fft`
- (B) `torch.special`
- (C) `torch.linalg` (`torch.linalg.eigh`)
- (D) `torch.nn.init`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: Fourier transforms.
- (B) Wrong: special functions such as `erf`, `gammaln`, Bessel functions.
- (C) Right: `torch.linalg.eigh` for Hermitian/symmetric matrices (Chapter 6).
- (D) Wrong: weight initialization schemes.

</details>

**Q19 (multiple — select all that apply).** In the course's ecosystem table, which modules belong to the performance/scale/deployment stack?

- (A) `torch.nn.functional`
- (B) `torch.export`
- (C) `torch.compile`
- (D) `torch.distributed`
- (E) `torch.profiler`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) Wrong: stateless layer functions are model-building tools.
- (B) Right: exporting graphs for deployment (Chapter 26).
- (C) Right: graph capture and compilation (Chapter 23).
- (D) Right: multi-process training (Chapter 24).
- (E) Right: profiling belongs to the performance toolbox (Chapter 12).

</details>

**Q20 (single).** `print(sum(p.numel() for p in torch.nn.Linear(10, 4).parameters()))` prints:

- (A) `50`
- (B) `44`
- (C) `40`
- (D) `14`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Weight $4\times10 = 40$ plus bias $4$ gives $44$ (verified).
- (C) forgets the bias; (D) adds the dimensions instead of multiplying; (A) uses $5\times10$.

</details>

---

## Part C — Installation (Q21–Q34)

**Q21 (single).** You install the CUDA build of PyTorch with pip on a Linux workstation with an NVIDIA GPU. What else must be installed for `torch.cuda.is_available()` to return `True`?

- (A) The full CUDA toolkit with `nvcc`.
- (B) cuDNN downloaded manually from NVIDIA.
- (C) A sufficiently recent NVIDIA driver; the CUDA runtime libraries come with the wheel.
- (D) Nothing; the wheel includes the driver.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: the toolkit is needed to *compile* CUDA code (extensions), not to use PyTorch.
- (B) Wrong: cuDNN is pulled in as a pip dependency.
- (C) Right: the wheel's dependencies bundle the CUDA runtime, cuBLAS, cuDNN, NCCL; the kernel-mode driver must be on the machine.
- (D) Wrong: drivers are system software and cannot be installed by pip.

</details>

**Q22 (single).** On a GPU node, `torch.version.cuda` prints `None`. What is the most likely cause?

- (A) A CPU-only PyTorch build is installed.
- (B) `CUDA_VISIBLE_DEVICES` is empty.
- (C) The GPU driver is too old.
- (D) The job did not request a GPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: `torch.version.cuda` is the version the *binary* was compiled with; `None` means a CPU build.
- (B) Wrong: same reason as (D).
- (C) Wrong: an old driver gives a CUDA build that cannot initialize; `torch.version.cuda` would still show a version.
- (D) Wrong: that affects `torch.cuda.is_available()`, not the compile-time version string.

</details>

**Q23 (multiple — select all that apply).** Which commands install a PyTorch variant appropriate for the stated hardware?

- (A) CPU-only CI machine: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- (B) Apple M-series Mac: `pip install torch` (default wheel includes MPS)
- (C) NVIDIA GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu126` (or whichever `cu*` variant the selector recommends)
- (D) Apple M-series Mac: `pip install torch --index-url https://download.pytorch.org/whl/cu126`
- (E) AMD GPU on Linux: `pip install torch --index-url https://download.pytorch.org/whl/rocm6.2` (or the current ROCm variant)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the CPU index gives small wheels without CUDA dependencies.
- (B) Right: macOS wheels include the MPS backend.
- (C) Right: one index per CUDA variant.
- (D) Wrong: there are no CUDA builds for macOS; Apple GPUs use MPS.
- (E) Right: ROCm wheels come from `rocm*` indices.

</details>

**Q24 (single).** Why is `pip install torchvision` (from plain PyPI) run *after* installing a CUDA-specific `torch` risky?

- (A) It always installs a CPU-only torchvision that cannot read images.
- (B) It may resolve a different `torch` version and replace your carefully chosen build.
- (C) torchvision deletes CUDA.
- (D) torchvision is not on PyPI.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: CPU-only torchvision reads images fine; the issue is version coupling.
- (B) Right: each torchvision release pins a specific torch version; pip may upgrade or swap torch to satisfy it. Install them together from the same index or pin versions.
- (C) Wrong: nothing is deleted except possibly the replaced `torch` package.
- (D) Wrong: it is on PyPI.

</details>

**Q25 (multiple — select all that apply).** Which practices are recommended for installing PyTorch on a shared HPC cluster?

- (A) Put the environment and pip cache on a project/scratch file system if home quotas are small.
- (B) Create the environment on a login node (compute nodes may lack internet access).
- (C) Always `module load` the newest CUDA toolkit before running pip-installed PyTorch.
- (D) Set `OMP_NUM_THREADS` to the number of CPUs allocated to the job.
- (E) Check `torch.cuda.is_available()` on the login node to verify the GPU build.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: CUDA wheels and their dependencies need several GB.
- (B) Right: a common restriction on clusters.
- (C) Wrong: pip wheels bundle CUDA; a mismatched module can even break things through `LD_LIBRARY_PATH`. Load it only to compile extensions.
- (D) Right: otherwise PyTorch uses every core it sees, oversubscribing shared nodes.
- (E) Wrong: login nodes usually have no GPU, so this returns `False` even for a correct installation; test in a GPU job.

</details>

**Q26 (single).** What is the current recommendation for installing official PyTorch builds inside a conda environment?

- (A) Conda environments cannot contain PyTorch.
- (B) `conda install pytorch -c pytorch` for every new release.
- (C) Build PyTorch from source; binaries are not provided.
- (D) Use conda for the interpreter and non-Python dependencies, and pip (from the PyTorch index) for `torch`; community builds also exist on conda-forge.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong: the official `pytorch` conda channel stopped receiving new releases during the 2.x series.
- (C) Wrong: binaries (wheels) are provided for all major platforms.
- (D) Right: pip inside a conda environment is the supported path; `conda-forge` has community builds.

</details>

**Q27 (single).** A cluster job fails with an `ImportError` mentioning a `libcudnn` symbol right after you added `module load cudnn/old-version` to your job script. What should you try first?

- (A) Remove the module load (or clean `LD_LIBRARY_PATH`) so PyTorch uses the cuDNN shipped with its wheel.
- (B) Downgrade Python.
- (C) Use `torch.backends.cudnn.enabled = False` before importing torch.
- (D) Reinstall the NVIDIA driver.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: a mismatched cuDNN found first on `LD_LIBRARY_PATH` shadows the bundled one.
- (B) Wrong: unrelated.
- (C) Wrong: you cannot set a torch flag before importing torch, and the import itself fails.
- (D) Wrong: the driver is not involved in a cuDNN symbol mismatch.

</details>

**Q28 (multiple — select all that apply).** Why use a virtual environment (venv, uv, conda) for PyTorch projects?

- (A) Different projects can pin different PyTorch versions.
- (B) It makes PyTorch run faster.
- (C) It avoids modifying the system Python, which the operating system may depend on.
- (D) A lock file or `requirements.txt` per environment makes the setup reproducible.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right.
- (B) Wrong: environments isolate packages; they do not change execution speed.
- (C) Right.
- (D) Right: pinning is what lets a colleague (or you in a year) recreate it.

</details>

**Q29 (single).** On an Apple M-series Mac, which is true of the MPS backend?

- (A) It supports `float64` tensors on the GPU.
- (B) It is selected with `torch.device("metal")`.
- (C) It requires installing CUDA for macOS.
- (D) Unsupported operations can be sent to the CPU when `PYTORCH_ENABLE_MPS_FALLBACK=1` is set.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: `float64` is not supported on MPS; keep double-precision work on the CPU.
- (B) Wrong: the device string is `"mps"`.
- (C) Wrong: CUDA does not exist for Apple GPUs.
- (D) Right: the fallback is slow but makes code run.

</details>

**Q30 (single).** Your laptop has an old NVIDIA driver that supports at most CUDA 11.8, and you installed a wheel built for CUDA 12.6. What happens?

- (A) PyTorch silently recompiles the kernels for CUDA 11.8.
- (B) Everything works, CUDA is forward compatible.
- (C) CUDA initialization fails (e.g. "driver version is insufficient"), so use a wheel for an older CUDA or update the driver.
- (D) The wheel refuses to install.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: no such mechanism.
- (B) Wrong: drivers are *backward* compatible (newer driver runs older CUDA), not the other way.
- (C) Right.
- (D) Wrong: pip does not check the driver at install time.

</details>

**Q31 (multiple — select all that apply).** You need to compile a custom CUDA extension. Which statements are true?

- (A) Its CUDA version should match `torch.version.cuda` closely.
- (B) You need the CUDA toolkit (`nvcc`) installed.
- (C) The pip wheel's bundled runtime libraries are sufficient for compiling.
- (D) On a cluster, `module load cuda/...` is a typical way to get `nvcc`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: mismatched major versions cause build or runtime failures (Chapter 25).
- (B) Right.
- (C) Wrong: the wheel ships runtime libraries, not the compiler and headers needed to build.
- (D) Right: this is exactly when the CUDA module is needed.

</details>

**Q32 (single).** `pip install torch` fails with "No matching distribution found". Which cause is most plausible?

- (A) NumPy is not installed.
- (B) You are using a Python version (or 32-bit interpreter) for which no PyTorch wheels exist.
- (C) Your GPU is too old.
- (D) The CUDA toolkit is missing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: NumPy is an optional dependency and would be installed if required.
- (B) Right: wheels exist only for supported 64-bit CPython versions; a brand-new or very old Python often has none yet.
- (C) Wrong: pip does not inspect your GPU.
- (D) Wrong: not needed and not checked by pip.

</details>

**Q33 (multiple — select all that apply).** Which commands or calls help you write a good bug report about your environment?

- (A) `torch.__config__.show()`
- (B) `nvidia-smi` (on NVIDIA systems)
- (C) `python -m torch.utils.collect_env`
- (D) `torch.manual_seed(0)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: build configuration (compiler, BLAS, OpenMP, CUDA flags).
- (B) Right: driver version and GPU state.
- (C) Right: prints OS, Python, PyTorch, CUDA/cuDNN, GPU models and relevant package versions.
- (D) Wrong: seeding is useful for a *reproducer*, but it reports nothing about the environment.

</details>

**Q34 (single).** In a job script, why is `export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK` written *before* `python train.py`?

- (A) Because Python cannot read environment variables after it starts.
- (B) It does not matter; PyTorch ignores `OMP_NUM_THREADS`.
- (C) Because SLURM deletes the variable after Python starts.
- (D) Because OpenMP's thread pool reads the variable at initialization; setting it inside the job environment before Python starts guarantees it takes effect.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: Python can read environment variables at any time; the issue is when the *thread pool* is created.
- (B) Wrong: PyTorch's default intra-op thread count respects `OMP_NUM_THREADS`.
- (C) Wrong.
- (D) Right: alternatively call `torch.set_num_threads(k)` early in the script.

</details>

---

## Part D — Verifying the installation and choosing a device (Q35–Q44)

**Q35 (single).** On a machine with a CUDA build of PyTorch but no visible GPU, what do `torch.version.cuda is not None` and `torch.cuda.is_available()` return?

- (A) `False`, `True`
- (B) `True`, `False`
- (C) `True`, `True`
- (D) `False`, `False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- The binary was built with CUDA, so `torch.version.cuda` is a version string (first value `True`); no usable GPU, so `is_available()` is `False`. This is exactly the situation of the course machine.
- (C) would need a usable GPU; (D) would mean a CPU build; (A) is impossible (a CPU build cannot use CUDA).

</details>

**Q36 (multiple — select all that apply).** Which lines are part of a robust device-selection function?

- (A) `if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return torch.device("mps")`
- (B) `return torch.device("cpu")` as the fallback
- (C) `torch.set_default_device("cuda")` unconditionally at the top of every script
- (D) `if torch.cuda.is_available(): return torch.device("cuda")`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (D)–(B) Right: the idiom of Section 1.4, in order of preference.
- (C) Wrong: unconditionally forcing CUDA breaks on machines without GPUs; and a global default device can surprise library code. Choose explicitly.

</details>

**Q37 (single).** You see `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`. What is the usual fix?

- (A) Move the model and the input tensors to the same device (e.g. `x = x.to(device)`).
- (B) Reinstall PyTorch.
- (C) Call `torch.cuda.empty_cache()`.
- (D) Set `torch.backends.cudnn.benchmark = True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: operations need inputs on one device; usually the data was not moved.
- (B) Wrong: the installation is fine.
- (C) Wrong: frees cached GPU memory; irrelevant to device mismatch.
- (D) Wrong: a convolution-autotuning flag.

</details>

**Q38 (single).** Which of these mixtures is *allowed* without an error?

- (A) An MPS tensor plus a `(3,)` CPU tensor.
- (B) A model on CUDA applied to a CPU batch.
- (C) A `(3,)` CUDA tensor plus a 0-dimensional CPU tensor.
- (D) A `(3,)` CUDA tensor plus a `(3,)` CPU tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: same rule as (D).
- (B) Wrong: the layer's weights (CUDA) and the input (CPU) mismatch.
- (C) Right: zero-dimensional CPU tensors are treated like scalars and may be combined with tensors on other devices.
- (D) Wrong: two non-scalar tensors on different devices raise the device-mismatch error.

</details>

**Q39 (multiple — select all that apply).** Which calls *only query* the environment and are safe to run on any machine?

- (A) `torch.get_default_dtype()`
- (B) `torch.cuda.is_available()`
- (C) `torch.backends.mps.is_available()`
- (D) `torch.cuda.get_device_name(0)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: `torch.float32` by default.
- (B) Right: returns `False` without error when there is no GPU.
- (C) Right: returns `False` on non-Apple machines.
- (D) Wrong: on a machine without CUDA it raises an error (it tries to initialize CUDA and query device 0).

</details>

**Q40 (single).** What does `model.to(device)` do to an `nn.Module`?

- (A) Moves the module's parameters and buffers to the device in place and returns the module itself.
- (B) Moves the input data passed to the model in future calls.
- (C) Moves only the parameters that require gradients.
- (D) Returns a copy on the device and leaves the original unchanged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right.
- (B) Wrong: inputs must be moved by you.
- (C) Wrong: buffers (e.g. BatchNorm running statistics) and frozen parameters move too.
- (D) Wrong: unlike `Tensor.to`, `Module.to` modifies the module in place (returning `self` for chaining).

</details>

**Q41 (single).** Which statement about `Tensor.to(device)` is correct?

- (A) It only works for CUDA devices.
- (B) It returns the same tensor object (no copy) if the tensor already has the requested device and dtype; otherwise it returns a new tensor.
- (C) It always copies, even if the tensor is already on that device.
- (D) It moves the tensor in place.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: works for `"cpu"`, `"mps"`, `"meta"`, etc.
- (B) Right: this is why `x = x.to(device)` must be assigned.
- (C) Wrong: no-op conversions return `self` (unless `copy=True`).
- (D) Wrong: tensors are not moved in place; you must use the returned tensor.

</details>

**Q42 (multiple — select all that apply).** Which facts about `torch.ones(3, device=device)` versus `torch.ones(3).to(device)` are correct when `device` is a GPU?

- (A) They give tensors with equal values.
- (B) The first allocates directly on the GPU.
- (C) The second is preferable for performance.
- (D) The second allocates on the CPU, then copies to the GPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: both are ones.
- (B) Right: factory functions accept `device=`.
- (C) Wrong: creating directly on the device avoids the transfer; that is the habit encoded in the script template.
- (D) Right: an extra allocation and host-to-device transfer.

</details>

**Q43 (multiple — select all that apply).** In a fresh interpreter, which statements about default dtypes are correct?

- (A) `torch.tensor([1, 2]).dtype` is `torch.int64`.
- (B) NumPy's default floating dtype (`np.zeros(3).dtype`) is `float64`, unlike PyTorch's.
- (C) `torch.get_default_dtype()` is `torch.float64`.
- (D) `torch.get_default_dtype()` is `torch.float32`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: Python ints become `int64`, the default integer dtype.
- (B) Right: this difference is why NumPy data imported with `torch.tensor` is `float64` until you convert it.
- (C) Wrong: that is NumPy's convention, not PyTorch's (unless you call `torch.set_default_dtype`).
- (D) Right: PyTorch's default floating dtype is single precision.

</details>

**Q44 (multiple — select all that apply).** Which pieces of information does `torch.cuda.get_device_properties(0)` give on a GPU machine?

- (A) The number of streaming multiprocessors.
- (B) The current loss of your model.
- (C) Total GPU memory.
- (D) The compute capability (major/minor).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (C)–(A) Right: the properties object reports the name, total memory, compute capability and multiprocessor count, among others.
- (B) Wrong: obviously not a device property.

</details>

---

## Part E — Eager execution, define-by-run and asynchronous execution (Q45–Q56)

**Q45 (single).** Consider

```python
# no-check
w = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(1.5)
steps = 0
while y.abs() < 10:
    y = y * w
    steps += 1
```

How many multiplications does the recorded graph contain?

- (A) 0, because loops are not recorded.
- (B) 10
- (C) 3
- (D) It depends on the random seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- The loop runs while $|y| < 10$: $1.5 \to 3 \to 6 \to 12$, i.e. three iterations, each recording one `MulBackward0` node.
- (A) Wrong: operations inside Python loops are recorded like any other.
- (B) Wrong: 10 is the threshold, not the count.
- (D) Wrong: there is no randomness.

</details>

**Q46 (single).** In the same example, `out = y.sqrt()` with $y = 1.5\,w^3$. What is $\partial\,\text{out}/\partial w$ at $w=2$?

- (A) $\sqrt{12}\approx 3.464$
- (B) $1/(2\sqrt{12})\approx 0.144$
- (C) $3\cdot1.5\cdot 4 = 18$
- (D) $\tfrac32\sqrt{1.5}\,\sqrt{2}\approx 2.598$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- $\text{out} = \sqrt{1.5}\,w^{3/2}$, so the derivative is $\tfrac32\sqrt{1.5}\,w^{1/2} = 1.5\times1.2247\times1.4142 = 2.598$ (autograd prints `2.5981`).
- (A) is the value of `out`, not its derivative.
- (B) is $\partial\,\text{out}/\partial y$, the derivative of the square root alone.
- (C) is $\partial y/\partial w = 4.5\,w^2$ at $w=2$, i.e. it forgets the square root.

</details>

**Q47 (multiple — select all that apply).** Which operations force a CPU–GPU synchronization when applied to a CUDA tensor?

- (A) `x.cpu()`
- (B) `x.item()`
- (C) `print(x)`
- (D) `if x.sum() > 0:`
- (E) `y = x * 2`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A), (B), (C) Right: each needs the actual values on the host, so Python waits for queued kernels to finish.
- (D) Right: a Python `if` converts the 0-dim tensor to a Python bool, which requires its value.
- (E) Wrong: launches a kernel asynchronously and returns immediately.

</details>

**Q48 (single).** Why is this timing of GPU code misleading?

```python
# no-check
t0 = time.perf_counter(); c = a @ b; t1 = time.perf_counter()
```

- (A) `perf_counter` has only 1 s resolution.
- (B) It is not misleading.
- (C) CUDA kernel launches are asynchronous, so it measures (mostly) the launch, not the computation; you must call `torch.cuda.synchronize()` before reading the clock.
- (D) Matrix multiplication on GPUs runs on the CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `perf_counter` has sub-microsecond resolution.
- (B) Wrong.
- (C) Right: the launch returns while the GPU still works. Also include warm-up iterations, or use `torch.utils.benchmark`.
- (D) Wrong.

</details>

**Q49 (single).** On the CPU, is the same timing (without synchronization) correct?

- (A) Only for integer tensors.
- (B) Yes, because CPU operations are synchronous: the call returns after the result is computed.
- (C) Only if `torch.cuda.synchronize()` is called.
- (D) No, CPU operations are asynchronous too.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: dtype is irrelevant.
- (B) Right: though for good measurements you still want warm-up and repetitions.
- (C) Wrong: `cuda.synchronize` concerns GPU streams; it does nothing for CPU work.
- (D) Wrong: CPU ops in eager mode block until done.

</details>

**Q50 (multiple — select all that apply).** What makes per-iteration `loss.item()` calls costly on GPUs?

- (A) It can be avoided by accumulating the loss on the device and calling `.item()` every $N$ steps.
- (B) It prevents the CPU from running ahead and queuing the next iteration's kernels.
- (C) Each call forces a device synchronization, stalling the queue of launched kernels.
- (D) `.item()` copies the entire model to the CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: e.g. `running += loss.detach()` and log occasionally.
- (B) Right: the cost is lost overlap between host and device.
- (C) Right.
- (D) Wrong: it copies one number.

</details>

**Q51 (single).** What is `out.grad_fn` for `out = torch.tensor(12.0, requires_grad=True).sqrt()`?

- (A) The function `torch.sqrt`
- (B) A `PowBackward0` node
- (C) `None`
- (D) A `SqrtBackward0` node

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: `grad_fn` is an autograd graph node, not the forward function.
- (B) Wrong: `sqrt` has its own backward formula; `PowBackward0` would come from `** 0.5`.
- (C) Wrong: `None` is the `grad_fn` of leaf tensors and of results computed without grad tracking.
- (D) Right: each differentiable op records a backward node named after it (`SqrtBackward0`).

</details>

**Q52 (multiple — select all that apply).** Which statements about define-by-run graphs are true?

- (A) After `backward()` the graph's intermediate buffers are freed by default.
- (B) The graph is stored in a file before training starts.
- (C) Two forward passes with different inputs can produce graphs of different sizes.
- (D) The graph contains only the branch of an `if` that actually executed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: hence the "backward through the graph a second time" error unless `retain_graph=True` (Chapter 4).
- (B) Wrong: the graph lives in memory as `grad_fn` objects.
- (C) Right: e.g. a data-dependent loop count.
- (D) Right.

</details>

**Q53 (single).** For an $n\times n$ by $n\times n$ matrix product, the course uses $2n^3$ to convert time into FLOP/s. Why the factor 2?

- (A) Each of the $n^2$ output entries needs $n$ multiplications and (about) $n$ additions.
- (B) Because float32 uses 2 words.
- (C) Because matrices are square.
- (D) Because of the backward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: one multiply-add per term, counted as two floating-point operations.
- (B) Wrong: float32 is one 32-bit word.
- (C) Wrong: square matrices make the count $n^3$-based, but the 2 has another origin.
- (D) Wrong: no backward pass is involved.

</details>

**Q54 (single).** Why do we run `a @ b` once before starting the timer in the CPU benchmark?

- (A) To check the result.
- (B) Because the first call is always wrong.
- (C) To seed the random generator.
- (D) As a warm-up: the first call can include one-time costs (library initialization, thread-pool start-up, memory allocation).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the result is discarded.
- (B) Wrong.
- (C) Wrong: seeding is unrelated.
- (D) Right: warm-up is standard benchmarking practice (more so on GPUs and with `torch.compile`).

</details>

**Q55 (multiple — select all that apply).** Which are valid reasons that `torch.compile` exists even though eager mode is convenient?

- (A) To reduce per-operation Python/dispatch overhead.
- (B) To keep the eager programming model while gaining graph-level optimizations.
- (C) Because eager mode cannot compute gradients.
- (D) To fuse consecutive operations into fewer kernels, reducing memory traffic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: that is the PyTorch 2 design goal.
- (C) Wrong: eager autograd works fine.
- (D) Right: e.g. `x * w + b` followed by `relu` becomes one kernel.

</details>

**Q56 (single).** In eager mode on CUDA, what does a tensor returned by `c = a @ b` represent before synchronization?

- (A) A handle to device memory that will hold the result once the queued kernel runs; later GPU operations on the same stream see the correct value automatically.
- (B) A Python future object that must be awaited with `await`.
- (C) An uninitialized tensor that will raise an error if used.
- (D) A CPU copy of the result.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: kernels on the same stream execute in order.
- (B) Wrong: no `async`/`await` is involved.
- (C) Wrong: you can use `c` immediately in further operations; stream ordering guarantees correctness.
- (D) Wrong: the result is on the GPU.

</details>

---

## Part F — From a Python call to a kernel (Q57–Q64)

**Q57 (single).** What is the role of the c10 *dispatcher*?

- (A) It schedules training jobs on a cluster.
- (B) It splits batches across GPUs.
- (C) It routes each operator call to the right implementation based on dispatch keys (device, autograd, autocast, tensor subclasses, functorch transforms...).
- (D) It downloads missing kernels at run time.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that is a job scheduler such as SLURM.
- (B) Wrong: that is data parallelism (Chapter 24).
- (C) Right: keys are processed in priority order; e.g. Autograd runs before the CPU/CUDA backend kernel.
- (D) Wrong: kernels are compiled into the library (or generated by `torch.compile`), never downloaded.

</details>

**Q58 (multiple — select all that apply).** For `torch.add(a, b)` with a CPU tensor `a` that requires grad, which steps happen?

- (A) The operation is sent to the GPU if one exists.
- (B) The Autograd kernel records an `AddBackward0` node, then redispatches.
- (C) A CPU kernel computes the sum (vectorized, possibly multithreaded).
- (D) A new tensor with its own storage is returned.
- (E) The Python arguments are parsed against the operator's schema.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) Wrong: the device is determined by where the tensors live, never by what hardware exists.
- (B) Right.
- (C) Right: SIMD loops with OpenMP parallelism.
- (D) Right: out-of-place ops allocate a result (in-place ops would reuse `a`'s storage).
- (E) Right: schemas like `add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`.

</details>

**Q59 (single).** What does this print?

```python
# no-check
a = torch.ones(2, 3, requires_grad=True)
b = torch.full((2, 3), 2.0)
c = torch.add(a, b, alpha=10)
print(c[0, 0].item())
```

- (A) `12.0`
- (B) `21.0`
- (C) `30.0`
- (D) `3.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `torch.add(a, b, alpha=10)` computes $a + 10\,b = 1 + 20 = 21$.
- (D) ignores `alpha`; (A) computes $10a + b$; (C) computes $10(a+b)$.

</details>

**Q60 (multiple — select all that apply).** Which statements about `torch.ops.aten` are correct?

- (A) It is where `torch.compile` graphs and custom-operator registrations meet the operator library.
- (B) It exposes PyTorch's raw operator library to Python.
- (C) Calling ATen operators directly disables autograd.
- (D) `torch.ops.aten.add.Tensor(a, b, alpha=10)` gives the same result as `torch.add(a, b, alpha=10)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: compiled graphs are expressed in ATen ops; `torch.library` registers new ones (Chapter 25).
- (B) Right.
- (C) Wrong: the call still goes through the dispatcher, including the Autograd key.
- (D) Right: verified `torch.equal(c, d)` is `True`.

</details>

**Q61 (single).** What does a `Tensor` object fundamentally consist of?

- (A) Only a pointer to GPU memory.
- (B) A Python list and a dtype string.
- (C) Metadata (sizes, strides, storage offset, dtype, device) plus a reference to a reference-counted storage holding the bytes.
- (D) A NumPy array.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: CPU tensors exist, and metadata matters.
- (B) Wrong.
- (C) Right: several tensors (views) can share one storage with different metadata (Chapter 3).
- (D) Wrong: interoperable, but not the same object.

</details>

**Q62 (single).** Why is inference inside `torch.no_grad()` cheaper?

- (A) It switches to `float16` automatically.
- (B) The Autograd dispatch key is skipped, so no graph nodes are created and no intermediate tensors are saved for backward.
- (C) It runs the model on the GPU.
- (D) It deletes the model's parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: precision is unchanged (that would be autocast).
- (B) Right: less memory and less bookkeeping.
- (C) Wrong: devices are not changed.
- (D) Wrong.

</details>

**Q63 (multiple — select all that apply).** Which errors originate in the dispatch/kernel-selection stage?

- (A) A dtype error such as "expected scalar type Float but found Double" in a matmul.
- (B) A Python `SyntaxError` in your model file.
- (C) `NotImplementedError` for an operator with no kernel on the MPS backend.
- (D) A device-mismatch error between a CUDA and a CPU tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (D)–(A) Right: they arise because no kernel exists for the given combination of devices/dtypes, or inputs disagree.
- (B) Wrong: syntax errors happen when Python parses your file, before any PyTorch code runs.

</details>

**Q64 (single).** Which source file in the PyTorch repository declares the schemas of native operators?

- (A) `native_functions.yaml`
- (B) `setup.py`
- (C) `torch/__init__.py`
- (D) `CMakeLists.txt`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) Wrong: build scripts and the Python package entry point do not declare operator schemas.
- (A) Right: `aten/src/ATen/native/native_functions.yaml` lists every operator, its schema and its kernels per backend; code generation builds the bindings from it.

</details>

---

## Part G — Gradient descent by hand (Q65–Q74)

**Q65 (single).** In the hand-written loop, why is the update wrapped in `with torch.no_grad():`?

- (A) To zero the gradients.
- (B) To make the update faster on the GPU only.
- (C) Because `backward()` cannot run otherwise.
- (D) Because the update must not be recorded in the graph, and in-place modification of a leaf that requires grad is forbidden while grad mode is on.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: zeroing is separate (`w.grad.zero_()`).
- (B) Wrong: the reason is correctness, on every device.
- (C) Wrong: `backward()` was already called before the update.
- (D) Right: without it you get "a leaf Variable that requires grad is being used in an in-place operation" (verified).

</details>

**Q66 (multiple — select all that apply).** What goes wrong if you replace `w -= lr * w.grad` (inside `no_grad`) with `w = w - lr * w.grad` (outside `no_grad`)?

- (A) The graph keeps growing across iterations because each `w` depends on the previous one.
- (B) On the next iteration `w.grad` is `None` (and accessing it warns that `.grad` of a non-leaf is being accessed).
- (C) The new `w` is a non-leaf tensor with a `grad_fn`.
- (D) Nothing; the two forms are equivalent.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the chain of updates becomes part of the graph.
- (B) Right: `.grad` is only populated for leaves by default; PyTorch emits a `UserWarning` and returns `None`.
- (C) Right: verified `w.is_leaf` is `False`.
- (D) Wrong.

</details>

**Q67 (single).** What does this print?

```python
# no-check
x = torch.tensor([1., 2., 3.], requires_grad=True)
(x ** 2).sum().backward()
(x ** 2).sum().backward()
print(x.grad)
```

- (A) `tensor([4., 8., 12.])`
- (B) `tensor([1., 4., 9.])`
- (C) An error about backward through the graph a second time.
- (D) `tensor([2., 4., 6.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Each line builds a *new* graph, so there is no "second backward" error. Each backward adds $2x = [2, 4, 6]$ into `x.grad`, giving $[4, 8, 12]$ (verified).
- (B) is $x^2$, the function value.
- (C) would occur if the *same* graph were backpropagated twice.
- (D) would require zeroing between calls.

</details>

**Q68 (single).** For $L(w,b) = \frac1N\sum_i (wx_i + b - y_i)^2$, what is $\partial L/\partial b$?

- (A) $2b$
- (B) $\frac{1}{N}\sum_i (wx_i + b - y_i)^2$
- (C) $\frac{2}{N}\sum_i (wx_i + b - y_i)\,x_i$
- (D) $\frac{2}{N}\sum_i (wx_i + b - y_i)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- The inner derivative of $wx_i + b - y_i$ with respect to $b$ is 1, so (D).
- (A) ignores the data.
- (B) is $L$ itself.
- (C) is $\partial L/\partial w$.

</details>

**Q69 (multiple — select all that apply).** After fitting $y = 3x - 2 + \varepsilon$ with $\varepsilon\sim\mathcal{N}(0, 0.1^2)$, the final MSE is about $0.011$. Which statements are correct?

- (A) More iterations would reduce the loss to zero.
- (B) The fit is broken because the loss is not zero.
- (C) Gradient descent and `torch.linalg.lstsq` agree on $(w, b)$.
- (D) An MSE near $0.01$ is expected: it is the noise variance, the irreducible error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.**

- (A) Wrong: the loss had already converged; the minimum is about the noise variance.
- (B) Wrong: zero loss would indicate overfitting or noise-free data.
- (C) Right: both give $w = 3.0047$, $b = -2.0079$ in the chapter.
- (D) Right: the best linear predictor cannot remove independent noise.

</details>

**Q70 (single).** What happens if you call `loss.backward()` where `loss` has shape `(3,)`?

- (A) It sums the losses automatically.
- (B) It computes three separate gradients and stores them in a list.
- (C) `RuntimeError: grad can be implicitly created only for scalar outputs`.
- (D) It averages the losses automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) and (D) Wrong: no implicit reduction; you must reduce (`.sum()`/`.mean()`) or pass a `gradient=` vector (a vector-Jacobian product, Chapter 4).
- (B) Wrong: `.grad` holds one tensor per leaf.
- (C) Right (verified).

</details>

**Q71 (single).** For $L(\theta)=\tfrac12\lambda\theta^2$ with $\lambda=4$, gradient descent converges for learning rates in which interval?

- (A) $0 < \eta < 0.25$
- (B) $0 < \eta < 0.5$
- (C) $0 < \eta < 4$
- (D) $0 < \eta < 2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- The update is $\theta \leftarrow (1-\eta\lambda)\theta$; convergence needs $|1-4\eta| < 1$, i.e. $0 < \eta < 2/\lambda = 0.5$.
- (A) is only the range without oscillation ($\eta < 1/\lambda$); $0.25 \le \eta < 0.5$ still converges, oscillating.
- (D) uses $2$ instead of $2/\lambda$; (C) uses $\lambda$.

</details>

**Q72 (multiple — select all that apply).** In the learning-rate experiment with $\lambda = 4$ and 50 steps from $\theta=1$, which outcomes are correct?

- (A) $\eta = 0.55$ diverges, reaching about $9.1\times10^3$ after 50 steps.
- (B) $\eta = 0.25$ reaches exactly 0 after one step.
- (C) $\eta = 0.1$ diverges.
- (D) $\eta = 0.5$ oscillates between $+1$ and $-1$ forever.
- (E) $\eta = 0.45$ oscillates in sign while shrinking by a factor 0.8 per step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: factor $-1.2$; $1.2^{50}\approx 9100$.
- (B) Right: factor $1-0.25\cdot4 = 0$.
- (C) Wrong: factor $0.6$, converges to about $8\times10^{-12}$.
- (D) Right: factor $-1$; after an even number of steps $\theta = 1$.
- (E) Right: factor $-0.8$; $0.8^{50}\approx1.4\times10^{-5}$.

</details>

**Q73 (single).** What does `w.grad = None` do compared with `w.grad.zero_()` before the next `backward()`?

- (A) `None` makes the next backward raise an error.
- (B) It disables gradients for `w` permanently.
- (C) Both lead to the same next gradient; setting `None` frees the tensor and the next backward allocates a fresh one.
- (D) `zero_()` frees memory while `None` keeps it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: backward simply creates a new `.grad`.
- (B) Wrong: `requires_grad` is unchanged.
- (C) Right: this is what `optimizer.zero_grad()` does by default (`set_to_none=True`).
- (D) Wrong: it is the other way round.

</details>

**Q74 (multiple — select all that apply).** Which are among "the three bugs everybody writes once" in a hand-written loop?

- (A) Updating parameters outside `torch.no_grad()`.
- (B) Rebinding the parameter name with `w = w - lr * w.grad`.
- (C) Using `float32` instead of `float64`.
- (D) Forgetting to zero gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (D)–(B) Right: the three listed in Section 1.7.
- (C) Wrong: `float32` is the normal training precision.

</details>

---

## Part H — `nn.Module`, optimizers and the training loop (Q75–Q84)

**Q75 (single).** What is the correct order of the five core steps in one training iteration?

- (A) forward, `loss.backward()`, loss, `opt.zero_grad()`, `opt.step()`
- (B) forward, loss, `opt.zero_grad()`, `loss.backward()`, `opt.step()`
- (C) `opt.step()`, forward, loss, `loss.backward()`, `opt.zero_grad()`
- (D) `opt.zero_grad()`, `opt.step()`, forward, loss, `loss.backward()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Cannot call `backward` before the loss exists.
- (B) Right. (`zero_grad()` may also be the first line or come after `step()`.)
- (C) Steps before any gradient exists; on the first iteration nothing happens, and the order of later operations is wrong.
- (D) Zeroes gradients and then steps with none, i.e. the update uses no current gradient.

</details>

**Q76 (multiple — select all that apply).** Which statements about `model.eval()` are true?

- (A) It switches layers such as dropout and batch normalization to evaluation behaviour.
- (B) It disables gradient tracking.
- (C) Outputs of a model in eval mode still have `requires_grad=True` if parameters require grad and no `no_grad` context is active.
- (D) For evaluation you usually want both `model.eval()` and `torch.no_grad()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: it sets `self.training = False` recursively.
- (B) Wrong: that is `torch.no_grad()`/`inference_mode()`.
- (C) Right: verified, `m.eval(); m(x).requires_grad` is `True`.
- (D) Right.

</details>

**Q77 (single).** Why should you call `model(x)` rather than `model.forward(x)`?

- (A) `model(x)` is faster because it is compiled.
- (B) `forward` is private and raises an error.
- (C) There is no difference.
- (D) `__call__` runs registered forward pre-hooks and hooks (and other bookkeeping) around `forward`; calling `forward` directly bypasses them.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: no compilation happens.
- (B) Wrong: it is public and runs.
- (C) Wrong.
- (D) Right: hooks matter for profiling, feature extraction, some parametrizations (Chapter 7).

</details>

**Q78 (single).** By default in PyTorch 2.x, what does `optimizer.zero_grad()` do?

- (A) Sets each `.grad` to `None` (`set_to_none=True` is the default).
- (B) Resets the optimizer's momentum buffers.
- (C) Fills each `.grad` with zeros.
- (D) Sets the learning rate to zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: verified, `.grad` is `None` after `zero_grad()`; the signature is `zero_grad(self, set_to_none: bool = True)`.
- (B) Wrong: optimizer state (e.g. Adam moments) is untouched.
- (C) Was the old default; now only with `set_to_none=False`.
- (D) Wrong.

</details>

**Q79 (multiple — select all that apply).** The spiral MLP is `Linear(2,64) → Tanh → Linear(64,64) → Tanh → Linear(64,2)`. Which statements are correct?

- (A) Predictions are obtained with `logits.argmax(dim=1)`.
- (B) It has 4482 parameters.
- (C) Its output is two logits per example.
- (D) `nn.CrossEntropyLoss` expects probabilities, so a softmax layer must be added at the end.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: argmax over the class dimension; softmax is monotone, so argmax of logits equals argmax of probabilities.
- (B) Right: $192 + 4160 + 130$.
- (C) Right.
- (D) Wrong: `CrossEntropyLoss` takes raw logits and applies log-softmax internally (stably); adding a softmax would be a bug that hurts training.

</details>

**Q80 (single).** Where is the bug?

```python
# no-check
for xb, yb in loader:
    loss = loss_fn(model(xb), yb)
    loss.backward()
    opt.zero_grad()
    opt.step()
```

- (A) `loss_fn` must come after `backward()`.
- (B) `zero_grad()` between `backward()` and `step()` erases the gradients just computed, so `step()` sees no gradient and the parameters never change.
- (C) There is no bug.
- (D) `opt.step()` must come before `loss.backward()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) Right: with `set_to_none=True` the grads are `None`, and optimizers skip parameters whose grad is `None`. (Weight decay in some optimizers also does nothing for such parameters.)
- (C) Wrong.
- (A), (D) Wrong orders.

</details>

**Q81 (multiple — select all that apply).** Which statements about `torch.optim.Adam(model.parameters(), lr=1e-2)` are correct?

- (A) The optimizer stores references to the parameter tensors.
- (B) `opt.step()` reads each parameter's `.grad` to update it.
- (C) It computes gradients itself, so `loss.backward()` is optional.
- (D) It keeps per-parameter state such as first and second moment estimates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: `model.parameters()` yields the actual tensors.
- (B) Right.
- (C) Wrong: optimizers never compute gradients; autograd does.
- (D) Right: `exp_avg`, `exp_avg_sq`, `step`.

</details>

**Q82 (single).** In the spiral example the training accuracy reaches 1.000 while test accuracy is about 0.983. What is the best interpretation?

- (A) A bug in the accuracy function.
- (B) The learning rate is too small.
- (C) Mild overfitting: the network fits the training points perfectly, with a small generalization gap.
- (D) The test set is mislabeled.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: same function for both sets.
- (B) Wrong: training converged quickly.
- (C) Right: training loss near zero and a small gap; regularization (Chapter 11) targets this.
- (D) Wrong: generated labels are correct (noise moves points, not labels, and some noisy points cross into the other arm).

</details>

**Q83 (multiple — select all that apply).** What does mini-batching by `perm = torch.randperm(n)` and slicing achieve?

- (A) It guarantees that each batch has balanced classes.
- (B) Gradients are computed on subsets, giving cheaper and noisier updates than full-batch gradient descent.
- (C) Each epoch visits every training example exactly once.
- (D) The order is reshuffled every epoch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: a random permutation does not stratify; use a sampler for that (Chapter 9).
- (B) Right: stochastic (mini-batch) gradient descent.
- (C) Right: a permutation covers all indices once.
- (D) Right: `randperm` is called inside the epoch loop.

</details>

**Q84 (single).** Which is the main reason to construct the optimizer *after* moving the model to its device?

- (A) The learning rate depends on the device.
- (B) Adam only works on GPUs.
- (C) Optimizers cannot be constructed on the CPU.
- (D) It is the safe convention: the optimizer must hold the same parameter tensors the model uses; since `Module.to` moves parameters in place this usually works either way, but constructing last avoids subtle mismatches (e.g. with code that replaces parameters).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong.
- (C) Wrong.
- (D) Right, as discussed in Section 1.9.2.

</details>

---

## Part I — Saving and loading (Q85–Q90)

**Q85 (single).** What are the `state_dict` keys of `nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))`?

- (A) `['0.weight', '0.bias', '2.weight', '2.bias']`
- (B) `['linear1.weight', 'linear1.bias', 'linear2.weight', 'linear2.bias']`
- (C) `['weight', 'bias']`
- (D) `['0.weight', '0.bias', '1.weight', '1.bias']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Keys combine the submodule index in the `Sequential` with the parameter name. Index 1 is the `ReLU`, which has no parameters, so it is skipped (verified).
- (D) renumbers indices; (C) drops the module prefix; (B) invents names that `Sequential` does not create (you would get them from a custom module with attributes `linear1`, `linear2`).

</details>

**Q86 (multiple — select all that apply).** Which are good practices for saving and loading models?

- (A) Load any checkpoint downloaded from the internet with `weights_only=False` to avoid errors.
- (B) Use `map_location="cpu"` to open a GPU checkpoint on a CPU-only machine.
- (C) Save `model.state_dict()` rather than pickling the whole model object.
- (D) Load with `torch.load(path, weights_only=True)` (the default since PyTorch 2.6).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: pickle can execute arbitrary code; only use `weights_only=False` for files you created.
- (B) Right.
- (C) Right: robust to code refactoring; whole-object pickles depend on class definitions and import paths.
- (D) Right: restricts unpickling to tensors and safe types.

</details>

**Q87 (single).** You saved a whole model with `torch.save(model, buf)` and load it with `torch.load(buf)` on PyTorch 2.6+. What happens by default?

- (A) It loads to the GPU.
- (B) An `UnpicklingError` ("Weights only load failed...") because the default `weights_only=True` refuses arbitrary classes such as your module class.
- (C) It loads normally.
- (D) It loads only the weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (B) Right: verified; the message explains the two options (allow-list the class, or pass `weights_only=False` if you trust the file).
- (C) Wrong under the new default.
- (D) Wrong: nothing is partially loaded.

</details>

**Q88 (single).** What does `model.load_state_dict(sd)` return when all keys match?

- (A) `None`
- (B) The model
- (C) `True`
- (D) A result object that prints as `<All keys matched successfully>` (it lists missing and unexpected keys)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- It returns a named tuple `(missing_keys, unexpected_keys)` whose repr is `<All keys matched successfully>` when both are empty. With `strict=False` you inspect these lists.
- (A), (B), (C) are not what it returns.

</details>

**Q89 (multiple — select all that apply).** To *resume* training with Adam exactly where it stopped, the checkpoint must contain:

- (A) the Python source code of `torch.optim.Adam`
- (B) the model `state_dict`
- (C) the step/epoch counter (and scheduler state, if any)
- (D) the optimizer `state_dict` (moment estimates and step counts)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (B)–(C) Right: Exercise 1.8 shows that restoring both state dicts gives bitwise identical continuation. For full reproducibility you would also save RNG states (Chapter 10).
- (A) Wrong: the library code is not part of a checkpoint.

</details>

**Q90 (single).** A `Linear(4, 8)` layer's weight in a `state_dict` has shape:

- (A) `(8, 4)`
- (B) `(4, 8)`
- (C) `(8,)`
- (D) `(32,)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `(out_features, in_features)`.
- (B) is transposed; (D) would be a flattened weight (state dicts keep shapes); (C) is the bias shape.

</details>

---

## Part J — Reading the documentation and the source (Q91–Q95)

**Q91 (single).** In the signature `torch.sum(input, dim, keepdim=False, *, dtype=None)`, what does the bare `*` mean?

- (A) `dim` accepts any number of values.
- (B) `input` can be unpacked from a list.
- (C) Arguments after it (here `dtype`) are keyword-only.
- (D) It is a typo in the docs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Python's keyword-only marker: you must write `dtype=torch.float64`.
- (A), (B) describe `*args`-style unpacking, which a bare `*` does not do. (D) Wrong.

</details>

**Q92 (multiple — select all that apply).** Which statements about PyTorch naming conventions are correct?

- (A) Every in-place method also exists as a function `torch.<name>_`.
- (B) `zero_` and `uniform_` have no out-of-place twin method.
- (C) A trailing underscore (`add_`, `mul_`, `clamp_`) marks an in-place method that mutates the tensor and returns it.
- (D) `x.add_(1)` returns the same Python object as `x`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: verified, `hasattr(torch, "add_")` is `False`; in-place variants are mostly methods.
- (B) Right: they only make sense as in-place fills; out-of-place equivalents are factory functions.
- (C) Right.
- (D) Right: verified `y is x` is `True`.

</details>

**Q93 (single).** How do you see the Python implementation of `nn.Linear.forward`?

- (A) `inspect.getsource(nn.Linear.forward)`
- (B) `torch.ops.aten.linear.source()`
- (C) `print(nn.Linear.forward)`
- (D) `help(torch.add)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: it shows `return F.linear(input, self.weight, self.bias)`.
- (B) No such method.
- (C) Prints the function object's repr, not the code.
- (D) Shows docs of a different, C++-implemented function.

</details>

**Q94 (multiple — select all that apply).** Which pages of the official docs are *notes* (conceptual explanations) that every PyTorch user should read?

- (A) "Reproducibility"
- (B) "Broadcasting semantics"
- (C) "Autograd mechanics"
- (D) "CUDA semantics"
- (E) The alphabetical index of `torch.nn` layers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (C)–(A) Right: they are in the "Notes" section and explain behaviour.
- (E) Wrong: that is API reference, useful for lookup, not a conceptual note.

</details>

**Q95 (single).** An example from a blog post fails with an unexpected-keyword error on your machine. What should you check first?

- (A) Whether NumPy is installed.
- (B) Whether the docs/blog version matches your installed PyTorch version (the docs are versioned; arguments are added and deprecated over time).
- (C) Whether you used single or double quotes.
- (D) Whether your GPU is fast enough.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) cannot cause an unexpected-keyword error.
- (B) Right: compare `torch.__version__` with the docs version in the URL.

</details>

---

## Part K — Threads, seeds and reproducibility (Q96–Q100)

**Q96 (multiple — select all that apply).** Consider

```python
# no-check
torch.manual_seed(0); a = torch.rand(2)
torch.manual_seed(0); b = torch.rand(2)
```

Which statements are correct?

- (A) `torch.equal(a, b)` is `True`.
- (B) Calling `manual_seed` a second time raises an error.
- (C) The result depends on the number of CPU threads.
- (D) `a` is `tensor([0.4963, 0.7682])` on the CPU generator.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D.**

- (A) Right: reseeding restarts the same stream.
- (B) Wrong: you can reseed as often as you like.
- (C) Wrong: CPU random draws do not depend on the thread count.
- (D) Right: these are the first two uniform draws after `manual_seed(0)` (verified; also quoted in Chapter 2).

</details>

**Q97 (multiple — select all that apply).** Why use a private `torch.Generator` for data generation?

- (A) It makes data and model-initialization randomness separately controllable.
- (B) It is required on GPUs.
- (C) Its stream is independent of the global generator, so adding a layer (which consumes global random numbers at initialization) does not change the data.
- (D) It is faster than the global generator.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Right: e.g. `train(seed, data_seed)` in Exercise 1.14.
- (B) Wrong: optional on any device.
- (C) Right: the failure mode "my data changed when I added a layer" disappears.
- (D) Wrong: no speed difference to speak of.

</details>

**Q98 (multiple — select all that apply).** Which statements about reproducibility are correct?

- (A) `torch.use_deterministic_algorithms(True)` makes PyTorch raise an error when an operation has no deterministic implementation.
- (B) Results should be reported over several seeds.
- (C) Different thread counts can change floating-point results slightly because addition is not associative.
- (D) Bitwise reproducibility is expected on the same hardware, software versions and thread settings, with deterministic algorithms.
- (E) Seeding once guarantees identical results on any GPU model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: it errors rather than silently running nondeterministic kernels.
- (B) Right: a single seed is anecdote, not evidence (Chapter 31).
- (C) Right: parallel reductions sum in different orders.
- (D) Right.
- (E) Wrong: different GPUs and library versions use different kernels and reduction orders.

</details>

**Q99 (single).** Four experiments run at once on an 8-core machine, each with PyTorch's default thread count. What is the likely effect, and the fix?

- (A) Perfect scaling; no fix needed.
- (B) The processes crash.
- (C) PyTorch automatically detects the other processes and divides the cores.
- (D) Oversubscription (each process tries to use all cores), making all of them slower; set `torch.set_num_threads(2)` (or `OMP_NUM_THREADS=2`) in each.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: 32 threads compete for 8 cores, with context-switching and cache thrashing.
- (B) Wrong: they run, just slowly.
- (C) Wrong: there is no such coordination.
- (D) Right.

</details>

**Q100 (multiple — select all that apply).** Which habits make Jupyter-based PyTorch work less error-prone?

- (A) Restart the kernel and run all cells top to bottom before trusting a result.
- (B) Move reusable code into a package and import it.
- (C) Inspect `shape`, `dtype`, `device`, `requires_grad` and `grad_fn` first when something looks wrong.
- (D) Keep a model object from an earlier version of a cell and keep training it after changing the architecture code.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: stale state is the most common notebook bug.
- (B) Right: scripts and packages for anything run more than twice.
- (C) Right: most bugs are one of those five attributes.
- (D) Wrong: the object no longer matches the code; this is exactly the stale-state trap.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can set up, verify and debug a PyTorch environment and explain the execution model. Move on to [Chapter 2](../chapters/02-tensors-basics.md). |
| 75–89 | Solid: reread the sections of the parts where you lost points, then redo those questions. |
| 60–74 | Partial: work through the chapter's code blocks yourself and redo Exercises 1.3, 1.4, 1.8 and 1.11. |
| below 60 | Restart the chapter, running every example and predicting each output before you run it. |
