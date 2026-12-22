# Chapter 23 — Performance

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Decide whether a workload is bound by Python/dispatch overhead, memory bandwidth or arithmetic, using arithmetic intensity and the roofline model.
    2. Benchmark PyTorch code correctly: warm-up, synchronization, repetition statistics, thread control, `torch.utils.benchmark`.
    3. Remove eager-mode inefficiencies: Python loops, hidden synchronizations, needless copies, per-parameter optimizer loops, autograd bookkeeping at inference.
    4. Explain how `torch.compile` works (Dynamo, guards, graph breaks, AOTAutograd, Inductor), diagnose graph breaks and recompilations, and choose compile modes.
    5. Use mixed precision correctly: number formats, autocast op policies, dynamic loss scaling (implemented from scratch), bf16 versus fp16, TF32.
    6. Budget memory for training (parameters, gradients, optimizer state, activations) and trade compute for memory with activation checkpointing.
    7. Reason about CUDA's asynchronous execution: streams, events, synchronization points, pinned memory and CUDA graphs.

**Prerequisites:** [Chapter 3](03-tensors-advanced.md) (strides, contiguity, memory formats), [Chapter 6](06-numerics-linalg.md) (floating point), [Chapter 10](10-training-loop.md) (training loop), [Chapter 12](12-debugging-profiling.md) (profiler basics).

---

Performance work has one golden rule: **measure, then change one thing, then measure again**. Intuition about what is slow is wrong surprisingly often, and the effect of an optimization depends on the hardware, the tensor sizes, the PyTorch version and the rest of the program. This chapter gives you the mental models that tell you *where to look* and the tools that tell you *what is actually happening*, then walks through the main levers PyTorch offers: eager-mode hygiene, `torch.compile`, mixed precision, memory management and the CUDA execution model.

All code in this chapter runs on a CPU. GPU-specific code is shown in blocks marked `# gpu-only`, each next to a CPU version of the same idea. **Every timing number quoted in this chapter was measured on a small, shared CPU machine while other jobs were running; your absolute numbers will differ, sometimes by large factors.** What transfers is the *method* and the *direction* of the effects; always re-measure on your own hardware.

## 23.1 Where does the time go?

### 23.1.1 Three regimes

Every PyTorch operation you call goes through several layers: the Python interpreter executes your line, the call crosses into C++, the **dispatcher** selects an implementation based on device, dtype, autograd state and other "dispatch keys", autograd records a graph node if needed, and finally a **kernel** runs. A useful model of the time of one operation is

$$
t_{\text{op}}\approx t_{\text{overhead}}+\max\Big(\frac{\text{bytes moved}}{\text{bandwidth}},\ \frac{\text{FLOPs}}{\text{peak FLOP/s}}\Big).
$$

This gives three regimes:

1. **Overhead-bound.** Tiny tensors: the few microseconds of Python and dispatch dominate. Typical symptoms: GPU utilization is low, and making the tensors 10× larger barely changes the runtime. Fixes: batch work into fewer, larger operations; fuse operations (`torch.compile`); on GPU, CUDA graphs.
2. **Memory-bandwidth-bound.** Elementwise operations, reductions, normalization layers, most activation functions: each element is read and written once and used for one or two FLOPs. Fixes: fusion (read once, do many operations, write once), lower precision (fewer bytes), avoiding copies.
3. **Compute-bound.** Large matrix multiplications and convolutions: $O(n^3)$ FLOPs on $O(n^2)$ data. Fixes: use the fastest math units (TF32/bf16/fp16 tensor cores on GPU), good shapes (multiples of 8 or 16), fewer FLOPs (better algorithm).

### 23.1.2 Arithmetic intensity and the roofline

The **arithmetic intensity** $I$ of a kernel is FLOPs per byte moved. The **roofline model** (Williams, Waterman and Patterson, 2009) says achievable throughput is $\min(\text{peak FLOP/s},\ I\times\text{bandwidth})$. The *ridge point* $I^*=\text{peak}/\text{bandwidth}$ separates memory-bound ($I<I^*$) from compute-bound ($I>I^*$) kernels. For a modern data-centre GPU, $I^*$ is of order 100–300 FLOP/byte in half precision; for a CPU core it is of order 10.

| Operation (fp32, size $n$) | FLOPs | Bytes moved (min.) | Intensity |
|---|---|---|---|
| `y = x + 1` ($n$ elements) | $n$ | $8n$ | $0.125$ |
| `y = gelu(x)` | $\sim 10n$ | $8n$ | $\sim1$ |
| `C = A @ B` ($n\times n$) | $2n^3$ | $12n^2$ | $n/6$ |

The matrix product's intensity grows with $n$: large matmuls are compute-bound, while every elementwise op is memory-bound no matter how large. That single observation explains why fusing elementwise chains is the bread and butter of compilers, and why "the transformer's matmuls run at 70% of peak but the whole model at 40%".

The following block measures all three regimes on your CPU.

```python
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)

def bench(fn, reps):
    fn()                                   # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps

# 1) overhead: a tiny op costs microseconds regardless of its size
tiny = torch.ones(1)
t_tiny = bench(lambda: tiny + 1, 20000)
print(f"tiny add      : {t_tiny * 1e6:7.2f} us per call")

# 2) bandwidth: a large elementwise op
x = torch.randn(4_000_000)
t_add = bench(lambda: x + 1, 20)
gbs = 2 * x.numel() * 4 / t_add / 1e9     # read x, write result
print(f"large add     : {t_add * 1e3:7.2f} ms  ->  {gbs:5.1f} GB/s effective")

# 3) compute: a matrix product
n = 512
A, B = torch.randn(n, n), torch.randn(n, n)
t_mm = bench(lambda: A @ B, 10)
print(f"512^3 matmul  : {t_mm * 1e3:7.2f} ms  ->  {2 * n**3 / t_mm / 1e9:5.1f} GFLOP/s")
print(f"add  intensity: {1 / 8:.3f} FLOP/byte;  matmul intensity: {2 * n**3 / (3 * n * n * 4):.1f} FLOP/byte")
```

**What you should see.** On our machine (one thread, other jobs running): a tiny add took `16.70 us` per call, a 4-million-element add `17.63 ms` (an effective `1.8 GB/s`), and the $512^3$ matmul `12.44 ms`, i.e. `21.6 GFLOP/s`; the add has intensity `0.125` FLOP/byte while the matmul has `85.3`. On an idle modern desktop the add reaches tens of GB/s and the matmul tens to hundreds of GFLOP/s per core. The ratios carry the lesson: a tiny add costs microseconds (pure overhead, since the arithmetic takes nanoseconds); the large add moves bytes at a rate set by memory bandwidth, doing a fraction of a FLOP per byte; the matmul does hundreds of times more arithmetic per byte and reaches a far higher FLOP rate.

!!! warning "Pitfalls"
    - Optimizing the arithmetic of a memory-bound kernel: it changes nothing. Count bytes first.
    - Concluding that "the GPU is slow" from a model made of many tiny ops: it is overhead-bound, and the GPU is idle between launches.
    - Forgetting that a matmul of shape `(B, d) @ (d, d)` with small `B` (e.g. inference with batch 1) has intensity about $B/2$ and is memory-bound.

## 23.2 Benchmarking correctly

### 23.2.1 The rules

1. **Warm up.** The first call pays for lazy initialization: memory allocation, kernel selection (cuDNN autotuning), JIT compilation (`torch.compile`), CPU frequency ramp-up, page faults. Exclude it.
2. **Synchronize on asynchronous devices.** CUDA kernels are *queued*; `time.perf_counter()` around a GPU op measures the time to launch it, not to run it. Call `torch.cuda.synchronize()` before reading the clock, or use CUDA events (section 23.8).
3. **Repeat and use robust statistics.** Report the median (or the minimum for micro-benchmarks) over many runs, with the spread; individual runs fluctuate by tens of percent on a shared machine.
4. **Control threads.** CPU results depend strongly on the number of intra-op threads; fix it explicitly when comparing.
5. **Benchmark what you will run.** Same shapes, dtypes, memory layout and `requires_grad` as in the real program; a kernel can be fast for $1024\times1024$ and slow for $1000\times1000$.
6. **Avoid measuring the measurement.** Don't call `.item()` or print inside the timed loop unless that is what you want to measure.

### 23.2.2 `torch.utils.benchmark`

PyTorch ships a benchmarking module that implements these rules: `Timer` handles warm-up, sets the thread count, synchronizes CUDA automatically, and `blocked_autorange` chooses the number of repetitions to reach a target total time and returns a `Measurement` with median and interquartile range. `Compare` prints tables over parameter sweeps.

```python
import time
import torch
import torch.utils.benchmark as benchmark

torch.manual_seed(0)
x = torch.randn(256, 256)

# naive: one call, no warm-up
t0 = time.perf_counter(); x @ x; naive = time.perf_counter() - t0

t = benchmark.Timer(stmt="x @ x", globals={"x": x}, num_threads=1, label="matmul", sub_label="256")
m = t.blocked_autorange(min_run_time=0.5)
print(f"naive single call : {naive * 1e6:8.1f} us")
print(f"Timer median      : {m.median * 1e6:8.1f} us  (IQR {m.iqr * 1e6:.1f} us, {m.number_per_run} runs per block,"
      f" {len(m.times)} blocks)")

# a small sweep printed with Compare
results = []
for n in (64, 128, 256):
    for dtype in (torch.float32, torch.float64):
        a = torch.randn(n, n, dtype=dtype)
        results.append(benchmark.Timer("a @ a", globals={"a": a}, num_threads=1,
                                       label="square matmul", sub_label=f"n={n}",
                                       description=str(dtype)).blocked_autorange(min_run_time=0.2))
cmp = benchmark.Compare(results)
cmp.trim_significant_figures()
cmp.print()
```

**What you should see.** The naive single call took `46070.9 us` — about 20 times longer than the steady-state median of `2359.7 us` reported by `Timer` (IQR `12.2 us` over 23 blocks of 10 runs), because the first call pays for lazy initialization. The `Compare` table shows the median for each size and dtype: `48`, `250` and `2350` us in `float32` versus `70`, `489` and `5000` us in `float64` for $n=64,128,256$ — double precision costs about twice as much, as it moves twice the bytes and uses half-width SIMD lanes. Your numbers will differ; the table format will not.

!!! warning "Pitfalls"
    - Timing GPU code without synchronization: you measure launch latency (microseconds) and conclude the kernel is free.
    - Benchmarking with `requires_grad=True` inputs when production runs under `inference_mode`, or vice versa: autograd bookkeeping changes the cost of small ops.
    - Comparing two variants in one process where the second benefits from the first's warm-up (caches, allocator). Interleave or randomize the order.
    - Python's `timeit` with default settings disables garbage collection and doesn't synchronize CUDA; `torch.utils.benchmark` handles both.

### 23.2.3 A device-agnostic timing helper

When you write code that must run on both CPU and GPU, centralize the synchronization:

```python
import time
import torch

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

def time_it(fn, device, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
a = torch.randn(512, 512, device=device)
print(f"device {device.type}: median matmul time {time_it(lambda: a @ a, device) * 1e3:.2f} ms")
```

**What you should see.** On a CPU-only machine the helper reports the median CPU time (`36.32 ms` for a $512\times512$ matmul on our busy machine, three times slower than the uncontended measurement of section 23.1 — another reminder to report the environment). On a GPU machine the same code synchronizes before every clock read and reports kernel time rather than launch time.

## 23.3 CPU threads and parallelism

PyTorch on CPU parallelizes inside an operation (**intra-op** parallelism, OpenMP or the native thread pool) and, for TorchScript and some `torch.jit.fork` workloads, across operations (**inter-op**). The defaults usually equal the number of physical cores. Relevant controls:

| Control | Effect |
|---|---|
| `torch.set_num_threads(n)` / `torch.get_num_threads()` | intra-op threads for this process |
| `torch.set_num_interop_threads(n)` | inter-op pool (set once, before any parallel work) |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | environment variables read at startup |
| `DataLoader(num_workers=k)` | separate *processes* for data loading, each with its own threads |

The classic CPU performance bug is **oversubscription**: $k$ processes (data-loader workers, several training processes, MPI ranks) each spawning one thread per core, so the machine runs $k\times$cores threads that fight over caches and the scheduler. Rule of thumb: (processes) × (threads per process) ≤ physical cores. PyTorch's data-loader workers set their own intra-op threads to 1 for this reason, and `torchrun` sets `OMP_NUM_THREADS=1` by default for multi-process jobs ([Chapter 24](24-distributed-training.md)).

```python
import torch
import torch.utils.benchmark as benchmark

torch.manual_seed(0)
print("default threads:", torch.get_num_threads(), " inter-op threads:", torch.get_num_interop_threads())
x = torch.randn(1024, 1024)
for threads in (1, 2):
    m = benchmark.Timer("x @ x", globals={"x": x}, num_threads=threads).blocked_autorange(min_run_time=0.5)
    print(f"{threads} thread(s): median {m.median * 1e3:6.2f} ms")
small = torch.randn(64, 64)
for threads in (1, 2):
    m = benchmark.Timer("s @ s", globals={"s": small}, num_threads=threads).blocked_autorange(min_run_time=0.2)
    print(f"64x64 with {threads} thread(s): median {m.median * 1e6:6.1f} us")
```

**What you should see.** On our machine the defaults were `2` intra-op and `4` inter-op threads. With every core already busy with other jobs, two threads were *slower* than one for the $1024\times1024$ matmul (`301.94 ms` versus `264.46 ms`) and dramatically slower for the $64\times64$ one (`40076.7 us` versus `100.1 us`): extra threads that have to wait for a free core are pure overhead. This is oversubscription in action. On an idle machine you would instead see close to a 2× speed-up for the large matmul and little change for the small one. Threads help large operations and do little (or harm) for small ones, because forking work to a thread pool has its own overhead.

!!! warning "Pitfalls"
    - Setting `torch.set_num_interop_threads` after parallel work has started raises an error; set it at program start.
    - Running $N$ training processes on an $N$-core node without `OMP_NUM_THREADS=1` (or an appropriate split): each process grabs every core.
    - Measuring on a shared node while other jobs run (as we did here): use the minimum or median of many runs, and report the environment.

## 23.4 Eager-mode efficiency

Before reaching for compilers, remove the inefficiencies that no compiler can fix — or that make compilation harder.

### 23.4.1 Vectorize: replace Python loops with tensor operations

Every Python-level iteration pays the per-operation overhead of section 23.1. Expressing the computation as a few large tensor operations (broadcasting, `einsum`, `index_add_`, `scatter`, batched `linalg`; [Chapter 3](03-tensors-advanced.md)) is usually the biggest single win.

```python
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
X = torch.randn(300, 3)          # e.g. 300 atoms in 3D

def pairwise_loop(X):
    n = X.shape[0]
    D = torch.empty(n, n)
    for i in range(n):
        for j in range(n):
            D[i, j] = torch.sqrt(((X[i] - X[j]) ** 2).sum())
    return D

def pairwise_broadcast(X):
    diff = X[:, None, :] - X[None, :, :]                       # (n, n, 3)
    return diff.pow(2).sum(-1).sqrt()

def pairwise_gram(X):
    sq = (X * X).sum(1)
    return (sq[:, None] + sq[None, :] - 2 * X @ X.T).clamp_min(0).sqrt()

for name, fn, reps in [("python loop", pairwise_loop, 1), ("broadcast", pairwise_broadcast, 20),
                       ("gram trick", pairwise_gram, 20), ("torch.cdist", lambda X: torch.cdist(X, X), 20)]:
    fn(X)
    t0 = time.perf_counter()
    for _ in range(reps):
        D = fn(X)
    dt = (time.perf_counter() - t0) / reps
    print(f"{name:12s} {dt * 1e3:9.2f} ms   max |D - D_ref| = {(D - pairwise_broadcast(X)).abs().max():.1e}")
```

**What you should see.** The double Python loop took `8357.89 ms` (90,000 iterations of several tiny ops each), broadcasting `10.61 ms`, the Gram trick `1.02 ms` and `torch.cdist` `1.40 ms` — almost four orders of magnitude between the slowest and the fastest. The loop and the broadcast agree exactly, while the Gram trick and `cdist` (which uses the same trick for large inputs by default) differ from them by up to `1.4e-03`. The Gram-matrix trick turns the problem into a matmul (compute-bound and highly optimized) but trades accuracy for speed: $\|x\|^2+\|y\|^2-2x\cdot y$ suffers cancellation for nearby points, which is why its error is larger and why `cdist` offers `compute_mode` options.

### 23.4.2 Avoid hidden synchronizations and host round trips

On a GPU, any operation that needs a *value* on the host forces the CPU to wait for all queued kernels: `.item()`, `.cpu()`, `.numpy()`, `print(tensor)`, `if tensor > 0:` (Python `bool` of a tensor), `torch.nonzero`, boolean-mask indexing `x[mask]` (its output size depends on the data), and `.tolist()`. One `.item()` per training step to log the loss is often acceptable; one per sample in an inner loop destroys throughput. Patterns:

- Accumulate metrics as tensors (`running_loss += loss.detach()`) and call `.item()` once every $k$ steps.
- Replace data-dependent Python control flow with `torch.where`.
- Use `torch.cuda.set_sync_debug_mode("warn")` to make PyTorch warn on synchronizing calls (GPU only).

```python
import torch

torch.manual_seed(0)
losses = [torch.rand(()) for _ in range(1000)]
# pattern 1: one host round trip per step (a sync on GPU each time)
total_py = 0.0
for l in losses:
    total_py += l.item()
# pattern 2: accumulate on the device, read once
total_t = torch.zeros(())
for l in losses:
    total_t += l.detach()
print(round(total_py, 4), round(total_t.item(), 4))

# data-dependent branch replaced by torch.where (no host round trip, compile-friendly)
x = torch.randn(5)
y_branchy = torch.stack([v * 2 if v > 0 else v for v in x])   # 5 host reads of v > 0
y_where = torch.where(x > 0, x * 2, x)
print(torch.equal(y_branchy, y_where))
```

**What you should see.** Both totals agree (`500.9248` vs `500.9247`, a last-digit difference from summation order in `float64` Python floats versus a `float32` tensor), and the branchy and `torch.where` versions give identical tensors (`True`).

### 23.4.3 Fewer kernels in the optimizer: foreach and fused

A naive optimizer step launches several small kernels *per parameter tensor*. A model with 500 parameter tensors and Adam therefore launches thousands of tiny kernels per step. PyTorch's optimizers have three implementations:

- `foreach=False`: a Python loop over parameters (the reference);
- `foreach=True`: multi-tensor `torch._foreach_*` kernels that process lists of tensors per launch (default on CUDA when possible);
- `fused=True`: a single fused kernel for the whole update (supported for Adam/AdamW/SGD on CUDA and, in recent versions, on CPU).

They compute the same update (up to floating-point reassociation).

```python
import copy
import time
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
model = nn.Sequential(*[nn.Linear(32, 32) for _ in range(100)])     # 200 small parameter tensors

def time_step(kind, reps=20):
    m = copy.deepcopy(model)                    # deepcopy does NOT copy .grad, so set grads afterwards
    g = torch.Generator().manual_seed(1)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)
    kwargs = {"foreach": False} if kind == "for-loop" else {"foreach": True} if kind == "foreach" else {"fused": True}
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, **kwargs)
    opt.step()                                   # warm-up (creates state)
    t0 = time.perf_counter()
    for _ in range(reps):
        opt.step()
    return (time.perf_counter() - t0) / reps, m

results = {}
for kind in ("for-loop", "foreach", "fused"):
    try:
        dt, m = time_step(kind)
        results[kind] = m
        print(f"{kind:9s} {dt * 1e3:7.2f} ms per step")
    except (RuntimeError, ValueError) as e:
        print(f"{kind:9s} not available here: {type(e).__name__}")
ref = list(results["for-loop"].parameters())
for kind, m in results.items():
    diff = max((a - b).abs().max().item() for a, b in zip(ref, m.parameters()))
    print(f"max |{kind} - for-loop| = {diff:.1e}")
```

**What you should see.** On our machine one Adam step over 200 small tensors took `62.12 ms` with the Python loop, `39.43 ms` with `foreach` and `13.07 ms` with `fused` (the gains are much larger on GPUs, where each saved kernel launch is worth several microseconds). The `foreach` result is bit-identical to the loop, and the fused kernel differs by at most `1.5e-08` — floating-point reassociation, not a different algorithm. Note the first comment in the code: `copy.deepcopy` does not copy `.grad`; without setting gradients after copying, the optimizer would skip every parameter and "run" in microseconds.

### 23.4.4 Inference: `inference_mode`, `eval`, and avoiding bookkeeping

At inference, autograd bookkeeping is pure overhead. `torch.no_grad()` skips graph construction; `torch.inference_mode()` additionally skips version-counter and view tracking, which is measurably faster for small ops, at the price that tensors created inside cannot later be used in autograd ([Chapter 4](04-autograd-basics.md)). Don't forget `model.eval()` — it changes *behaviour* (dropout, batch norm), not speed.

```python
import time
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
x = torch.randn(8, 64)

def run(ctx, reps=3000):
    with ctx():
        for _ in range(50):
            net(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            y = net(x)
    return (time.perf_counter() - t0) / reps * 1e6, y

import contextlib
for name, ctx in [("grad enabled", contextlib.nullcontext), ("no_grad", torch.no_grad),
                  ("inference_mode", torch.inference_mode)]:
    us, y = run(ctx)
    print(f"{name:15s} {us:6.1f} us per forward   requires_grad={y.requires_grad}  is_inference={y.is_inference()}")
```

**What you should see.** Per forward pass of a small MLP with a batch of 8: `262.5 us` with autograd enabled, `172.4 us` under `no_grad` and `200.7 us` under `inference_mode` on our busy machine. Disabling autograd clearly helps; the difference between `no_grad` and `inference_mode` is within the noise of a shared machine here (on an idle machine `inference_mode` is usually slightly faster). The flags confirm the semantics: only the last output is an inference tensor.

### 23.4.5 Layout, copies and dtypes

- **Contiguity.** Many kernels need contiguous inputs and silently call `.contiguous()` (a copy) on a transposed or sliced tensor. Keep tensors in the layout the next operation wants; check with `x.is_contiguous()` and `x.stride()`.
- **Memory format.** Convolutions on GPU tensor cores are faster in `channels_last` (NHWC) format: `model.to(memory_format=torch.channels_last)` and the same for inputs ([Chapter 13](13-cnns.md)).
- **In-place and `out=`.** `x.add_(y)` and `torch.add(x, y, out=buf)` avoid allocating a result; useful in tight loops but dangerous under autograd ([Chapter 3](03-tensors-advanced.md), version counters).
- **Dtypes.** `float64` is 2× the bytes of `float32` and (on most GPUs) many times slower; use it only where accuracy needs it ([Chapter 6](06-numerics-linalg.md)). Integer indices should be `int64` (PyTorch's default) or `int32` only where an API accepts it.
- **Shapes.** Matrix dimensions that are multiples of 8 (fp16/bf16) or 16 map onto tensor cores efficiently; padding a vocabulary from 50257 to 50304 is a well-known speed-up for GPT models.
## 23.5 `torch.compile`

### 23.5.1 What problem does it solve?

Eager PyTorch executes one operation at a time: each op reads its inputs from memory, writes its output to memory, and pays the dispatch overhead. A chain like `gelu(x @ W + b) * mask` therefore makes several round trips through memory and several launches. A compiler that sees the *whole* chain can **fuse** the elementwise tail into one kernel (read once, write once), remove intermediate allocations, choose better kernels, and — with CUDA graphs — remove launch overhead. `torch.compile`, introduced in PyTorch 2.0 (Ansel et al., 2024), does this without asking you to rewrite your model in a restricted language: you keep writing Python.

### 23.5.2 The pipeline

`torch.compile(fn_or_module)` returns a wrapper. On the first call:

1. **TorchDynamo** hooks into CPython's frame evaluation (PEP 523) and *symbolically executes the Python bytecode* of your function. Tensor operations are recorded into an **FX graph**; ordinary Python (loops over constants, attribute access, `if` on non-tensor values) is evaluated at trace time and disappears from the graph. Dynamo also records **guards**: conditions under which the captured graph is valid (tensor shapes, dtypes, devices, `requires_grad`, values of Python globals and constants used during tracing).
2. When Dynamo meets something it cannot trace — printing, a call into an unsupported C extension, data-dependent Python control flow such as `if x.sum() > 0:` — it inserts a **graph break**: the graph so far is compiled, the offending code runs in normal Python, and tracing resumes in a new graph afterwards.
3. **AOTAutograd** traces the backward pass ahead of time, producing joint forward and backward graphs, decomposes high-level ops into a smaller set of primitives, and decides which activations to save (a min-cut "rematerialization" that may recompute cheap ops instead of storing them).
4. A **backend** compiles each graph. The default, **TorchInductor**, generates Triton kernels for GPUs and C++/OpenMP code for CPUs, fusing pointwise and reduction ops and calling vendor libraries for matmuls and convolutions.

On later calls the guards are checked (cheaply); if they pass, the compiled code runs. If a guard fails — say, a new input shape — Dynamo **recompiles**. By default the first recompilation due to a shape change marks that dimension as dynamic and produces a shape-polymorphic graph ("automatic dynamic shapes"), so a function called with many sizes is typically compiled twice, not once per size.

### 23.5.3 Seeing what Dynamo captures: custom backends and `explain`

A backend is just a callable `backend(gm: torch.fx.GraphModule, example_inputs) -> callable`. Writing one that prints the graph and returns `gm.forward` is the quickest way to see what Dynamo captured — and it needs no C++ compiler, so it runs anywhere.

```python
import torch

graphs = []
def inspect_backend(gm, example_inputs):
    graphs.append(gm)
    return gm.forward                   # run the captured graph eagerly

def f(x, w):
    y = torch.relu(x @ w)
    for _ in range(2):                  # a Python loop over a constant: unrolled at trace time
        y = y * 2 + 1
    return y.sum()

cf = torch.compile(f, backend=inspect_backend)
torch.manual_seed(0)
x, w = torch.randn(4, 3), torch.randn(3, 5)
print("compiled == eager:", torch.allclose(cf(x, w), f(x, w)))
print("graphs captured:", len(graphs))
print(graphs[0].code)
```

**What you should see.** The compiled function matches eager (`True`) and Dynamo captured a single graph. The printed FX code shows `matmul`, `relu`, and then the two loop iterations *unrolled* (`mul`, `y_1`, `mul_1`, `y_2`) followed by `sum_1`: the Python `for` loop has vanished, because Dynamo executed it at trace time. The `= None` assignments are Dynamo freeing intermediates as early as possible.

`torch._dynamo.explain` runs Dynamo only and reports how many graphs and graph breaks a function produces, with the reasons:

```python
import torch
import torch._dynamo as dynamo

def leaky(x):
    y = x.sin()
    if y.sum() > 0:           # data-dependent Python branch -> graph break
        y = y * 2
    print("debug")            # side effect: rejected under fullgraph=True
    return y.cos()

def clean(x):
    y = x.sin()
    y = torch.where(y.sum() > 0, y * 2, y)   # branch expressed as a tensor op
    return y.cos()

torch.manual_seed(0)
x = torch.randn(10)
for fn in (leaky, clean):
    dynamo.reset()
    e = dynamo.explain(fn)(x)
    print(f"{fn.__name__:6s}: {e.graph_count} graph(s), {e.graph_break_count} graph break(s)")
    for br in e.break_reasons:
        print("   reason:", str(br.reason).splitlines()[0][:70])
```

**What you should see.** `leaky : 2 graph(s), 1 graph break(s)` with reason `generic_jump TensorVariable()` — Dynamo cannot decide a Python `if` on a tensor value at trace time. (Only the data-dependent branch is reported as a break in this run; a side effect such as `print` is always rejected under `fullgraph=True`, as the next block shows, so use that flag when you need certainty.) `clean : 1 graph(s), 0 graph break(s)`: the `torch.where` version stays inside the graph. (The `print` inside `leaky` executes during the explain run, so the word `debug` also appears in the output.) Each break costs a return to Python, splits the fusion opportunities in two, and in training can force extra activations to be saved at the boundary.

### 23.5.4 `fullgraph=True`, recompilation and dynamic shapes

When you need a single graph (for export, CUDA graphs, or simply to be sure), pass `fullgraph=True`: a graph break then raises an error instead of silently splitting.

```python
import torch
import torch._dynamo as dynamo

def with_print(x):
    print("side effect")
    return x + 1

try:
    torch.compile(with_print, backend="eager", fullgraph=True)(torch.randn(2))
except Exception as e:
    print(type(e).__name__, "->", str(e).splitlines()[0][:60])

# recompilation: count graphs per call pattern
compiled = []
def counting_backend(gm, ex):
    compiled.append(tuple(ex[0].shape) if hasattr(ex[0], "shape") else ex[0])
    return gm.forward

for dynamic in (None, False, True):
    dynamo.reset(); compiled.clear()
    g = torch.compile(lambda x: (x * 2).sin().sum(0), backend=counting_backend, dynamic=dynamic)
    for n in (3, 4, 5, 6, 7):
        g(torch.randn(n, 2))
    print(f"dynamic={dynamic!s:5s}: {len(compiled)} compilation(s) for 5 different sizes")
```

**What you should see.** `Unsupported -> Failed to trace builtin operator` (the `print`), then `dynamic=None : 2 compilation(s)`, `dynamic=False: 5 compilation(s)` and `dynamic=True : 1 compilation(s)` for the same five input sizes. With the default (`dynamic=None`) the first call compiles a static graph for size 3; the size-4 call fails the guard, Dynamo marks the dimension dynamic, and that second, shape-polymorphic graph serves all later sizes. `dynamic=False` forces one compilation per size (until the recompile limit is hit, after which PyTorch falls back to eager with a warning); `dynamic=True` compiles a dynamic graph immediately.

Related tools:

- `torch._dynamo.mark_dynamic(x, dim)` marks a dimension dynamic before the first call (e.g. sequence length).
- `torch.compiler.disable` (decorator) excludes a function from compilation — useful for logging code or a known-unsupported library call.
- Environment variable `TORCH_LOGS` controls compiler logging:

```bash
TORCH_LOGS="graph_breaks,recompiles" python train.py     # why did it break / recompile?
TORCH_LOGS="+dynamo" python train.py                      # very verbose Dynamo trace
TORCH_LOGS="output_code" python train.py                  # print the generated Triton/C++ code
TORCH_COMPILE_DEBUG=1 python train.py                     # dump everything to ./torch_compile_debug
```

### 23.5.5 Inductor on CPU: a fused elementwise chain

The block below compiles a chain of elementwise operations with the default Inductor backend. **It needs a working C++ compiler** (Inductor generates and compiles C++ on CPU); on our machine `g++` is present. The first call includes compilation time (tens of seconds on a small CPU); later calls run the fused kernel.

```python
import time
import torch
import torch.utils.benchmark as benchmark

torch.manual_seed(0)

def chain(x):
    # 6 elementwise ops: eager makes 6 passes over memory, a fused kernel makes 1
    y = x * 1.5 + 0.5
    y = torch.tanh(y)
    y = y * torch.sigmoid(y)
    return y - 0.1 * x

x = torch.randn(2_000_000)
compiled = torch.compile(chain)
t0 = time.perf_counter()
out = compiled(x)
print(f"first call (includes compilation): {time.perf_counter() - t0:.1f} s")
print("max |compiled - eager| =", f"{(out - chain(x)).abs().max().item():.1e}")
for name, fn in [("eager", chain), ("compiled", compiled)]:
    m = benchmark.Timer("fn(x)", globals={"fn": fn, "x": x}, num_threads=1).blocked_autorange(min_run_time=0.5)
    print(f"{name:8s} median {m.median * 1e3:6.2f} ms")
```

**What you should see.** On our machine the first call took `14.0 s` (tracing plus C++ code generation and compilation). The compiled result matches eager to `1.8e-07` (fusion changes the order of floating-point operations slightly, so bitwise equality is not expected). Steady state: eager `103.18 ms`, compiled `36.12 ms` per call — about 2.9× faster, because the fused kernel reads `x` once and writes the result once instead of materializing every intermediate. The absolute times reflect a busy shared CPU; the speed-up from fusing a memory-bound chain is the transferable part.

!!! warning "Pitfalls"
    - Timing the first call of a compiled function: it includes tracing and code generation. Always warm up (and expect *recompilations* to cost the same again).
    - Graph breaks hidden in "harmless" code: `print`, logging, `.item()`, `.tolist()`, NumPy calls on tensors, Python `bool(tensor)`. Run `explain` or `TORCH_LOGS=graph_breaks`.
    - Recompilation storms: a Python scalar that changes every step (e.g. a step counter or learning rate passed as a Python `float`) becomes a guarded constant and triggers a recompile on every new value. Pass it as a tensor instead.
    - Compiling the whole training step including the optimizer without checking that the optimizer step is captured; `torch.compile` supports compiling `opt.step()` in recent versions, but test it.
    - Expecting `torch.compile` to speed up a model dominated by large matmuls: they already run near peak; the gains come from the surrounding memory-bound ops and overhead.

### 23.5.6 Compile modes

| `mode=` | What it does | When to use |
|---|---|---|
| `"default"` | Inductor with fusion, good compile time | Start here |
| `"reduce-overhead"` | Adds **CUDA graphs**: records the kernel launches once and replays them with one launch | Small batches / many small ops on GPU (inference, RL, small models); requires static shapes and stable memory addresses |
| `"max-autotune"` | Benchmarks multiple kernel configurations (Triton matmul templates, etc.) and uses CUDA graphs | Long training or serving runs where minutes of compile time pay off |
| `"max-autotune-no-cudagraphs"` | Autotuning without CUDA graphs | When CUDA graphs are incompatible with your code |

Other options: `backend="eager"` (Dynamo only, for debugging capture), `backend="aot_eager"` (Dynamo + AOTAutograd, no code generation — isolates Inductor bugs), `options={...}` for Inductor knobs. A minimal debugging ladder when compiled results differ from eager: try `"eager"`, then `"aot_eager"`, then `"inductor"`; the first backend at which the discrepancy appears tells you which layer is responsible.

## 23.6 Mixed precision

### 23.6.1 Number formats

| Format | Bits (sign/exponent/mantissa) | Machine epsilon | Largest finite | Smallest normal |
|---|---|---|---|---|
| fp32 | 1/8/23 | $1.19\times10^{-7}$ | $3.4\times10^{38}$ | $1.18\times10^{-38}$ |
| TF32 (matmul internal) | 1/8/10 | $9.8\times10^{-4}$ | $3.4\times10^{38}$ | $1.18\times10^{-38}$ |
| fp16 | 1/5/10 | $9.8\times10^{-4}$ | 65504 | $6.1\times10^{-5}$ |
| bf16 | 1/8/7 | $7.8\times10^{-3}$ | $3.4\times10^{38}$ | $1.18\times10^{-38}$ |

The two 16-bit formats fail in different ways. **fp16** has a small *range*: values above 65504 overflow to `inf` and gradients below about $6\times10^{-8}$ (the smallest subnormal) underflow to 0. **bf16** has the full fp32 range but only about 2–3 significant decimal digits. So fp16 training needs **loss scaling** to keep small gradients representable, while bf16 usually does not, but accumulations in bf16 lose accuracy quickly. In both cases, matrix multiplications accumulate in fp32 internally, and master weights and optimizer states are kept in fp32.

```python
import torch

for dt in (torch.float16, torch.bfloat16, torch.float32):
    fi = torch.finfo(dt)
    print(f"{str(dt):15s} eps={fi.eps:.3e}  max={fi.max:.3e}  smallest normal={fi.smallest_normal:.3e}")
print("1 + 1e-3 in fp16:", torch.tensor(1 + 1e-3, dtype=torch.float16).item(),
      "  in bf16:", torch.tensor(1 + 1e-3, dtype=torch.bfloat16).item())
print("1e-8 in fp16:", torch.tensor(1e-8).half().item(), "  in bf16:", torch.tensor(1e-8).bfloat16().item())
print("70000 in fp16:", torch.tensor(70000.0).half().item(), "  in bf16:", torch.tensor(70000.0).bfloat16().item())

# accumulation: summing 10000 copies of 0.01 sequentially in each dtype
for dt in (torch.float16, torch.bfloat16, torch.float32):
    s = torch.zeros((), dtype=dt)
    for _ in range(10000):
        s = s + torch.tensor(0.01, dtype=dt)
    print(f"sequential sum in {str(dt):15s}: {s.item():.4f} (exact 100)")
```

**What you should see.** fp16 has eps `9.766e-04` and max `6.550e+04`; bf16 has eps `7.812e-03` but the same max (`3.390e+38`) and smallest normal (`1.175e-38`) as fp32. $1+10^{-3}$ is representable in fp16 (`1.0009765625`) but rounds to `1.0` in bf16; $10^{-8}$ underflows to `0.0` in fp16 but survives in bf16; 70000 overflows to `inf` in fp16 but is `70144.0` in bf16 (rounded to 3 significant digits). Summing 0.01 ten thousand times sequentially gives `32.0000` in fp16, `4.0000` in bf16 and `100.0030` in fp32. The last lines are why autocast keeps reductions and losses in fp32, and why optimizers keep fp32 master weights: once the running sum is large, adding a small increment rounds to no change at all.

### 23.6.2 Autocast

`torch.autocast(device_type, dtype)` is a context manager that changes the dtype in which *eligible* operations run, without changing your model code. Internally it is a dispatch key: when an op is called inside the region, autocast casts its inputs according to the op's category:

- **Lower-precision list** (matmul, `linear`, convolutions, `bmm`, attention): inputs cast to fp16/bf16 — these are fast on tensor cores and safe because they accumulate in fp32.
- **fp32 list** (on CUDA: `softmax`, `log_softmax`, `layer_norm`, `exp`, `log`, `pow`, `sum`, losses such as `mse_loss` and `cross_entropy`, and more): inputs cast up to fp32 because these ops need range or precision.
- **Promote list** (e.g. `cat`, `stack`, `add` of mixed dtypes): run in the widest input dtype.
- **Everything else**: runs in whatever dtype its inputs have.

The lists are device-specific; the CPU lists are shorter than the CUDA ones. Use autocast only for the **forward pass and loss computation**; the backward pass automatically runs each op's gradient in the dtype its forward used. Don't call `.half()` on the model — autocast keeps parameters in fp32 and casts copies on the fly (cached within the region).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
lin = nn.Linear(8, 8)
x = torch.randn(4, 8)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = lin(x)
    results = {
        "linear output": y,
        "x @ x.T (fp32 inputs)": x @ x.T,
        "softmax(y)": torch.softmax(y, -1),
        "mse_loss(y, 0)": F.mse_loss(y, torch.zeros(4, 8)),
        "cross_entropy(y, t)": F.cross_entropy(y, torch.zeros(4, dtype=torch.long)),
        "y + x (bf16 + fp32)": y + x,
    }
for k, v in results.items():
    print(f"{k:24s} {v.dtype}")
print("parameter dtype stays:", lin.weight.dtype)
loss = results["mse_loss(y, 0)"]
loss.backward()
print("gradient dtype:", lin.weight.grad.dtype)
```

**What you should see.** The `linear` output and even `x @ x.T` with fp32 inputs come out as `torch.bfloat16` (matmuls are on the lower-precision list); `softmax(y)` stays `torch.bfloat16`; `mse_loss` and `cross_entropy` run in `torch.float32`; adding the bf16 `y` to the fp32 `x` promotes to `torch.float32`. The parameters stay `torch.float32`, and so do their gradients after `backward()`. Note that `softmax` of a bf16 tensor stays bf16 on CPU (it is not on the CPU fp32 list in this version), whereas on CUDA it would run in fp32. When in doubt, check the dtype as we did — and cast explicitly (`y.float()`) before numerically sensitive custom code.

### 23.6.3 Dynamic loss scaling, from scratch

With fp16, many gradient values in deep networks are smaller than $6\times10^{-8}$ and flush to zero. **Loss scaling** (Micikevicius et al., 2018) multiplies the loss by a factor $S$ before `backward()` — by linearity every gradient is multiplied by $S$, shifting them into the representable range — and divides the gradients by $S$ (in fp32) before the optimizer step. **Dynamic** loss scaling chooses $S$ automatically:

1. Start with a large $S$ (e.g. $2^{16}$).
2. After `backward()`, unscale the gradients and check them for `inf`/`nan`.
3. If any are non-finite: **skip** the optimizer step and multiply $S$ by a backoff factor (0.5).
4. Otherwise: take the step; after `growth_interval` (e.g. 2000) consecutive good steps, multiply $S$ by a growth factor (2).

The scale thus hovers just below the overflow threshold. Here is the algorithm on a toy problem whose gradients are tiny, simulated by casting gradients to fp16:

```python
import torch

class ToyLossScaler:
    def __init__(self, init_scale=2.0**16, growth=2.0, backoff=0.5, growth_interval=3):
        self.scale, self.growth, self.backoff, self.interval = init_scale, growth, backoff, growth_interval
        self.good_steps = 0

    def step(self, params, grads_fp16_fn, lr):
        """grads_fp16_fn(scale) returns fp16 gradients of (scale * loss)."""
        g16 = grads_fp16_fn(self.scale)
        g32 = [g.float() / self.scale for g in g16]          # unscale in fp32
        finite = all(torch.isfinite(g).all() for g in g32)
        if finite:
            with torch.no_grad():
                for p, g in zip(params, g32):
                    p -= lr * g
            self.good_steps += 1
            if self.good_steps == self.interval:
                self.scale *= self.growth; self.good_steps = 0
        else:
            self.scale *= self.backoff; self.good_steps = 0  # skip the step
        return finite

true_grad = torch.tensor([1e-8, -2e-8, 1e-2])                 # two tiny components, one normal
print("fp16 without scaling:", true_grad.half().tolist())

p = [torch.zeros(3)]
scaler = ToyLossScaler(init_scale=2.0**20)
fake_grads = lambda S: [(true_grad * S).half()]               # backward in fp16 of S * loss
for it in range(10):
    ok = scaler.step(p, fake_grads, lr=1.0)
    print(f"step {it}: applied={ok!s:5s} scale after = {scaler.scale:>9.0f}")
print("parameter after the applied steps:", p[0].tolist())
```

**What you should see.** Without scaling, the two tiny gradient components flush to `0.0` and `-0.0` in fp16 — that information is simply lost. With scaling, every step is applied and the scale doubles every three good steps (`1048576` → `2097152` → `4194304` → `8388608`); at step 9 the scaled large component ($10^{-2}\times2^{23}\approx83{,}886$) exceeds the fp16 maximum, the gradient is `inf`, the step is **skipped** and the scale is halved back to `4194304`. The final parameters `[-9.0e-08, 1.8e-07, -0.090]` are 9 applied steps of the *true* gradients, tiny components included. This is exactly what `torch.amp.GradScaler` does, with its default `growth_interval=2000` and with the bookkeeping fused into CUDA kernels.

### 23.6.4 The standard AMP training loops

On CUDA with fp16 (the classic recipe):

```python
# gpu-only
import torch
import torch.nn as nn

device = "cuda"
model = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
scaler = torch.amp.GradScaler("cuda")
for step in range(100):
    x = torch.randn(256, 512, device=device)
    y = torch.randint(0, 10, (256,), device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)                                   # needed only to clip in true units
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)                                       # skips the step if grads are inf/nan
    scaler.update()
```

With bf16 (Ampere GPUs and newer, recent CPUs) the scaler is unnecessary because bf16 has the fp32 range. The following CPU version is runnable everywhere and is the same loop minus the scaler:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
X = torch.randn(512, 32)
w_true = torch.randn(32, 1)
Y = (X @ w_true).squeeze(1) + 0.1 * torch.randn(512)
def train(use_bf16, steps=200):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(steps):
        idx = torch.randint(0, 512, (64,))
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            pred = model(X[idx]).squeeze(1)
            loss = nn.functional.mse_loss(pred.float(), Y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return nn.functional.mse_loss(model(X).squeeze(1), Y).item(), model[0].weight.dtype

for flag in (False, True):
    mse, dt = train(flag)
    print(f"bf16 autocast={flag!s:5s}: final full-batch MSE (fp32 eval) {mse:.4f}, weights stored as {dt}")
```

**What you should see.** Both runs reach essentially the same full-batch MSE (`0.0930` in fp32 and `0.0932` with bf16 autocast), and the weights remain stored in `torch.float32` in both cases: autocast changes the compute dtype of eligible ops, not the parameters.

`torch.amp.GradScaler("cpu")` also exists and works with `torch.autocast("cpu", dtype=torch.float16)` if you need to emulate the fp16 recipe on a CPU; fp16 matmuls on most CPUs are slow, so this is for testing, not speed.

### 23.6.5 TF32 and matmul precision

On NVIDIA Ampere and later GPUs, fp32 matmuls can run on tensor cores in **TF32** (fp32 range, 10-bit mantissa), typically several times faster. PyTorch controls this with `torch.set_float32_matmul_precision("highest" | "high" | "medium")`: `"highest"` uses full fp32, `"high"` allows TF32 (or a split-bf16 scheme), `"medium"` allows bf16. Convolutions are controlled separately by `torch.backends.cudnn.allow_tf32` (default `True`). For scientific code where fp32 accuracy matters (e.g. solving linear systems by iterative refinement, or computing forces by finite differences), check which setting is active — a factor of $10^3$ in relative error can hide here.

```python
# gpu-only
import torch
torch.set_float32_matmul_precision("high")     # allow TF32 for fp32 matmuls
a = torch.randn(4096, 4096, device="cuda")
b = a @ a                                      # runs on tensor cores in TF32
torch.set_float32_matmul_precision("highest")  # back to strict fp32
```

!!! warning "Pitfalls"
    - Calling `model.half()` and training without master weights: small updates $\eta g$ round to zero against weights of order 1 (fp16 eps is $10^{-3}$).
    - Running the backward pass inside `autocast`: unnecessary and not recommended; exit the context before `backward()`.
    - Clipping gradients with `GradScaler` without `unscale_` first: you clip the *scaled* gradients, i.e. with a threshold that is effectively $S$ times smaller.
    - Custom numerically sensitive code (log-sum-exp, variance, norms) inside autocast: cast to fp32 explicitly.
    - Comparing fp32 and mixed-precision runs bit-for-bit: expect differences at the $10^{-3}$ level; compare learning curves.
## 23.7 Memory

### 23.7.1 Where training memory goes

For a model with $N$ parameters trained with Adam in plain fp32, the **model states** take

$$
\underbrace{4N}_{\text{weights}}+\underbrace{4N}_{\text{gradients}}+\underbrace{8N}_{\text{Adam }m,v}=16N\ \text{bytes}.
$$

With mixed precision and fp32 master weights (the ZeRO paper's accounting, Rajbhandari et al., 2020) it is $2N$ (bf16/fp16 weights) $+2N$ (half-precision gradients) $+4N$ (fp32 master copy) $+8N$ (Adam) $=16N$ bytes as well — mixed precision saves compute and *activation* memory, not model-state memory. On top come:

- **Activations** saved for backward: proportional to batch size × sequence length × width × depth; for large models usually the dominant term.
- **Temporary buffers** inside kernels (workspaces for convolutions and matmuls).
- **Allocator overhead and fragmentation** on GPU (the caching allocator keeps freed blocks for reuse).

```python
def model_state_bytes(n_params, recipe):
    per_param = {"fp32 + Adam": 4 + 4 + 8,
                 "mixed precision + Adam (fp32 master)": 2 + 2 + 4 + 8,
                 "bf16 weights + SGD (no momentum)": 2 + 2,
                 "inference fp32": 4,
                 "inference bf16": 2,
                 "inference int8 weights": 1}[recipe]
    return n_params * per_param

for n in (125e6, 1.3e9, 7e9):
    print(f"--- {n / 1e9:.3g} B parameters ---")
    for recipe in ("fp32 + Adam", "mixed precision + Adam (fp32 master)", "inference bf16", "inference int8 weights"):
        print(f"  {recipe:38s} {model_state_bytes(n, recipe) / 2**30:8.1f} GiB")
```

**What you should see.** The 125M-parameter model needs `1.9 GiB` of model state for Adam training (fp32 or mixed precision alike) and `0.2 GiB` of bf16 weights for inference; the 1.3B model needs `19.4 GiB` and `2.4 GiB`; the 7B model `104.3 GiB` for training, `13.0 GiB` (bf16) or `6.5 GiB` (int8) for inference. The 7B model's 104 GiB of training state does not fit on one 80 GB GPU before a single activation is stored; that is the problem FSDP/ZeRO solve by sharding these states across GPUs ([Chapter 24](24-distributed-training.md)).

### 23.7.2 Measuring activation memory with saved-tensor hooks

Autograd saves the tensors each backward formula needs. `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` lets us intercept every saved tensor — the same mechanism used to offload activations to CPU (`torch.autograd.graph.save_on_cpu`). We count the bytes, excluding parameters (they are saved too, but are not extra memory).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SavedBytes:
    """Count bytes of tensors saved for backward, excluding the given parameters."""
    def __init__(self, params=()):
        self.ptrs = {p.data_ptr() for p in params}
        self.bytes, self.count = 0, 0
    def pack(self, t):
        if t.data_ptr() not in self.ptrs:
            self.bytes += t.numel() * t.element_size(); self.count += 1
        return t
    def __enter__(self):
        self.ctx = torch.autograd.graph.saved_tensors_hooks(self.pack, lambda t: t)
        self.ctx.__enter__(); return self
    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)

torch.manual_seed(0)
x = torch.randn(1000, 1000, requires_grad=True)
for name, fn in [("F.silu(x)", lambda: F.silu(x)),
                 ("x * torch.sigmoid(x)", lambda: x * torch.sigmoid(x)),
                 ("F.relu(x)", lambda: F.relu(x)),
                 ("F.gelu(x)", lambda: F.gelu(x))]:
    with SavedBytes() as sb:
        y = fn()
    print(f"{name:22s} saves {sb.count} tensor(s), {sb.bytes / 1e6:5.1f} MB")

mlp = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
inp = torch.randn(64, 512)
with SavedBytes(mlp.parameters()) as sb:
    out = mlp(inp)
print(f"MLP block, batch 64: {sb.count} activations, {sb.bytes / 2**20:.2f} MiB "
      f"(= 4 bytes x 64 x (512 + 2048 + 2048))")
```

**What you should see.** `F.silu`, `F.relu` and `F.gelu` each save one tensor of `4.0 MB` ($10^6$ floats), while `x * torch.sigmoid(x)` saves three (`12.0 MB`): the input and the sigmoid output for the product's backward, and the sigmoid output again for the sigmoid's own backward. The MLP block with a batch of 64 saves 3 activations, `1.12 MiB` — the input of the first linear layer, the input of the GELU and the input of the second linear layer. The fused `F.silu` saves only its input and recomputes the sigmoid in backward; the hand-written composite saves three tensors. Writing activations as single ops (or letting `torch.compile`'s rematerialization do it) is a memory optimization as much as a speed one.

### 23.7.3 Activation checkpointing

**Activation checkpointing** (gradient checkpointing; Chen et al., 2016) trades compute for memory: inside a checkpointed region, the forward pass saves only the region's *inputs*; during backward the region's forward is re-run to regenerate the activations it needs. For a network of $L$ equal layers split into segments of $k$ layers, the peak activation memory is about (number of segment boundaries) + (one segment's activations) $\propto L/k+k$, minimized at $k=\sqrt L$: memory $O(\sqrt L)$ for one extra forward pass (about 33% more compute in a forward+backward step).

PyTorch provides `torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)` and `checkpoint_sequential(module, segments, input, use_reentrant=False)`. Always pass `use_reentrant=False` (the non-reentrant implementation supports keyword arguments, inputs that don't require grad, nested structures and `torch.autograd.grad`; the reentrant one is legacy, and recent versions warn if you don't choose explicitly).

```python
import time
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint, checkpoint_sequential

torch.manual_seed(0)
torch.set_num_threads(1)
L = 16
net = nn.Sequential(*[nn.Sequential(nn.Linear(256, 256), nn.GELU()) for _ in range(L)])
x = torch.randn(128, 256, requires_grad=True)
params = list(net.parameters())

def saved_bytes(fn):
    ptrs, total = {p.data_ptr() for p in params}, [0]
    def pack(t):
        if t.data_ptr() not in ptrs:
            total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, total[0]

def grads_and_time(fn):
    for p in params:
        p.grad = None
    t0 = time.perf_counter()
    fn().sum().backward()
    return [p.grad.clone() for p in params], time.perf_counter() - t0

variants = {
    "no checkpointing": lambda: net(x),
    "checkpoint whole net": lambda: checkpoint(net, x, use_reentrant=False),
    "checkpoint_sequential, 4 segments": lambda: checkpoint_sequential(net, 4, x, use_reentrant=False),
}
ref, _ = grads_and_time(variants["no checkpointing"])
for name, fn in variants.items():
    _, b = saved_bytes(fn)
    g, dt = grads_and_time(fn)
    same = all(torch.allclose(a, c, atol=1e-6) for a, c in zip(ref, g))
    print(f"{name:34s} forward saves {b / 2**20:6.2f} MiB   fwd+bwd {dt * 1e3:6.1f} ms   same grads: {same}")
```

**What you should see.** Without checkpointing the forward pass saves `4.00 MiB` (16 layers × 2 activations × 128 KiB). Checkpointing the whole network saves only its input (`0.12 MiB`), and 4 segments save `1.38 MiB` (3 boundaries plus the last segment's 8 activations). All three give the same gradients (`True`). The cost is time: on our machine one forward+backward took `58.2 ms` without checkpointing versus `155.9 ms` and `143.8 ms` with it — more than the theoretical +33% here because these tiny layers are overhead-bound on a busy CPU; on a GPU with large layers the overhead is close to one extra forward pass. (`checkpoint_sequential` runs its *last* segment without checkpointing, which is why 4 segments save the three boundaries plus the full activations of the last 4 layers.) In real models the checkpoint boundary is usually one transformer block, and the selective variants (checkpoint only the attention, or only cheap-to-recompute ops) give most of the memory savings for a fraction of the recompute.

!!! warning "Pitfalls"
    - Randomness inside a checkpointed region (dropout): the recomputation must reproduce the same mask. PyTorch saves and restores the RNG state by default (`preserve_rng_state=True`); turning it off silently changes gradients.
    - Checkpointing a region whose inputs do not require grad with the legacy reentrant implementation: gradients of the parameters inside are silently `None`. Use `use_reentrant=False`.
    - Side effects in the checkpointed function (appending to a list, updating batch-norm running statistics) happen twice.
    - Expecting checkpointing to reduce *model-state* memory: it reduces activations only.

### 23.7.4 GPU memory tools

On CUDA, PyTorch uses a **caching allocator**: freed blocks are kept and reused instead of returned to the driver, because `cudaMalloc`/`cudaFree` are slow and synchronizing. Consequences: `nvidia-smi` shows *reserved* memory, not what tensors use; `torch.cuda.empty_cache()` returns cached blocks to the driver (useful only when another process needs them, never as a "fix" for out-of-memory inside your process); fragmentation can cause OOM with free memory available, mitigated by `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

```python
# gpu-only
import torch
dev = "cuda"
torch.cuda.reset_peak_memory_stats(dev)
x = torch.randn(4096, 4096, device=dev)             # 64 MiB
y = x @ x
print("allocated now :", torch.cuda.memory_allocated(dev) / 2**20, "MiB")
print("peak allocated:", torch.cuda.max_memory_allocated(dev) / 2**20, "MiB")
print("reserved      :", torch.cuda.memory_reserved(dev) / 2**20, "MiB")
del x, y
print("after del, allocated:", torch.cuda.memory_allocated(dev) / 2**20, "reserved:", torch.cuda.memory_reserved(dev) / 2**20)
print(torch.cuda.memory_summary(dev, abbreviated=True))
# Memory snapshots for a visual timeline (open the pickle at pytorch.org/memory_viz):
torch.cuda.memory._record_memory_history(max_entries=100000)
# ... run a few training steps ...
torch.cuda.memory._dump_snapshot("snapshot.pickle")
```

Other memory levers, in rough order of how often they help: smaller micro-batches with gradient accumulation ([Chapter 10](10-training-loop.md)); `optimizer.zero_grad(set_to_none=True)` (the default in PyTorch 2.x: gradients are freed rather than zero-filled); deleting references to the loss and outputs before the next step (a `total_loss += loss` without `.detach()` keeps every step's graph alive — [Chapter 12](12-debugging-profiling.md)); mixed precision (halves activation memory); activation checkpointing; CPU offloading (`save_on_cpu`); sharding states across devices (FSDP, [Chapter 24](24-distributed-training.md)); 8-bit optimizers.

## 23.8 CUDA semantics: asynchrony, streams and synchronization

### 23.8.1 The execution model

A CUDA GPU executes work submitted to **streams** — ordered queues. When Python calls `y = x @ w` on CUDA tensors, PyTorch *enqueues* a kernel on the current stream and returns immediately; the CPU races ahead and enqueues the next kernels while the GPU works through the queue. This asynchrony is why well-written GPU code keeps the GPU busy: the CPU's Python overhead is hidden as long as the CPU stays ahead of the GPU.

Consequences:

1. **Errors are reported late.** A kernel's out-of-bounds index error surfaces at a later, unrelated line. Run with `CUDA_LAUNCH_BLOCKING=1` to make launches synchronous while debugging.
2. **Timing needs synchronization** (section 23.2) or CUDA events.
3. **Synchronization points** stall the CPU until the GPU catches up, exposing all the Python overhead you had hidden: `.item()`, `.cpu()`, `.tolist()`, printing a tensor, `torch.cuda.synchronize()`, `nonzero`, boolean indexing, `torch.unique` and other ops with data-dependent output sizes, and copies to non-pinned host memory.

```python
# gpu-only
import torch
x = torch.randn(8192, 8192, device="cuda")
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()                     # enqueued on the current stream
y = x @ x
end.record()
end.synchronize()                  # wait only for this event
print("matmul took", start.elapsed_time(end), "ms")   # GPU-side time, in milliseconds
```

### 23.8.2 Streams

All work goes to the *current stream* (by default, the device's default stream), so kernels execute in program order. Additional streams allow independent work to overlap — typically a host-to-device copy of the next batch overlapping with compute on the current one, or communication overlapping with computation (DDP and FSDP do this internally, [Chapter 24](24-distributed-training.md)).

```python
# gpu-only
import torch
compute = torch.cuda.current_stream()
copy_stream = torch.cuda.Stream()
host_batch = torch.randn(1024, 1024).pin_memory()     # page-locked host memory
with torch.cuda.stream(copy_stream):
    dev_batch = host_batch.to("cuda", non_blocking=True)   # async H2D copy on copy_stream
# ... compute on the previous batch runs concurrently on the default stream ...
compute.wait_stream(copy_stream)          # the compute stream must not read dev_batch before the copy ends
dev_batch.record_stream(compute)          # tell the allocator dev_batch is used on another stream
out = dev_batch @ dev_batch
```

Two rules prevent races: (1) before a stream consumes a tensor produced on another stream, make it wait (`wait_stream` or an event); (2) if a tensor allocated on one stream is used on another, call `record_stream` so the caching allocator does not reuse its memory too early.

### 23.8.3 Pinned memory and non-blocking copies

A host-to-device copy from ordinary (pageable) memory is staged through a pinned buffer by the driver and is effectively synchronous. Allocating the host tensor in **pinned** (page-locked) memory — `tensor.pin_memory()` or `DataLoader(pin_memory=True)` ([Chapter 9](09-data-pipelines.md)) — allows `x.to("cuda", non_blocking=True)` to run asynchronously, overlapping with compute. Pinned memory is a limited OS resource; pinning everything can slow the whole machine.

### 23.8.4 CUDA graphs

For workloads made of many small kernels (small-batch inference, RL, small models), even asynchronous launches are too slow: the CPU cannot enqueue kernels as fast as the GPU finishes them. A **CUDA graph** records a sequence of kernels once and replays it with a single launch. Requirements: static shapes, static memory addresses (inputs are copied into fixed buffers), no CPU synchronization or dynamic control flow inside. `torch.compile(mode="reduce-overhead")` applies CUDA graphs automatically; the manual API is:

```python
# gpu-only
import torch
model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64)).cuda().eval()
static_in = torch.randn(8, 64, device="cuda")
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s), torch.no_grad():          # warm up on a side stream
    for _ in range(3):
        model(static_in)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g), torch.no_grad():
    static_out = model(static_in)                    # captured, not executed eagerly
for batch in [torch.randn(8, 64, device="cuda") for _ in range(5)]:
    static_in.copy_(batch)                           # write new data into the captured input buffer
    g.replay()                                       # one launch for the whole forward
    result = static_out.clone()
```

### 23.8.5 What carries over to CPU

On CPU, PyTorch operations execute synchronously on the calling thread (with intra-op parallelism inside each op), so there are no streams, events or launch queues, and `non_blocking=True` is a no-op. Writing **device-agnostic code** — a `device` variable, `torch.autocast(device.type, ...)`, synchronization through a helper like `sync(device)` from section 23.2 — lets the same script run on a laptop CPU for debugging and on a GPU node for production:

```python
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randn(64, 16).to(device, non_blocking=True)     # no-op flag on CPU, async with pinned memory on GPU
y = torch.randn(64, 1).to(device, non_blocking=True)
for step in range(3):
    with torch.autocast(device.type, dtype=amp_dtype):
        loss = nn.functional.mse_loss(model(x).float(), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print(f"ran on {device.type}; last loss {loss.item():.4f}; CUDA available: {torch.cuda.is_available()}")
```

**What you should see.** On a machine without a GPU: `ran on cpu; last loss 1.0293; CUDA available: False`. The identical script runs on a GPU node, where `non_blocking=True` and the bf16 autocast take effect on CUDA.

## 23.9 Profiling for performance

[Chapter 12](12-debugging-profiling.md) introduced `torch.profiler` for finding bugs; here we use it to answer the performance questions of section 23.1: which ops dominate, are we overhead-, memory- or compute-bound, and how far from peak are we?

- `record_function("name")` labels regions so that they appear in the trace.
- `key_averages()` aggregates by op; sort by `self_cpu_time_total` (time inside the op itself, excluding children) or, on GPU, `self_cuda_time_total`.
- `profile_memory=True` records allocations; `record_shapes=True` groups by input shapes; `with_flops=True` estimates FLOPs for matmuls and convolutions.
- `export_chrome_trace("trace.json")` writes a timeline viewable in Perfetto or `chrome://tracing`; on GPU, gaps in the device timeline are idle time (usually CPU overhead or synchronization).
- `torch.profiler.schedule(wait, warmup, active)` profiles a few steps of a long run.

`torch.utils.flop_counter.FlopCounterMode` counts FLOPs exactly for the ops it knows; dividing by the measured time gives achieved FLOP/s, and dividing that by the hardware peak gives the **model FLOP utilization (MFU)**, the standard efficiency metric for large-model training.

```python
import time
import torch
import torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
torch.set_num_threads(1)
model = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256), nn.LayerNorm(256))
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
x, y = torch.randn(256, 256), torch.randn(256, 256)

def train_step():
    with record_function("forward"):
        loss = nn.functional.mse_loss(model(x), y)
    with record_function("backward"):
        opt.zero_grad(set_to_none=True)
        loss.backward()
    with record_function("optimizer"):
        opt.step()

for _ in range(3):
    train_step()                                     # warm-up
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(5):
        train_step()
table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=6)
print(table)

with FlopCounterMode(display=False) as fc:
    train_step()
flops = fc.get_total_flops()
t0 = time.perf_counter()
for _ in range(5):
    train_step()
dt = (time.perf_counter() - t0) / 5
print(f"FLOPs per step: {flops / 1e6:.1f} M (theory 6 x batch x params_in_matmuls = "
      f"{6 * 256 * (256 * 1024 + 1024 * 256) / 1e6:.1f} M, minus the unneeded input-gradient of layer 1)")
print(f"achieved: {flops / dt / 1e9:.2f} GFLOP/s at {dt * 1e3:.1f} ms per step")
```

**What you should see.** The profiler table lists the ops by self CPU time: on our run `aten::mm` (the backward matmuls, 56.8%) and `aten::addmm` (the forward linear layers, 25.9%) dominate, followed by `aten::gelu` and `aten::gelu_backward`; the labelled regions `forward` and `backward` appear with their total times (36.4% and 62.0% of the profiled time). The FLOP counter reports `671.1 M` FLOPs per step against the rule-of-thumb `805.3 M`: the difference, $2\times256\times256\times1024=134$ M, is exactly the input gradient of the first layer, which is never computed because `x` does not require grad. The step ran at `19.89 GFLOP/s` (`33.7 ms` per step) on our busy single thread — compare it with the matmul peak measured in section 23.1 to get a utilization figure.

The **"6 × parameters × tokens" rule** (forward $2N$ FLOPs per token, backward $4N$: $2N$ for input gradients and $2N$ for weight gradients) is the quickest estimate of training compute for dense networks. The input layer needs no input gradient, so the measured count is $6NB-2N_1B$; FLOP counters are exact where rules of thumb are approximate.

## 23.10 Data loading and the input pipeline

A fast model starved of data is a slow model. The input pipeline is covered in [Chapter 9](09-data-pipelines.md); the performance-critical points are:

- **Overlap.** `num_workers > 0` prepares batches in parallel processes; `prefetch_factor` controls how many batches each worker keeps ready; `persistent_workers=True` avoids re-forking every epoch; `pin_memory=True` enables asynchronous copies to the GPU.
- **Batch-level indexing.** If your data is already in a tensor, indexing it one sample at a time through `__getitem__` and collating thousands of small tensors is pure overhead. Fetch whole batches with one indexing operation.
- **Measure the input pipeline alone**: iterate the `DataLoader` without the model. If it is slower than the training step, no model optimization will help.

```python
import time
import torch
from torch.utils.data import DataLoader, Dataset, BatchSampler, RandomSampler

torch.manual_seed(0)
torch.set_num_threads(1)
X, Y = torch.randn(20000, 64), torch.randint(0, 10, (20000,))

class PerItem(Dataset):
    def __len__(self): return len(X)
    def __getitem__(self, i): return X[i], Y[i]

class PerBatch(Dataset):
    def __len__(self): return len(X)
    def __getitem__(self, idx):                  # idx is a list of indices from a BatchSampler
        idx = torch.as_tensor(idx)
        return X[idx], Y[idx]

def epoch_time(loader):
    t0 = time.perf_counter(); n = 0
    for xb, yb in loader:
        n += len(xb)
    return time.perf_counter() - t0, n

g = torch.Generator().manual_seed(0)
per_item = DataLoader(PerItem(), batch_size=256, shuffle=True, generator=g)
per_batch = DataLoader(PerBatch(), batch_size=None,
                       sampler=BatchSampler(RandomSampler(range(len(X)), generator=g), 256, drop_last=False))
for name, loader in [("per-item + collate", per_item), ("batched indexing", per_batch)]:
    dt, n = epoch_time(loader)
    print(f"{name:20s} {dt * 1e3:8.1f} ms per epoch ({n} samples)")
```

**What you should see.** On our machine one epoch took `205.5 ms` with per-item fetching and default collation, versus `40.1 ms` with batched indexing — about 5× faster, with no change to the data. With expensive per-sample work (decoding images, augmentations) per-item datasets plus worker processes are the right design; with data already in memory, batch-level indexing wins.
## 23.11 Worked examples

### Worked example 23.1 — Speeding up a training step, one change at a time

We start from a deliberately naive training loop for a small regression MLP (the kind of code that appears in many first drafts) and apply one optimization at a time, re-measuring after each. The naive version computes the loss with a Python loop over samples, reads the loss with `.item()` every step, and uses the per-parameter optimizer loop.

```python
import time
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
X, Y = torch.randn(4096, 32), torch.randn(4096, 1)

def make():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(32, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

def run(version, steps=30, B=128):
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, foreach=(version >= 2))
    g = torch.Generator().manual_seed(0)
    log = []
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, 4096, (B,), generator=g)
        xb, yb = X[idx], Y[idx]
        pred = model(xb)
        if version == 0:                       # v0: per-sample Python loss
            loss = sum((pred[i] - yb[i]).pow(2).sum() for i in range(B)) / B
        else:                                  # v1+: one vectorized op
            loss = nn.functional.mse_loss(pred, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if version <= 1:
            log.append(loss.item())            # host read every step
        else:
            log.append(loss.detach())          # keep on device, read later
    final = log[-1] if version <= 1 else torch.stack(log)[-1].item()
    return (time.perf_counter() - t0) / steps, final

base = None
for v, desc in [(0, "naive per-sample loss, .item() each step"),
                (1, "vectorized loss"),
                (2, "+ foreach Adam, deferred .item()")]:
    dt, last = run(v)
    base = base or dt
    print(f"v{v} {desc:42s} {dt * 1e3:7.2f} ms/step  speed-up x{base / dt:5.1f}  last loss {last:.4f}")
```

**What you should see.** On our machine: `29.58 ms/step` for the naive version, `5.39 ms` after vectorizing the loss (5.5×) and `4.83 ms` with foreach Adam and deferred host reads (6.1× in total). All three versions end with the same loss `1.1021` — they compute identical arithmetic, only faster. The single largest win is the vectorized loss: 128 Python iterations with several tiny ops each (plus their autograd nodes) replaced by one `mse_loss`.

**Discussion.** The order of the changes matters for the lesson, not for the result: always fix the biggest *measured* cost first. Two further levers would come next on real hardware: `torch.compile(model)` (fuses the `tanh` and bias additions with neighbouring ops; on GPU removes most launch overhead) and bf16 autocast (halves the bytes; large gains on tensor-core GPUs, often *none* on older CPUs without native bf16 arithmetic — measure). Note that every version produces the same final loss: optimizations that change results are bugs unless explicitly intended (like reduced precision).

### Worked example 23.2 — Choosing a checkpointing granularity under a memory budget

Suppose the activations of a 16-layer network must fit in a budget. With $k$ layers per checkpointed segment, the forward pass keeps one input per segment, and the backward pass temporarily rematerializes one segment at a time. A simple model of the peak is

$$
M(k)\approx\Big(\frac{L}{k}-1\Big)a_{\text{in}}+k\,a_{\text{layer}},
$$

where $a_{\text{in}}$ is the size of a segment input and $a_{\text{layer}}$ the activations of one layer. We fit $a_{\text{in}}$ and $a_{\text{layer}}$ from saved-tensor measurements and pick the $k$ that minimizes $M(k)$.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
L, width, batch = 16, 256, 128
layer = nn.Sequential(nn.Linear(width, width), nn.GELU())
x = torch.randn(batch, width, requires_grad=True)
ptrs = {p.data_ptr() for p in layer.parameters()}
saved = [0]
def pack(t):
    if t.data_ptr() not in ptrs:
        saved[0] += t.numel() * t.element_size()
    return t
with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    layer(x)
a_layer = saved[0]                          # activations saved by one layer
a_in = x.numel() * x.element_size()         # one segment input
print(f"a_layer = {a_layer / 1024:.0f} KiB, a_in = {a_in / 1024:.0f} KiB")
for k in (1, 2, 4, 8, 16):
    M = (L / k - 1) * a_in + k * a_layer
    print(f"k = {k:2d} layers per segment -> peak activations ~ {M / 1024:6.0f} KiB")
k_star = math.sqrt(L * a_in / a_layer)
print(f"continuous optimum k* = sqrt(L a_in / a_layer) = {k_star:.2f}")
```

**What you should see.** One layer saves `256 KiB` and a segment input is `128 KiB`. The model gives `2176 KiB` for $k=1$, `1408 KiB` for $k=2$ and $k=4$, `2176 KiB` for $k=8$ and `4096 KiB` for $k=16$ (one segment, i.e. no checkpointing); the continuous optimum is $k^*=2.83$, between the two best integers. Without checkpointing all $16\times256=4096$ KiB would be held; the best segment size cuts the peak by about 2.9×, at the cost of one extra forward pass. In transformers the per-layer activations are much larger than the block input (attention scores, MLP expansion), which makes per-block checkpointing very effective.

### Worked example 23.3 — Removing graph breaks from a model

A module that logs statistics with `.item()` and branches on a tensor value breaks the graph twice per call. We measure with `explain`, fix both issues, and check the result is unchanged.

```python
import torch
import torch.nn as nn
import torch._dynamo as dynamo

class Leaky(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16)
        self.stats = []
    def forward(self, x):
        h = self.lin(x)
        self.stats.append(h.abs().mean().item())     # host read -> graph break
        if h.mean() > 0:                              # data-dependent branch -> graph break
            h = h - h.mean()
        return torch.relu(h)

class Clean(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16)
        self.register_buffer("last_abs_mean", torch.zeros(()))
    def forward(self, x):
        h = self.lin(x)
        self.last_abs_mean.copy_(h.detach().abs().mean())        # stays a tensor; read it outside
        h = torch.where(h.mean() > 0, h - h.mean(), h)            # branch as a tensor op
        return torch.relu(h)

torch.manual_seed(0)
leaky = Leaky()
clean = Clean()
clean.load_state_dict(leaky.state_dict(), strict=False)
x = torch.randn(8, 16)
for m in (leaky, clean):
    dynamo.reset()
    e = dynamo.explain(m)(x)
    print(f"{type(m).__name__:5s}: {e.graph_count} graph(s), {e.graph_break_count} break(s)")
print("same output:", torch.allclose(leaky(x), clean(x)))
```

**What you should see.** `Leaky: 3 graph(s), 2 break(s)`, `Clean: 1 graph(s), 0 break(s)`, and `same output: True` (the two modules share the linear layer's weights through `load_state_dict(..., strict=False)`; the `strict=False` tolerates the buffer that `Leaky` does not have). The design principle: inside the compiled region, keep everything as tensors; move host reads to the training loop, every $k$ steps.

## 23.12 Exercises with full solutions

**Exercise 23.1 ★ (arithmetic intensity of a linear layer).** For $Y=XW$ with $X\in\mathbb R^{B\times d}$, $W\in\mathbb R^{d\times d}$, $d=4096$, compute FLOPs, minimum bytes moved and intensity in fp32 and bf16 for $B=1$ and $B=1024$. Which cases are memory-bound on a GPU with ridge point 150 FLOP/byte?

<details markdown="1"><summary>Solution</summary>

FLOPs $=2Bd^2$; bytes $=s(Bd+d^2+Bd)$ with $s$ bytes per element.

```python
d = 4096
for s, name in ((4, "fp32"), (2, "bf16")):
    for B in (1, 1024):
        flops = 2 * B * d * d
        bytes_ = s * (B * d + d * d + B * d)
        I = flops / bytes_
        print(f"{name} B={B:5d}: {flops / 1e9:7.3f} GFLOP, {bytes_ / 2**20:7.1f} MiB, "
              f"intensity {I:7.1f} -> {'memory' if I < 150 else 'compute'}-bound")
```

Output: for $B=1$ the intensity is `0.5` (fp32) and `1.0` (bf16) FLOP/byte — hopelessly memory-bound: the whole weight matrix is read to do one matrix-vector product. For $B=1024$ it is `341.3` (fp32) and `682.7` (bf16): compute-bound. This is why LLM decoding with batch 1 is limited by memory bandwidth (reading the weights once per generated token), and why batching requests or quantizing weights (fewer bytes) speeds it up.

</details>

**Exercise 23.2 ★ (training memory).** Estimate the model-state memory for training a 1.3B-parameter model with AdamW in mixed precision with fp32 master weights, and the memory if the same model is trained with SGD without momentum in pure bf16. Use the per-parameter accounting of section 23.7.

<details markdown="1"><summary>Solution</summary>

```python
N = 1.3e9
adamw_mixed = N * (2 + 2 + 4 + 4 + 4)      # bf16 w, bf16 g, fp32 master, fp32 m, fp32 v
sgd_bf16 = N * (2 + 2)                     # bf16 weights and gradients, no state
print(f"AdamW mixed precision: {adamw_mixed / 2**30:.1f} GiB;  SGD pure bf16: {sgd_bf16 / 2**30:.1f} GiB")
```

Output: `AdamW mixed precision: 19.4 GiB;  SGD pure bf16: 4.8 GiB`. Adam's two moments dominate; this is why memory-efficient optimizers (8-bit Adam, Adafactor's factored moments, sharding with ZeRO) matter. Pure-bf16 SGD without fp32 master weights is cheap but suffers from update rounding (Exercise 23.8 shows the effect).

</details>

**Exercise 23.3 ★ (benchmarking a reduction properly).** Compare `x.sum()` with Python's `sum(x.tolist())` for $x$ of size $10^5$ using `torch.utils.benchmark.Timer` with one thread. Explain the difference.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.utils.benchmark as benchmark

torch.manual_seed(0)
x = torch.randn(100_000)
for stmt in ("x.sum()", "sum(x.tolist())"):
    m = benchmark.Timer(stmt, globals={"x": x}, num_threads=1).blocked_autorange(min_run_time=0.3)
    print(f"{stmt:16s} median {m.median * 1e6:9.1f} us")
```

Output (on our machine; yours will differ): `x.sum()` took `31.1 us` and `sum(x.tolist())` `9005.9 us` — almost 300 times slower. `tolist` creates $10^5$ Python float objects and Python's `sum` adds them one at a time through the interpreter; `x.sum()` is a single vectorized C++ loop over contiguous memory. On a GPU, `tolist()` would additionally synchronize and copy to the host.

</details>

**Exercise 23.4 ★★ (fp16-safe log-sum-exp).** Show that computing `torch.log(torch.exp(z).sum())` in fp16 overflows for logits around 12, while `torch.logsumexp` (or the max-shift trick) does not.

<details markdown="1"><summary>Solution</summary>

$e^{12}\approx162{,}755>65504$, so `exp` overflows to `inf` in fp16. The max-shift identity $\log\sum e^{z_i}=m+\log\sum e^{z_i-m}$ with $m=\max z$ keeps every exponent $\le0$.

```python
import torch

z = torch.tensor([12.0, 11.0, 10.0], dtype=torch.float16)
naive = torch.log(torch.exp(z).sum())
m = z.max()
shifted = m + torch.log(torch.exp(z - m).sum())
print("naive  :", naive.item())
print("shifted:", shifted.item())
print("logsumexp:", torch.logsumexp(z, 0).item(), "  fp64 reference:", torch.logsumexp(z.double(), 0).item())
```

Output: the naive version gives `inf`; the shifted version and `torch.logsumexp` give `12.40625` (fp16 rounding of the true `12.4076`). This is why autocast runs `softmax`, `log_softmax` and the losses in fp32 on CUDA, and why you should cast to fp32 for your own numerically sensitive code.

</details>

**Exercise 23.5 ★★ (selective checkpointing in a `ModuleList`).** Write a model with 8 blocks in an `nn.ModuleList` whose `forward` checkpoints every other block. Verify that its gradients equal those of the plain model and that it saves fewer activation bytes.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class Net(nn.Module):
    def __init__(self, ckpt_every_other):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(128, 128), nn.GELU()) for _ in range(8))
        self.ckpt = ckpt_every_other
    def forward(self, x):
        for i, blk in enumerate(self.blocks):
            if self.ckpt and i % 2 == 0:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

torch.manual_seed(0)
plain, ck = Net(False), Net(True)
ck.load_state_dict(plain.state_dict())
x = torch.randn(64, 128)
def saved_and_grads(model):
    ptrs, total = {p.data_ptr() for p in model.parameters()}, [0]
    def pack(t):
        if t.data_ptr() not in ptrs:
            total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(x)
    out.pow(2).sum().backward()
    return total[0], [p.grad for p in model.parameters()]
b1, g1 = saved_and_grads(plain)
b2, g2 = saved_and_grads(ck)
print(f"saved bytes: plain {b1 // 1024} KiB, every-other checkpointed {b2 // 1024} KiB")
print("same gradients:", all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g1, g2)))
```

Output: `saved bytes: plain 512 KiB, every-other checkpointed 384 KiB` and `same gradients: True`. Each plain block saves 64 KiB (linear input and GELU input, $2\times64\times128\times4$ bytes); a checkpointed block saves only its 32 KiB input, so the total is $4\times32+4\times64=384$ KiB instead of $8\times64=512$ KiB.

</details>

**Exercise 23.6 ★★ (recompilation from a changing Python scalar).** Compile `f(x, lr) = x * lr` with a counting backend and call it with `lr` = 0.1, 0.2, 0.3 as Python floats, then as 0-d tensors. How many graphs are compiled in each case?

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch._dynamo as dynamo

count = [0]
def backend(gm, ex):
    count[0] += 1
    return gm.forward

f = lambda x, lr: x * lr
x = torch.randn(4)
for kind in ("python float", "tensor"):
    dynamo.reset(); count[0] = 0
    cf = torch.compile(f, backend=backend)
    for lr in (0.1, 0.2, 0.3):
        cf(x, lr if kind == "python float" else torch.tensor(lr))
    print(f"lr as {kind:12s}: {count[0]} compilation(s)")
```

Output: `lr as python float : 2 compilation(s)` and `lr as tensor      : 1 compilation(s)`. A Python scalar is specialized as a constant in the first graph; the second value fails the guard, and Dynamo then treats it as a symbolic input (automatic dynamic), so further values reuse the second graph. A tensor is a graph input from the start. In larger programs, where the scalar flows into shapes or control flow, each new value can force a fresh compilation — pass changing scalars as tensors.

</details>

**Exercise 23.7 ★★ (bf16 gradient accuracy).** For a 3-layer MLP, compare the parameter gradients computed under bf16 autocast with fp32 gradients. Report the relative error $\|g_{\text{bf16}}-g_{\text{fp32}}\|/\|g_{\text{fp32}}\|$ for each weight.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
x, y = torch.randn(512, 64), torch.randn(512, 1)
def grads(bf16):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        loss = nn.functional.mse_loss(model(x).float(), y)
    loss.backward()
    return [p.grad.clone() for p in model.parameters() if p.dim() == 2]
g32, g16 = grads(False), grads(True)
for i, (a, b) in enumerate(zip(g32, g16)):
    print(f"weight {i}: relative error {((a - b).norm() / a.norm()).item():.2e}")
```

Output: relative errors of `5.45e-03`, `5.73e-03` and `5.61e-03` for the three weights (bf16 has about 3 significant digits; the matmuls accumulate in fp32 but inputs and outputs are rounded). That is harmless for SGD-type training — gradient noise from minibatching is far larger — but it is far too inaccurate for, e.g., computing forces for molecular dynamics by autograd, where fp32 or fp64 is needed ([Chapter 28](28-ml-interatomic-potentials.md)).

</details>

**Exercise 23.8 ★★ (why master weights).** A weight of 1.0 receives 1000 updates of $-10^{-4}$ each. Compute the result when the weight is stored in bf16, in fp16 and in fp32.

<details markdown="1"><summary>Solution</summary>

```python
import torch

for dt in (torch.bfloat16, torch.float16, torch.float32):
    w = torch.tensor(1.0, dtype=dt)
    for _ in range(1000):
        w = w - torch.tensor(1e-4, dtype=dt)
    print(f"{str(dt):15s}: {w.item():.5f} (exact 0.90000)")
```

Output: bf16 *and* fp16 both stay at `1.00000`, while fp32 gives `0.89998` (with its own small accumulated rounding error). Just below 1 the spacing of representable numbers is $2^{-8}\approx0.0039$ in bf16 and $2^{-11}\approx0.00049$ in fp16; in both cases $10^{-4}$ is less than half the spacing, so $1-10^{-4}$ rounds back to 1 at every step. Updates smaller than half the spacing are lost entirely — the reason mixed-precision training keeps an fp32 master copy of the weights (or uses stochastic rounding / Kahan summation in pure-bf16 optimizers).

</details>

**Exercise 23.9 ★★ (layout and reductions).** For a $4000\times4000$ matrix, time summing over rows (`x.sum(0)`) and columns (`x.sum(1)`), and the same for `x.t()`. Then time `x.t().contiguous()`. Explain.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.utils.benchmark as benchmark

torch.manual_seed(0)
x = torch.randn(4000, 4000)
xt = x.t()
for stmt in ("x.sum(0)", "x.sum(1)", "xt.sum(0)", "xt.sum(1)", "xt.contiguous()"):
    m = benchmark.Timer(stmt, globals={"x": x, "xt": xt}, num_threads=1).blocked_autorange(min_run_time=0.3)
    print(f"{stmt:16s} {m.median * 1e3:7.2f} ms")
print("x contiguous:", x.is_contiguous(), x.stride(), "  xt contiguous:", xt.is_contiguous(), xt.stride())
```

Output: the four reductions take comparable times (a few to tens of ms, each reading the 64 MB matrix once — PyTorch's reduction kernels pick a good traversal order for either stride pattern), while `xt.contiguous()` costs a full read *and* write of 64 MB with a strided (cache-unfriendly) access pattern and is the slowest line. The transposed view itself is free (`stride (1, 4000)`); copies are what cost. Avoid calling `.contiguous()` unless a kernel needs it — and when it does, do it once, not inside a loop.

</details>

**Exercise 23.10 ★★ (checking the 6N rule).** Use `FlopCounterMode` to count the FLOPs of one forward+backward pass of an MLP with layers 100→200→10 on a batch of 32, first with an input that does not require grad, then with one that does. Compare with $6NB$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
m = nn.Sequential(nn.Linear(100, 200), nn.ReLU(), nn.Linear(200, 10))
N, B = 100 * 200 + 200 * 10, 32
for req in (False, True):
    x = torch.randn(B, 100, requires_grad=req)
    with FlopCounterMode(display=False) as fc:
        m(x).sum().backward()
    print(f"input requires_grad={req!s:5s}: {fc.get_total_flops():,} FLOPs   (6NB = {6 * N * B:,})")
```

Output: `2,944,000` FLOPs when the input does not require grad and `4,224,000` (exactly $6NB$) when it does. The difference $2\times B\times100\times200=1{,}280{,}000$ is the input gradient of the first layer, which autograd skips when nobody needs it. Biases add only $O(NB/d)$ FLOPs that the counter ignores.

</details>

**Exercise 23.11 ★★★ (a multi-tensor Adam with `_foreach` ops).** Implement Adam's update (without weight decay) for a list of parameters using only `torch._foreach_*` operations, and verify it matches `torch.optim.Adam(foreach=False)` over 3 steps.

<details markdown="1"><summary>Solution</summary>

Adam: $m\leftarrow\beta_1m+(1-\beta_1)g$, $v\leftarrow\beta_2v+(1-\beta_2)g^2$, $\theta\leftarrow\theta-\eta\,\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)}+\epsilon}$.

```python
import copy
import math
import torch
import torch.nn as nn

@torch.no_grad()
def foreach_adam_step(params, grads, ms, vs, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    torch._foreach_mul_(ms, b1); torch._foreach_add_(ms, grads, alpha=1 - b1)
    torch._foreach_mul_(vs, b2); torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)
    bc1, bc2 = 1 - b1**t, 1 - b2**t
    denom = torch._foreach_sqrt(vs)
    torch._foreach_div_(denom, math.sqrt(bc2))
    torch._foreach_add_(denom, eps)
    torch._foreach_addcdiv_(params, ms, denom, value=-lr / bc1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))
ref = copy.deepcopy(model)
opt = torch.optim.Adam(ref.parameters(), lr=1e-3, foreach=False)
params = list(model.parameters())
ms = [torch.zeros_like(p) for p in params]; vs = [torch.zeros_like(p) for p in params]
x, y = torch.randn(32, 8), torch.randn(32, 1)
for t in range(1, 4):
    for m_ in (model, ref):
        m_.zero_grad(set_to_none=True)
        nn.functional.mse_loss(m_(x), y).backward()
    foreach_adam_step(params, [p.grad for p in params], ms, vs, t)
    opt.step()
print("max |ours - torch.optim.Adam| =",
      max((a - b).abs().max().item() for a, b in zip(model.parameters(), ref.parameters())))
```

Output: a maximum difference of order $10^{-9}$ or exactly 0 — the same update up to floating-point rounding. Each `_foreach_` call launches one (or a few) kernels for *all* parameters, instead of one per parameter.

</details>

**Exercise 23.12 ★★★ (memory budget search).** Write a function that, given a `nn.Sequential` of identical blocks, an input, and a byte budget for *forward-saved* activations, returns the smallest number of `checkpoint_sequential` segments that fits the budget (measure with saved-tensor hooks). Test it on a 12-block MLP with a budget of 1.2 MiB.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint_sequential

def forward_saved_bytes(net, x, segments):
    ptrs, total = {p.data_ptr() for p in net.parameters()}, [0]
    def pack(t):
        if t.data_ptr() not in ptrs:
            total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        if segments == 0:
            net(x)
        else:
            checkpoint_sequential(net, segments, x, use_reentrant=False)
    return total[0]

def smallest_segments(net, x, budget):
    for s in [0] + list(range(1, len(net) + 1)):
        b = forward_saved_bytes(net, x, s)
        print(f"  segments={s:2d}: {b / 2**20:5.2f} MiB")
        if b <= budget:
            return s
    return None

torch.manual_seed(0)
net = nn.Sequential(*[nn.Sequential(nn.Linear(256, 256), nn.GELU()) for _ in range(12)])
x = torch.randn(128, 256, requires_grad=True)
print("chosen number of segments:", smallest_segments(net, x, budget=int(1.2 * 2**20)))
```

Output: no checkpointing (segments=0) saves `3.00 MiB`; 1 segment (which `checkpoint_sequential` runs entirely without checkpointing, since the last segment is never checkpointed) also `3.00 MiB`; 2 segments `1.62 MiB`; 3 segments `1.25 MiB`; 4 segments `1.12 MiB`, the first that fits, so the function returns `4`. The curve is not monotone beyond that: with 1 MiB as budget no segment count fits (we checked: 5 segments give 1.50 MiB because the uneven split makes the uncheckpointed last segment longer, and 12 segments give 1.62 MiB because of the 11 stored boundaries), which is the $L/k+k$ trade-off of Worked example 23.2 in measured form. Remember that this measures forward-saved bytes only; the backward pass adds one segment's rematerialized activations at a time.

</details>

**Exercise 23.13 ★★★ (profile and explain).** Profile 5 training steps of a 2-layer MLP with batch 512 and widths 512→2048→512 using `torch.profiler`. Report the top three ops by self CPU time and the achieved GFLOP/s from `FlopCounterMode`. Then halve the batch and repeat: does GFLOP/s change? Why?

<details markdown="1"><summary>Solution</summary>

```python
import time
import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
torch.set_num_threads(1)
model = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
opt = torch.optim.SGD(model.parameters(), lr=1e-3)

def step(x):
    opt.zero_grad(set_to_none=True)
    model(x).pow(2).mean().backward()
    opt.step()

for B in (512, 256):
    x = torch.randn(B, 512)
    step(x)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(5):
            step(x)
    top = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)[:3]
    with FlopCounterMode(display=False) as fc:
        step(x)
    t0 = time.perf_counter()
    for _ in range(5):
        step(x)
    dt = (time.perf_counter() - t0) / 5
    print(f"B={B}: top ops {[e.key for e in top]}, {fc.get_total_flops() / dt / 1e9:.1f} GFLOP/s")
```

Output: the top three ops are the matmul kernels (`aten::mm`, `aten::addmm`) and `aten::gelu` (for $B=512$) or `aten::gelu_backward` (for $B=256$). On our busy machine the achieved rate was `30.7` GFLOP/s at $B=512$ and `18.7` GFLOP/s at $B=256$. Both matmuls are nominally compute-bound (intensity in the hundreds), so in principle the rate should change little; in practice the smaller problem amortizes fixed costs (GELU, optimizer, allocation, Python) over fewer FLOPs, and measurements on a shared machine fluctuate — repeat the measurement several times before drawing conclusions. Shrink the batch to 8 and the rate collapses for real: the matmuls become memory- and overhead-bound (Exercise 23.1).

</details>

## 23.13 Projects

!!! example "Project 23.1 — A performance report for your own model"
    Take a model from your research (or the GPT of [Chapter 16](16-language-models.md)). Produce a one-page report: model-state and activation memory estimates versus measurements; profiler breakdown by op type (matmul vs elementwise vs normalization vs data loading); achieved FLOP/s and MFU; then the effect of each of: `foreach`/`fused` optimizer, `torch.compile` (default and `max-autotune`), bf16 autocast, activation checkpointing, larger batch. Report medians and spreads over at least 5 repetitions and state the hardware.

!!! example "Project 23.2 — Fast neighbour lists for atomistic models (science)"
    Machine-learned interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)) spend much of their time building neighbour lists. Implement (a) the $O(N^2)$ all-pairs method with `cdist` and a cutoff, (b) a cell-list method with periodic boundary conditions using only tensor operations (bin atoms with integer division, build candidate pairs from the 27 neighbouring cells), and (c) a `torch.compile`d version of (b). Benchmark for $N$ from $10^2$ to $10^5$ atoms, find the crossover, and verify that all methods return identical pair sets.

!!! example "Project 23.3 — Mixed-precision robustness study"
    For three tasks (image classification with a small CNN, a character-level transformer, and a PINN from [Chapter 27](27-physics-informed-operators.md)), train in fp32, bf16 autocast, and (on GPU) fp16 with `GradScaler`. Track the loss scale over time in the fp16 runs, count skipped steps, and measure final accuracy over 5 seeds. Which task is precision-sensitive, and which operations need to stay in fp32?

## 23.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Compiling dynamic, data-dependent programs (variable shapes, sparse/irregular computation such as graphs and molecules) without recompilation storms | Symbolic shapes, unbacked symbolic integers, bucketing, ragged/nested tensors, specialized kernels | MLSys, PLDI, ASPLOS, OSDI |
| Training in ever lower precision (fp8, fp4, integer) without accuracy loss | Per-tensor/per-block scaling, stochastic rounding, outlier-aware formats, precision-aware optimizers | ICML, NeurIPS, MLSys |
| Memory-optimal training schedules | Optimal checkpointing via integer programming, offloading, activation compression, rematerialization in compilers | MLSys, ICLR, SC |
| Automatic kernel generation competitive with hand-written kernels (attention, scientific operators) | Tile-based DSLs (Triton and successors), autotuning, learned cost models, LLM-assisted kernel search | MLSys, CGO, PPoPP |
| Performance portability across accelerators for scientific ML codes | Hardware-agnostic compiler IRs, roofline-guided design, differentiable simulators written once and compiled everywhere | SC, ISC, Journal of Computational Physics |

## 23.15 Summary

- Classify the bottleneck first: overhead (tiny ops), memory bandwidth (elementwise, low intensity) or compute (large matmuls). The roofline model and FLOP/byte counts tell you which.
- Benchmark with warm-up, synchronization, repetitions and fixed threads; `torch.utils.benchmark.Timer` does this for you. Report hardware and spread.
- Eager hygiene: vectorize, avoid host round trips (`.item()`, `bool(tensor)`), use `foreach`/`fused` optimizers, `inference_mode` at inference, and mind layouts and copies.
- `torch.compile` = Dynamo (bytecode capture, guards, graph breaks) + AOTAutograd (joint forward/backward) + Inductor (fused Triton/C++ kernels). Diagnose with custom backends, `explain`, `fullgraph=True` and `TORCH_LOGS`; avoid recompilations from changing Python scalars.
- Mixed precision: autocast casts per op category; fp16 needs dynamic loss scaling (`GradScaler`), bf16 usually does not; keep fp32 master weights and fp32 reductions.
- Training state costs about 16 bytes per parameter with Adam; activations are reduced by checkpointing ($O(\sqrt L)$ memory for one extra forward).
- CUDA is asynchronous: time with events or synchronization, avoid hidden syncs, overlap copies with pinned memory and streams, and remove launch overhead with CUDA graphs.

**Quiz:** [100 questions on this chapter](../quizzes/23-performance-quiz.md)

**Further reading:**

- PyTorch documentation: "torch.compile" and the "torch.compiler" troubleshooting guide; "Automatic Mixed Precision package — torch.amp"; "CUDA semantics"; "torch.utils.benchmark"; "torch.utils.checkpoint"; "PyTorch Profiler" (all at [pytorch.org/docs/stable](https://pytorch.org/docs/stable/index.html)).
- J. Ansel et al., "PyTorch 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation" (ASPLOS 2024).
- P. Micikevicius et al., "Mixed precision training" (ICLR 2018); D. Kalamkar et al., "A study of BFLOAT16 for deep learning training" (2019).
- T. Chen, B. Xu, C. Zhang, C. Guestrin, "Training deep nets with sublinear memory cost" (2016).
- S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance model for multicore architectures" (CACM 2009).
- S. Rajbhandari et al., "ZeRO: Memory optimizations toward training trillion parameter models" (SC 2020); V. Korthikanti et al., "Reducing activation recomputation in large transformer models" (2022).
- H. He, "Making deep learning go brrrr from first principles" (2022, blog essay on overhead, bandwidth and compute).
