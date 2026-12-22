# Chapter 25 — Custom operators and extensions

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Decide, for a given performance or capability gap, whether you need a custom operator at all, and if so which of the five routes (pure PyTorch, `torch.autograd.Function`, `torch.library.custom_op`, C++ extension, CUDA/Triton kernel) is the cheapest one that works.
    2. Explain how the PyTorch dispatcher routes one operator call through dispatch keys (Autograd, Autocast, Functionalize, backend, Meta/Fake) and why a "real" operator needs several registrations.
    3. Write Python custom operators with `torch.library.custom_op`, give them fake (meta) kernels, autograd formulas, vmap and autocast rules, and validate them with `torch.library.opcheck`, `gradcheck` and `gradgradcheck`.
    4. Make a custom operator work under `torch.compile` (no graph breaks) and `torch.export` (it appears as a single node in the exported graph).
    5. Build CPU C++ extensions with `torch.utils.cpp_extension.load_inline` and `setup.py`, register them with `TORCH_LIBRARY`, dispatch on dtype, parallelise with `at::parallel_for`, and attach autograd.
    6. Read and write simple CUDA and Triton kernels (indexing, masking, coalescing, shared memory, block-level reductions), test them against a pure-PyTorch reference, and register them so the compiler can see them.
    7. Benchmark an extension honestly and judge when it is (and is not) faster than ATen's own vectorised kernels.

**Prerequisites:** [Chapter 3](03-tensors-advanced.md) (strides, contiguity), [Chapter 5](05-autograd-advanced.md) (custom `autograd.Function`, `gradcheck`), [Chapter 7](07-nn-module.md), [Chapter 12](12-debugging-profiling.md) (profiling), [Chapter 23](23-performance.md) (`torch.compile`, CUDA semantics). Basic C++ helps for Sections 25.9–25.10.

---

## 25.1 When (and when not) to write a custom operator

A PyTorch program is a sequence of *operator* calls: `aten::add`, `aten::mm`, `aten::softmax`, and about two thousand others that ship with the library. Each operator has a *schema* (its typed signature), one *kernel* per device (CPU, CUDA, MPS, ...), a derivative formula, a "meta" rule that computes output shapes without touching data, and often a decomposition into simpler operators. When you call `torch.sin(x)`, all of these pieces cooperate behind one function call.

A **custom operator** is an operator *you* add to that registry. You reach for one when the built-in operators cannot express what you need, or cannot express it fast enough:

1. **A capability gap.** The computation lives in code PyTorch cannot trace: a SciPy special function, a sparse direct solver, a Fortran physics routine, a vendor library, a random-number generator on custom hardware.
2. **A performance gap.** A chain of elementwise operators reads and writes memory once per operator. A *fused* kernel reads the inputs once, does all the arithmetic in registers and writes once. For memory-bound work (most elementwise and reduction chains) this can give a 2–10× speed-up.
3. **A compiler gap.** `torch.compile` and `torch.export` must *trace* your code. A call into NumPy or into an opaque C library breaks the graph. Wrapping that call as a custom operator turns it into a single opaque node that the compiler can schedule around.

Before writing anything, climb this ladder from the bottom and stop at the first rung that works:

| Rung | Tool | You write | Works with autograd | Works with compile/export | Typical effort |
|---|---|---|---|---|---|
| 0 | Plain PyTorch ops | Python | automatically | yes | minutes |
| 1 | `torch.compile` on the plain code | nothing new | automatically | yes (it *is* the compiler) | minutes |
| 2 | `torch.autograd.Function` ([Chapter 5](05-autograd-advanced.md)) | forward + backward in PyTorch ops | yes | usually (traced through) | an hour |
| 3 | `torch.library.custom_op` | any Python (NumPy, SciPy, C library via ctypes) | after `register_autograd` | after `register_fake` | an hour |
| 4 | C++ extension + `TORCH_LIBRARY` | C++ | after registering autograd | after registering a fake kernel | a day |
| 5 | CUDA or Triton kernel | device code | as above | as above (Triton via `triton_op`) | days, plus maintenance |

Rung 1 deserves emphasis: the inductor backend of `torch.compile` already *fuses* elementwise chains and generates C++/OpenMP code on CPU and Triton code on GPU ([Chapter 23](23-performance.md)). Many "I need a fused kernel" problems disappear once the code is compiled. Write a hand kernel only after a profiler ([Chapter 12](12-debugging-profiling.md)) shows that a specific operator dominates and the compiler does not fix it.

The rest of the chapter climbs the ladder from rung 3 upward. First, let us look at what an operator already is.

```python
import torch

# Every built-in operator lives under torch.ops.<namespace>.<name>.<overload>
op = torch.ops.aten.add.Tensor
print(type(op).__name__)
print(op._schema)

# One operator name can have many overloads, each with its own schema
print(torch.ops.aten.add.overloads()[:6])

# The "packet" torch.ops.aten.add picks an overload from the argument types
print(torch.ops.aten.add(torch.ones(2), 5))

# A tensor carries a set of dispatch keys that decide which kernels run
x = torch.randn(3)
print(torch._C._dispatch_keys(x))
```

**What you should see.**

```text
OpOverload
aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
['Tensor', 'Scalar', 'out', 'Scalar_out', 't', 'str']
tensor([6., 6.])
DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
```

Three objects matter. `torch.ops.aten.add` is an `OpOverloadPacket` (all overloads of one name). `torch.ops.aten.add.Tensor` is an `OpOverload`, a single schema. The schema string `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` is written in PyTorch's small *schema language*, which we meet again in Section 25.8. Your own operators will live in your own namespace, for example `torch.ops.mylib.fused_gelu.default`.

!!! warning "Pitfalls when deciding"
    - **Writing a kernel for an elementwise op that ATen already vectorises.** ATen's CPU kernels use SIMD (AVX2/AVX-512) and multithreading; a naive scalar C++ loop is usually *slower* (we measure this in Section 25.9).
    - **Benchmarking without `torch.compile` as the baseline.** The fair baseline for a fused hand kernel is the compiled version of the unfused code, not eager mode.
    - **Underestimating maintenance.** A C++/CUDA extension must be rebuilt for every PyTorch version, Python version, CUDA version and GPU architecture you support. A Python custom op has none of that cost.

---

## 25.2 The dispatcher: how one operator call travels

When you call `torch.ops.aten.mul.Tensor(a, b)`, PyTorch does not jump straight into a multiplication loop. It consults the **dispatcher**, a table indexed by (operator, dispatch key). The dispatch keys present on the inputs (plus some thread-local state such as "autocast is on" or "grad mode is on") form a *key set*; the dispatcher calls the kernel registered for the highest-priority key, and that kernel usually does a little work and then *redispatches* to the next key down. A simplified ordering, from first to last:

| Order | Dispatch key | What its kernel does |
|---|---|---|
| 1 | `FuncTorchBatched` | applies `torch.vmap` batching rules (only inside `vmap`) |
| 2 | `AutocastCPU` / `AutocastCUDA` | casts inputs to the autocast dtype ([Chapter 23](23-performance.md)) |
| 3 | `AutogradCPU` / `AutogradCUDA` | records a backward node in the graph, then redispatches with autograd off |
| 4 | `ADInplaceOrView` | bumps version counters, sets up view metadata ([Chapter 3](03-tensors-advanced.md)) |
| 5 | `Functionalize` | rewrites in-place/view ops into pure functions (active while compile/export trace) |
| 6 | `Python` | lets a Python `TorchDispatchMode` or tensor subclass intercept the call (below autograd) |
| 7 | `CPU`, `CUDA`, `MPS`, `Meta`, ... | the *backend* kernel that actually computes (or, for `Meta`, only computes shapes) |

Two consequences shape everything in this chapter:

- **A backend kernel never sees autograd.** By the time the CPU kernel runs, the Autograd key has already recorded the graph node and turned grad mode off. That is why a custom op must *register* a backward formula separately: the kernel itself is opaque to autograd.
- **Compilers run your program on fake data.** `torch.compile` and `torch.export` execute the model on *fake tensors* (tensors with shape, dtype, device and strides but no storage). Every operator therefore needs a rule that computes output metadata from input metadata: the `Meta` kernel or, for custom ops, the **fake kernel**.

We can watch the dispatcher at work with a `TorchDispatchMode`, which intercepts calls at the `Python` key *below* autograd and so sees the actual ATen operators a function decomposes into, including those of the backward pass.

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode

class LogOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))          # func is an OpOverload, e.g. aten.mul.Tensor
        return func(*args, **(kwargs or {}))

torch.manual_seed(0)
x = torch.randn(4, requires_grad=True)
with LogOps() as log:
    y = torch.nn.functional.softplus(x, beta=2.0)
    y.sum().backward()
print("ops seen:", log.ops)
print("grad == sigmoid(2x):", torch.allclose(x.grad, torch.sigmoid(2 * x)))
```

**What you should see.**

```text
ops seen: ['aten.softplus.default', 'aten.sum.default', 'aten.ones_like.default', 'aten.expand.default', 'aten.softplus_backward.default', 'aten.detach.default']
grad == sigmoid(2x): True
```

The forward pass called `aten.softplus` and `aten.sum`; the backward pass seeded the gradient with `ones_like`, broadcast it with `expand` (the backward of `sum`) and called the dedicated `softplus_backward` kernel; the final `detach` is autograd storing the result in the leaf's `.grad`. Every one of these is an operator with its own schema, kernels and fake rule.

Fake tensors are easy to try directly. `FakeTensorMode` makes every factory function return a fake tensor, and every operator then runs only its meta/fake rule:

```python
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

with FakeTensorMode():
    a = torch.empty(1000, 1000, 64)          # no 256 MB allocation happens
    w = torch.empty(64, 32)
    out = torch.nn.functional.gelu(a @ w).sum(dim=1)
    print(type(out).__name__, out.shape, out.dtype, out.device)

# The 'meta' device is the user-facing cousin of fake tensors
m = torch.empty(8, 3, 224, 224, device="meta")
conv = torch.nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3, device="meta")
print(conv(m).shape)
```

**What you should see.**

```text
FakeTensor torch.Size([1000, 32]) torch.float32 cpu
torch.Size([8, 16, 112, 112])
```

No memory was allocated for the 1000×1000×64 tensor, yet PyTorch knew the output shape of the matmul, GELU and reduction. A custom operator that wants to live inside compiled or exported programs must provide exactly this kind of rule.

!!! note "Composite kernels"
    Some operators are registered under `CompositeImplicitAutograd`: they are *defined* as a sequence of other operators, so autograd, fake tensors and every backend come for free (autograd differentiates the pieces). `CompositeExplicitAutograd` is a composite that works on every backend but has its *own* derivative formula. You can register your own composites too (Section 25.8).

!!! warning "Pitfalls"
    - `TorchDispatchMode` and `torch._C._dispatch_keys` are semi-private tools for learning and debugging; do not build production code on their exact output.
    - The order above is simplified. The authoritative list lives in `c10/core/DispatchKey.h` in the PyTorch source; it changes between releases.

---

## 25.3 `torch.library.custom_op`: Python custom operators

The modern, recommended entry point is the decorator `torch.library.custom_op`. It turns an ordinary Python function into a real operator: registered with the dispatcher, with a schema, callable as `torch.ops.<namespace>.<name>`, and ready to receive fake, autograd, vmap and autocast registrations.

Our running example is the Bessel function of the first kind $J_0(x)$, which appears in cylindrical wave problems, diffraction, and the radial part of 2D Green's functions. PyTorch has `torch.special.bessel_j0`, but we pretend it does not and use SciPy's implementation, which autograd and the compiler cannot see into.

```python
import torch
import numpy as np
import scipy.special as sp
from torch import Tensor

@torch.library.custom_op("phys::bessel_j0", mutates_args=())
def bessel_j0(x: Tensor) -> Tensor:
    # The body may run arbitrary Python: here NumPy/SciPy on the CPU.
    x_np = x.detach().cpu().numpy()
    return torch.from_numpy(sp.j0(x_np)).to(device=x.device, dtype=x.dtype)

x = torch.linspace(0.0, 6.0, 4, dtype=torch.float64)
print(bessel_j0(x))                              # call the decorated function...
print(torch.ops.phys.bessel_j0(x))               # ...or the registered operator
print(torch.ops.phys.bessel_j0.default._schema)  # schema inferred from type hints
print(torch.allclose(bessel_j0(x), torch.special.bessel_j0(x)))
```

**What you should see.**

```text
tensor([ 1.0000,  0.2239, -0.3971,  0.1506], dtype=torch.float64)
tensor([ 1.0000,  0.2239, -0.3971,  0.1506], dtype=torch.float64)
phys::bessel_j0(Tensor x) -> Tensor
True
```

Line by line:

- `"phys::bessel_j0"` is the qualified name: a *namespace* (`phys`) and an operator name. Use a namespace unique to your project. Re-running the decorator with the same name (for example re-executing a notebook cell) *replaces* the earlier definition in current PyTorch 2.x, which is convenient in notebooks but means two libraries that pick the same name silently override each other.
- `mutates_args=()` is **required**. It lists the arguments the function writes to in place. An empty tuple promises that the op is *functional*: it only reads its inputs and returns fresh outputs. The compiler relies on this promise for reordering and fusion.
- The type hints are not decoration; they *are* the schema. `custom_op` calls `torch.library.infer_schema` and refuses functions whose types it cannot map.
- The body is opaque: PyTorch never looks inside. That is the point. It also means PyTorch has no idea how to differentiate it or what shape it returns, which the next two sections fix.

### Supported types and the schema they produce

```python
import torch
from typing import Optional, Sequence
from torch import Tensor

def f1(x: Tensor, n: int, scale: float = 2.0, flag: bool = False) -> Tensor: ...
def f2(xs: list[Tensor], w: Optional[Tensor], dims: Sequence[int], mode: str = "sum") -> tuple[Tensor, Tensor]: ...
def f3(out: Tensor, x: Tensor) -> None: ...

print(torch.library.infer_schema(f1, mutates_args=()))
print(torch.library.infer_schema(f2, mutates_args=()))
print(torch.library.infer_schema(f3, mutates_args={"out"}))
```

**What you should see.**

```text
(Tensor x, SymInt n, float scale=2.0, bool flag=False) -> Tensor
(Tensor[] xs, Tensor? w, SymInt[] dims, str mode="sum") -> (Tensor, Tensor)
(Tensor(a0!) out, Tensor x) -> ()
```

Note the translations: Python `int` becomes `SymInt` (an integer that may be *symbolic* under dynamic shapes), `list[Tensor]` becomes `Tensor[]`, `Optional[Tensor]` becomes `Tensor?`, a tuple return becomes a parenthesised list, `None` becomes `()`, and a mutated tensor is annotated `Tensor(a0!)` (the `!` means "written to"). Allowed argument types are `Tensor`, `int`, `float`, `bool`, `str`, `torch.dtype`, `torch.device`, `torch.types.Number`, `Optional[...]` and sequences of these. Arbitrary Python objects (dicts, dataclasses, NumPy arrays) are *not* allowed: an operator's interface must be serialisable so that exported programs can store calls to it.

### Mutation, multiple outputs and the no-aliasing rule

```python
import torch
from torch import Tensor

@torch.library.custom_op("demo25::clamp_", mutates_args={"x"})
def clamp_(x: Tensor, lo: float, hi: float) -> None:
    x.clamp_(lo, hi)                              # writes into x

@torch.library.custom_op("demo25::minmax", mutates_args=())
def minmax(x: Tensor) -> tuple[Tensor, Tensor]:
    return x.min().clone(), x.max().clone()

t = torch.tensor([-2.0, 0.5, 3.0])
clamp_(t, 0.0, 1.0)
print(t, torch.ops.demo25.clamp_.default._schema)
print(minmax(torch.tensor([3.0, -1.0, 2.0])))

@torch.library.custom_op("demo25::bad_alias", mutates_args=())
def bad_alias(x: Tensor) -> Tensor:
    return x                                       # returns its own input!

try:
    bad_alias(torch.ones(2))
except RuntimeError as e:
    print("RuntimeError:", "may not alias any inputs" in str(e))
```

**What you should see.**

```text
tensor([0.0000, 0.5000, 1.0000]) demo25::clamp_(Tensor(a0!) x, float lo, float hi) -> ()
(tensor(-1.), tensor(3.))
RuntimeError: True
```

Outputs of a custom op must be **fresh tensors**: they may not alias (share storage with) any input or with each other, and you cannot return a view of an input. The reason is the functionalisation pass used by the compiler: it must know exactly which tensors share memory, and an opaque function that secretly returns a view would make that analysis wrong. If you need to return something equal to an input, return `x.clone()`. The `.clone()` in `minmax` is there for the same reason (`x.min()` returns a fresh tensor anyway, but being explicit costs nothing for scalars).

!!! warning "Pitfalls"
    - **Forgetting `mutates_args` for an op that writes to an input.** The compiler may then reorder or eliminate the call, and you get silently wrong results. Always list every mutated argument; if unsure, list it.
    - **Using NumPy on a CUDA tensor.** `x.numpy()` only works on CPU tensors. Either move with `.cpu()` (slow, synchronising) or register a separate CUDA kernel with `register_kernel("cuda")` (Section 25.7).
    - **Returning NumPy arrays or Python numbers.** The return type must match the schema: wrap results with `torch.from_numpy` or `torch.tensor`, and match the input dtype if your users expect that (SciPy often promotes to float64).
    - **Name collisions.** A second `custom_op` with the same qualified name replaces the first one without an error, whereas defining the same schema twice through the low-level `torch.library.Library` API (Section 25.8) raises `RuntimeError`. Either way, pick a namespace nobody else will use.

---

## 25.4 Fake kernels: making an operator traceable

A **fake kernel** (historically "meta" or "abstract impl") is a function with the same signature as the operator that returns tensors with the correct *metadata*: shape, dtype, device, and (if it matters) strides. It must not read data, because during tracing there is none. It is what lets `torch.compile` and `torch.export` push fake tensors through your op.

```python
import torch
import numpy as np
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

@torch.library.custom_op("demo25::poly_features", mutates_args=())
def poly_features(x: Tensor, degree: int) -> Tensor:
    # x: (n, d)  ->  (n, d * degree) with columns x, x^2, ..., x^degree  (NumPy kernel)
    xn = x.detach().cpu().numpy()
    feats = np.concatenate([xn ** k for k in range(1, degree + 1)], axis=1)
    return torch.from_numpy(feats).to(x.dtype)

@poly_features.register_fake
def _(x, degree):
    torch._check(x.dim() == 2, lambda: "poly_features expects a 2-D input")
    n, d = x.shape
    return x.new_empty(n, d * degree)              # metadata only, no data access

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(poly_features(x, 3))

with FakeTensorMode():
    big = torch.empty(100_000, 16)
    out = poly_features(big, 4)                    # runs the fake kernel only
    print(type(out).__name__, out.shape)

print(torch.library.opcheck(poly_features, (torch.randn(5, 3), 2)))
```

**What you should see.**

```text
tensor([[ 1.,  2.,  1.,  4.,  1.,  8.],
        [ 3.,  4.,  9., 16., 27., 64.]])
FakeTensor torch.Size([100000, 64])
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Notes on writing fake kernels:

- Use `x.new_empty(...)`, `torch.empty_like(x)` or `x.new_empty(..., dtype=...)` so device and dtype follow the input. Under fake mode these create fake tensors automatically.
- Shapes may be **symbolic** (`SymInt`) under dynamic shapes, so write arithmetic like `d * degree` normally, but avoid Python control flow that needs a concrete value (`if n > 1000:`). Use `torch._check(...)` to state assumptions; it becomes a guard or a runtime assertion.
- If the real kernel returns a different dtype than the input (for example indices), the fake kernel must do the same: `x.new_empty(n, dtype=torch.int64)`.

### Data-dependent output shapes

Some ops cannot know their output size without looking at data: `nonzero`, `unique`, "all atoms within a cutoff". For these the fake kernel asks for a fresh *unbacked* symbolic size:

```python
import torch
import numpy as np
from torch import Tensor

@torch.library.custom_op("demo25::nonzero_np", mutates_args=())
def nonzero_np(x: Tensor) -> Tensor:
    return torch.from_numpy(np.nonzero(x.detach().cpu().numpy())[0]).to(torch.int64)

@nonzero_np.register_fake
def _(x):
    ctx = torch.library.get_ctx()
    n = ctx.new_dynamic_size()                     # an unbacked SymInt, n >= 0
    return x.new_empty(n, dtype=torch.int64)

print(nonzero_np(torch.tensor([0.0, 1.5, 0.0, -2.0, 3.0])))
print(torch.library.opcheck(nonzero_np, (torch.tensor([0.0, 1.0, 0.0, 2.0]),)))

def f(x):
    idx = nonzero_np(x)
    return x[idx] * 2
print(torch.compile(f, fullgraph=True)(torch.tensor([0.0, 1.0, 0.0, 2.0])))
```

**What you should see.**

```text
tensor([1, 3, 4])
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
tensor([2., 4.])
```

The compiled function traced through an operator whose output length is unknown at compile time; downstream operators (`x[idx]`, the multiplication) were traced with a symbolic length `u0`.

### What happens without a fake kernel

If you forget `register_fake`, eager mode works but every tracing system fails. Under `FakeTensorMode` you get `RuntimeError: There was no fake impl registered for <CustomOpDef(...)>. This is necessary for torch.compile/export/fx tracing to work.` Under `torch.compile` the same error surfaces wrapped in a `TorchRuntimeError`. The fix is always the same: register a fake kernel.

!!! warning "Pitfalls"
    - **A fake kernel that disagrees with the real kernel** (wrong dtype, wrong shape, wrong device) produces confusing errors far downstream, or silently wrong compiled code. `opcheck`'s `test_faketensor` compares the two on your sample inputs; always run it (Section 25.6).
    - **Reading data in a fake kernel** (`x.sum().item()`, `x.numpy()`) fails under fake mode. If the shape depends on data, use `new_dynamic_size()`.
    - **Ignoring strides.** If downstream code relies on your output being contiguous, return contiguous fake tensors (the default for `new_empty`); if your real kernel returns a transposed layout, the fake kernel must too.

---
## 25.5 Autograd for custom operators

A custom op is opaque to autograd, so we register its derivative with `register_autograd(backward, setup_context=...)`. The contract mirrors `torch.autograd.Function` ([Chapter 5](05-autograd-advanced.md)) but is split in two:

- `setup_context(ctx, inputs, output)` runs after the forward. `inputs` is the tuple of the operator's arguments, `output` is what it returned. Save what the backward needs: tensors through `ctx.save_for_backward(...)` (so the version counter detects in-place corruption), everything else as attributes on `ctx`.
- `backward(ctx, *grad_outputs)` returns **one gradient per input**, in order, with `None` for non-tensor inputs and for tensors that do not need a gradient. `ctx.needs_input_grad` tells you which ones are wanted.

The backward is itself traced by autograd if it is written in differentiable operators. That gives double backward for free, provided every operator used in `backward` is differentiable. Our Bessel example is a perfect illustration: $J_0'(x) = -J_1(x)$ and $J_1'(x) = J_0(x) - J_1(x)/x$. If both $J_0$ and $J_1$ are custom ops with autograd formulas written in terms of each other, we get derivatives of every order.

```python
import torch
import scipy.special as sp
from torch import Tensor

def _scipy_unary(fn, x):
    return torch.from_numpy(fn(x.detach().cpu().numpy())).to(device=x.device, dtype=x.dtype)

@torch.library.custom_op("phys25::j0", mutates_args=())
def j0(x: Tensor) -> Tensor:
    return _scipy_unary(sp.j0, x)

@torch.library.custom_op("phys25::j1", mutates_args=())
def j1(x: Tensor) -> Tensor:
    return _scipy_unary(sp.j1, x)

for op in (j0, j1):
    op.register_fake(lambda x: torch.empty_like(x))

def save_x(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)

def j0_backward(ctx, grad):
    (x,) = ctx.saved_tensors
    return -grad * j1(x)                       # d/dx J0 = -J1

def j1_backward(ctx, grad):
    (x,) = ctx.saved_tensors
    return grad * (j0(x) - j1(x) / x)          # d/dx J1 = J0 - J1/x  (x != 0)

j0.register_autograd(j0_backward, setup_context=save_x)
j1.register_autograd(j1_backward, setup_context=save_x)

x = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
y = j0(x)
(g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
(h,) = torch.autograd.grad(g.sum(), x)
print("J0     :", y.detach())
print("J0'    :", g.detach())
print("J0''   :", h)
# Check against the Bessel ODE  x^2 y'' + x y' + x^2 y = 0
print("ODE residual:", (x**2 * h + x * g + x**2 * y).detach().abs().max().item() < 1e-12)
print("gradcheck    :", torch.autograd.gradcheck(j0, (x,)))
print("gradgradcheck:", torch.autograd.gradgradcheck(j0, (x,)))
```

**What you should see.**

```text
J0     : tensor([ 0.9385,  0.7652,  0.2239, -0.2601], dtype=torch.float64)
J0'    : tensor([-0.2423, -0.4401, -0.5767, -0.3391], dtype=torch.float64)
J0''   : tensor([-0.4539, -0.3251,  0.0645,  0.3731], dtype=torch.float64)
ODE residual: True
gradcheck    : True
gradgradcheck: True
```

The second derivative obtained by differentiating *through our own backward* satisfies Bessel's differential equation $x^2y''+xy'+x^2y=0$ to machine precision: a physics-based unit test that is stronger than comparing numbers by eye.

Why does double backward work? During the first `autograd.grad(..., create_graph=True)`, autograd calls `j0_backward`, which calls the custom op `j1`; because `j1` has its own autograd registration, autograd records it in the graph, and the second `grad` call can differentiate through it. If `j0_backward` had called `sp.j1` directly on NumPy arrays, the first derivative would be right and the second would fail.

### Non-tensor inputs and `needs_input_grad`

```python
import torch
from torch import Tensor

@torch.library.custom_op("demo25::scaled_softplus", mutates_args=())
def scaled_softplus(x: Tensor, w: Tensor, beta: float) -> Tensor:
    return w * torch.nn.functional.softplus(x, beta=beta)

@scaled_softplus.register_fake
def _(x, w, beta):
    return torch.empty(torch.broadcast_shapes(x.shape, w.shape), dtype=x.dtype, device=x.device)

def setup_context(ctx, inputs, output):
    x, w, beta = inputs
    ctx.save_for_backward(x, w)
    ctx.beta = beta                                  # a float: store as an attribute

def backward(ctx, grad):
    x, w = ctx.saved_tensors
    gx = gw = None
    if ctx.needs_input_grad[0]:
        gx = grad * w * torch.sigmoid(ctx.beta * x)
    if ctx.needs_input_grad[1]:
        gw = grad * torch.nn.functional.softplus(x, beta=ctx.beta)
        gw = gw.sum_to_size(w.shape)                 # undo broadcasting
    return gx, gw, None                              # None for the float beta

scaled_softplus.register_autograd(backward, setup_context=setup_context)

torch.manual_seed(0)
x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
w = torch.randn(4, dtype=torch.float64, requires_grad=True)
print(torch.autograd.gradcheck(lambda a, b: scaled_softplus(a, b, 2.0), (x, w)))
print(torch.library.opcheck(scaled_softplus, (x, w, 2.0)))
```

**What you should see.**

```text
True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

The `sum_to_size` line is the standard trick for broadcasting: if `w` of shape `(4,)` was broadcast to `(3, 4)` in the forward, its gradient must be summed over the broadcast dimension.

!!! note "`custom_op` versus `autograd.Function`"
    `torch.autograd.Function` (Chapter 5) is still the right tool when forward and backward are written in PyTorch operators and you only want a custom gradient (straight-through estimators, gradient clipping tricks, memory-saving recomputation). `torch.compile` traces *through* it. Use `custom_op` when the computation itself is opaque (NumPy, SciPy, C/C++, hand-written kernels) or when you *want* the compiler to treat it as one indivisible node.

!!! warning "Pitfalls"
    - **No autograd registration.** Eager forward works, but backward raises `RuntimeError: Trying to backward through ... but no autograd formula was registered. Please use register_autograd to add one.`
    - **Wrong number of returned gradients.** `backward` must return exactly one value per operator argument, including `None` for floats, ints, bools and strings.
    - **Saving tensors as ctx attributes** (`ctx.x = x`) instead of `save_for_backward` skips the in-place safety check and can create reference cycles that leak memory ([Chapter 12](12-debugging-profiling.md)).
    - **Singularities.** `j1_backward` divides by `x`; at $x=0$ it returns `nan` although $J_1'(0)=1/2$. Real code must handle such points explicitly (for example with `torch.where` and a Taylor expansion).

---

## 25.6 Testing custom operators: `opcheck`, `gradcheck` and friends

An operator has many registrations that must agree with each other. `torch.library.opcheck(op, args, kwargs=None)` runs a battery of consistency tests on one set of sample inputs:

| Test | What it checks |
|---|---|
| `test_schema` | the kernel does not mutate inputs the schema says are read-only, and outputs do not alias inputs |
| `test_autograd_registration` | if any input requires grad, an autograd formula is registered (not silently missing) |
| `test_faketensor` | the fake kernel exists and its output metadata (shape, dtype, device, strides) matches the real kernel |
| `test_aot_dispatch_dynamic` | the op works with AOTAutograd under dynamic shapes, i.e. inside `torch.compile` with both forward and backward |

`opcheck` does *not* check that your gradients are numerically correct; `torch.autograd.gradcheck` (finite differences, Chapter 5) does that. A good test suite uses both, over several shapes, dtypes and `requires_grad` settings.

Here is a bug that `opcheck` catches and eager testing does not: a fake kernel that gets the dtype wrong.

```python
import torch
import numpy as np
from torch import Tensor

@torch.library.custom_op("demo25::argmax_np", mutates_args=())
def argmax_np(x: Tensor) -> Tensor:
    return torch.from_numpy(np.argmax(x.detach().cpu().numpy(), axis=-1)).to(torch.int64)

@argmax_np.register_fake
def _(x):
    return x.new_empty(x.shape[:-1])        # BUG: float32 instead of int64

x = torch.randn(4, 5)
print("eager works:", argmax_np(x).dtype)
try:
    torch.library.opcheck(argmax_np, (x,))
except Exception as e:
    print(type(e).__name__, "| test_faketensor failed:", "test_faketensor failed" in str(e),
          "| mentions dtypes:", "dtype" in str(e).lower())
```

**What you should see.**

```text
eager works: torch.int64
OpCheckError | test_faketensor failed: True | mentions dtypes: True
```

Eager mode never runs the fake kernel, so the bug is invisible until someone compiles or exports a model that uses the op, at which point downstream operators receive a "float" tensor that is really an integer tensor. `opcheck` raised `OpCheckError`; its message reads `test_faketensor failed with ... found mismatched tensor metadata: Dtypes torch.int64 and torch.float32 are not equal!`. The fix is `x.new_empty(x.shape[:-1], dtype=torch.int64)`.

A reusable test pattern runs `opcheck` and `gradcheck` across a grid of sample inputs:

```python
import itertools
import torch
from torch import Tensor

@torch.library.custom_op("demo25::cubic", mutates_args=())
def cubic(x: Tensor, a: float) -> Tensor:
    return (x * x * x + a * x).clone()

cubic.register_fake(lambda x, a: torch.empty_like(x))

def _setup(ctx, inputs, output):
    x, a = inputs
    ctx.save_for_backward(x)
    ctx.a = a

def _bwd(ctx, g):
    (x,) = ctx.saved_tensors
    return g * (3 * x * x + ctx.a), None

cubic.register_autograd(_bwd, setup_context=_setup)

def sample_inputs():
    shapes = [(), (5,), (2, 3)]
    for shape, rg, a in itertools.product(shapes, [False, True], [0.0, -1.5]):
        yield torch.randn(shape, dtype=torch.float64, requires_grad=rg), a

torch.manual_seed(0)
n = 0
for x, a in sample_inputs():
    torch.library.opcheck(cubic, (x, a))
    if x.requires_grad:
        assert torch.autograd.gradcheck(lambda t: cubic(t, a), (x,))
        assert torch.autograd.gradgradcheck(lambda t: cubic(t, a), (x,))
    n += 1
print(f"{n} sample inputs passed opcheck; gradients verified for {n // 2}")
```

**What you should see.**

```text
12 sample inputs passed opcheck; gradients verified for 6
```

In a real project these loops live in `pytest` files parametrised over devices (`cpu`, `cuda` when available), dtypes and shapes, including edge cases: empty tensors, zero-dimensional tensors, non-contiguous inputs (`x.t()`, `x[:, ::2]`), and very large/small values.

!!! tip "Test non-contiguous inputs"
    Kernels written in C++ or CUDA often assume contiguous memory. Feed them `torch.randn(4, 6)[:, ::2]` or a transposed tensor in tests. Either make the kernel stride-aware or call `.contiguous()` at the top of it.

!!! warning "Pitfalls"
    - `gradcheck` in float32 fails for reasons that have nothing to do with your formula (finite differences need float64). Always test gradients in float64.
    - `opcheck` checks only the inputs you give it. A fake kernel that is right for 2-D inputs and wrong for 3-D ones passes if you test only 2-D.
    - `opcheck` runs your kernel several times; ops with side effects (counters, file writes, random numbers) may misbehave. Seed or mock them in tests.

---

## 25.7 Custom ops inside `torch.compile` and `torch.export`

The payoff of registering properly: the compiler stops breaking your graph. Compare a function that calls SciPy directly with one that calls our operator.

```python
import torch
import scipy.special as sp
from torch import Tensor

def plain(x):
    y = torch.from_numpy(sp.j0(x.numpy()))       # opaque call in the middle
    return y * 2 + 1

@torch.library.custom_op("demo25::j0_op", mutates_args=())
def j0_op(x: Tensor) -> Tensor:
    return torch.from_numpy(sp.j0(x.detach().cpu().numpy())).to(x.dtype)

j0_op.register_fake(lambda x: torch.empty_like(x))

def wrapped(x):
    return j0_op(x) * 2 + 1

for fn in (plain, wrapped):
    ex = torch._dynamo.explain(fn)(torch.ones(4))
    print(f"{fn.__name__:8s} graphs={ex.graph_count} graph_breaks={ex.graph_break_count}")

compiled = torch.compile(wrapped, fullgraph=True)  # fullgraph=True would raise on any break
x = torch.linspace(0, 3, 4)
print(torch.allclose(compiled(x), wrapped(x)))
```

**What you should see.**

```text
plain    graphs=2 graph_breaks=1
wrapped  graphs=1 graph_breaks=0
True
```

With the raw SciPy call, Dynamo had to stop tracing, run the call in Python, and start a second graph: two graphs, one break, no fusion across the boundary. With the custom op, the whole function is one graph in which `demo25::j0_op` is an ordinary node; `fullgraph=True` succeeds.

### Export: the operator is a node in the saved program

```python
import torch
from torch import Tensor

@torch.library.custom_op("demo25::gauss_rbf", mutates_args=())
def gauss_rbf(r: Tensor, centers: Tensor, gamma: float) -> Tensor:
    # radial basis expansion used in ML potentials: exp(-gamma (r - c_k)^2)
    return torch.exp(-gamma * (r[:, None] - centers[None, :]) ** 2)

@gauss_rbf.register_fake
def _(r, centers, gamma):
    return r.new_empty(r.shape[0], centers.shape[0])

class Featurizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.5, 5.0, 8))
        self.lin = torch.nn.Linear(8, 1)
    def forward(self, r):
        return self.lin(gauss_rbf(r, self.centers, 4.0))

torch.manual_seed(0)
m = Featurizer().eval()
ep = torch.export.export(m, (torch.rand(10) * 5,))
targets = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
print(targets)
print(torch.allclose(ep.module()(torch.ones(10)), m(torch.ones(10))))
```

**What you should see.**

```text
['demo25.gauss_rbf.default', 'aten.linear.default']
True
```

The exported graph contains exactly two calls: our operator and the linear layer. Because `gauss_rbf` is written in PyTorch operators we could have exported it without a custom op too (export would then inline the `exp`, `sub`, `pow` calls); wrapping it keeps the graph small and lets a deployment runtime supply its own optimised implementation of `demo25::gauss_rbf`. ([Chapter 26](26-deployment.md) covers export in depth.)

!!! warning "Exported programs need the operator at load time"
    An `ExportedProgram` saved with `torch.export.save` stores the *name* `demo25::gauss_rbf`, not its Python code. The process that calls `torch.export.load` must first import the module that registers the operator (and its fake kernel); otherwise loading fails with an unknown-operator error. Package your op library and import it in every consumer.

### Device-specific kernels, vmap and autocast

A custom op can have several kernels and extra rules. `register_kernel(device_type)` adds a kernel for one device (the decorated function serves as the fallback for the `device_types` it was declared with); `register_vmap` tells `torch.vmap` how to batch the op without a Python loop; `torch.library.register_autocast` makes the op participate in autocast by casting its inputs.

```python
import torch
import numpy as np
from torch import Tensor

@torch.library.custom_op("demo25::rowsum", mutates_args=())
def rowsum(x: Tensor) -> Tensor:
    return torch.from_numpy(x.detach().cpu().numpy().sum(-1)).to(x.dtype)

@rowsum.register_fake
def _(x):
    return x.new_empty(x.shape[:-1])

def rowsum_vmap(info, in_dims, x):
    (bdim,) = in_dims
    x = x.movedim(bdim, 0)          # put the batch dim first; the op already handles leading dims
    return rowsum(x), 0             # output has the batch dim at position 0

rowsum.register_vmap(rowsum_vmap)
batched = torch.arange(12.0).reshape(2, 3, 2)
print(torch.vmap(rowsum)(batched))
print(torch.vmap(rowsum, in_dims=1)(batched).shape)

@torch.library.custom_op("demo25::mm_fp32", mutates_args=())
def mm_fp32(a: Tensor, b: Tensor) -> Tensor:
    return a @ b

@mm_fp32.register_fake
def _(a, b):
    return a.new_empty(a.shape[0], b.shape[1])

torch.library.register_autocast("demo25::mm_fp32", "cpu", torch.float32)
a, b = torch.randn(2, 3), torch.randn(3, 2)
with torch.autocast("cpu", dtype=torch.bfloat16):
    print((a @ b).dtype, mm_fp32(a.bfloat16(), b.bfloat16()).dtype)
```

**What you should see.**

```text
tensor([[ 1.,  5.,  9.],
        [13., 17., 21.]])
torch.Size([3, 2])
torch.bfloat16 torch.float32
```

Inside autocast the built-in matmul ran in bfloat16, while our op's inputs were cast to float32 first: useful for numerically sensitive kernels (reductions, solvers) that must not run in low precision. Without a vmap rule, `torch.vmap` over a custom op still works, but through a slow fallback that calls the operator once per batch element, with the warning "There is a performance drop because we have not yet implemented the batching rule for demo25::rowsum".

!!! warning "Pitfalls"
    - A `register_vmap` rule must return outputs *and* their batch dimensions (`out_dims`). If the batch dimension of an input is `None` (not batched), handle that case too.
    - `register_autocast` only casts floating-point tensor inputs; it does nothing outside an autocast region.
    - Under `torch.compile`, your op's *kernel* is still called as an opaque function: the compiler cannot fuse elementwise neighbours *into* it. If you want fusion, either let the compiler see PyTorch code (rung 1) or use a Triton kernel through `triton_op` (Section 25.11).

---

## 25.8 Lower-level registration: `torch.library.Library` and the schema language

`custom_op` is built on a lower-level API that mirrors the C++ one. You need it to add kernels to an operator defined elsewhere (for example a C++ op), to register composite implementations, or to write schemas with features that type hints cannot express (aliasing annotations, overload names).

| Schema fragment | Meaning |
|---|---|
| `Tensor x` | a tensor argument (read only) |
| `Tensor? x` | optional tensor (may be `None`) |
| `Tensor[] xs` | list of tensors |
| `Tensor(a!) x` | `x` is mutated in place (alias set `a`, `!` = written) |
| `Tensor(a) x -> Tensor(a)` | output is a *view* aliasing `x` (only allowed for registered view ops) |
| `int`, `SymInt`, `float`, `bool`, `str`, `Scalar` | scalar types (`Scalar` = int or float or bool) |
| `int[2] stride`, `SymInt[] size` | fixed-length or variable-length int lists |
| `*, float alpha=1.0` | arguments after `*` are keyword-only |
| `-> (Tensor, Tensor)` / `-> ()` | multiple returns / no return |
| `name.overload(...)` | an overload name, e.g. `add.Tensor` vs `add.Scalar` |

The registration modes of a `Library` are `"DEF"` (create a new namespace and define ops in it), `"IMPL"` (add kernels to an existing namespace) and `"FRAGMENT"` (define more ops in a namespace that already exists, possibly in another file).

```python
import torch
import warnings

lib = torch.library.Library("lowlvl25", "DEF")
lib.define("cube(Tensor x) -> Tensor")
lib.define("scale_add(Tensor x, Tensor y, *, float alpha=1.0) -> Tensor")
lib.define("scale_add.out(Tensor x, Tensor y, *, float alpha=1.0, Tensor(a!) out) -> Tensor(a!)")

# 1) A composite: defined in terms of other ops, so autograd and fake come for free.
lib.impl("cube", lambda x: x * x * x, "CompositeImplicitAutograd")

# 2) A backend kernel for CPU only, plus a Meta kernel for shape propagation.
def scale_add_cpu(x, y, *, alpha=1.0):
    return torch.add(x, y, alpha=alpha)
lib.impl("scale_add", scale_add_cpu, "CPU")
lib.impl("scale_add", lambda x, y, *, alpha=1.0: torch.empty_like(x), "Meta")

def scale_add_out(x, y, *, alpha=1.0, out):
    torch.add(x, y, alpha=alpha, out=out)
    return out
lib.impl("scale_add.out", scale_add_out, "CPU")

a = torch.tensor([2.0], requires_grad=True)
torch.ops.lowlvl25.cube(a).backward()
print("cube grad:", a.grad)

print(torch.ops.lowlvl25.scale_add(torch.ones(2), torch.ones(2), alpha=3.0))
buf = torch.empty(2)
torch.ops.lowlvl25.scale_add.out(torch.ones(2), torch.ones(2), alpha=0.5, out=buf)
print(buf, torch.ops.lowlvl25.scale_add.overloads())
print(torch.ops.lowlvl25.scale_add(torch.ones(2, device="meta"), torch.ones(2, device="meta")).device)

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    b = torch.ones(2, requires_grad=True)
    torch.ops.lowlvl25.scale_add(b, torch.ones(2), alpha=3.0).sum().backward()
print("backward through a CPU-only kernel warned:", any("autograd kernel was not registered" in str(m.message) for m in w))
```

**What you should see.**

```text
cube grad: tensor([12.])
tensor([4., 4.])
tensor([1.5000, 1.5000]) ['default', 'out']
meta
backward through a CPU-only kernel warned: True
```

Things to notice:

- The composite `cube` got the correct gradient $3x^2=12$ at $x=2$ without any backward registration, because autograd differentiated `x * x * x`.
- `scale_add` has two overloads, `default` and `out`; the `out=` variant follows ATen's convention of writing into a caller-supplied buffer and returning it (`Tensor(a!) out -> Tensor(a!)`).
- Backpropagating through `scale_add`, which has only a `CPU` kernel, emits a deprecation warning: "an autograd kernel was not registered to the Autograd key(s) but we are trying to backprop through it. This may lead to silently incorrect behavior." Here the gradient happens to be right only because the Python kernel used differentiable torch operators. A kernel written in NumPy or C++ would produce missing or wrong gradients. Register autograd (`torch.library.register_autograd("lowlvl25::scale_add", ...)`) or mark the op non-differentiable.

!!! tip "Mixing the levels"
    The functions `torch.library.register_fake`, `register_autograd`, `register_kernel`, `register_vmap` and `register_autocast` accept a qualified name string, so they work on operators defined with `Library.define` or in C++ with `TORCH_LIBRARY`. That is the standard pattern for C++ extensions: define and implement the kernel in C++, then add the fake kernel and autograd formula from Python (Section 25.9).

!!! warning "Pitfalls"
    - A `Library` object unregisters its definitions when it is garbage collected. Keep a module-level reference (`lib = torch.library.Library(...)` at import time), not a local variable inside a function.
    - `CompositeImplicitAutograd` kernels are expanded into their constituent ops whenever a backend kernel is needed: in eager autograd, in `torch.compile`'s lowering, and in `ExportedProgram.run_decompositions()`. The default export IR may still show the high-level call, but the lowered program will not. If you need the op preserved as an opaque node with its own kernel, use `custom_op` (or `CompositeExplicitAutograd` plus an autograd registration).
    - View/alias schemas (`Tensor(a) -> Tensor(a)`) are only safe for genuine view operations implemented in C++ with correct view metadata. Do not use them for Python ops.

---
## 25.9 C++ extensions on the CPU

When Python is too slow for the kernel itself (tight loops, irregular memory access such as neighbour lists, code you already have in C++), write the kernel in C++ against **ATen**, PyTorch's C++ tensor library. Everything you know from Python carries over: `at::Tensor` (alias `torch::Tensor`) has `.size(i)`, `.stride(i)`, `.dtype()`, `.device()`, `.contiguous()`, and all operators (`torch::exp(x)`, `x.matmul(y)`).

There are two ways to build and two ways to expose a C++ kernel:

| | JIT: `torch.utils.cpp_extension.load_inline` / `load` | Ahead of time: `setup.py` with `CppExtension` |
|---|---|---|
| when it compiles | on first import, cached in `~/.cache/torch_extensions` | when you `pip install` the package |
| best for | prototyping, notebooks, this course | distributing to users |
| needs a compiler at run time | yes | no (ships a compiled `.so`) |

| | pybind11 function (`functions=[...]`) | `TORCH_LIBRARY` operator |
|---|---|---|
| how you call it | `module.my_fn(x)` | `torch.ops.ns.my_fn(x)` |
| autograd, fake, compile, export | none (an opaque Python function) | yes, after registering fake/autograd |
| recommended for new code | quick experiments only | **yes** |

### A first kernel: pairwise squared distances

Distance matrices are everywhere in science (radial distribution functions, neighbour lists, kernel methods). The kernel below dispatches on dtype with `AT_DISPATCH_FLOATING_TYPES`, reads tensors through **accessors** (which respect strides, so non-contiguous inputs are fine), and parallelises the outer loop with `at::parallel_for`, which uses PyTorch's own thread pool (respecting `torch.set_num_threads`).

```python
import torch
from torch.utils.cpp_extension import load_inline

cpp_src = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>

torch::Tensor pairwise_sq_dist(const torch::Tensor& x) {
  TORCH_CHECK(x.dim() == 2, "pairwise_sq_dist: expected a 2-D (n, d) tensor, got ", x.dim(), " dims");
  TORCH_CHECK(x.device().is_cpu(), "pairwise_sq_dist: CPU tensors only");
  const int64_t n = x.size(0), d = x.size(1);
  auto out = torch::empty({n, n}, x.options());          // same dtype/device as x
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "pairwise_sq_dist", [&] {
    auto xa = x.accessor<scalar_t, 2>();                 // stride-aware 2-D view
    auto oa = out.accessor<scalar_t, 2>();
    at::parallel_for(0, n, /*grain_size=*/16, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        for (int64_t j = 0; j < n; ++j) {
          scalar_t s = 0;
          for (int64_t k = 0; k < d; ++k) {
            scalar_t diff = xa[i][k] - xa[j][k];
            s += diff * diff;
          }
          oa[i][j] = s;
        }
      }
    });
  });
  return out;
}
"""

ext = load_inline(name="ch25_pdist", cpp_sources=cpp_src, functions=["pairwise_sq_dist"],
                  extra_cflags=["-O3"], verbose=False)

torch.manual_seed(0)
x = torch.randn(200, 3, dtype=torch.float64)
ref = torch.cdist(x, x) ** 2
print("float64 matches cdist^2:", torch.allclose(ext.pairwise_sq_dist(x), ref))
print("float32 dtype kept     :", ext.pairwise_sq_dist(x.float()).dtype)
xt = torch.randn(3, 50).t()                               # non-contiguous (50, 3)
print("non-contiguous ok      :", torch.allclose(ext.pairwise_sq_dist(xt), torch.cdist(xt, xt) ** 2, atol=1e-5))
try:
    ext.pairwise_sq_dist(torch.randn(5))
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
try:
    ext.pairwise_sq_dist(torch.randint(0, 3, (4, 2)))
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
```

**What you should see** (the first run spends 20–60 s compiling; later runs load the cached library in milliseconds):

```text
float64 matches cdist^2: True
float32 dtype kept     : torch.float32
non-contiguous ok      : True
RuntimeError: pairwise_sq_dist: expected a 2-D (n, d) tensor, got 1 dims
RuntimeError: "pairwise_sq_dist" not implemented for 'Long'
```

Line by line:

- `#include <torch/extension.h>` pulls in ATen, the C++ autograd API and pybind11.
- `TORCH_CHECK(cond, msg...)` throws a C++ exception that PyTorch converts into a Python `RuntimeError` with your message. Check every assumption (dimensions, device, dtype, contiguity) at the top of the kernel; a wrong assumption in C++ is a segfault or silent memory corruption, not a nice traceback.
- `x.options()` carries dtype, device and layout, so `torch::empty({n, n}, x.options())` allocates an output "like" the input.
- `AT_DISPATCH_FLOATING_TYPES(type, name, lambda)` is a `switch` over `float` and `double` that defines the type alias `scalar_t` inside the lambda, so one template body serves both. For integer types we got the automatic error `"pairwise_sq_dist" not implemented for 'Long'`. Variants include `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)` and `AT_DISPATCH_ALL_TYPES`.
- `x.accessor<scalar_t, 2>()` returns an object whose `[i][k]` indexing multiplies by the strides, so transposed inputs work. The faster alternative for contiguous data is a raw pointer, `x.data_ptr<scalar_t>()`, with your own index arithmetic; then you must call `x.contiguous()` first.
- `at::parallel_for(begin, end, grain_size, f)` splits `[begin, end)` into chunks of at least `grain_size` iterations and runs them on PyTorch's intra-op thread pool. Each chunk writes to disjoint rows of `out`, so there are no data races.

### Registering a C++ kernel as a real operator: `TORCH_LIBRARY`

The pybind11 function above is invisible to autograd, `torch.compile` and `torch.export`. For production, register the kernel with the dispatcher. `TORCH_LIBRARY(ns, m)` defines operator schemas in namespace `ns`; `TORCH_LIBRARY_IMPL(ns, CPU, m)` provides the CPU kernel. With `is_python_module=False`, `load_inline` just loads the shared library, whose static initialisers run the registrations; the op then appears under `torch.ops.ns`. We then add the fake kernel and the autograd formula *from Python*, exactly as in Sections 25.4–25.5.

```python
import torch
from torch.utils.cpp_extension import load_inline

cpp_src = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>

torch::Tensor softplus_fwd(const torch::Tensor& x, double beta) {
  TORCH_CHECK(x.device().is_cpu(), "softplus_fwd: expected a CPU tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat, "softplus_fwd: expected float32");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const float* in = xc.data_ptr<float>();
  float* o = out.data_ptr<float>();
  const float b = static_cast<float>(beta);
  at::parallel_for(0, xc.numel(), 2048, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      float z = b * in[i];
      o[i] = (z > 20.f ? z : std::log1p(std::exp(z))) / b;   // stable for large z
    }
  });
  return out;
}

TORCH_LIBRARY(ext25, m) {
  m.def("softplus(Tensor x, float beta) -> Tensor");
}
TORCH_LIBRARY_IMPL(ext25, CPU, m) {
  m.impl("softplus", &softplus_fwd);
}
"""
load_inline(name="ch25_softplus", cpp_sources=cpp_src, is_python_module=False,
            extra_cflags=["-O3"], verbose=False)
op = torch.ops.ext25.softplus
print(op.default._schema)

@torch.library.register_fake("ext25::softplus")
def _(x, beta):
    return torch.empty_like(x)

def setup_context(ctx, inputs, output):
    x, beta = inputs
    ctx.save_for_backward(x)
    ctx.beta = beta

def backward(ctx, grad):
    (x,) = ctx.saved_tensors
    return grad * torch.sigmoid(ctx.beta * x), None

torch.library.register_autograd("ext25::softplus", backward, setup_context=setup_context)

torch.manual_seed(0)
x = torch.randn(6, requires_grad=True)
op(x, 2.0).sum().backward()
print("forward matches F.softplus :", torch.allclose(op(x, 2.0), torch.nn.functional.softplus(x, beta=2.0)))
print("grad == sigmoid(beta x)    :", torch.allclose(x.grad, torch.sigmoid(2.0 * x)))
print(torch.library.opcheck(op, (torch.randn(4, requires_grad=True), 1.5)))

class M(torch.nn.Module):
    def forward(self, x):
        return op(x, 1.0) * 2

ep = torch.export.export(M(), (torch.randn(3),))
print([str(n.target) for n in ep.graph.nodes if n.op == "call_function"])
print("compiled ok:", torch.allclose(torch.compile(M(), fullgraph=True)(torch.ones(5)), M()(torch.ones(5))))
```

**What you should see.**

```text
ext25::softplus(Tensor x, float beta) -> Tensor
forward matches F.softplus : True
grad == sigmoid(beta x)    : True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
['ext25.softplus.default', 'aten.mul.Tensor']
compiled ok: True
```

A C++ kernel, a Python fake kernel and a Python autograd formula combine into one operator that passes `opcheck`, exports as a single node and compiles without graph breaks. In C++ the schema's `float` maps to `double` and `int` to `int64_t`; `Tensor` arguments are received as `const at::Tensor&`.

### Is it faster? Measure honestly

```python
import torch
from torch.utils.cpp_extension import load_inline
from torch.utils.benchmark import Timer

cpp_src = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>

torch::Tensor softplus_fwd(const torch::Tensor& x, double beta) {
  TORCH_CHECK(x.device().is_cpu(), "softplus_fwd: expected a CPU tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat, "softplus_fwd: expected float32");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const float* in = xc.data_ptr<float>();
  float* o = out.data_ptr<float>();
  const float b = static_cast<float>(beta);
  at::parallel_for(0, xc.numel(), 2048, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      float z = b * in[i];
      o[i] = (z > 20.f ? z : std::log1p(std::exp(z))) / b;   // stable for large z
    }
  });
  return out;
}

TORCH_LIBRARY(ext25, m) {
  m.def("softplus(Tensor x, float beta) -> Tensor");
}
TORCH_LIBRARY_IMPL(ext25, CPU, m) {
  m.impl("softplus", &softplus_fwd);
}
"""
load_inline(name="ch25_softplus", cpp_sources=cpp_src, is_python_module=False,
            extra_cflags=["-O3"], verbose=False)

x = torch.randn(1_000_000)
results = {}
for label, stmt in [("naive C++ loop", "torch.ops.ext25.softplus(x, 1.0)"),
                    ("ATen F.softplus", "torch.nn.functional.softplus(x)")]:
    t = Timer(stmt, globals={"torch": torch, "x": x}, num_threads=1).blocked_autorange(min_run_time=0.5)
    results[label] = t.median
    print(f"{label:16s} {t.median * 1e3:7.2f} ms per call (1 thread, 1e6 floats)")
print("ATen faster:", results["ATen F.softplus"] < results["naive C++ loop"])
```

**What you should see:** absolute numbers depend on your CPU, but the vectorised ATen kernel is several times faster than our scalar loop (on the machine used for this course, roughly 7–10 ms versus 70–95 ms), and the last line prints `ATen faster: True`. ATen evaluates `exp` and `log1p` with SIMD vector math (8 or 16 floats per instruction); our loop calls the scalar C library functions one element at a time. Two lessons:

1. **Hand-written C++ is not automatically fast.** Writing an extension for an elementwise op that ATen already has is almost always a loss. C++ pays off for *fused* multi-step computations, irregular algorithms (graph traversal, neighbour searches, dynamic programming) and wrapping existing native libraries.
2. **`load_inline` compiles without optimisation by default.** Its compiler command line contains no `-O` flag, which means `-O0` for GCC/Clang. Always pass `extra_cflags=["-O3"]` (and, if you know the target machine, `-march=native`, which makes the binary non-portable).

To vectorise in C++ yourself, use ATen's `at::vec::Vectorized<float>` class and `at::native::cpu_kernel_vec` (internal APIs), or write the loop so the compiler can auto-vectorise it (no function calls inside, `-O3 -ffast-math` where acceptable).

### Building ahead of time with `setup.py`

For distribution, ship a compiled extension. A minimal package layout and build script:

```bash
my_ops/
├── pyproject.toml
├── setup.py
├── my_ops/__init__.py        # imports the compiled library and registers fake/autograd in Python
└── csrc/softplus.cpp         # the C++ source with TORCH_LIBRARY / TORCH_LIBRARY_IMPL
```

```python
# setup.py  # no-check
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="my_ops",
    packages=["my_ops"],
    ext_modules=[
        CppExtension(
            name="my_ops._C",                     # produces my_ops/_C.*.so
            sources=["csrc/softplus.cpp"],
            extra_compile_args={"cxx": ["-O3"]},
            py_limited_api=True,                  # optional: one wheel for many Python versions
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
)
```

```python
# my_ops/__init__.py  # no-check
import torch
from . import _C                       # loading the .so runs TORCH_LIBRARY registrations
# (for py_limited_api builds, load with torch.ops.load_library(path_to_so) instead of import)

@torch.library.register_fake("my_ops::softplus")
def _(x, beta):
    return torch.empty_like(x)
# ... register_autograd as in the example above
```

```bash
pip install --no-build-isolation -e .      # build against the torch already installed
python -c "import torch, my_ops; print(torch.ops.my_ops.softplus(torch.randn(3), 1.0))"
```

`--no-build-isolation` matters: by default pip builds in a fresh environment with whatever PyTorch it downloads, which may differ from the one you run with; the resulting binary then fails to load with undefined-symbol errors.

### Autograd written in C++

You can also implement the backward in C++ and register it under the `Autograd` dispatch key. This avoids Python overhead in the backward and makes the op usable from pure C++ (LibTorch) programs:

```python
cpp_autograd_fragment = r"""  # no-check
class SoftplusFn : public torch::autograd::Function<SoftplusFn> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor x, double beta) {
    at::AutoDispatchBelowADInplaceOrView guard;           // call the CPU kernel below autograd
    ctx->save_for_backward({x});
    ctx->saved_data["beta"] = beta;
    static auto op = c10::Dispatcher::singleton().findSchemaOrThrow("ext25::softplus", "")
                         .typed<torch::Tensor(const torch::Tensor&, double)>();
    return op.call(x, beta);
  }
  static torch::autograd::tensor_list backward(torch::autograd::AutogradContext* ctx,
                                               torch::autograd::tensor_list grads) {
    auto x = ctx->get_saved_variables()[0];
    double beta = ctx->saved_data["beta"].toDouble();
    return {grads[0] * torch::sigmoid(beta * x), torch::Tensor()};   // no grad for beta
  }
};
torch::Tensor softplus_autograd(const torch::Tensor& x, double beta) {
  return SoftplusFn::apply(x, beta);
}
TORCH_LIBRARY_IMPL(ext25, Autograd, m) { m.impl("softplus", &softplus_autograd); }
"""
```

The Python `register_autograd` route is simpler and is what we use in the rest of the chapter; the C++ route is the one used inside PyTorch itself and by large extension libraries.

!!! warning "Pitfalls"
    - **ABI mismatch.** An extension compiled against one PyTorch version usually fails to import under another (`undefined symbol: _ZN3c10...`). Rebuild after every PyTorch upgrade, or use the stable limited ABI where your operators fit it.
    - **Holding the GIL.** pybind11 functions hold the Python GIL while they run; long kernels block other Python threads. `TORCH_LIBRARY` ops called through the dispatcher release it.
    - **Uninitialised memory.** `torch::empty` does not zero memory. Every output element must be written.
    - **Name clashes in the JIT cache.** `load_inline` caches by `name`; two different extensions with the same name in the same environment overwrite each other's build directory. Use project-specific names.
    - **Thread oversubscription.** `at::parallel_for` inside a DataLoader worker or under an outer OpenMP region can spawn far more threads than cores. Set `torch.set_num_threads` appropriately.

---

## 25.10 CUDA kernels

On a GPU the custom-kernel question changes: ATen's CUDA kernels are good, but every operator launch reads and writes global memory (HBM), and for chains of cheap operations memory bandwidth, not arithmetic, is the bottleneck ([Chapter 23](23-performance.md)). A fused CUDA kernel can read the inputs once and write the output once.

### The programming model in five facts

1. A **kernel** is a C++ function marked `__global__`, executed by many **threads** in parallel.
2. Threads are grouped into **blocks** (up to 1024 threads, executed on one streaming multiprocessor, able to share fast **shared memory** and synchronise with `__syncthreads()`), and blocks form a **grid**. A launch `kernel<<<blocks, threads, shmem_bytes, stream>>>(args)` fixes both sizes.
3. Each thread computes its global index from `blockIdx.x * blockDim.x + threadIdx.x`. Because the number of elements $n$ is rarely a multiple of the block size, the grid has $\lceil n / B \rceil$ blocks and the **last block masks out** indices $\ge n$.
4. Groups of 32 consecutive threads (a **warp**) execute in lock-step. Memory accesses by a warp are **coalesced** into few transactions when consecutive threads touch consecutive addresses; strided access wastes bandwidth.
5. Kernel launches are **asynchronous** with respect to the host and are ordered on a **stream**. An extension must launch on PyTorch's current stream (`at::cuda::getCurrentCUDAStream()`), or it will race with surrounding PyTorch work.

The CUDA kernel below fuses "add a bias, then apply GELU (tanh approximation)", two separate kernels in eager PyTorch:

$$
\mathrm{GELU}_{\tanh}(z) = \tfrac12 z\left(1+\tanh\!\left[\sqrt{2/\pi}\,\left(z+0.044715\,z^3\right)\right]\right),\qquad z = x_{ij} + b_j .
$$

```python
# gpu-only
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void bias_gelu_kernel(const float* __restrict__ x, const float* __restrict__ b,
                                 float* __restrict__ out, int64_t n, int64_t cols) {
  // grid-stride loop: works for any n with any grid size
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
       i += (int64_t)blockDim.x * gridDim.x) {
    float z = x[i] + b[i % cols];                      // consecutive threads -> consecutive i: coalesced
    float t = tanhf(0.7978845608f * (z + 0.044715f * z * z * z));
    out[i] = 0.5f * z * (1.0f + t);
  }
}

torch::Tensor bias_gelu(const torch::Tensor& x, const torch::Tensor& b) {
  TORCH_CHECK(x.is_cuda() && b.is_cuda(), "bias_gelu: CUDA tensors expected");
  TORCH_CHECK(x.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat, "float32 only");
  TORCH_CHECK(x.size(-1) == b.numel(), "bias length must equal the last dimension");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const int64_t n = xc.numel();
  const int threads = 256;
  const int blocks = (int)std::min<int64_t>((n + threads - 1) / threads, 65535);
  auto stream = at::cuda::getCurrentCUDAStream();
  bias_gelu_kernel<<<blocks, threads, 0, stream>>>(
      xc.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n, b.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();                      // turns launch errors into exceptions
  return out;
}

TORCH_LIBRARY(cuda25, m) { m.def("bias_gelu(Tensor x, Tensor b) -> Tensor"); }
TORCH_LIBRARY_IMPL(cuda25, CUDA, m) { m.impl("bias_gelu", &bias_gelu); }
"""

load_inline(name="ch25_bias_gelu_cuda", cpp_sources="", cuda_sources=cuda_src,
            is_python_module=False, extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=True)

x = torch.randn(4096, 1024, device="cuda")
b = torch.randn(1024, device="cuda")
ref = torch.nn.functional.gelu(x + b, approximate="tanh")
out = torch.ops.cuda25.bias_gelu(x, b)
print(torch.allclose(out, ref, atol=1e-5))
```

What a GPU user would see: the build log from `nvcc`, then `True`. Note the details that make the kernel correct and fast: the grid-stride loop (any grid size covers all $n$ elements), `__restrict__` (promises no aliasing so the compiler can keep values in registers), contiguous input so that `x[i]` is coalesced, launching on the current stream, and `C10_CUDA_KERNEL_LAUNCH_CHECK()` after the launch. You would then add `register_fake` and `register_autograd` from Python exactly as for the CPU op, and optionally a CPU kernel under `TORCH_LIBRARY_IMPL(cuda25, CPU, m)` so the op works everywhere.

Because kernels are easy to get subtly wrong, we always keep a pure-PyTorch **reference implementation** and a CPU simulation of the index arithmetic. The block below runs anywhere: it emulates the launch geometry (blocks × threads, grid-stride loop) with tensors and checks that every element is visited exactly once, then compares the fused formula against PyTorch's GELU.

```python
import math
import torch

def simulate_grid_stride(n, threads=256, max_blocks=65535):
    """Return how many times each of the n elements is visited by the CUDA launch above."""
    blocks = min(math.ceil(n / threads), max_blocks)
    visits = torch.zeros(n, dtype=torch.int64)
    tid = torch.arange(blocks * threads)                 # every (block, thread) pair, flattened
    i = tid.clone()                                      # i = blockIdx.x * blockDim.x + threadIdx.x
    stride = blocks * threads
    while True:
        active = i < n                                   # threads past the end do nothing
        if not active.any():
            break
        visits.index_add_(0, i[active], torch.ones(int(active.sum()), dtype=torch.int64))
        i = i + stride                                   # grid-stride step
    return blocks, visits

for n in [1, 255, 256, 257, 100_000]:
    blocks, visits = simulate_grid_stride(n)
    print(f"n={n:6d} blocks={blocks:4d} all visited once: {bool((visits == 1).all())}  "
          f"idle threads in last block: {blocks * 256 - n if blocks * 256 >= n else 0}")

# The same simulation with a deliberately tiny grid forces the grid-stride loop to iterate
blocks, visits = simulate_grid_stride(10_000, threads=128, max_blocks=4)
print("tiny grid:", blocks, "blocks, all visited once:", bool((visits == 1).all()))

def bias_gelu_reference(x, b):
    z = x + b
    return 0.5 * z * (1.0 + torch.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))

torch.manual_seed(0)
x, b = torch.randn(64, 32), torch.randn(32)
print("formula matches F.gelu(tanh):",
      torch.allclose(bias_gelu_reference(x, b), torch.nn.functional.gelu(x + b, approximate="tanh"), atol=1e-6))
```

**What you should see.**

```text
n=     1 blocks=   1 all visited once: True  idle threads in last block: 255
n=   255 blocks=   1 all visited once: True  idle threads in last block: 1
n=   256 blocks=   1 all visited once: True  idle threads in last block: 0
n=   257 blocks=   2 all visited once: True  idle threads in last block: 255
n=100000 blocks= 391 all visited once: True  idle threads in last block: 96
tiny grid: 4 blocks, all visited once: True
formula matches F.gelu(tanh): True
```

The table illustrates the ceil-division launch rule: $n=257$ needs two blocks of 256, of which 255 threads in the second block are idle (masked by `i < n`). With 4 blocks of 128 threads (512 threads) covering 10,000 elements, each thread loops $\lceil 10000/512\rceil = 20$ times; the grid-stride pattern still visits everything exactly once.

### Shared memory and block reductions

Reductions (sums, norms, softmax denominators) need cooperation between threads. The classic pattern loads a tile into shared memory and halves the number of active threads each step:

```python
# gpu-only
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int BLOCK>
__global__ void row_sum_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t cols) {
  __shared__ float buf[BLOCK];
  const int64_t row = blockIdx.x;                       // one block per row
  float acc = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += BLOCK)   // strided loop: coalesced loads
    acc += x[row * cols + c];
  buf[threadIdx.x] = acc;
  __syncthreads();
  for (int s = BLOCK / 2; s > 0; s >>= 1) {             // tree reduction in shared memory
    if (threadIdx.x < s) buf[threadIdx.x] += buf[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[row] = buf[0];
}

torch::Tensor row_sum(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kFloat, "2-D float32 CUDA tensor expected");
  auto xc = x.contiguous();
  auto out = torch::empty({xc.size(0)}, xc.options());
  row_sum_kernel<256><<<xc.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      xc.data_ptr<float>(), out.data_ptr<float>(), xc.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
TORCH_LIBRARY(cuda25r, m) { m.def("row_sum(Tensor x) -> Tensor"); }
TORCH_LIBRARY_IMPL(cuda25r, CUDA, m) { m.impl("row_sum", &row_sum); }
"""
load_inline(name="ch25_rowsum_cuda", cpp_sources="", cuda_sources=cuda_src, is_python_module=False,
            extra_cuda_cflags=["-O3"])
x = torch.randn(1000, 5000, device="cuda")
print(torch.allclose(torch.ops.cuda25r.row_sum(x), x.sum(1), rtol=1e-4, atol=1e-3))
```

The `__syncthreads()` after every step is essential: without it a thread could read `buf[threadIdx.x + s]` before its neighbour has written it. Note also that the float sum is accumulated in a different order than `x.sum(1)`, so results agree only to rounding error, hence the tolerances. Production kernels use warp-shuffle intrinsics (`__shfl_down_sync`) for the last 32 elements and CUB's `BlockReduce`.

!!! warning "Pitfalls"
    - **Missing `TORCH_CUDA_ARCH_LIST`.** Ahead-of-time builds compile for the GPU architectures in this variable (for example `"8.0;9.0"`). A wheel built without the architecture of the user's GPU fails at run time with "no kernel image is available for execution on the device".
    - **Launching on the default stream** (`<<<blocks, threads>>>` without a stream) races with PyTorch work queued on non-default streams.
    - **Asynchronous errors.** An out-of-bounds write is reported at some later, unrelated CUDA call. Debug with `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer`.
    - **Integer overflow in indices.** `blockIdx.x * blockDim.x + threadIdx.x` is computed in 32-bit `int` unless you cast; for tensors with more than $2^{31}$ elements use 64-bit indices, as in the kernels above.

---

## 25.11 Triton kernels

Triton is a Python-embedded language for GPU kernels in which you program **blocks of data** rather than individual threads. A Triton *program* (one instance of the kernel) loads a whole block of elements into registers with one masked vector load, computes on it with NumPy-like operations, and stores it back; the compiler handles coalescing, vectorisation, shared memory and warp-level details. `torch.compile`'s inductor backend generates Triton code for GPUs ([Chapter 23](23-performance.md)), so reading Triton is also how you read what the compiler produced.

```python
# gpu-only
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                 # which block this program instance handles
    offs = pid * BLOCK + tl.arange(0, BLOCK)    # a vector of BLOCK indices
    mask = offs < n                             # tail masking replaces "if (i < n)"
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    return out

x, y = torch.randn(98_432, device="cuda"), torch.randn(98_432, device="cuda")
print(torch.allclose(add(x, y), x + y))
```

A more useful kernel is a **fused row softmax**: one program per row loads the whole row, subtracts the max, exponentiates, normalises and stores, touching global memory once for reading and once for writing (eager PyTorch reads the data several times: max, subtract, exp, sum, divide).

```python
# gpu-only
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, x_row_stride, out_row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                    # numerical stability
    num = tl.exp(x)
    out = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)

@triton_op("tri25::softmax", mutates_args={})
def softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(n_cols)       # one block covers a whole row
    wrap_triton(softmax_kernel)[(n_rows,)](x, out, n_cols, x.stride(0), out.stride(0), BLOCK=BLOCK)
    return out

x = torch.randn(4096, 781, device="cuda")
print(torch.allclose(softmax(x), torch.softmax(x, dim=1), atol=1e-6))
print(torch.allclose(torch.compile(lambda t: softmax(t) * 2)(x), 2 * torch.softmax(x, 1), atol=1e-6))
```

`torch.library.triton_op` is the Triton-aware sibling of `custom_op`: because the body calls the kernel through `wrap_triton`, `torch.compile` can look *inside* the operator, see the Triton kernel and include it in its generated code (instead of treating the op as a black box). Fake kernels are derived automatically by running the Python body on fake tensors (the kernel launch is skipped), and you can still add `register_autograd`. The masked load with `other=-inf` makes padded columns contribute $e^{-\infty}=0$ to the sum, so a 781-column row processed in a 1024-wide block is correct.

Since Triton requires a GPU, here is a faithful **CPU emulator of the Triton block model** in plain PyTorch: a loop over program ids, vector offsets, masks, masked loads with an `other` fill value, and masked stores. It is slow, but it lets you design and debug the indexing and masking logic of a Triton kernel on a laptop.

```python
import math
import torch

class TL:
    """A tiny CPU stand-in for triton.language, enough for 1-D blocked kernels."""
    @staticmethod
    def arange(start, end):
        return torch.arange(start, end)
    @staticmethod
    def load(buf, offs, mask, other=0.0):
        safe = torch.where(mask, offs, torch.zeros_like(offs))     # never read out of bounds
        return torch.where(mask, buf[safe], torch.full(offs.shape, other, dtype=buf.dtype))
    @staticmethod
    def store(buf, offs, value, mask):
        buf[offs[mask]] = value[mask]

def launch(kernel, grid, *args, **meta):
    for pid in range(grid):                 # on a GPU these run in parallel
        kernel(pid, *args, **meta)

tl = TL()

def softmax_kernel(pid, x, out, n_cols, row_stride, BLOCK):
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    row = tl.load(x, pid * row_stride + cols, mask, other=-math.inf)
    row = row - row.max()
    num = torch.exp(row)
    tl.store(out, pid * row_stride + cols, num / num.sum(), mask)

torch.manual_seed(0)
n_rows, n_cols = 5, 13
x = torch.randn(n_rows, n_cols)
out = torch.empty_like(x)
BLOCK = 1 << (n_cols - 1).bit_length()     # next power of two: 16
launch(softmax_kernel, n_rows, x.view(-1), out.view(-1), n_cols, x.stride(0), BLOCK=BLOCK)
print("BLOCK =", BLOCK, "| matches torch.softmax:", torch.allclose(out, torch.softmax(x, dim=1)))
print("row sums:", out.sum(1))
```

**What you should see.**

```text
BLOCK = 16 | matches torch.softmax: True
row sums: tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000])
```

The emulator makes the three key Triton ideas tangible: one program per row (`pid`), a power-of-two block of column offsets with a mask for the 3 padded columns, and a masked load that fills padding with $-\infty$ so it vanishes after `exp`. Exercise 25.12 extends the emulator to a tiled matrix multiply.

!!! tip "Triton or CUDA?"
    Prefer Triton for fused elementwise/reduction kernels, attention variants and matmul epilogues: it is shorter, portable across NVIDIA and AMD GPUs, autotunable (`@triton.autotune` over block sizes and `num_warps`) and integrates with `torch.compile` through `triton_op`. Prefer CUDA C++ when you need warp-level primitives, tensor-core instructions not exposed by Triton, or an existing CUDA code base.

!!! warning "Pitfalls"
    - `BLOCK` must be a `tl.constexpr` and (for `tl.arange`) a power of two.
    - Forgetting `mask=` on loads and stores reads/writes out of bounds; on a GPU this may not crash immediately.
    - Rows longer than the largest practical block (tens of thousands of elements) need a loop over column blocks with an *online* max/sum (the trick behind FlashAttention) instead of loading the whole row.
    - Use `wrap_triton` (inside `triton_op`) when the kernel should be visible to `torch.compile`; a raw launch inside a plain `custom_op` works but stays opaque.

---

## 25.12 Overheads, packaging and maintenance

**Dispatch overhead.** Every operator call costs some microseconds of Python and dispatcher work, and a Python `custom_op` adds its own layer (argument handling, the Python kernel call). For large tensors this is irrelevant; for tiny tensors the fixed per-call cost *is* the run time.

```python
import torch
from torch import Tensor
from torch.utils.benchmark import Timer

@torch.library.custom_op("demo25::axpy", mutates_args=())
def axpy(a: float, x: Tensor, y: Tensor) -> Tensor:
    return a * x + y

def axpy_plain(a, x, y):
    return a * x + y

times = {}
for n in (8, 1_000_000):
    x, y = torch.randn(n), torch.randn(n)
    for name, f in (("plain", axpy_plain), ("custom op", axpy)):
        t = Timer("f(2.0, x, y)", globals={"f": f, "x": x, "y": y}, num_threads=1).blocked_autorange(min_run_time=0.3)
        times[(n, name)] = t.median
        print(f"n={n:>8d} {name:9s} {t.median * 1e6:10.1f} us per call")
small = times[(8, "plain")]
print("8 elements cost under 1 ms:", small < 1e-3,
      "| 1e6 elements cost > 50x more than 8:", times[(1_000_000, "plain")] > 50 * small)
```

**What you should see** (timings vary from machine to machine and run to run; ours were measured on a busy shared CPU):

```text
n=       8 plain           15.5 us per call
n=       8 custom op       15.7 us per call
n= 1000000 plain        16270.7 us per call
n= 1000000 custom op    15829.8 us per call
8 elements cost under 1 ms: True | 1e6 elements cost > 50x more than 8: True
```

Two readings of these numbers. First, in current PyTorch 2.x the extra cost of going through a Python custom op is small, of the same order as the few microseconds every eager operator call costs (on an idle machine both drop to a few microseconds). Second, for 8 elements the whole call is pure overhead: the arithmetic takes nanoseconds. A model made of thousands of tiny operator calls is overhead-bound no matter how good each kernel is; the remedies are batching work into bigger tensors, `torch.compile` (which removes per-op Python overhead inside compiled regions) and CUDA graphs on GPUs ([Chapter 23](23-performance.md)). Never conclude from a microbenchmark on tiny tensors that one kernel is faster than another.

**Packaging and the compatibility matrix.** A compiled extension is tied to:

| Dimension | Why it matters | What to do |
|---|---|---|
| PyTorch version | the C++ ABI is not stable across releases | pin `torch==X.Y.*` in the wheel's requirements, or build against the stable limited ABI |
| Python version | the CPython ABI changes per minor version | build per Python version, or `py_limited_api=True` |
| CUDA version | the runtime must match the one PyTorch was built with | build one wheel per CUDA variant (as PyTorch itself does) |
| GPU architecture | kernels are compiled for specific compute capabilities | set `TORCH_CUDA_ARCH_LIST`; include PTX for forward compatibility |
| C++ standard library | `_GLIBCXX_USE_CXX11_ABI` flag must match PyTorch's | let `BuildExtension` set it; do not override |

A healthy extension project has: a pure-PyTorch reference implementation of every op (used in tests and as a fallback), `opcheck` + `gradcheck` tests over shapes/dtypes/devices, a benchmark script against both eager and `torch.compile` baselines, continuous integration that builds the wheel matrix, and a clear statement of supported versions. Appendix [C](../appendices/c-gpu-cluster-setup.md) discusses matching CUDA toolkits and drivers on clusters.

!!! warning "Pitfalls"
    - **"Works on my machine" builds.** `-march=native` or a local CUDA toolkit different from PyTorch's produce binaries that fail elsewhere.
    - **No fallback.** Users on unsupported platforms should get the reference implementation (with a warning), not an import error.
    - **Benchmarks without warm-up and synchronisation.** On GPUs, call `torch.cuda.synchronize()` before stopping a timer, or use `torch.utils.benchmark.Timer`, which does it for you ([Chapter 23](23-performance.md)).

---
## 25.13 Worked examples

### Worked example 25.1 — A Lennard-Jones energy-and-force operator in C++

Molecular dynamics spends most of its time in pair interactions. We implement the Lennard-Jones potential

$$
E = \sum_{i<j} 4\varepsilon\left[\left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6}\right],\qquad
\mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i} = \sum_{j\neq i} \frac{24\varepsilon}{r_{ij}^2}\left[2\left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6}\right](\mathbf{r}_i - \mathbf{r}_j)
$$

as a C++ operator that returns *both* the energy and the analytic forces in one $O(N^2)$ pass. The autograd formula then reuses the forces: $\partial E/\partial \mathbf{r}_i = -\mathbf{F}_i$, so the backward pass costs nothing extra. We validate against a pure-PyTorch reference differentiated by autograd, then relax a 27-atom cluster with L-BFGS. (Learned potentials in [Chapter 28](28-ml-interatomic-potentials.md) follow the same energy/force logic.)

```python
import torch
from torch.utils.cpp_extension import load_inline

cpp_src = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> lj_energy_forces(const torch::Tensor& pos, double eps, double sigma) {
  TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3, "pos must have shape (N, 3)");
  TORCH_CHECK(pos.scalar_type() == at::kDouble && pos.device().is_cpu(), "float64 CPU positions expected");
  auto p = pos.contiguous();
  const int64_t n = p.size(0);
  const double* r = p.data_ptr<double>();
  auto forces = torch::zeros_like(p);
  auto e_atom = torch::zeros({n}, p.options());
  double* f = forces.data_ptr<double>();
  double* e = e_atom.data_ptr<double>();
  const double s2 = sigma * sigma;
  at::parallel_for(0, n, 4, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {        // each thread owns rows i: no write conflicts
      double fx = 0, fy = 0, fz = 0, ei = 0;
      for (int64_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double dx = r[3*i] - r[3*j], dy = r[3*i+1] - r[3*j+1], dz = r[3*i+2] - r[3*j+2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        const double sr2 = s2 / r2, sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
        ei += 2.0 * eps * (sr12 - sr6);            // half of 4 eps (...) : each pair is seen twice
        const double c = 24.0 * eps * (2.0 * sr12 - sr6) / r2;
        fx += c * dx; fy += c * dy; fz += c * dz;
      }
      e[i] = ei; f[3*i] = fx; f[3*i+1] = fy; f[3*i+2] = fz;
    }
  });
  return std::make_tuple(e_atom.sum(), forces);
}

TORCH_LIBRARY(lj25, m) {
  m.def("energy_forces(Tensor pos, float eps, float sigma) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(lj25, CPU, m) {
  m.impl("energy_forces", &lj_energy_forces);
}
"""
load_inline(name="ch25_lj", cpp_sources=cpp_src, is_python_module=False, extra_cflags=["-O3"])

@torch.library.register_fake("lj25::energy_forces")
def _(pos, eps, sigma):
    return pos.new_empty(()), torch.empty_like(pos)

def setup_context(ctx, inputs, output):
    energy, forces = output
    ctx.save_for_backward(forces)

def backward(ctx, grad_energy, grad_forces):
    (forces,) = ctx.saved_tensors
    # dE/dpos = -F. Gradients flowing into the *forces* output (which would need the
    # Hessian) are not supported by this operator and are ignored.
    return -grad_energy * forces, None, None

torch.library.register_autograd("lj25::energy_forces", backward, setup_context=setup_context)

def lj_energy(pos, eps=1.0, sigma=1.0):
    return torch.ops.lj25.energy_forces(pos, eps, sigma)[0]

def lj_reference(pos, eps=1.0, sigma=1.0):
    i, j = torch.triu_indices(len(pos), len(pos), offset=1)
    r = (pos[i] - pos[j]).norm(dim=1)
    return (4 * eps * ((sigma / r) ** 12 - (sigma / r) ** 6)).sum()

# A 3x3x3 cubic cluster with spacing near the pair minimum 2^(1/6) sigma, slightly perturbed
torch.manual_seed(0)
g = torch.arange(3, dtype=torch.float64)
grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * 1.12
pos = (grid + 0.05 * torch.randn_like(grid)).requires_grad_(True)

e_op = lj_energy(pos)
(f_op,) = torch.autograd.grad(-e_op, pos)
pos_ref = pos.detach().clone().requires_grad_(True)
e_ref = lj_reference(pos_ref)
(f_ref,) = torch.autograd.grad(-e_ref, pos_ref)
print(f"energy op = {e_op.item():.6f}, reference = {e_ref.item():.6f}")
print("forces agree:", torch.allclose(f_op, f_ref, atol=1e-10))
print("net force ~ 0 (Newton's third law):", f_op.sum(0).abs().max().item() < 1e-10)
print(torch.library.opcheck(torch.ops.lj25.energy_forces.default, (pos.detach().clone(), 1.0, 1.0)))

# Relax the cluster with L-BFGS, using the C++ energy and its analytic gradient
x = pos.detach().clone().requires_grad_(True)
opt = torch.optim.LBFGS([x], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad()
    e = lj_energy(x)
    e.backward()
    return e
opt.step(closure)
e_final = lj_energy(x).item()
_, forces = torch.ops.lj25.energy_forces(x.detach(), 1.0, 1.0)
print(f"relaxed energy = {e_final:.4f} eps, max |F| = {forces.abs().max().item():.1e}")
print("energy per atom:", round(e_final / 27, 4))
```

**What you should see.**

```text
energy op = -67.079229, reference = -67.079229
forces agree: True
net force ~ 0 (Newton's third law): True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
relaxed energy = -106.3957 eps, max |F| = 1.0e-04
energy per atom: -3.9406
```

**Discussion.**

- The operator returns two outputs. `setup_context` receives both and saves the forces; the backward maps the energy gradient to positions with one multiplication. We return three gradients (positions, `eps`, `sigma`), the last two `None`.
- Two independent checks: agreement with autograd on a pure-PyTorch reference, and a physical invariant (forces sum to zero because the potential depends only on differences of positions).
- `opcheck` passes, so the op is ready for `torch.compile` and `torch.export`.
- The relaxed 27-atom cluster has an energy of about $-3.94\,\varepsilon$ per atom, a local minimum reached from the cubic start (the fcc bulk value is about $-8.6\,\varepsilon$ per atom; small clusters have many surface atoms with missing neighbours).
- Limitation, stated honestly in the code: we ignore `grad_forces`. If you train a model on forces you need second derivatives, which this op does not provide; either implement a Hessian-vector product or keep training in differentiable PyTorch code.

### Worked example 25.2 — A differentiable sparse solver and an inverse heat-conduction problem

Many physics problems need $\mathbf{x} = A^{-1}\mathbf{b}$ for a large sparse matrix $A$. PyTorch has no general sparse direct solver on CPU, but SciPy does (`scipy.sparse.linalg.spsolve`). We wrap it as a custom op and give it the **adjoint** gradient. With $A\mathbf{x}=\mathbf{b}$ and a scalar loss $L(\mathbf{x})$, define $\boldsymbol\lambda = A^{-\top}\,\partial L/\partial\mathbf{x}$. Then

$$
\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol\lambda,\qquad
\frac{\partial L}{\partial A_{kl}} = -\lambda_k\,x_l ,
$$

so the gradient with respect to the stored nonzero value at position $(k,l)$ is $-\lambda_k x_l$. The adjoint solve uses the same operator with rows and columns swapped, which also makes higher derivatives possible.

We then solve an **inverse problem**: the steady 1D heat equation $-\frac{d}{dx}\left(\kappa(x)\frac{du}{dx}\right) = f$ with $u(0)=u(1)=0$, discretised by finite differences. Given noisy "measurements" of $u$, recover the conductivity profile $\kappa(x)$.

```python
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import torch
from torch import Tensor

@torch.library.custom_op("phys25::sparse_solve", mutates_args=())
def sparse_solve(indices: Tensor, values: Tensor, b: Tensor) -> Tensor:
    n = b.shape[0]
    idx = indices.detach().cpu().numpy()
    A = sps.csc_matrix((values.detach().cpu().numpy(), (idx[0], idx[1])), shape=(n, n))
    x = spla.spsolve(A, b.detach().cpu().numpy())
    return torch.from_numpy(np.asarray(x)).to(dtype=b.dtype, device=b.device)

@sparse_solve.register_fake
def _(indices, values, b):
    return torch.empty_like(b)

def setup_context(ctx, inputs, output):
    indices, values, b = inputs
    ctx.save_for_backward(indices, values, output)

def backward(ctx, grad_x):
    indices, values, x = ctx.saved_tensors
    lam = sparse_solve(indices.flip(0), values, grad_x)       # A^T lam = dL/dx  (swap rows/cols)
    grad_values = -lam[indices[0]] * x[indices[1]]
    return None, grad_values, lam

sparse_solve.register_autograd(backward, setup_context=setup_context)

# --- check against a dense solve -----------------------------------------------
torch.manual_seed(0)
n = 6
dense = torch.randn(n, n, dtype=torch.float64) + 5 * torch.eye(n, dtype=torch.float64)
dense[dense.abs() < 0.5] = 0.0                                 # make it a bit sparse
idx = dense.nonzero().t().contiguous()
vals = dense[idx[0], idx[1]].clone().requires_grad_(True)
b = torch.randn(n, dtype=torch.float64, requires_grad=True)
print("matches dense solve:", torch.allclose(sparse_solve(idx, vals, b), torch.linalg.solve(dense, b)))
print("gradcheck:", torch.autograd.gradcheck(lambda v, bb: sparse_solve(idx, v, bb), (vals, b)))
print(torch.library.opcheck(sparse_solve, (idx, vals, b)))

# --- inverse heat-conduction problem ----------------------------------------------
N = 49                                   # interior grid points
h = 1.0 / (N + 1)
x_half = (torch.arange(N + 1, dtype=torch.float64) + 0.5) * h      # kappa lives on half points
kappa_true = 1.0 + 0.5 * torch.sin(2 * torch.pi * x_half)
f = torch.ones(N, dtype=torch.float64)

rows = torch.cat([torch.arange(N), torch.arange(N - 1), torch.arange(1, N)])
cols = torch.cat([torch.arange(N), torch.arange(1, N), torch.arange(N - 1)])
indices = torch.stack([rows, cols])

def assemble(kappa):
    diag = (kappa[:-1] + kappa[1:]) / h**2          # (k_{i-1/2} + k_{i+1/2}) / h^2
    off = -kappa[1:-1] / h**2                       # -k_{i+1/2} / h^2 on both off-diagonals
    return torch.cat([diag, off, off])

u_true = sparse_solve(indices, assemble(kappa_true), f)
u_obs = u_true + 1e-5 * torch.randn(N, dtype=torch.float64)

log_kappa = torch.zeros(N + 1, dtype=torch.float64, requires_grad=True)   # start from kappa = 1
opt = torch.optim.Adam([log_kappa], lr=0.05)
for step in range(400):
    opt.zero_grad()
    kappa = log_kappa.exp()
    u = sparse_solve(indices, assemble(kappa), f)
    misfit = ((u - u_obs) ** 2).sum() / (u_obs ** 2).sum()
    smooth = 1e-4 * ((log_kappa[1:] - log_kappa[:-1]) ** 2).sum()
    loss = misfit + smooth
    loss.backward()
    opt.step()
    if step in (0, 399):
        print(f"step {step:3d}  relative data misfit {misfit.item():.2e}")
err = ((log_kappa.exp() - kappa_true).abs().max() / kappa_true.max()).item()
print(f"max relative error in recovered kappa: {err:.3f}")
```

**What you should see.**

```text
matches dense solve: True
gradcheck: True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
step   0  relative data misfit 5.48e-03
step 399  relative data misfit 3.03e-07
max relative error in recovered kappa: 0.029
```

**Discussion.**

- The backward performs *one* extra sparse solve, independent of how many parameters ($N+1=50$ conductivities) we differentiate with respect to: the adjoint method in four lines. A dense Jacobian would need $N+1$ solves.
- `indices.flip(0)` swaps rows and columns, i.e. transposes $A$ without materialising anything.
- The indices are integer tensors: they get `None` as gradient.
- The recovered profile matches the true one to about 3% (maximum error). The smoothness penalty is essential: the inverse problem is ill-posed, and the conductivities next to the boundaries, where $du/dx$ is weakly constrained by the data, drift without it. With a penalty weight of $10^{-6}$ instead of $10^{-4}$ the data are fitted equally well but the maximum error in $\kappa$ exceeds 100%: a good fit to data does not imply a good estimate of parameters.
- Replace SciPy by a GPU sparse solver (cuDSS, AMGX) in a `register_kernel("cuda")` and the rest of the code is unchanged.

### Worked example 25.3 — A mutating operator inside a compiled training step

Exponential moving averages (EMA) of weights ([Chapter 11](11-init-norm-regularization.md)) update a buffer in place every step. Suppose the update is done by an external kernel. We must declare the mutation so that the compiler orders it correctly, and `opcheck` will catch us if we lie.

```python
import torch
from torch import Tensor

# A WRONG version: mutates `avg` but declares no mutation
@torch.library.custom_op("demo25::ema_wrong", mutates_args=())
def ema_wrong(avg: Tensor, new: Tensor, decay: float) -> Tensor:
    avg.mul_(decay).add_(new, alpha=1 - decay)
    return new.clone()

try:
    torch.library.opcheck(ema_wrong, (torch.zeros(3), torch.ones(3), 0.9))
except Exception as e:
    print("opcheck caught it:", "test_schema failed" in str(e))

# The RIGHT version: declare the mutated argument and return nothing
@torch.library.custom_op("demo25::ema_", mutates_args={"avg"})
def ema_(avg: Tensor, new: Tensor, decay: float) -> None:
    avg.mul_(decay).add_(new, alpha=1 - decay)

print(torch.library.opcheck(ema_, (torch.zeros(3), torch.ones(3), 0.9)))

torch.manual_seed(0)
model = torch.nn.Linear(4, 1)
ema_w = model.weight.detach().clone()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
X, y = torch.randn(64, 4), torch.randn(64, 1)

def train_step(x, t):
    loss = torch.nn.functional.mse_loss(model(x), t)
    opt.zero_grad()
    loss.backward()
    opt.step()
    ema_(ema_w, model.weight.detach(), 0.9)
    return loss

compiled_step = torch.compile(train_step)
for i in range(20):
    loss = compiled_step(X, y)
print(f"final loss {loss.item():.4f}")
print("EMA lags behind the weights:", not torch.allclose(ema_w, model.weight.detach()))

# Re-run the same 20 steps in eager mode from the same start: identical EMA
torch.manual_seed(0)
model2 = torch.nn.Linear(4, 1)
ema2 = model2.weight.detach().clone()
opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
for i in range(20):
    l2 = torch.nn.functional.mse_loss(model2(X), y)
    opt2.zero_grad(); l2.backward(); opt2.step()
    ema_(ema2, model2.weight.detach(), 0.9)
print("compiled == eager:", torch.allclose(ema_w, ema2, atol=1e-6))
```

**What you should see.**

```text
opcheck caught it: True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
final loss 0.7664
EMA lags behind the weights: True
compiled == eager: True
```

**Discussion.** `opcheck`'s `test_schema` runs the kernel on inputs it controls and detects that `avg` changed although the schema promised it would not. The correct op has schema `(Tensor(a0!) avg, Tensor new, float decay) -> ()`, and a fake kernel is not needed for an op that returns nothing (there is no output metadata to compute). Inside the compiled step the call appears as a node with a declared side effect, so the compiler keeps it after the optimizer update and does not eliminate it although its "result" is unused.

---

## 25.14 Exercises with full solutions

**Exercise 25.1 ★ — A NumPy-backed `log cosh` operator.** Implement `ex::logcosh(x) -> Tensor` with NumPy (`np.logaddexp(x, -x) - log 2` is a stable formula), a fake kernel and an autograd formula ($\frac{d}{dx}\log\cosh x = \tanh x$). Verify with `gradcheck` and `opcheck`, including large inputs such as $x=1000$.

<details markdown="1"><summary>Solution</summary>

```python
import math
import numpy as np
import torch
from torch import Tensor

@torch.library.custom_op("ex1::logcosh", mutates_args=())
def logcosh(x: Tensor) -> Tensor:
    xn = x.detach().cpu().numpy()
    return torch.from_numpy(np.logaddexp(xn, -xn) - math.log(2.0)).to(x.dtype)

logcosh.register_fake(lambda x: torch.empty_like(x))

def setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])

def backward(ctx, g):
    (x,) = ctx.saved_tensors
    return g * torch.tanh(x)

logcosh.register_autograd(backward, setup_context=setup_context)

x = torch.tensor([-3.0, 0.0, 0.5, 1000.0], dtype=torch.float64, requires_grad=True)
print(logcosh(x).detach())
print("naive formula overflows:", torch.log(torch.cosh(x.detach())))
print("gradcheck:", torch.autograd.gradcheck(logcosh, (x,)))
print(torch.library.opcheck(logcosh, (x,)))
```

**What you should see.**

```text
tensor([2.3093e+00, 0.0000e+00, 1.2011e-01, 9.9931e+02], dtype=torch.float64)
naive formula overflows: tensor([2.3093, 0.0000, 0.1201,    inf], dtype=torch.float64)
gradcheck: True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. `np.logaddexp(x, -x)` $=\log(e^x+e^{-x})$ is computed stably, and subtracting $\log 2$ gives $\log\cosh x$; at $x=1000$ the naive `log(cosh(x))` overflows to `inf` while ours returns $1000-\log 2 = 999.31$. `.to(x.dtype)` keeps float32 inputs float32. The fake kernel returns an empty tensor of the same shape/dtype. `setup_context` saves the input; `backward` returns one gradient for the one tensor input. `gradcheck` (float64) confirms $\tanh x$ is the derivative, and `opcheck` confirms all registrations are consistent.

</details>

**Exercise 25.2 ★ — Predict the schema.** Without running, write the schema `infer_schema` produces for each signature; then check.
(a) `def f(x: Tensor, k: int = 3) -> Tensor`
(b) `def f(xs: list[Tensor], weights: Optional[Tensor] = None) -> Tensor`
(c) `def f(x: Tensor, out: Tensor) -> None` with `mutates_args={"out"}`
(d) `def f(x: Tensor, eps: float, name: str) -> tuple[Tensor, Tensor, Tensor]`

<details markdown="1"><summary>Solution</summary>

```python
from typing import Optional
import torch
from torch import Tensor

def a(x: Tensor, k: int = 3) -> Tensor: ...
def b(xs: list[Tensor], weights: Optional[Tensor] = None) -> Tensor: ...
def c(x: Tensor, out: Tensor) -> None: ...
def d(x: Tensor, eps: float, name: str) -> tuple[Tensor, Tensor, Tensor]: ...

print(torch.library.infer_schema(a, mutates_args=()))
print(torch.library.infer_schema(b, mutates_args=()))
print(torch.library.infer_schema(c, mutates_args={"out"}))
print(torch.library.infer_schema(d, mutates_args=()))
```

**What you should see.**

```text
(Tensor x, SymInt k=3) -> Tensor
(Tensor[] xs, Tensor? weights=None) -> Tensor
(Tensor x, Tensor(a1!) out) -> ()
(Tensor x, float eps, str name) -> (Tensor, Tensor, Tensor)
```

Explanation. `int` becomes `SymInt` so that sizes can be symbolic; `list[Tensor]` is `Tensor[]`; `Optional[Tensor]` is `Tensor?` and keeps its default `None`; a mutated tensor gets an alias annotation with `!` (the alias set is numbered by argument position, `a1` because `out` is argument 1); `None` return is `()`; a tuple of tensors is a parenthesised list.

</details>

**Exercise 25.3 ★ — Two outputs, two dtypes.** Write `ex3::pair_stats(x)` for `x` of shape `(n, d)` returning the `(n, n)` matrix of Euclidean distances (computed with SciPy's `cdist`) and the number of pairs closer than 1.0 as an int64 scalar tensor. Give it a correct fake kernel and run `opcheck`.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import Tensor

@torch.library.custom_op("ex3::pair_stats", mutates_args=())
def pair_stats(x: Tensor) -> tuple[Tensor, Tensor]:
    xn = x.detach().cpu().numpy()
    dist = cdist(xn, xn)
    close = (np.triu(dist < 1.0, k=1)).sum()
    return torch.from_numpy(dist).to(x.dtype), torch.tensor(int(close), dtype=torch.int64)

@pair_stats.register_fake
def _(x):
    n = x.shape[0]
    return x.new_empty(n, n), x.new_empty((), dtype=torch.int64)

torch.manual_seed(0)
x = torch.rand(10, 2) * 3
dist, count = pair_stats(x)
print(dist.shape, dist.dtype, count, count.dtype)
print("count matches torch:", int((torch.cdist(x, x).triu(1) < 1.0).logical_and(torch.ones(10, 10).triu(1).bool()).sum()) == count.item())
print(torch.library.opcheck(pair_stats, (x,)))
```

**What you should see.**

```text
torch.Size([10, 10]) torch.float32 tensor(20) torch.int64
count matches torch: True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. The fake kernel must return a *tuple* with both outputs, each with the right dtype: float for distances, `int64` and zero-dimensional (`new_empty(())`) for the count. `np.triu(..., k=1)` counts each unordered pair once and excludes the diagonal. The cross-check builds the same count with PyTorch: strictly-upper-triangular entries whose distance is below 1.

</details>

**Exercise 25.4 ★★ — Sorting with a scatter backward.** Implement `ex4::sort_np(x) -> (values, indices)` that sorts the last dimension with `np.argsort` (stable). The backward with respect to `x` must route each output gradient back to the input position it came from. Check with `gradcheck` on a 2-D input.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch
from torch import Tensor

@torch.library.custom_op("ex4::sort_np", mutates_args=())
def sort_np(x: Tensor) -> tuple[Tensor, Tensor]:
    xn = x.detach().cpu().numpy()
    idx = np.argsort(xn, axis=-1, kind="stable")
    vals = np.take_along_axis(xn, idx, axis=-1)
    return torch.from_numpy(vals).to(x.dtype), torch.from_numpy(idx).to(torch.int64)

@sort_np.register_fake
def _(x):
    return torch.empty_like(x), torch.empty_like(x, dtype=torch.int64)

def setup_context(ctx, inputs, output):
    _, idx = output
    ctx.save_for_backward(idx)
    ctx.mark_non_differentiable(idx)

def backward(ctx, g_vals, g_idx):
    (idx,) = ctx.saved_tensors
    return torch.zeros_like(g_vals).scatter(-1, idx, g_vals)

sort_np.register_autograd(backward, setup_context=setup_context)

torch.manual_seed(0)
x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
v, i = sort_np(x)
print(torch.equal(v, torch.sort(x, dim=-1).values), torch.equal(i, torch.sort(x, dim=-1, stable=True).indices))
print("gradcheck:", torch.autograd.gradcheck(lambda t: sort_np(t)[0], (x,)))
print(torch.library.opcheck(sort_np, (x,)))
```

**What you should see.**

```text
True True
gradcheck: True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. Sorting is a permutation: output position $k$ holds input element `idx[k]`. The gradient of a permutation is the inverse permutation, implemented by scattering $g_k$ into position `idx[k]`. The indices output is integer, so we mark it non-differentiable and ignore its gradient. The fake kernel returns an int64 tensor for the indices.

</details>

**Exercise 25.5 ★★ — Catch an undeclared mutation.** The op below normalises its input in place but declares `mutates_args=()`. Show that eager results look fine, that `opcheck` fails, and fix it.

```python
# no-check
@torch.library.custom_op("ex5::normalize", mutates_args=())
def normalize(x: Tensor) -> Tensor:
    x.div_(x.norm())
    return x.clone()
```

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import Tensor

@torch.library.custom_op("ex5::normalize_bad", mutates_args=())
def normalize_bad(x: Tensor) -> Tensor:
    x.div_(x.norm())
    return x.clone()
normalize_bad.register_fake(lambda x: torch.empty_like(x))

t = torch.tensor([3.0, 4.0])
print("eager result:", normalize_bad(t), "| input silently changed:", t)
try:
    torch.library.opcheck(normalize_bad, (torch.tensor([3.0, 4.0]),))
except Exception as e:
    print("opcheck:", "test_schema failed" in str(e))

# Fix 1: make it functional (preferred)
@torch.library.custom_op("ex5::normalize", mutates_args=())
def normalize(x: Tensor) -> Tensor:
    return x / x.norm()
normalize.register_fake(lambda x: torch.empty_like(x))

# Fix 2: an honest in-place op
@torch.library.custom_op("ex5::normalize_", mutates_args={"x"})
def normalize_(x: Tensor) -> None:
    x.div_(x.norm())

print(torch.library.opcheck(normalize, (torch.tensor([3.0, 4.0]),))["test_schema"])
print(torch.library.opcheck(normalize_, (torch.tensor([3.0, 4.0]),))["test_schema"])
```

**What you should see.**

```text
eager result: tensor([0.6000, 0.8000]) | input silently changed: tensor([0.6000, 0.8000])
opcheck: True
SUCCESS
SUCCESS
```

Explanation. Eager output looks right, but the caller's tensor was modified behind its back; under `torch.compile`, which assumes functional ops do not mutate, this can produce wrong results (for example, the compiler may reuse `x` after the call expecting the old value). `test_schema` detects that an input declared read-only changed. Fix 1 makes the op truly functional; Fix 2 declares the mutation and returns nothing.

</details>

**Exercise 25.6 ★★ — `unique` with a data-dependent size under `torch.compile`.** Implement `ex6::unique_np(x) -> Tensor` (sorted unique values of a 1-D tensor via `np.unique`) with a fake kernel using `new_dynamic_size`. Compile `lambda x: unique_np(x).sum()` with `fullgraph=True` and check it.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch
from torch import Tensor

@torch.library.custom_op("ex6::unique_np", mutates_args=())
def unique_np(x: Tensor) -> Tensor:
    return torch.from_numpy(np.unique(x.detach().cpu().numpy())).to(x.dtype)

@unique_np.register_fake
def _(x):
    torch._check(x.dim() == 1)
    n = torch.library.get_ctx().new_dynamic_size()
    return x.new_empty(n)

x = torch.tensor([3.0, 1.0, 3.0, 2.0, 1.0])
print(unique_np(x))
f = torch.compile(lambda t: unique_np(t).sum(), fullgraph=True)
print(f(x), f(torch.tensor([5.0, 5.0, 5.0])))
print(torch.library.opcheck(unique_np, (x,)))
```

**What you should see.**

```text
tensor([1., 2., 3.])
tensor(6.) tensor(5.)
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. The output length depends on the data, so the fake kernel cannot use any input size; `new_dynamic_size()` creates an unbacked symbolic integer (constrained to be non-negative) that the compiler threads through the following `sum`. The compiled function works for inputs with different numbers of unique values (3 and 1).

</details>

**Exercise 25.7 ★★ — A vmap rule.** `ex7::matvec_np(A, v)` computes `A @ v` with `np.einsum("...mn,...n->...m")`, so its kernel already broadcasts over leading dimensions. Write a fake kernel and a vmap rule that handles the cases where only `A`, only `v`, or both are batched. Compare `torch.vmap(matvec_np)` with `torch.vmap(torch.mv)`.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch
from torch import Tensor

@torch.library.custom_op("ex7::matvec_np", mutates_args=())
def matvec_np(A: Tensor, v: Tensor) -> Tensor:
    out = np.einsum("...mn,...n->...m", A.detach().cpu().numpy(), v.detach().cpu().numpy())
    return torch.from_numpy(np.ascontiguousarray(out)).to(A.dtype)

@matvec_np.register_fake
def _(A, v):
    batch = torch.broadcast_shapes(A.shape[:-2], v.shape[:-1])
    return A.new_empty(*batch, A.shape[-2])

def matvec_vmap(info, in_dims, A, v):
    a_dim, v_dim = in_dims
    B = info.batch_size
    A = A.movedim(a_dim, 0) if a_dim is not None else A.expand(B, *A.shape)
    v = v.movedim(v_dim, 0) if v_dim is not None else v.expand(B, *v.shape)
    return matvec_np(A, v), 0

matvec_np.register_vmap(matvec_vmap)

torch.manual_seed(0)
A, v = torch.randn(4, 3, 5), torch.randn(4, 5)
A1, v1 = torch.randn(3, 5), torch.randn(5)
print(torch.allclose(torch.vmap(matvec_np)(A, v), torch.vmap(torch.mv)(A, v)))                       # both batched
print(torch.allclose(torch.vmap(matvec_np, in_dims=(0, None))(A, v1), torch.vmap(torch.mv, in_dims=(0, None))(A, v1)))
print(torch.allclose(torch.vmap(matvec_np, in_dims=(None, 0))(A1, v), torch.vmap(torch.mv, in_dims=(None, 0))(A1, v)))
print(torch.vmap(torch.vmap(matvec_np))(torch.randn(2, 4, 3, 5), torch.randn(2, 4, 5)).shape)          # nested vmap
```

**What you should see.**

```text
True
True
True
torch.Size([2, 4, 3])
```

Explanation. The rule receives `info.batch_size` and the batch dimension of each input (`None` for unbatched). It moves batch dimensions to the front and expands unbatched inputs, then calls the op once on the whole batch (no Python loop), returning output batch dimension 0. Nested `vmap` works because the inner rule's output is itself batched by the outer level.

</details>

**Exercise 25.8 ★★ — A composite Huber loss with `torch.library.Library`.** Define `ex8::huber(Tensor x, float delta) -> Tensor` (elementwise Huber function) with a `CompositeImplicitAutograd` kernel built from `torch.where`. Show that gradients are correct without registering autograd, and inspect the exported graph before and after `run_decompositions()`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

lib = torch.library.Library("ex8", "DEF")
lib.define("huber(Tensor x, float delta) -> Tensor")

def huber_impl(x, delta):
    ax = x.abs()
    return torch.where(ax <= delta, 0.5 * x * x, delta * (ax - 0.5 * delta))

lib.impl("huber", huber_impl, "CompositeImplicitAutograd")

x = torch.tensor([-3.0, -0.5, 0.2, 2.0], dtype=torch.float64, requires_grad=True)
torch.ops.ex8.huber(x, 1.0).sum().backward()
print("grad:", x.grad)                                    # clip(x, -delta, delta)
print(torch.autograd.gradcheck(lambda t: torch.ops.ex8.huber(t, 1.0), (x.detach().requires_grad_(),)))

class M(torch.nn.Module):
    def forward(self, t):
        return torch.ops.ex8.huber(t, 1.0).mean()
ep = torch.export.export(M(), (torch.randn(4),))
print(sorted({str(n.target) for n in ep.graph.nodes if n.op == "call_function"}))
core = ep.run_decompositions()
print(sorted({str(n.target) for n in core.graph.nodes if n.op == "call_function"}))
```

**What you should see.**

```text
grad: tensor([-1.0000, -0.5000,  0.2000,  1.0000], dtype=torch.float64)
True
['aten.mean.default', 'ex8.huber.default']
['aten.abs.default', 'aten.le.Scalar', 'aten.mean.default', 'aten.mul.Tensor', 'aten.sub.Tensor', 'aten.where.self']
```

Explanation. The Huber derivative is $x$ for $|x|\le\delta$ and $\delta\,\mathrm{sign}(x)$ outside, i.e. `clamp(x, -delta, delta)`, which is what autograd produced by differentiating `torch.where` and its branches. The default export IR keeps the high-level call `ex8.huber` (just as it keeps `aten.linear`, itself a composite), but because the kernel is `CompositeImplicitAutograd`, `run_decompositions()` can inline it into its constituent core ATen ops: `abs`, `le`, `mul`, `sub`, `where`, `mean`. A runtime that only implements core ATen can therefore run the program without knowing anything about `ex8`. Use `custom_op` (with its own kernel) when the operator must stay a single node in the lowered program.

</details>

**Exercise 25.9 ★★ — A C++ `relu6` operator.** Write a C++ kernel for $\mathrm{relu6}(x)=\min(\max(x,0),6)$ supporting float32 and float64 via `AT_DISPATCH_FLOATING_TYPES`, register it with `TORCH_LIBRARY` as `ex9::relu6`, then add a fake kernel and autograd (derivative 1 on $(0,6)$, else 0) from Python. Compare with `torch.nn.functional.relu6` and run `opcheck`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.cpp_extension import load_inline

cpp = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <algorithm>

torch::Tensor relu6_cpu(const torch::Tensor& x) {
  TORCH_CHECK(x.device().is_cpu(), "relu6: CPU only");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  AT_DISPATCH_FLOATING_TYPES(xc.scalar_type(), "relu6_cpu", [&] {
    const scalar_t* in = xc.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    at::parallel_for(0, xc.numel(), 4096, [&](int64_t b, int64_t e) {
      for (int64_t i = b; i < e; ++i)
        o[i] = std::min(std::max(in[i], scalar_t(0)), scalar_t(6));
    });
  });
  return out;
}
TORCH_LIBRARY(ex9, m) { m.def("relu6(Tensor x) -> Tensor"); }
TORCH_LIBRARY_IMPL(ex9, CPU, m) { m.impl("relu6", &relu6_cpu); }
"""
load_inline(name="ch25_ex9_relu6", cpp_sources=cpp, is_python_module=False, extra_cflags=["-O3"])

torch.library.register_fake("ex9::relu6")(lambda x: torch.empty_like(x))

def setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])
def bwd(ctx, g):
    (x,) = ctx.saved_tensors
    return g * ((x > 0) & (x < 6)).to(g.dtype)
torch.library.register_autograd("ex9::relu6", bwd, setup_context=setup)

x = torch.tensor([-2.0, 0.5, 3.0, 7.0, 6.5])
print(torch.ops.ex9.relu6(x), torch.equal(torch.ops.ex9.relu6(x), torch.nn.functional.relu6(x)))
xd = x.double().requires_grad_(True)
torch.ops.ex9.relu6(xd).sum().backward()
print(xd.grad)
print(torch.library.opcheck(torch.ops.ex9.relu6.default, (torch.randn(8, dtype=torch.float64, requires_grad=True) * 5,)))
```

**What you should see.**

```text
tensor([0.0000, 0.5000, 3.0000, 6.0000, 6.0000]) True
tensor([0., 1., 1., 0., 0.], dtype=torch.float64)
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. `AT_DISPATCH_FLOATING_TYPES` instantiates the lambda for `float` and `double`; `scalar_t(0)` and `scalar_t(6)` keep `std::min/max` arguments the same type. The kernel works on a contiguous copy so raw-pointer indexing is valid. From Python, `register_fake` (used as a function on a lambda) and `register_autograd` complete the operator. The derivative mask `(x > 0) & (x < 6)` matches PyTorch's convention of zero gradient at the kinks.

</details>

**Exercise 25.10 ★★★ — A stable row-wise `logsumexp` in C++.** Implement `ex10::row_lse(Tensor x) -> Tensor` for 2-D float64 input, computing $\mathrm{LSE}_i = m_i + \log\sum_j e^{x_{ij}-m_i}$ with $m_i=\max_j x_{ij}$, parallelised over rows. Check against `torch.logsumexp` on random data and on rows with values around $\pm 1000$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.cpp_extension import load_inline

cpp = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <limits>

torch::Tensor row_lse(const torch::Tensor& x) {
  TORCH_CHECK(x.dim() == 2, "row_lse: 2-D input expected");
  TORCH_CHECK(x.scalar_type() == at::kDouble && x.device().is_cpu(), "row_lse: float64 CPU tensor expected");
  auto xc = x.contiguous();
  const int64_t rows = xc.size(0), cols = xc.size(1);
  auto out = torch::empty({rows}, xc.options());
  const double* p = xc.data_ptr<double>();
  double* o = out.data_ptr<double>();
  at::parallel_for(0, rows, 1, [&](int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i) {
      const double* r = p + i * cols;
      double m = -std::numeric_limits<double>::infinity();
      for (int64_t j = 0; j < cols; ++j) m = std::max(m, r[j]);
      if (std::isinf(m)) { o[i] = m; continue; }     // all -inf (or +inf present)
      double s = 0.0;
      for (int64_t j = 0; j < cols; ++j) s += std::exp(r[j] - m);
      o[i] = m + std::log(s);
    }
  });
  return out;
}
TORCH_LIBRARY(ex10, m) { m.def("row_lse(Tensor x) -> Tensor"); }
TORCH_LIBRARY_IMPL(ex10, CPU, m) { m.impl("row_lse", &row_lse); }
"""
load_inline(name="ch25_ex10_lse", cpp_sources=cpp, is_python_module=False, extra_cflags=["-O3"])
torch.library.register_fake("ex10::row_lse")(lambda x: x.new_empty(x.shape[0]))

torch.manual_seed(0)
x = torch.randn(300, 70, dtype=torch.float64)
print("random  :", torch.allclose(torch.ops.ex10.row_lse(x), torch.logsumexp(x, 1)))
big = torch.tensor([[1000.0, 1000.0, 999.0], [-1000.0, -1001.0, -1002.0]], dtype=torch.float64)
print("extreme :", torch.ops.ex10.row_lse(big))
print("naive   :", torch.log(torch.exp(big).sum(1)))
print("torch   :", torch.logsumexp(big, 1))
print(torch.library.opcheck(torch.ops.ex10.row_lse.default, (x[:5],)))
```

**What you should see.**

```text
random  : True
extreme : tensor([1000.8620, -999.5924], dtype=torch.float64)
naive   : tensor([inf, -inf], dtype=torch.float64)
torch   : tensor([1000.8620, -999.5924], dtype=torch.float64)
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. Subtracting the row maximum makes the largest exponent $e^0=1$, so the sum lies in $[1, \text{cols}]$ and never overflows or underflows to zero; the naive formula overflows ($e^{1000}$) or underflows ($e^{-1000}=0$, $\log 0=-\infty$). Each thread handles whole rows (`grain_size=1` lets even small row counts parallelise), writing to distinct `o[i]`. The `isinf(m)` branch handles rows that are all $-\infty$ (where $x-m$ would be `nan`). `opcheck` passes without autograd registration because none of the sample inputs requires grad; adding the backward ($\partial\,\mathrm{LSE}_i/\partial x_{ij}=\mathrm{softmax}(x_i)_j$) is a natural extension.

</details>

**Exercise 25.11 ★★★ — Kepler's equation with implicit differentiation.** The eccentric anomaly $E$ solves $E - e\sin E = M$ for mean anomaly $M$ and eccentricity $0\le e<1$. Implement `ex11::kepler(M, e)` solving elementwise with Newton iterations in NumPy, and derive the gradients by the implicit function theorem: differentiate $g(E,M,e)=E-e\sin E-M=0$.

<details markdown="1"><summary>Solution</summary>

From $g=0$: $\partial g/\partial E = 1-e\cos E$, $\partial g/\partial M=-1$, $\partial g/\partial e = -\sin E$. Hence
$$
\frac{\partial E}{\partial M} = \frac{1}{1-e\cos E},\qquad \frac{\partial E}{\partial e} = \frac{\sin E}{1-e\cos E}.
$$

```python
import numpy as np
import torch
from torch import Tensor

@torch.library.custom_op("ex11::kepler", mutates_args=())
def kepler(M: Tensor, e: Tensor) -> Tensor:
    Mn, en = np.broadcast_arrays(M.detach().cpu().numpy(), e.detach().cpu().numpy())
    E = Mn + en * np.sin(Mn)                         # good starting guess
    for _ in range(50):                              # Newton: E <- E - g/g'
        step = (E - en * np.sin(E) - Mn) / (1 - en * np.cos(E))
        E = E - step
        if np.max(np.abs(step)) < 1e-15:
            break
    return torch.from_numpy(np.ascontiguousarray(E)).to(M.dtype)

@kepler.register_fake
def _(M, e):
    return M.new_empty(torch.broadcast_shapes(M.shape, e.shape))

def setup(ctx, inputs, output):
    M, e = inputs
    ctx.save_for_backward(e, output)
    ctx.shapes = (M.shape, e.shape)

def bwd(ctx, g):
    e, E = ctx.saved_tensors
    denom = 1 - e * torch.cos(E)
    gM = (g / denom).sum_to_size(ctx.shapes[0])
    ge = (g * torch.sin(E) / denom).sum_to_size(ctx.shapes[1])
    return gM, ge

kepler.register_autograd(bwd, setup_context=setup)

M = torch.tensor([0.1, 1.0, 2.5, 3.0], dtype=torch.float64, requires_grad=True)
e = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
E = kepler(M, e)
print("E:", E.detach())
print("residual:", (E - e * torch.sin(E) - M).abs().max().item() < 1e-12)
print("gradcheck:", torch.autograd.gradcheck(kepler, (M, e)))
print(torch.library.opcheck(kepler, (M, e)))
```

**What you should see.**

```text
E: tensor([0.2463, 1.5997, 2.7365, 3.0531], dtype=torch.float64)
residual: True
gradcheck: True
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

Explanation. The forward is an iterative solver we never differentiate through: implicit differentiation needs only the converged $E$. `ctx.save_for_backward(e, output)` saves the solution. Because `e` is a scalar broadcast against the vector `M`, the gradient for `e` is summed back to its shape with `sum_to_size` (it is a total derivative over all four equations). `gradcheck` with finite differences confirms the analytic formulas. The same pattern differentiates any root-finder, fixed-point iteration or self-consistent-field loop.

</details>

**Exercise 25.12 ★★★ — A tiled matrix multiply in the Triton block model.** Extend the CPU emulator of Section 25.11 to a 2-D grid: program $(p_m, p_n)$ computes the output tile `C[pm*BM:(pm+1)*BM, pn*BN:(pn+1)*BN]` by looping over `K` in steps of `BK`, loading masked tiles of `A` and `B` (fill 0) and accumulating `acc += a_tile @ b_tile`. Test with sizes that are not multiples of the block sizes.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

def load_tile(X, rows, cols):
    """Masked 2-D load: X[rows, cols] with zeros where out of bounds (like tl.load(..., other=0))."""
    mask = (rows[:, None] < X.shape[0]) & (cols[None, :] < X.shape[1])
    r = rows.clamp(max=X.shape[0] - 1)[:, None]
    c = cols.clamp(max=X.shape[1] - 1)[None, :]
    return torch.where(mask, X[r, c], torch.zeros((), dtype=X.dtype)), mask

def matmul_kernel(pm, pn, A, B, C, BM, BN, BK):
    rm = pm * BM + torch.arange(BM)              # rows of this output tile
    rn = pn * BN + torch.arange(BN)              # columns of this output tile
    acc = torch.zeros(BM, BN, dtype=torch.float64)
    for k0 in range(0, A.shape[1], BK):          # march along the shared dimension
        rk = k0 + torch.arange(BK)
        a, _ = load_tile(A, rm, rk)
        b, _ = load_tile(B, rk, rn)
        acc += a @ b                              # on a GPU: tl.dot, using tensor cores
    _, mask = load_tile(C, rm, rn)
    rr, cc = torch.meshgrid(rm, rn, indexing="ij")
    C[rr[mask], cc[mask]] = acc[mask]             # masked store

def matmul(A, B, BM=16, BN=16, BK=8):
    M, K = A.shape
    _, N = B.shape
    C = torch.empty(M, N, dtype=torch.float64)
    grid = (math.ceil(M / BM), math.ceil(N / BN))
    for pm in range(grid[0]):
        for pn in range(grid[1]):
            matmul_kernel(pm, pn, A, B, C, BM, BN, BK)
    return C, grid

torch.manual_seed(0)
A = torch.randn(37, 29, dtype=torch.float64)
B = torch.randn(29, 45, dtype=torch.float64)
C, grid = matmul(A, B)
print("grid:", grid, "| matches torch.mm:", torch.allclose(C, A @ B))
C2, grid2 = matmul(A, B, BM=32, BN=8, BK=16)
print("grid:", grid2, "| matches torch.mm:", torch.allclose(C2, A @ B))
```

**What you should see.**

```text
grid: (3, 3) | matches torch.mm: True
grid: (2, 6) | matches torch.mm: True
```

Explanation. With $M=37$, $N=45$ and 16×16 tiles, the grid is $\lceil 37/16\rceil\times\lceil 45/16\rceil = 3\times3$ programs. Each loads `BM×BK` and `BK×BN` tiles; out-of-range entries are zero, so they add nothing to the dot products (this is why the load mask fills with 0, unlike softmax's $-\infty$). The K-loop runs $\lceil 29/8\rceil=4$ times with the last tile partially masked. The masked store discards the padded rows/columns of edge tiles. On a GPU this is exactly the structure of Triton's matmul tutorial; block sizes are then autotuned, and data reuse within a tile (each loaded element is used `BN` or `BM` times) is what makes tiling fast.

</details>

**Exercise 25.13 ★★ — CUDA launch geometry and coalescing, simulated.** (a) For an image of shape $(H,W)=(1080,1920)$ processed with 16×16 thread blocks, compute the grid, the total number of threads and the fraction that are idle. (b) A warp of 32 threads reads float32 values from a row-major $1024\times1024$ matrix. Count the 128-byte memory segments touched when thread $t$ reads `A[r, t]` (row access) versus `A[t, c]` (column access).

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

# (a) 2-D launch geometry
H, W, BY, BX = 1080, 1920, 16, 16
grid = (math.ceil(W / BX), math.ceil(H / BY))          # CUDA convention: x = columns, y = rows
threads = grid[0] * grid[1] * BX * BY
print("grid (x, y):", grid, "| threads:", threads, f"| idle fraction: {1 - H * W / threads:.4f}")

# Simulate coverage: global (row, col) of every thread, keep those inside the image
by, bx, ty, tx = torch.meshgrid(torch.arange(grid[1]), torch.arange(grid[0]),
                                torch.arange(BY), torch.arange(BX), indexing="ij")
row, col = (by * BY + ty).flatten(), (bx * BX + tx).flatten()
inside = (row < H) & (col < W)
print("pixels covered exactly once:",
      torch.bincount(row[inside] * W + col[inside], minlength=H * W).eq(1).all().item())

# (b) coalescing: which 128-byte segments does one warp touch?
def segments(byte_addresses):
    return len(set((byte_addresses // 128).tolist()))

N, elem = 1024, 4
t = torch.arange(32)
row_access = (5 * N + t) * elem                  # A[5, t]: consecutive addresses
col_access = (t * N + 7) * elem                  # A[t, 7]: stride of N elements
print("row access segments:", segments(row_access), "| column access segments:", segments(col_access))
```

**What you should see.**

```text
grid (x, y): (120, 68) | threads: 2088960 | idle fraction: 0.0074
pixels covered exactly once: True
row access segments: 1 | column access segments: 32
```

Explanation. (a) $1920/16=120$ blocks exactly, but $1080/16=67.5$ rounds up to 68, so the last block row has 8 idle rows of threads: $1-\frac{1080\cdot1920}{120\cdot68\cdot256}=0.74\%$ idle, negligible. The kernel must still guard with `if (row < H && col < W)`. (b) A warp reading 32 consecutive floats touches exactly one 128-byte segment (fully coalesced); reading down a column touches 32 different segments, i.e. 32× the memory transactions for the same useful data. This is why kernels map `threadIdx.x` to the fastest-varying (contiguous) dimension, and why transposes are done through shared-memory tiles.

</details>

**Exercise 25.14 ★★ — Should I fuse? Count memory traffic with a dispatch mode.** For `y = torch.relu(x * 2.0 + 1.0)` on a float32 tensor with $10^6$ elements, write a `TorchDispatchMode` that records each ATen call and the bytes it reads and writes (inputs and outputs that are tensors). Compare total traffic with an ideal fused kernel that reads `x` once and writes `y` once.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

class Traffic(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        nbytes = lambda tree: sum(t.numel() * t.element_size()
                                  for t in tree_flatten(tree)[0] if isinstance(t, torch.Tensor))
        self.rows.append((str(func), nbytes((args, kwargs)), nbytes(out)))
        return out

x = torch.randn(1_000_000)
with Traffic() as tr:
    y = torch.relu(x * 2.0 + 1.0)
total = 0
for name, rd, wr in tr.rows:
    print(f"{name:20s} read {rd / 1e6:4.1f} MB  write {wr / 1e6:4.1f} MB")
    total += rd + wr
fused = 2 * x.numel() * x.element_size()
print(f"eager total {total / 1e6:.1f} MB vs fused {fused / 1e6:.1f} MB -> {total / fused:.1f}x more traffic")
```

**What you should see.**

```text
aten.mul.Tensor      read  4.0 MB  write  4.0 MB
aten.add.Tensor      read  4.0 MB  write  4.0 MB
aten.relu.default    read  4.0 MB  write  4.0 MB
eager total 24.0 MB vs fused 8.0 MB -> 3.0x more traffic
```

Explanation. Each eager op streams a full 4 MB tensor in and another out, so three ops move 24 MB; a fused kernel moves 8 MB. For memory-bound elementwise chains run time is roughly proportional to bytes moved, so fusion promises up to ~3× here. That is the quantitative argument for fusion, and also the reason to try `torch.compile` first: inductor performs exactly this fusion automatically. (Scalar arguments such as `2.0` are Python numbers, not tensors, and are not counted.)

</details>

---

## 25.15 Projects

!!! example "Project 25.1 — A cell-list neighbour search operator for molecular simulation"
    Implement `md::neighbor_list(pos, box, cutoff) -> (i, j, shift)` in C++ with a cell list ($O(N)$ instead of $O(N^2)$) and periodic boundary conditions, registered with `TORCH_LIBRARY`. Its output size is data dependent: write the fake kernel with `new_dynamic_size()`. Validate against a brute-force PyTorch reference for random and crystalline configurations (fcc, bcc, with skewed cells), then use it inside an energy model like the one in [Chapter 28](28-ml-interatomic-potentials.md) and benchmark scaling from $10^3$ to $10^6$ atoms. Stretch: a CUDA or Triton version and a comparison against `torch.compile`d brute force on GPU.

!!! example "Project 25.2 — Wrap a legacy scientific code as a differentiable operator"
    Pick a small native code you know (a Fortran tight-binding Hamiltonian builder, a C ODE integrator, a band-structure routine). Build it as a shared library, call it from a `custom_op` (through `ctypes` or a C++ extension), and derive its gradient with the adjoint or implicit-function method as in Worked example 25.2 and Exercise 25.11. Demonstrate an inverse-design task (for example, fitting hopping parameters to target bands as in [Chapter 29](29-quantum-differentiable-physics.md)) and verify gradients with `gradcheck`.

!!! example "Project 25.3 — An extension package with a release pipeline"
    Turn three operators from this chapter into an installable package: `setup.py`/`pyproject.toml`, C++ sources with `TORCH_LIBRARY`, Python fake/autograd registrations, pure-PyTorch fallbacks, `pytest` suites with `opcheck`, `gradcheck` and non-contiguous inputs, and a benchmark script with eager and compiled baselines. Add a CI configuration that builds wheels for two Python versions and checks that the package imports and passes tests in a clean environment. Document the supported version matrix.

!!! example "Project 25.4 — A fused attention variant in Triton (GPU)"
    Starting from the fused-softmax kernel, write a Triton kernel for attention with an online softmax over key blocks (FlashAttention-style) and an extra additive bias, for example a distance-dependent bias for point clouds or molecules. Expose it with `triton_op`, register autograd (start with a PyTorch backward, then a Triton backward), compare against `F.scaled_dot_product_attention` with an explicit mask ([Chapter 15](15-attention-transformers.md)) for accuracy, memory and speed, and check that `torch.compile` integrates it without graph breaks. Develop the indexing logic first in the CPU emulator.

---

## 25.16 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Kernels that are fast *and* portable across GPU vendors and generations | block-level DSLs (Triton, tile languages), autotuning, compiler IRs such as MLIR; learned cost models | MLSys, PLDI, CGO, ASPLOS |
| Automatic generation of fused kernels for irregular scientific workloads (neighbour lists, sparse tensors, equivariant tensor products) | specialised compilers and code generators for sparse and equivariant operations; inductor extensions | SC, PPoPP, MLSys, J. Chem. Theory Comput. |
| Correctness of hand-written kernels | differential testing against reference implementations, property-based testing, formal verification of index arithmetic, sanitizers | PLDI, OOPSLA, CAV |
| Using language models or search to write and optimise kernels | search over schedules, LLM-generated candidates verified by tests and benchmarks | NeurIPS, ICML, MLSys |
| Differentiating through external solvers efficiently and stably | adjoint methods, implicit differentiation, checkpointing for time stepping, mixed-precision adjoints | NeurIPS, ICLR, SIAM J. Sci. Comput. |

---

## 25.17 Summary

- Climb the ladder: plain PyTorch, then `torch.compile`, then `autograd.Function`, then `torch.library.custom_op`, then C++, then CUDA/Triton. Each rung costs more to build and maintain.
- The dispatcher routes every call through dispatch keys; backend kernels never see autograd, and compilers run your program on fake tensors. A complete operator therefore needs a kernel, a fake kernel and (if differentiable) an autograd formula.
- `torch.library.custom_op` creates a real operator from a Python function; its type hints become a schema; `mutates_args` must list every mutated input; outputs must not alias inputs.
- `register_fake` makes an op traceable (`new_dynamic_size()` for data-dependent sizes); `register_autograd` adds gradients (double backward works when the backward uses differentiable ops); `register_vmap`, `register_autocast` and `register_kernel` add batching, mixed-precision and device-specific behaviour.
- `torch.library.opcheck` tests schema, autograd registration, fake kernel and compile integration; `gradcheck`/`gradgradcheck` test the numbers. Use both, over many inputs.
- Registered custom ops are single nodes in `torch.compile` graphs (no graph breaks) and in `torch.export` programs (the loader must import the op library).
- C++ extensions: `load_inline` for prototypes (pass `-O3`!), `setup.py` with `CppExtension` for distribution; register with `TORCH_LIBRARY` and add fake/autograd from Python. Scalar C++ loops do not beat ATen's vectorised elementwise kernels; C++ wins for fused, irregular or legacy code.
- CUDA: grid/block/thread indexing with tail masking, coalesced access, shared-memory reductions, launch on the current stream, check launches. Triton: program blocks of data with masks; integrate with `triton_op` + `wrap_triton`.
- Every custom kernel deserves a pure-PyTorch reference implementation, tests on edge cases (non-contiguous, empty, extreme values) and honest benchmarks against compiled baselines.

**Quiz:** [100 questions on this chapter](../quizzes/25-custom-ops-extensions-quiz.md)

**Further reading:**

- PyTorch documentation: "PyTorch Custom Operators" landing page and tutorials (Python custom operators, C++ custom operators), `torch.library` API reference, "The Custom Operators Manual", `torch.utils.cpp_extension` reference, "Extending PyTorch" notes, `torch.utils.benchmark`; all at pytorch.org/docs and pytorch.org/tutorials.
- E. Z. Yang, "Let's talk about the PyTorch dispatcher" (2020), blog post explaining dispatch keys.
- A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library", NeurIPS 2019.
- J. Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation", ASPLOS 2024.
- P. Tillet, H. T. Kung, D. Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations", MAPL 2019.
- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022.
- NVIDIA, *CUDA C++ Programming Guide* and *CUDA C++ Best Practices Guide* (memory coalescing, shared memory, occupancy).
- M. B. Giles, "Collected matrix derivative results for forward and reverse mode algorithmic differentiation" (2008), for adjoint formulas such as those of Worked example 25.2.
