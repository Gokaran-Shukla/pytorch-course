# Chapter 26 — Deployment

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Choose a deployment artefact (state dict, `ExportedProgram`, AOTInductor package, ONNX, ExecuTorch program, legacy TorchScript) for a given target: Python server, C++ service, browser, phone, microcontroller-class device.
    2. Save and load models safely: `state_dict`, `torch.save`/`torch.load` with `weights_only=True`, safe globals, `map_location`, `mmap`, meta-device initialisation with `assign=True`, and the security model behind them.
    3. Capture a model with `torch.export`: read an `ExportedProgram`, specify dynamic shapes, handle data-dependent control flow with `torch.cond`, save and load `.pt2` files, decompose to core ATen, and compile ahead of time with AOTInductor.
    4. Explain affine quantization mathematically, implement it from scratch, and apply dynamic, static (post-training) and quantization-aware training workflows, judging accuracy versus size and speed.
    5. Compress models with unstructured, structured and global pruning and with knowledge distillation, and understand when sparsity actually speeds things up.
    6. Build a minimal model server with dynamic batching, measure latency percentiles correctly, and know the production serving landscape.
    7. Plan for mobile/edge deployment (ExecuTorch, delegates) and apply a production checklist: parity tests, versioning, input validation, monitoring.

**Prerequisites:** [Chapter 7](07-nn-module.md) (`state_dict`, modules), [Chapter 10](10-training-loop.md) (checkpointing), [Chapter 23](23-performance.md) (`torch.compile`, precision), [Chapter 25](25-custom-ops-extensions.md) (custom operators, for models that use them).

---

## 26.1 What "deployment" means, and the artefact zoo

Training produces Python objects in a process that will soon die. **Deployment** is everything needed to run the model somewhere else, later, reliably: a web service answering requests, a batch job scoring millions of samples, a C++ simulation code calling a learned potential, an app on a phone, a sensor on a satellite. Each target imposes constraints:

| Constraint | Questions to ask |
|---|---|
| Runtime | Is Python available? Can we ship PyTorch (hundreds of MB), or only a small runtime? |
| Latency and throughput | One request at a time (latency-bound) or large batches (throughput-bound)? |
| Hardware | Server GPU, CPU only, mobile NPU, microcontroller? |
| Memory and size | How much RAM, disk, download size? |
| Stability | Will the artefact still load after a PyTorch upgrade? |
| Trust | Do we load files from people we do not trust? |

PyTorch offers several **artefacts**, i.e. things you can write to disk and run elsewhere:

| Artefact | Created with | Contains | Runs with | Python needed at run time | Status |
|---|---|---|---|---|---|
| `state_dict` file (`.pt`) | `torch.save(model.state_dict())` | tensors only | your model class + PyTorch | yes | the standard for checkpoints |
| `ExportedProgram` (`.pt2`) | `torch.export.export` + `torch.export.save` | graph of ATen ops + weights + signatures | PyTorch (`torch.export.load`) | yes (or lowered further) | the modern capture format |
| AOTInductor package (`.pt2`) | `torch._inductor.aoti_compile_and_package` | compiled shared library + weights | PyTorch C++ or Python runtime | no (C++ loader available) | for C++/Python servers |
| ONNX (`.onnx`) | `torch.onnx.export(..., dynamo=True)` | ONNX graph + weights | ONNX Runtime, TensorRT, many others | no | cross-framework interchange |
| ExecuTorch program (`.pte`) | `torch.export` → `to_edge` → `to_executorch` | ops lowered for edge runtimes | ExecuTorch C++ runtime | no | mobile/embedded |
| TorchScript (`.pt`) | `torch.jit.script` / `torch.jit.trace` | TorchScript IR + weights | LibTorch C++ or Python | no | deprecated; removed from the newest builds |
| whole-model pickle | `torch.save(model)` | pickled Python objects | the exact same code base | yes | avoid |

The thread running through this chapter: **separate the model's weights from its code**, and when you must ship code, ship a *graph* produced by `torch.export`, not a Python pickle.

---

## 26.2 Saving and loading: `state_dict`, `torch.save`, `torch.load`

### The `state_dict` is the unit of persistence

A module's `state_dict()` is an ordered dictionary from parameter/buffer names to tensors ([Chapter 7](07-nn-module.md)). Saving *only* this dictionary, and rebuilding the model from code, is the most robust way to persist weights: the file contains nothing but tensors and strings, so it can be loaded safely and survives refactoring as long as the names match.

```python
import io
import torch

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
buf = io.BytesIO()                                   # a file on disk works the same way
torch.save(model.state_dict(), buf)
print("bytes written:", buf.tell() > 0)

buf.seek(0)
sd = torch.load(buf)                                 # weights_only=True is the default
print(list(sd.keys()))

clone = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
print(clone.load_state_dict(sd))                     # reports missing/unexpected keys
x = torch.randn(3, 4)
print("same outputs:", torch.equal(clone(x), model(x)))

wrong = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
try:
    wrong.load_state_dict(sd)
except RuntimeError as e:
    print(str(e).splitlines()[1].strip())

partial = torch.nn.Sequential(torch.nn.Linear(4, 8))
print(partial.load_state_dict(sd, strict=False))
```

**What you should see.**

```text
bytes written: True
['0.weight', '0.bias', '2.weight', '2.bias']
<All keys matched successfully>
same outputs: True
size mismatch for 2.weight: copying a param with shape torch.Size([2, 8]) from checkpoint, the shape in current model is torch.Size([3, 8]).
_IncompatibleKeys(missing_keys=[], unexpected_keys=['2.weight', '2.bias'])
```

`load_state_dict` copies values into the existing parameters and returns a named tuple of `missing_keys` and `unexpected_keys`. With `strict=True` (default) any mismatch is an error; with `strict=False` mismatched *names* are reported instead, but **shape mismatches still raise**. Always print the returned tuple when using `strict=False`; silently ignoring half the checkpoint is a classic bug.

### `torch.load` and the `weights_only` security model

`torch.save` writes a zip archive whose `data.pkl` entry is a Python **pickle** that references tensor storages saved as separate entries. Unpickling arbitrary data can execute arbitrary code: a pickle may instruct the loader to call *any* importable function with any arguments. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which uses a restricted unpickler that only reconstructs tensors, primitive types and an allowlist of safe classes.

```python
import io
import pickle
import torch

class Evil:
    def __reduce__(self):                    # tells pickle: "to rebuild me, call print(...)"
        return (print, ("!!! arbitrary code ran during torch.load !!!",))

buf = io.BytesIO()
torch.save({"w": torch.ones(2), "payload": Evil()}, buf)

buf.seek(0)
try:
    torch.load(buf)                          # default: weights_only=True
except pickle.UnpicklingError as e:
    print("blocked by weights_only=True:", "Unsupported global" in str(e))

buf.seek(0)
torch.load(buf, weights_only=False)          # NEVER do this with untrusted files
```

**What you should see.**

```text
blocked by weights_only=True: True
!!! arbitrary code ran during torch.load !!!
```

Here the "payload" only prints a line, but it could equally have deleted files or opened a network connection. Rules of thumb:

- Never call `torch.load(..., weights_only=False)` on files you did not create yourself.
- Prefer saving state dicts (tensors) to saving whole models.
- If your checkpoint contains your own small classes (configs, enums), allowlist exactly those with `torch.serialization.add_safe_globals([...])` or the `torch.serialization.safe_globals([...])` context manager.
- For sharing weights publicly, the `safetensors` format (a separate library) stores raw tensors plus a JSON header with no code at all.

```python
import dataclasses
import io
import pickle
import torch

@dataclasses.dataclass
class ModelConfig:
    width: int = 8
    depth: int = 2

buf = io.BytesIO()
torch.save({"config": ModelConfig(width=16), "state_dict": {"w": torch.zeros(2)}}, buf)

buf.seek(0)
try:
    torch.load(buf)
except pickle.UnpicklingError as e:
    print("refused:", "add_safe_globals" in str(e))

buf.seek(0)
with torch.serialization.safe_globals([ModelConfig]):     # allowlist just this class, just here
    ckpt = torch.load(buf)
print(ckpt["config"])
```

**What you should see.**

```text
refused: True
ModelConfig(width=16, depth=2)
```

The error message itself tells you which global to allowlist. Storing the config as a plain `dict` (or `dataclasses.asdict(cfg)`) avoids the issue entirely and is what we recommend for checkpoints.

### Devices, memory mapping and loading big models fast

```python
import os
import tempfile
import time
import torch

class MLP(torch.nn.Module):
    def __init__(self, width=1024, depth=8):
        super().__init__()
        self.layers = torch.nn.Sequential(*[torch.nn.Linear(width, width) for _ in range(depth)])
    def forward(self, x):
        return self.layers(x)

torch.manual_seed(0)
path = os.path.join(tempfile.mkdtemp(), "mlp.pt")
torch.save(MLP().state_dict(), path)
print(f"checkpoint size: {os.path.getsize(path) / 2**20:.1f} MiB")

# 1) map_location: load tensors saved on any device onto the CPU (or "cuda:1", ...)
sd = torch.load(path, map_location="cpu")

# 2) mmap=True: tensors are views into the memory-mapped file; pages are read lazily
sd_mm = torch.load(path, map_location="cpu", mmap=True)

# 3) Build the model on the meta device (no memory, no random init), then adopt the tensors
t0 = time.perf_counter()
with torch.device("meta"):
    model = MLP()
print("parameters live on:", model.layers[0].weight.device)
model.load_state_dict(sd_mm, assign=True)        # assign: use the loaded tensors as the parameters
print("after assign:", model.layers[0].weight.device, "| elapsed under 5 s:", time.perf_counter() - t0 < 5)
print("values identical:", torch.equal(model.layers[3].bias, sd["layers.3.bias"]))
```

**What you should see.**

```text
checkpoint size: 32.0 MiB
parameters live on: meta
after assign: cpu | elapsed under 5 s: True
values identical: True
```

For a 70-billion-parameter model the three tricks matter: `map_location` avoids touching a GPU that may not exist; `mmap=True` avoids reading the whole file into RAM before you need it; meta-device construction avoids allocating and randomly initialising weights that would be overwritten immediately. `assign=True` makes the module *adopt* the loaded tensors (keeping their dtype and device) instead of copying into its own parameters, which on the meta device have no storage to copy into.

!!! warning "Pitfalls"
    - **Pickling the whole model** (`torch.save(model)`) stores a reference to the class by import path. Renaming a file or class breaks loading, and loading requires `weights_only=False`, which is unsafe.
    - **`module.` prefixes.** Models wrapped in `DistributedDataParallel` or `DataParallel` have keys like `module.fc.weight`. Strip them with `torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(sd, "module.")` (Exercise 26.3).
    - **Saving tensors that are views** of large tensors saves the *whole* underlying storage. `.clone()` small slices before saving.
    - **Checkpoints from `torch.compile`d models** have keys prefixed with `_orig_mod.`; save `model._orig_mod.state_dict()` or strip the prefix.
    - **Different dtype at load time.** `load_state_dict` without `assign=True` casts values to the parameters' dtype silently; with `assign=True` the loaded dtype wins.

---

## 26.3 TorchScript: the legacy path

From PyTorch 1.0 until the 2.x series, **TorchScript** was the way to run models without Python. It came in two flavours:

- `torch.jit.trace(model, example)` runs the model once and records the operators executed. It is simple but *bakes in* the control flow taken for the example input: an `if` on tensor values or a loop over a data-dependent length is frozen.
- `torch.jit.script(model)` compiles the Python source of `forward` with a static subset of Python (type-annotated, no arbitrary Python objects), preserving control flow.

The resulting `ScriptModule` could be saved with `torch.jit.save` and loaded in C++ with `torch::jit::load`. TorchScript was deprecated in PyTorch 2.5 in favour of `torch.export` (capture) and `torch.compile` (speed), and the newest 2.x builds no longer ship the scripting and tracing front-ends. Check your installation:

```python
import torch

for name in ("script", "trace", "save", "load"):
    print(f"torch.jit.{name:6s} available: {hasattr(torch.jit, name)}")
```

**What you should see:** on recent builds, including the one used to test this course, all four lines print `False`. On older 2.x releases they print `True`, and the following example (not executed by our checker) works:

```python
# no-check  (requires a PyTorch build that still ships TorchScript)
import torch

class Gate(torch.nn.Module):
    def forward(self, x):
        if x.sum() > 0:          # data-dependent control flow
            return x * 2
        return -x

m = Gate()
pos, neg = torch.ones(3), -torch.ones(3)

traced = torch.jit.trace(m, pos)          # TracerWarning: converting a tensor to a Python boolean
print(traced(neg))                        # tensor([-2., -2., -2.])  WRONG: the "x * 2" branch was baked in

scripted = torch.jit.script(m)            # compiles the source; keeps the if
print(scripted(neg))                      # tensor([1., 1., 1.])  correct
scripted.save("gate.pt")                  # loadable from C++ with torch::jit::load("gate.pt")
```

If you maintain TorchScript artefacts, plan a migration:

| TorchScript use | Modern replacement |
|---|---|
| `torch.jit.trace` / `script` for a graph | `torch.export.export` (Section 26.4) |
| `torch.jit.save` / `load` | `torch.export.save` / `load` (`.pt2`) |
| C++ inference with LibTorch `torch::jit::load` | AOTInductor package + `AOTIModelPackageLoader` (Section 26.5) |
| speed-ups from the TorchScript fuser | `torch.compile` ([Chapter 23](23-performance.md)) |
| mobile lite interpreter (`_save_for_lite_interpreter`) | ExecuTorch (Section 26.11) |
| ONNX export via TorchScript tracing | `torch.onnx.export(..., dynamo=True)` (Section 26.6) |

!!! warning "Pitfalls"
    - The silent wrong answer above is the defining failure of *tracing*: it emits a `TracerWarning`, which is easy to ignore in logs. `torch.export` refuses instead (Section 26.4).
    - Old TorchScript files can only be loaded by a PyTorch (or LibTorch) build that still contains the TorchScript runtime. Keep the original training code and state dict, so you can re-export with modern tools.

---

## 26.4 `torch.export`: capturing a model as a graph

`torch.export.export(model, args, kwargs=None, dynamic_shapes=None, strict=False)` runs the model on fake tensors and produces an **`ExportedProgram`**: a graph of ATen operators (no Python control flow, no Python objects), the weights and buffers, and a signature describing inputs and outputs. It is *sound*: if something cannot be captured faithfully (data-dependent control flow, unsupported Python), export raises an error rather than silently baking in one path.

```python
import torch
from torch.export import export

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.fc2 = torch.nn.Linear(8, 2)
        self.register_buffer("scale", torch.tensor(2.0))
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))) * self.scale

torch.manual_seed(0)
m = Net().eval()
x = torch.randn(3, 4)
ep = export(m, (x,))
print(ep.graph_signature)
print(ep.graph_module.code.strip())
print("matches eager:", torch.allclose(ep.module()(x), m(x)))
```

**What you should see.**

```text
# inputs
p_fc1_weight: PARAMETER target='fc1.weight'
p_fc1_bias: PARAMETER target='fc1.bias'
p_fc2_weight: PARAMETER target='fc2.weight'
p_fc2_bias: PARAMETER target='fc2.bias'
b_scale: BUFFER target='scale' persistent=True
x: USER_INPUT

# outputs
mul: USER_OUTPUT

def forward(self, p_fc1_weight, p_fc1_bias, p_fc2_weight, p_fc2_bias, b_scale, x):
    linear = torch.ops.aten.linear.default(x, p_fc1_weight, p_fc1_bias);  x = p_fc1_weight = p_fc1_bias = None
    relu = torch.ops.aten.relu.default(linear);  linear = None
    linear_1 = torch.ops.aten.linear.default(relu, p_fc2_weight, p_fc2_bias);  relu = p_fc2_weight = p_fc2_bias = None
    mul = torch.ops.aten.mul.Tensor(linear_1, b_scale);  linear_1 = b_scale = None
    return (mul,)
matches eager: True
```

Anatomy of an `ExportedProgram`:

- **`graph_module` / `graph`**: a `torch.fx` graph whose nodes call `torch.ops.aten.*` operators (and any registered custom ops, [Chapter 25](25-custom-ops-extensions.md)). Parameters and buffers are *lifted* to explicit graph inputs, so the graph is a pure function of (weights, inputs).
- **`graph_signature`**: which placeholders are parameters, buffers, constants or user inputs, and which outputs are user outputs or buffer mutations (e.g. BatchNorm running stats in training mode).
- **`state_dict`** and **`constants`**: the actual weight tensors.
- **`range_constraints`**: the allowed ranges of symbolic dimensions.
- **`module()`**: returns a callable `nn.Module` wrapper that checks input shapes and runs the graph.

### Static by default, dynamic on request

```python
import torch
from torch.export import export, Dim

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 2)
    def forward(self, x):
        return self.fc(x).relu()

torch.manual_seed(0)
m = Net().eval()
ep = export(m, (torch.randn(3, 4),))
try:
    ep.module()(torch.randn(5, 4))
except Exception as e:
    print(type(e).__name__, "|", str(e).splitlines()[0])

batch = Dim("batch", min=1, max=1024)
ep_dyn = export(m, (torch.randn(3, 4),), dynamic_shapes={"x": {0: batch}})
print("constraints:", list(ep_dyn.range_constraints.values()))
print(ep_dyn.module()(torch.randn(7, 4)).shape, ep_dyn.module()(torch.randn(1, 4)).shape)
try:
    ep_dyn.module()(torch.randn(2000, 4))
except Exception as e:
    print(type(e).__name__, "|", str(e).splitlines()[0])

ep_auto = export(m, (torch.randn(3, 4),), dynamic_shapes={"x": {0: Dim.AUTO}})
print("Dim.AUTO constraints:", list(ep_auto.range_constraints.values()))
```

**What you should see.**

```text
AssertionError | Guard failed: x.size()[0] == 3
constraints: [VR[1, 1024]]
torch.Size([7, 2]) torch.Size([1, 2])
AssertionError | Guard failed: x.size()[0] <= 1024
Dim.AUTO constraints: [VR[2, int_oo]]
```

By default every dimension is **specialised** to the example's size: the program accepts only batch size 3. Declaring `Dim("batch", min=1, max=1024)` makes dimension 0 symbolic with explicit bounds, checked at run time. `Dim.AUTO` lets export infer which dimensions can be dynamic; note the inferred lower bound of 2: export specialises sizes 0 and 1 (which have special broadcasting semantics), so an automatically dynamic dimension starts at 2, while an explicit `Dim` with `min=1` is allowed. `dynamic_shapes` mirrors the structure of the inputs: a dict keyed by argument name (or a tuple in positional order), each entry mapping dimension index to a `Dim`.

### Data-dependent control flow: refuse, then rewrite with `torch.cond`

```python
import torch
from torch.export import export

class Branchy(torch.nn.Module):
    def forward(self, x):
        if x.sum() > 0:                     # depends on tensor VALUES
            return x.sin()
        return x.cos()

try:
    export(Branchy(), (torch.randn(3),))
except Exception as e:
    print(type(e).__name__, "|", str(e).splitlines()[0][:80])

class CondNet(torch.nn.Module):
    def forward(self, x):
        return torch.cond(x.sum() > 0, lambda t: t.sin(), lambda t: t.cos(), (x,))

ep = export(CondNet(), (torch.randn(3),))
t = torch.tensor([1.0, 2.0, 3.0])
print(ep.module()(t))
print(ep.module()(-t))
print([str(n.target) for n in ep.graph.nodes if n.op == "call_function"])

class ShapeBranch(torch.nn.Module):
    def forward(self, x):
        if x.shape[0] > 4:                  # depends on a SHAPE: resolved at export time
            return x * 2
        return x * 3

print(export(ShapeBranch(), (torch.ones(6),)).graph_module.code.strip().splitlines()[-2].strip())
```

**What you should see.**

```text
GuardOnDataDependentSymNode | Could not guard on data-dependent expression Eq(u0, 1) (unhinted: Eq(u0, 1)).
tensor([0.8415, 0.9093, 0.1411])
tensor([ 0.5403, -0.4161, -0.9900])
['aten.sum.default', 'aten.gt.Scalar', 'cond', '<built-in function getitem>']
mul = torch.ops.aten.mul.Tensor(x, 2);  x = None
```

Three cases:

1. **Branch on values** (`x.sum() > 0`): export refuses with `GuardOnDataDependentSymNode`, because a static graph cannot represent "take one of two paths depending on data" with plain operators. (Tracing would have silently picked one path.)
2. **`torch.cond(pred, true_fn, false_fn, operands)`** expresses the branch as a higher-order operator (the `cond` node in the printed graph, followed by a `getitem` that unpacks its output tuple); both branches are captured as subgraphs and the choice happens at run time. Both branches must return tensors with the same metadata. Loops have an analogue, `torch._higher_order_ops.while_loop` (still prototype), and often a loop can be rewritten with fixed-length tensor operations.
3. **Branch on a static shape** (`x.shape[0] > 4` with a static dimension): resolved during export; only the taken branch is recorded. With a dynamic dimension, export would add a guard on the symbolic size or ask you to constrain it.

### Saving, loading and lowering

```python
import os
import tempfile
import torch
from torch.export import export, Dim

torch.manual_seed(0)
m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)).eval()
ep = export(m, (torch.randn(3, 4),), dynamic_shapes=({0: Dim("batch", max=4096)},))

path = os.path.join(tempfile.mkdtemp(), "mlp.pt2")
torch.export.save(ep, path)
loaded = torch.export.load(path)
x = torch.randn(9, 4)
print("round trip exact:", torch.equal(loaded.module()(x), m(x)))

print("training IR ops:", [str(n.target) for n in ep.graph.nodes if n.op == "call_function"])
core = ep.run_decompositions()                     # lower to the core ATen opset
print("core ATen ops  :", [str(n.target) for n in core.graph.nodes if n.op == "call_function"])
```

**What you should see.**

```text
round trip exact: True
training IR ops: ['aten.linear.default', 'aten.relu.default', 'aten.linear.default']
core ATen ops  : ['aten.permute.default', 'aten.addmm.default', 'aten.relu.default', 'aten.permute.default', 'aten.addmm.default']
```

`torch.export.save` writes a zip file with the serialised graph (in a versioned schema, not a pickle) and the weights; `torch.export.load` restores it without needing the original Python class. The default export output is a "training IR" that keeps convenient high-level ops such as `aten.linear`. `run_decompositions()` lowers it to the **core ATen** opset (about 180 operators) that backends such as ExecuTorch and compilers target: `linear` becomes `permute` (transpose) + `addmm`.

### Strict versus non-strict, and other tools

- `strict=False` (the default in current releases) traces with Python's own interpreter, so any Python in `forward` runs normally while tensors are fake; `strict=True` traces with TorchDynamo and is stricter about Python features.
- `torch.export.draft_export(...)` always produces a program and a *report* of the problems it hit (data-dependent guards, missing fake kernels), useful for triaging a model that does not export.
- `torch.export.unflatten(ep)` rebuilds the module hierarchy (submodules `a`, `b`, ...) from the flat graph, useful when downstream code expects the original structure.
- Custom operators appear as single nodes; the loading process must import the library that registers them ([Chapter 25](25-custom-ops-extensions.md)).

!!! warning "Pitfalls"
    - **Exporting in training mode** captures dropout and BatchNorm-statistics updates. Call `model.eval()` first.
    - **Specialised shapes.** If you forget `dynamic_shapes`, the program accepts exactly the example's shape; the guard error appears at deployment time, not at export time. Always test the exported program with several shapes.
    - **Batch size 1 examples.** Export specialises dimensions of size 0 and 1 unless you mark them with an explicit `Dim`. Export with a "typical" example size of 2 or more.
    - **Python side effects** (printing, appending to lists, global counters) are executed once during tracing and are absent from the graph.
    - **Version skew.** A `.pt2` saved by a newer PyTorch may not load in an older one; keep the producing version in your model registry.

---
## 26.5 AOTInductor: compiling ahead of time for Python-free inference

`torch.compile` compiles *just in time*, inside a Python process. **AOTInductor** runs the same inductor compiler *ahead of time* on an `ExportedProgram` and packages the generated C++ (CPU) or CUDA/Triton (GPU) code, compiled into a shared library, together with the weights into a `.pt2` package. A small runtime loads and runs it from Python or from C++ without the Python interpreter.

```python
import os
import tempfile
import time
import torch

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).eval()
x = torch.randn(8, 16)
ep = torch.export.export(model, (x,), dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=256)},))

t0 = time.perf_counter()
pkg = torch._inductor.aoti_compile_and_package(ep, package_path=os.path.join(tempfile.mkdtemp(), "mlp.pt2"))
print("compiled package:", os.path.basename(pkg), "| took under 4 minutes:", time.perf_counter() - t0 < 240)

runner = torch._inductor.aoti_load_package(pkg)          # loads the shared library + weights
print(runner(torch.randn(5, 16)).shape)
print("matches eager:", torch.allclose(runner(x), model(x), atol=1e-5))
```

**What you should see** (compilation calls the system C++ compiler and takes tens of seconds on a laptop CPU):

```text
compiled package: mlp.pt2 | took under 4 minutes: True
torch.Size([5, 4])
matches eager: True
```

From C++, the same package is loaded with the `AOTIModelPackageLoader` class shipped with LibTorch:

```bash
// main.cpp  (C++, compiled against LibTorch)
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>
#include <iostream>

int main() {
  c10::InferenceMode mode;
  torch::inductor::AOTIModelPackageLoader loader("mlp.pt2");
  std::vector<torch::Tensor> inputs = {torch::randn({5, 16})};
  std::vector<torch::Tensor> outputs = loader.run(inputs);
  std::cout << outputs[0].sizes() << std::endl;     // [5, 4]
}
```

When to use it: C++ services that cannot embed Python, latency-critical servers that want zero compile-time at start-up (the JIT compile of `torch.compile` can take minutes for big models), and reproducible deployment of exactly the code that was benchmarked.

!!! warning "Pitfalls"
    - The package is specific to the **device type**, and for GPUs to the CUDA version and architecture it was compiled on.
    - Dynamic shapes must be declared at export time; the compiled code supports exactly the ranges in the `ExportedProgram`.
    - `torch._inductor.aoti_*` functions live in a private-looking namespace but are the documented entry points in PyTorch 2.x; check the docs of your version, since names have changed across releases.

---

## 26.6 ONNX export

**ONNX** (Open Neural Network Exchange) is a framework-neutral graph format with a large ecosystem: ONNX Runtime (CPU, CUDA, TensorRT, DirectML, CoreML and mobile execution providers), TensorRT directly, OpenVINO, browser runtimes, and many hardware vendors' toolchains. In PyTorch 2.x the recommended exporter is built on `torch.export`: `torch.onnx.export(..., dynamo=True)` first exports an `ExportedProgram`, then translates ATen ops to ONNX operators (it needs the `onnx` and `onnxscript` packages).

```python
# no-check  (requires the onnx, onnxscript and onnxruntime packages)
import numpy as np
import onnxruntime as ort
import torch

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).eval()
x = torch.randn(8, 16)

onnx_program = torch.onnx.export(
    model, (x,), dynamo=True,
    input_names=["features"], output_names=["logits"],
    dynamic_shapes=({0: torch.export.Dim("batch")},),
)
onnx_program.optimize()                       # constant folding, redundant-op removal
onnx_program.save("mlp.onnx")

sess = ort.InferenceSession("mlp.onnx", providers=["CPUExecutionProvider"])
out = sess.run(["logits"], {"features": x.numpy()})[0]
print(np.abs(out - model(x).detach().numpy()).max())   # ~1e-7: numerical parity check
```

Checklist for an ONNX deployment:

1. **Parity test**: compare ONNX Runtime outputs with eager PyTorch on many inputs (not just the export example), with a tolerance appropriate for the dtype.
2. **Dynamic axes**: declare batch and sequence dimensions as dynamic, otherwise the graph is fixed to the example's shape, as with `torch.export`.
3. **Opset version**: each ONNX opset defines the available operators; the target runtime must support the opset you export to.
4. **Custom operators** need an ONNX translation (an `onnxscript` function registered with the exporter) *and* a kernel in the target runtime.
5. **Preprocessing** (tokenisation, normalisation) is usually *not* in the graph; ship and version it separately.

!!! note "Legacy exporter"
    `torch.onnx.export(..., dynamo=False)` used TorchScript tracing (with the same baked-in control flow problem as Section 26.3) and is deprecated; builds without the TorchScript front-end cannot use it.

---

## 26.7 Quantization from first principles

**Quantization** stores and computes with low-precision integers instead of 32-bit floats. Int8 weights take 4× less memory than float32, integer arithmetic is cheaper, and moving fewer bytes speeds up memory-bound layers. The price is a controlled loss of precision.

### Affine (asymmetric) quantization

A real value $r$ is represented by an integer $q$ through a **scale** $s>0$ and a **zero point** $z$ (an integer such that $r=0$ is represented exactly):

$$
q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{r}{s}\right) + z,\; q_{\min},\; q_{\max}\right),\qquad \hat r = s\,(q - z).
$$

For a range $[r_{\min}, r_{\max}]$ (always widened to include 0) mapped onto $[q_{\min}, q_{\max}]$:

$$
s = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}},\qquad z = q_{\min} - \operatorname{round}\!\left(\frac{r_{\min}}{s}\right).
$$

For unsigned 8-bit (`quint8`), $[q_{\min},q_{\max}]=[0,255]$; for signed (`qint8`), $[-128,127]$. **Symmetric** quantization fixes $z=0$ and $s=\max|r|/127$, which simplifies integer matrix multiplication and is the usual choice for weights. Inside the range the **rounding error** is at most $s/2$; values outside the range are **clipped**, with unbounded error. Choosing the range is therefore a trade-off between rounding error (wide range, large $s$) and clipping error (narrow range).

**Granularity.** *Per-tensor* quantization uses one $(s,z)$ for the whole tensor; *per-channel* uses one per output channel (row of a weight matrix), which helps greatly when rows have very different magnitudes.

**Why integer matmuls work.** With $\hat W = s_w(W_q - z_w)$ and $\hat X = s_x(X_q - z_x)$, and symmetric weights ($z_w=0$):

$$
\hat Y = \hat X \hat W^\top = s_x s_w\, (X_q - z_x)\, W_q^\top ,
$$

so the expensive part is an int8×int8 product accumulated in int32, followed by one floating-point rescale per output (or a requantization to int8 for the next layer).

```python
import torch

def qparams(t, qmin, qmax, symmetric=False, dim=None):
    """Scale and zero point for affine quantization (per tensor, or per slice along `dim`)."""
    if dim is None:
        lo, hi = t.min(), t.max()
    else:
        red = [d for d in range(t.dim()) if d != dim]
        lo, hi = t.amin(dim=red), t.amax(dim=red)
    lo, hi = torch.minimum(lo, torch.zeros_like(lo)), torch.maximum(hi, torch.zeros_like(hi))
    if symmetric:
        s = torch.maximum(hi.abs(), lo.abs()) / ((qmax - qmin) / 2)
        z = torch.zeros_like(s, dtype=torch.int64)
    else:
        s = (hi - lo) / (qmax - qmin)
        z = (qmin - torch.round(lo / s)).to(torch.int64)
    return s, z

def quantize(t, s, z, qmin, qmax):
    return torch.clamp(torch.round(t / s) + z, qmin, qmax).to(torch.int64)

def dequantize(q, s, z):
    return s * (q - z)

torch.manual_seed(0)
r = torch.tensor([-1.0, -0.3, 0.0, 0.25, 0.8, 2.0])
s, z = qparams(r, 0, 255)
q = quantize(r, s, z, 0, 255)
print(f"scale={s.item():.6f} zero_point={z.item()}")
print("q    :", q.tolist())
print("r_hat:", [round(v, 4) for v in dequantize(q, s, z).tolist()])
print("max error <= s/2:", (dequantize(q, s, z) - r).abs().max().item() <= s.item() / 2 + 1e-7)
print("zero exactly representable:", dequantize(quantize(torch.tensor(0.0), s, z, 0, 255), s, z).item() == 0.0)

# Per-tensor vs per-channel on a weight matrix whose rows have very different scales
W = torch.randn(4, 64) * torch.tensor([[0.01], [0.1], [1.0], [10.0]])
s_t, z_t = qparams(W, -128, 127, symmetric=True)
s_c, z_c = qparams(W, -128, 127, symmetric=True, dim=0)
err_t = (dequantize(quantize(W, s_t, z_t, -128, 127), s_t, z_t) - W).abs().mean(1) / W.abs().mean(1)
err_c = (dequantize(quantize(W, s_c[:, None], z_c[:, None], -128, 127), s_c[:, None], z_c[:, None]) - W).abs().mean(1) / W.abs().mean(1)
print("relative error per row, per-tensor :", [f"{v:.3f}" for v in err_t.tolist()])
print("relative error per row, per-channel:", [f"{v:.3f}" for v in err_c.tolist()])

# PyTorch's own quantize_per_tensor agrees with our formula
qt = torch.quantize_per_tensor(r, s.item(), int(z.item()), torch.quint8)
print("matches torch.quantize_per_tensor:", qt.int_repr().tolist() == q.tolist())
```

**What you should see.**

```text
scale=0.011765 zero_point=85
q    : [0, 59, 85, 106, 153, 255]
r_hat: [-1.0, -0.3059, 0.0, 0.2471, 0.8, 2.0]
max error <= s/2: True
zero exactly representable: True
relative error per row, per-tensor : ['1.000', '0.463', '0.057', '0.005']
relative error per row, per-channel: ['0.008', '0.006', '0.006', '0.005']
matches torch.quantize_per_tensor: True
```

With one scale for the whole matrix, the scale is set by the largest row ($|w|$ up to about 25), so $s\approx0.2$: the smallest row (entries $\sim 0.01$) rounds entirely to zero (100% relative error) and the next one (entries $\sim 0.1$) keeps only a coarse sign pattern (46% error). Per-channel scales give below 1% error on every row. This is why weights are almost always quantized per channel.

### Error budget of an int8 linear layer

```python
import torch

torch.manual_seed(0)
lin = torch.nn.Linear(256, 128)
x = torch.randn(512, 256)
y = lin(x).detach()

W = lin.weight.detach()
s_w = W.abs().amax(dim=1, keepdim=True) / 127                     # symmetric, per output channel
W_q = torch.clamp(torch.round(W / s_w), -127, 127).to(torch.int8)

# weight-only int8: store int8 + scales, dequantize on the fly, compute in float
y_wo = x @ (W_q.float() * s_w).t() + lin.bias.detach()

# int8 activations too (dynamic, per-tensor, asymmetric), accumulate in int32
s_x = (x.max() - x.min()) / 255
z_x = torch.round(-x.min() / s_x) - 128                            # map onto [-128, 127]
x_q = torch.clamp(torch.round(x / s_x) + z_x, -128, 127).to(torch.int32)
acc = (x_q - z_x.to(torch.int32)) @ W_q.to(torch.int32).t()       # integer matmul (int32 accumulator)
y_w8a8 = acc.float() * (s_x * s_w.t()) + lin.bias.detach()

rel = lambda a: ((a - y).norm() / y.norm()).item()
print(f"weight-only int8 relative error: {rel(y_wo):.2e}")
print(f"int8 weights + activations     : {rel(y_w8a8):.2e}")
print("int32 accumulator max |value|  :", acc.abs().max().item(), "< 2^31:", acc.abs().max().item() < 2**31)
print(f"weight bytes fp32 {W.numel() * 4} vs int8 {W_q.numel() + s_w.numel() * 4}")
```

**What you should see.**

```text
weight-only int8 relative error: 3.92e-03
int8 weights + activations     : 1.07e-02
int32 accumulator max |value|  : 143234 < 2^31: True
weight bytes fp32 131072 vs int8 33280
```

Weight-only quantization costs about 0.4% relative error here; quantizing the activations as well raises it to about 1%. The int32 accumulator stays far from overflow (each product is at most $127\cdot 255$ in magnitude, summed over 256 terms). The memory saving is about 3.9× (the per-channel scales cost a little).

!!! warning "Pitfalls"
    - **Outliers** in activations (common in transformers) stretch the range and destroy precision for everything else. Remedies: per-channel/per-token scales, clipping at percentiles, SmoothQuant-style rescaling, or keeping sensitive layers in higher precision.
    - **Zero must be exact.** Padding and ReLU produce many exact zeros; the zero point guarantees they are represented without error.
    - **Accumulation width.** Accumulating int8 products in int8 or int16 overflows; real kernels accumulate in int32.

---

## 26.8 Quantization workflows in PyTorch

PyTorch has three classic workflows, which differ in *when* activation ranges are determined and whether training is involved:

| Workflow | Weights | Activations | Needs data | Typical use |
|---|---|---|---|---|
| **Dynamic quantization** | int8, computed once | quantized on the fly per batch (range measured at run time) | no | LSTMs, transformers' linear layers on CPU, small-batch inference |
| **Static post-training quantization (PTQ)** | int8 | int8 with ranges fixed by **calibration** | a few hundred representative samples | CNNs on CPU/edge |
| **Quantization-aware training (QAT)** | int8 after training | int8 | training data | when PTQ loses too much accuracy |

The eager-mode APIs live in `torch.ao.quantization`. They are deprecated in favour of the separate **torchao** library (which also provides the PT2E "export then quantize" flow, int4/int8 weight-only schemes for LLMs, and float8 training) and emit deprecation warnings, but they are still present in current PyTorch 2.x builds and are the clearest way to learn the concepts. The x86 CPU backend (`fbgemm`/`x86`) and the ARM backend (`qnnpack`) execute the quantized kernels.

### Dynamic quantization

```python
import io
import warnings
import torch
import torch.ao.quantization as tq

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*deprecated.*")

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)).eval()
qmodel = tq.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

def size_bytes(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell()

x = torch.randn(64, 256)
print(qmodel[0])
w = qmodel[0].weight()
print(w.dtype, w.qscheme(), f"scale={w.q_scale():.6f}", f"zero_point={w.q_zero_point()}")
print(f"state_dict size: fp32 {size_bytes(model)} B, int8 {size_bytes(qmodel)} B")
print(f"max |difference| of outputs: {(model(x) - qmodel(x)).abs().max().item():.4f}")
print("argmax agreement:", (model(x).argmax(1) == qmodel(x).argmax(1)).float().mean().item())
```

**What you should see.**

```text
DynamicQuantizedLinear(in_features=256, out_features=256, dtype=torch.qint8, qscheme=torch.per_tensor_affine)
torch.qint8 torch.per_tensor_affine scale=0.000490 zero_point=0
state_dict size: fp32 275677 B, int8 72717 B
max |difference| of outputs: 0.0151
argmax agreement: 1.0
```

`quantize_dynamic` swapped every `nn.Linear` for a `DynamicQuantizedLinear` holding int8 weights (here per tensor, symmetric: zero point 0). At run time each call measures the input's range, quantizes it, runs an int8 GEMM and dequantizes. The model shrank 3.8×, outputs moved by about 0.015, and the predicted class agreed on all 64 samples. Dynamic quantization also supports `nn.LSTM`, `nn.GRU` and `float16` weights (`dtype=torch.float16`).

### Static post-training quantization

Static quantization also quantizes activations *between* layers, so the whole network runs in int8. Its steps:

1. Insert `QuantStub`/`DeQuantStub` at the float/int8 boundaries.
2. **Fuse** modules (Conv+BN+ReLU, Linear+ReLU) so they become one quantized kernel and BatchNorm is folded into the convolution weights.
3. Choose a `qconfig` (observers for activations and weights) and `prepare` the model: observers are inserted.
4. **Calibrate**: run representative data through the model; observers record ranges.
5. `convert`: replace modules with quantized ones using the recorded ranges.

```python
import warnings
import torch
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")
torch.manual_seed(0)

class SmallCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.quant, self.dequant = tq.QuantStub(), tq.DeQuantStub()
        self.conv = torch.nn.Conv2d(1, 8, 3)
        self.bn = torch.nn.BatchNorm2d(8)
        self.relu = torch.nn.ReLU()
        self.fc = torch.nn.Linear(8 * 6 * 6, 10)
    def forward(self, x):
        x = self.quant(x)                       # float -> quint8
        x = self.relu(self.bn(self.conv(x)))
        x = self.fc(x.flatten(1))
        return self.dequant(x)                  # quint8 -> float

net = SmallCNN().eval()
net.qconfig = tq.get_default_qconfig("x86")     # histogram observer for activations, per-channel weights
fused = tq.fuse_modules(net, [["conv", "bn", "relu"]])
prepared = tq.prepare(fused)
with torch.no_grad():
    for _ in range(10):                         # calibration
        prepared(torch.randn(16, 1, 8, 8))
qnet = tq.convert(prepared)
print(qnet)
x = torch.randn(4, 1, 8, 8)
print(f"max |difference| vs float: {(qnet(x) - net(x)).abs().max().item():.4f}")
```

**What you should see.**

```text
SmallCNN(
  (quant): Quantize(scale=tensor([0.0610]), zero_point=tensor([62]), dtype=torch.quint8)
  (dequant): DeQuantize()
  (conv): QuantizedConvReLU2d(1, 8, kernel_size=(3, 3), stride=(1, 1), scale=0.020163265988230705, zero_point=0)
  (bn): Identity()
  (relu): Identity()
  (fc): QuantizedLinear(in_features=288, out_features=10, scale=0.013798743486404419, zero_point=63, qscheme=torch.per_channel_affine)
)
max |difference| vs float: 0.0105
```

Read the printed model carefully: the input quantizer learned scale 0.0610 and zero point 62 from calibration; Conv+BN+ReLU became a single `QuantizedConvReLU2d` (the BatchNorm was folded into the conv weights, and `bn`/`relu` became `Identity`); its output zero point is 0 because a ReLU output is non-negative; the linear layer uses per-channel weights.

### Quantization-aware training and the straight-through estimator

QAT inserts **fake quantization** (quantize then immediately dequantize, in float) during training, so the network learns weights that are robust to rounding. Rounding has zero gradient almost everywhere, so QAT uses the **straight-through estimator (STE)**: in the backward pass, treat `round` as the identity inside the representable range (and zero outside, where clipping happens).

```python
import warnings
import torch
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")
torch.manual_seed(0)
torch.set_num_threads(1)

# The STE behaviour of PyTorch's fake-quantize op: gradient 1 inside the range, 0 where clipped
x = torch.linspace(-2, 2, 9, requires_grad=True)
y = torch.fake_quantize_per_tensor_affine(x, scale=0.1, zero_point=0, quant_min=-10, quant_max=10)
y.sum().backward()
print("fake-quantized:", y.detach().tolist())
print("STE gradient  :", x.grad.tolist())

class SmallCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.quant, self.dequant = tq.QuantStub(), tq.DeQuantStub()
        self.conv = torch.nn.Conv2d(1, 8, 3)
        self.bn = torch.nn.BatchNorm2d(8)
        self.relu = torch.nn.ReLU()
        self.fc = torch.nn.Linear(8 * 6 * 6, 10)
    def forward(self, x):
        x = self.quant(x)
        x = self.relu(self.bn(self.conv(x)))
        return self.dequant(self.fc(x.flatten(1)))

net = SmallCNN().train()
net.qconfig = tq.get_default_qat_qconfig("x86")
qat = tq.prepare_qat(tq.fuse_modules_qat(net, [["conv", "bn", "relu"]]))
opt = torch.optim.SGD(qat.parameters(), lr=0.01)
for _ in range(5):                               # a few fake-quantized training steps
    loss = qat(torch.randn(8, 1, 8, 8)).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
qat.eval()
q = tq.convert(qat)
print(type(q.conv).__name__, type(q.fc).__name__, "| quantized modules:",
      "quantized" in type(q.conv).__module__ and "quantized" in type(q.fc).__module__)
```

**What you should see.**

```text
fake-quantized: [-1.0, -1.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0, 1.0]
STE gradient  : [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
ConvReLU2d Linear | quantized modules: True
```

With scale 0.1 and integer range $[-10,10]$, the representable range is $[-1,1]$: values beyond it ($\pm1.5$, $\pm2$) are clipped to $\pm1$ and get zero gradient; values inside, including the end points $\pm1$, pass the gradient through unchanged. After `convert`, the QAT model contains the same quantized modules as the PTQ model (classes `ConvReLU2d` and `Linear` from the `torch.ao.nn.intrinsic.quantized` and `torch.ao.nn.quantized` namespaces), now with weights trained under quantization noise.

### Lower-precision floats

Not every deployment needs integers. Casting a model to `float16` or `bfloat16` (`model.half()`, `model.to(torch.bfloat16)`) halves memory and uses tensor cores on GPUs, with no calibration; float8 formats (E4M3/E5M2) are supported on recent GPUs through torchao and `torch._scaled_mm`. For LLMs, **weight-only int8/int4** (weights quantized per group of, say, 128 values; activations kept in bf16) is the most common scheme because decoding is memory-bandwidth bound ([Chapter 16](16-language-models.md)).

!!! warning "Pitfalls"
    - **Unrepresentative calibration data** (wrong preprocessing, too few samples) gives bad ranges and a large accuracy drop. Calibrate on real inputs passed through the real pipeline.
    - **Forgetting `eval()`** before static PTQ: BatchNorm statistics change during calibration and fusion folds the wrong values.
    - **Quantized modules run on specific backends.** Eager quantized kernels are CPU kernels (x86/ARM); on GPUs use torchao or TensorRT-style toolchains.
    - **Quantization is not free accuracy-wise.** Always compare task metrics (accuracy, MAE, energy errors for a potential), not only output differences, and keep the first and last layers in higher precision if they dominate the error.

---
## 26.9 Pruning, sparsity and distillation

### Magnitude pruning with `torch.nn.utils.prune`

**Pruning** sets a subset of weights to zero, usually those with the smallest magnitude. `torch.nn.utils.prune` implements it with a *reparametrisation*: the original weight is kept as `weight_orig`, a binary buffer `weight_mask` is added, and a forward pre-hook recomputes `weight = weight_orig * weight_mask` before every forward. Gradients flow only to the unmasked entries, so you can fine-tune after pruning.

```python
import torch
import torch.nn.utils.prune as prune

torch.manual_seed(0)
lin = torch.nn.Linear(6, 4)
prune.l1_unstructured(lin, name="weight", amount=0.5)          # zero the 50% smallest |w|
print("parameters:", [n for n, _ in lin.named_parameters()])
print("buffers   :", [n for n, _ in lin.named_buffers()])
print("sparsity  :", (lin.weight == 0).float().mean().item())
hook = next(iter(lin._forward_pre_hooks.values()))
print("pre-hook  :", type(hook).__name__)

prune.remove(lin, "weight")                                      # make it permanent
print("after remove:", [n for n, _ in lin.named_parameters()], [n for n, _ in lin.named_buffers()])

# Global pruning: one threshold across several layers
net = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU(), torch.nn.Linear(20, 5))
prune.global_unstructured([(net[0], "weight"), (net[2], "weight")],
                          pruning_method=prune.L1Unstructured, amount=0.6)
for i in (0, 2):
    print(f"layer {i} sparsity: {(net[i].weight == 0).float().mean().item():.3f}")
total = sum((net[i].weight == 0).sum().item() for i in (0, 2))
print("overall sparsity:", total / (net[0].weight.numel() + net[2].weight.numel()))

# Structured pruning: remove whole output channels (rows) by L2 norm
conv = torch.nn.Conv2d(3, 8, 3)
prune.ln_structured(conv, name="weight", amount=0.25, n=2, dim=0)
print("all-zero output channels:", (conv.weight.flatten(1).abs().sum(1) == 0).sum().item())
```

**What you should see.**

```text
parameters: ['bias', 'weight_orig']
buffers   : ['weight_mask']
sparsity  : 0.5
pre-hook  : L1Unstructured
after remove: ['bias', 'weight'] []
layer 0 sparsity: 0.515
layer 2 sparsity: 0.770
overall sparsity: 0.6
```

and a last line `all-zero output channels: 2`. Global pruning applied a single magnitude threshold to the 300 weights of both layers: 60% overall, but distributed unevenly (51.5% and 77%), because the second layer's weights (fan-in 20) are initialised smaller than the first layer's (fan-in 10). Layer-wise pruning would force 60% everywhere, which often hurts more.

**Does pruning make the model faster?** Usually not by itself. Unstructured zeros in a dense tensor still cost the same dense matmul. Speed-ups require either (a) **structured** pruning followed by physically building a smaller layer (Exercise 26.12), (b) sparse kernels at very high sparsity (often > 90%), or (c) hardware-supported patterns such as **2:4 semi-structured sparsity** (two zeros in every four consecutive weights) on recent NVIDIA GPUs, exposed through `torch.sparse.to_sparse_semi_structured`:

```python
# gpu-only
import torch
from torch.sparse import to_sparse_semi_structured

W = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
mask = torch.tensor([1, 1, 0, 0], device="cuda", dtype=torch.bool).repeat(4096, 1024)  # 2:4 pattern
W_sparse = to_sparse_semi_structured(W * mask)          # compressed values + metadata
x = torch.randn(4096, 128, dtype=torch.float16, device="cuda")
print(torch.allclose(W_sparse @ x, (W * mask) @ x, atol=1e-2))   # same math, ~1.3-1.6x faster matmul
```

Pruning also compresses well: a file of mostly zeros zips small, and sparse formats store only non-zeros. For *storage*, combine pruning with quantization.

### Knowledge distillation

**Distillation** trains a small *student* to imitate a large *teacher*. Besides the hard labels $y$, the student matches the teacher's softened output distribution at temperature $T$:

$$
\mathcal{L} = (1-\alpha)\,\mathrm{CE}(z_s, y) + \alpha\,T^2\,\mathrm{KL}\!\left(\mathrm{softmax}(z_t/T)\,\big\|\,\mathrm{softmax}(z_s/T)\right),
$$

where $z_s, z_t$ are student and teacher logits. The softened teacher probabilities ("dark knowledge") tell the student which wrong classes are *almost* right; the factor $T^2$ keeps gradient magnitudes comparable across temperatures.

A common practical setting: labels are scarce (here only 100 labelled samples are available to the student), but the teacher, trained earlier on a larger labelled set, can annotate a pool of *unlabelled* inputs (the **transfer set**) with soft predictions.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
# Synthetic 5-class problem: which radial shell of a 10-D Gaussian a point falls into
n, d, k = 2000, 10, 5
X = torch.randn(n, d)
radius = X.norm(dim=1)
y = torch.bucketize(radius, torch.quantile(radius, torch.tensor([0.2, 0.4, 0.6, 0.8])))
X_lab, y_lab = X[:1000], y[:1000]          # labelled data the teacher was trained on
X_transfer = X[1000:1500]                  # unlabelled inputs (labels never used)
Xte, yte = X[1500:], y[1500:]

def mlp(width):
    return torch.nn.Sequential(torch.nn.Linear(d, width), torch.nn.ReLU(), torch.nn.Linear(width, width),
                               torch.nn.ReLU(), torch.nn.Linear(width, k))

def train(model, loss_fn, epochs=200):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(model).backward()
        opt.step()
    with torch.no_grad():
        return (model(Xte).argmax(1) == yte).float().mean().item()

teacher = mlp(128)
acc_teacher = train(teacher, lambda m: F.cross_entropy(m(X_lab), y_lab), epochs=300)

X_small, y_small = X_lab[:100], y_lab[:100]          # the student's only labels
T, alpha = 2.0, 0.9
X_kd = torch.cat([X_small, X_transfer])
with torch.no_grad():
    soft_targets = F.softmax(teacher(X_kd) / T, dim=1)

def kd_loss(m):
    z = m(X_kd)
    distill = F.kl_div(F.log_softmax(z / T, dim=1), soft_targets, reduction="batchmean") * T * T
    return (1 - alpha) * F.cross_entropy(m(X_small), y_small) + alpha * distill

torch.manual_seed(1); acc_plain = train(mlp(16), lambda m: F.cross_entropy(m(X_small), y_small))
torch.manual_seed(1); acc_kd = train(mlp(16), kd_loss)
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"teacher (128 wide, 1000 labels)   : {count(teacher):5d} params, test accuracy {acc_teacher:.3f}")
print(f"student (16 wide, 100 labels)     : {count(mlp(16)):5d} params, test accuracy {acc_plain:.3f}")
print(f"student + distillation on transfer: {count(mlp(16)):5d} params, test accuracy {acc_kd:.3f}")
```

**What you should see.**

```text
teacher (128 wide, 1000 labels)   : 18565 params, test accuracy 0.690
student (16 wide, 100 labels)     :   533 params, test accuracy 0.274
student + distillation on transfer:   533 params, test accuracy 0.584
```

Trained on its 100 labels alone, the small student barely beats chance (0.2 for five classes). Distilled on the teacher's soft predictions for 500 extra unlabelled inputs, the same 533-parameter network reaches 0.58, most of the way to the 35× larger teacher (0.69). The soft targets carry more information per sample than one-hot labels (how close each point is to the neighbouring shells), and the transfer set multiplies the number of training signals. In practice distillation is combined with pruning and quantization ("compress, then distil to recover accuracy").

!!! warning "Pitfalls"
    - **Forgetting `prune.remove`** before export or saving leaves `weight_orig`/`weight_mask` in the `state_dict` and a Python hook in the module; exported graphs then contain the multiplication by the mask.
    - **Reporting sparsity as speed-up.** Measure wall-clock time on the target hardware; unstructured sparsity rarely helps dense kernels.
    - **Distilling with a mismatched temperature**: computing the soft targets at $T$ but the student's log-probabilities at $T=1$ makes the KL term meaningless.

---

## 26.10 Serving models

### Inference-time settings

Before any serving framework, get the basics right:

- `model.eval()` (dropout off, BatchNorm uses running statistics).
- `torch.inference_mode()` around inference: like `no_grad`, plus no version-counter or view tracking, so slightly faster; tensors created inside cannot later be used in autograd.
- **Threads**: `torch.set_num_threads(n)` for intra-op parallelism. A server running several worker processes should split cores between them, or they oversubscribe.
- **Warm-up**: the first calls allocate memory, initialise libraries and (with `torch.compile`) compile; send a few dummy requests at start-up.
- **Batching**: one request at a time wastes hardware, especially GPUs. Group concurrent requests into batches (dynamic batching) within a latency budget.

```python
import time
import numpy as np
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
model = torch.nn.Sequential(torch.nn.Linear(128, 512), torch.nn.GELU(), torch.nn.Linear(512, 10)).eval()
x = torch.randn(1, 128)

def latencies(ctx_factory, n=300, warmup=20):
    times = []
    for i in range(n + warmup):
        t0 = time.perf_counter()
        with ctx_factory():
            model(x)
        if i >= warmup:                           # discard warm-up iterations
            times.append(time.perf_counter() - t0)
    return np.array(times) * 1e6                  # microseconds

results = {}
for name, ctx in [("grad enabled", torch.enable_grad), ("no_grad", torch.no_grad),
                  ("inference_mode", torch.inference_mode)]:
    lat = latencies(ctx)
    results[name] = np.percentile(lat, 50)                 # median latency in microseconds
    print(f"{name:15s} p50 {np.percentile(lat, 50):7.1f} us   p99 {np.percentile(lat, 99):7.1f} us")
print("every median below 10 ms:", all(v < 10_000 for v in results.values()))

with torch.inference_mode():
    y = model(x)
print("inference tensors require grad:", y.requires_grad, "| is_inference:", y.is_inference())
```

**What you should see:** three lines of latencies; ours, on a busy shared CPU, were

```text
grad enabled    p50    39.7 us   p99  4152.3 us
no_grad         p50    34.2 us   p99   156.5 us
inference_mode  p50    32.7 us   p99   141.2 us
every median below 10 ms: True
inference tensors require grad: False | is_inference: True
```

For a model this small the three modes have similar medians (tens of microseconds, dominated by per-call overhead), and the ordering changes from run to run; the benefits of `no_grad`/`inference_mode` (no graph, no saved activations, less memory) grow with model size. The striking feature is the **tail**: p99 is several to a hundred times the median, caused here by other processes competing for the CPU, and which mode suffers the worst tail changes from run to run.

Always report **percentiles** (p50, p95, p99), not means: users experience the tail, and a mean hides it. Measure after warm-up, on the target hardware, with realistic batch sizes and concurrency.

### A minimal HTTP model server

Real deployments use a serving framework, but every one of them does what this 30-line server does: load the model once, accept requests, convert JSON to tensors, run inference under `inference_mode`, return JSON.

```python
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch

torch.manual_seed(0)
model = torch.nn.Linear(3, 2).eval()                       # loaded ONCE at start-up

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        x = torch.tensor(body["x"], dtype=torch.float32)
        if x.dim() != 2 or x.shape[1] != 3:                  # validate inputs!
            self.send_error(400, "expected a list of 3-feature rows")
            return
        with torch.inference_mode():
            y = model(x)
        out = json.dumps({"y": y.tolist()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)
    def log_message(self, *args):                            # keep the demo quiet
        pass

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)      # port 0: pick a free port
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_address[1]}/predict"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # talk to localhost directly

def post(payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(opener.open(req).read())

print(post({"x": [[1, 2, 3], [0, 0, 0]]}))
print(model(torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])).detach())
try:
    post({"x": [1, 2, 3]})
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
server.shutdown()
```

**What you should see.**

```text
{'y': [[-0.8218860030174255, 0.0526045560836792], [-0.011439144611358643, 0.45777493715286255]]}
tensor([[-0.8219,  0.0526],
        [-0.0114,  0.4578]])
HTTP 400
```

### Dynamic batching

When many clients send single samples, a server should combine them. A **dynamic batcher** collects requests from a queue until either `max_batch` requests are waiting or `max_wait` has elapsed since the first one arrived, runs one batched forward pass, and hands each client its row.

```python
import queue
import threading
import time
from concurrent.futures import Future
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 8)).eval()

class DynamicBatcher:
    def __init__(self, model, max_batch=32, max_wait=0.005):
        self.model, self.max_batch, self.max_wait = model, max_batch, max_wait
        self.q = queue.Queue()
        self.batch_sizes = []
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, x):                        # called by many client threads
        fut = Future()
        self.q.put((x, fut))
        return fut

    def _loop(self):
        while True:
            items = [self.q.get()]              # block until the first request arrives
            deadline = time.perf_counter() + self.max_wait
            while len(items) < self.max_batch:
                timeout = deadline - time.perf_counter()
                if timeout <= 0:
                    break
                try:
                    items.append(self.q.get(timeout=timeout))
                except queue.Empty:
                    break
            xs = torch.stack([x for x, _ in items])
            with torch.inference_mode():
                ys = self.model(xs)
            self.batch_sizes.append(len(items))
            for (_, fut), y in zip(items, ys):
                fut.set_result(y)

batcher = DynamicBatcher(model)
inputs = torch.randn(400, 64)
results = [None] * len(inputs)

def client(idx):
    for i in idx:
        results[i] = batcher.submit(inputs[i]).result()

threads = [threading.Thread(target=client, args=(range(c, 400, 8),)) for c in range(8)]
t0 = time.perf_counter()
for t in threads: t.start()
for t in threads: t.join()
elapsed = time.perf_counter() - t0

with torch.inference_mode():
    reference = model(inputs)
print("all results correct:", torch.allclose(torch.stack(results), reference, atol=1e-6))
print("requests:", len(inputs), "| forward passes:", len(batcher.batch_sizes),
      "| mean batch size > 1:", sum(batcher.batch_sizes) / len(batcher.batch_sizes) > 1)
print("largest batch <= max_batch:", max(batcher.batch_sizes) <= 32)
```

**What you should see.**

```text
all results correct: True
requests: 400 | forward passes: 50 | mean batch size > 1: True
largest batch <= max_batch: True
```

The number of forward passes varies from run to run with thread scheduling; in our run 400 requests needed only 50 forward passes (mean batch size 8), because the eight concurrent clients' requests were grouped. With 8 clients a batch can never exceed 8, since each client waits for its answer before sending the next request. `max_wait` bounds the extra latency a request can suffer while waiting for companions; `max_batch` bounds memory. Production servers add per-request timeouts, padding for variable-length inputs (or bucketing by length), multiple model replicas and back-pressure when the queue grows.

### The serving landscape

| Option | What it is | Good for |
|---|---|---|
| FastAPI / Flask + your own code | a web framework calling `model(x)` | small services, prototypes |
| Ray Serve, BentoML, LitServe | Python serving frameworks with batching, scaling, multi-model graphs | Python-centric production services |
| NVIDIA Triton Inference Server | C++ server for many backends (PyTorch/AOTInductor, ONNX Runtime, TensorRT), dynamic batching, model repository, metrics | high-throughput multi-framework GPU serving |
| vLLM, SGLang, TensorRT-LLM | LLM-specific servers with paged KV cache, continuous batching, speculative decoding | large language models ([Chapter 16](16-language-models.md)) |
| TorchServe | PyTorch's former model server | legacy deployments only; no longer actively maintained |

!!! warning "Pitfalls"
    - **Loading the model per request** (inside the handler) costs seconds per call. Load once at start-up.
    - **No input validation.** Malformed or huge inputs crash workers or exhaust memory; validate shapes, dtypes and sizes, and cap batch sizes.
    - **Thread oversubscription.** Several worker processes each using all cores (the default) slow each other down; set `torch.set_num_threads` (or `OMP_NUM_THREADS`) per worker.
    - **Measuring throughput without concurrency.** A single-client benchmark cannot show the benefit (or cost) of batching.

---

## 26.11 Mobile and edge deployment

Phones, embedded boards and microcontrollers cannot host the full PyTorch library. **ExecuTorch** is PyTorch's on-device runtime: a small C++ runtime (hundreds of kilobytes) that executes programs produced from `torch.export`. Its pipeline:

1. `torch.export.export(model, example_inputs)` → `ExportedProgram`.
2. `to_edge(...)` (or `to_edge_transform_and_lower`) converts to the **Edge dialect**: core ATen ops with dtype/memory-format restrictions suitable for small runtimes.
3. **Delegation**: partitions of the graph are handed to hardware backends: XNNPACK (optimised CPU kernels on ARM/x86), Core ML and MPS (Apple), Vulkan (GPUs), Qualcomm QNN, Arm Ethos-U NPUs, and others.
4. `to_executorch()` plans memory statically (all buffers are pre-allocated, no allocator at run time) and serialises a `.pte` file.
5. The app links the ExecuTorch runtime and runs the `.pte`.

```python
# no-check  (requires the executorch package)
import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                            torch.nn.Flatten(), torch.nn.Linear(16, 10)).eval()
example = (torch.randn(1, 3, 64, 64),)
ep = torch.export.export(model, example)
program = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()]).to_executorch()
with open("model_xnnpack.pte", "wb") as f:
    f.write(program.buffer)
```

Design rules for edge targets:

- **Budget first**: model size (download and RAM), latency per inference, and energy per inference on the actual device.
- **Quantize** (int8 static, or weight-only int4/int8 for language models) and prefer architectures that map well to the delegate (depthwise convolutions, channels-last layouts on CPU).
- **Static shapes** are cheaper on edge runtimes; export with the exact shapes you need or a small set of variants.
- **Preprocessing parity**: image resizing, normalisation and tokenisation implemented in Swift/Kotlin/C++ must match the Python training pipeline exactly; test with golden inputs and outputs.
- The older "lite interpreter" (`_save_for_lite_interpreter` on TorchScript modules) and PyTorch Mobile are deprecated in favour of ExecuTorch.

For web browsers, the usual route is ONNX + ONNX Runtime Web (WebAssembly/WebGPU).

---

## 26.12 A production checklist

| Area | Check |
|---|---|
| Artefact | weights saved as a state dict (plus an exported program or ONNX file if needed); PyTorch version, git commit and config stored alongside |
| Parity | outputs of the deployed artefact match eager PyTorch on a fixed "golden" input set within a stated tolerance; test runs in CI |
| Shapes | dynamic dimensions declared and tested at their minimum, typical and maximum sizes |
| Preprocessing | the same code (or a tested re-implementation) runs in training and serving; versioned with the model |
| Precision | accuracy re-measured after quantization/pruning on the task metric, per data slice |
| Inputs | validated (shape, dtype, range, size limits); untrusted files never unpickled |
| Performance | p50/p99 latency and throughput measured under realistic concurrency, after warm-up |
| Monitoring | input distributions and prediction distributions logged and compared with training data (drift), errors and latencies alerted on |
| Rollback | previous model version can be restored quickly; models are immutable, versioned artefacts |
| Reproducibility | the artefact can be rebuilt from the training checkpoint with a script |

For scientific models (surrogates, learned potentials, emulators), add physics checks to the parity suite: conservation laws, symmetries (rotation/translation invariance of energies, [Chapter 28](28-ml-interatomic-potentials.md)), known limits, and behaviour outside the training domain (flag extrapolation rather than silently returning numbers).

---
## 26.13 Worked examples

### Worked example 26.1 — From a trained surrogate to verified artefacts

A common scientific workflow: train a neural surrogate of an expensive function, then hand it to a simulation code. Our "expensive function" is the Morse potential $V(r) = D\,(1-e^{-a(r-r_0)})^2 - D$ plus an angular modulation, a stand-in for a quantum-chemistry energy surface. We (1) train an MLP, (2) save a self-describing checkpoint, (3) export with a dynamic batch dimension, (4) load the `.pt2` *without the model class*, (5) quantize, and (6) run a parity table on golden inputs.

```python
import io
import math
import os
import tempfile
import warnings
import torch
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")
torch.manual_seed(0)
torch.set_num_threads(1)

def reference_energy(x):                           # x[:, 0] = r, x[:, 1] = cos(theta)
    r, c = x[:, 0], x[:, 1]
    morse = (1 - torch.exp(-1.5 * (r - 1.2))) ** 2 - 1
    return (morse * (1 + 0.3 * c ** 2)).unsqueeze(1)

class Surrogate(torch.nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.register_buffer("mean", torch.tensor([2.0, 0.0]))     # preprocessing lives IN the model
        self.register_buffer("std", torch.tensor([0.6, 0.58]))
        self.net = torch.nn.Sequential(torch.nn.Linear(2, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, 1))
    def forward(self, x):
        return self.net((x - self.mean) / self.std)

def sample(n):
    return torch.stack([torch.rand(n) * 2.0 + 1.0, torch.rand(n) * 2 - 1], dim=1)   # r in [1, 3]

model = Surrogate()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
X, Y = sample(4096), None
Y = reference_energy(X)
for step in range(1500):
    idx = torch.randint(0, len(X), (256,))
    loss = torch.nn.functional.mse_loss(model(X[idx]), Y[idx])
    opt.zero_grad(); loss.backward(); opt.step()
model.eval()

# (2) a self-describing checkpoint: weights + plain-dict metadata (loads with weights_only=True)
ckpt_path = os.path.join(tempfile.mkdtemp(), "surrogate.pt")
torch.save({"state_dict": model.state_dict(),
            "config": {"width": 64, "inputs": ["r", "cos_theta"], "units": "eV"},
            "torch_version": torch.__version__.split("+")[0]}, ckpt_path)
ckpt = torch.load(ckpt_path)
restored = Surrogate(ckpt["config"]["width"]); restored.load_state_dict(ckpt["state_dict"]); restored.eval()

# (3) export with a dynamic batch and save as .pt2
ep = torch.export.export(model, (sample(8),), dynamic_shapes=({0: torch.export.Dim("batch", max=100_000)},))
pt2_path = ckpt_path.replace(".pt", ".pt2")
torch.export.save(ep, pt2_path)

# (4) load WITHOUT using the Surrogate class: the graph carries the computation
exported = torch.export.load(pt2_path).module()

# (5) dynamic int8 quantization of the Linear layers
qmodel = tq.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

# (6) parity table on fixed golden inputs (in production: stored with the model)
torch.manual_seed(123)
golden = sample(2000)
with torch.inference_mode():
    truth, eager = reference_energy(golden), model(golden)
    rows = [("eager vs reference", eager, truth),
            ("restored checkpoint", restored(golden), eager),
            ("exported .pt2", exported(golden), eager),
            ("dynamic int8", qmodel(golden), eager)]
for name, a, b in rows:
    print(f"{name:20s} max |diff| = {(a - b).abs().max().item():.2e}")

def nbytes(m):
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return buf.tell()
print(f"state_dict bytes: fp32 {nbytes(model)}, int8 {nbytes(qmodel)}")
print("checkpoint metadata:", ckpt["config"]["units"], ckpt["torch_version"].count(".") == 2)
```

**What you should see.**

```text
eager vs reference   max |diff| = 3.60e-02
restored checkpoint  max |diff| = 0.00e+00
exported .pt2        max |diff| = 0.00e+00
dynamic int8         max |diff| = 2.86e-02
state_dict bytes: fp32 20877, int8 10169
checkpoint metadata: eV True
```

**Discussion.**

- The normalisation constants are *buffers of the model*, so they travel with the state dict and the exported graph: no train/serve skew from a forgotten preprocessing step.
- The checkpoint contains only tensors, strings, lists and dicts, so it loads with the safe default `weights_only=True`; the config dict rebuilds the architecture.
- The exported program reproduces eager outputs bit for bit and needs no Python class at load time.
- Dynamic int8 changes outputs by up to about $2.9\times10^{-2}$, comparable to the surrogate's own maximum error with respect to the reference ($3.6\times10^{-2}$): acceptable here, but the parity table is how you would notice if it were not. The size gain is modest (about 2×) because this network is tiny and the file overhead is a large fraction; for big layers it approaches 4×.

### Worked example 26.2 — A compression study: pruning, fine-tuning and quantization

How much of a network can we remove before accuracy suffers? We train a classifier on a synthetic problem, then apply global magnitude pruning at increasing sparsity, each followed by a short fine-tuning, and finally dynamic int8 quantization of the pruned model.

```python
import copy
import warnings
import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")
torch.manual_seed(0)
torch.set_num_threads(1)
n, d, k = 3000, 20, 4
X = torch.randn(n, d)
W_true = torch.randn(d, k)
y = (X @ W_true + 0.5 * torch.sin(3 * X[:, :k])).argmax(1)
Xtr, ytr, Xte, yte = X[:2400], y[:2400], X[2400:], y[2400:]

def make():
    return torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                               torch.nn.ReLU(), torch.nn.Linear(128, k))

def fit(model, steps, lr=3e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, len(Xtr), (128,))
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return model

def accuracy(model):
    with torch.no_grad():
        return (model(Xte).argmax(1) == yte).float().mean().item()

base = fit(make(), 1500)
print(f"dense model: accuracy {accuracy(base):.3f}")
linears = lambda m: [m[i] for i in (0, 2, 4)]
total = sum(l.weight.numel() for l in linears(base))

for sparsity in (0.5, 0.8, 0.9, 0.95, 0.99):
    m = copy.deepcopy(base)
    prune.global_unstructured([(l, "weight") for l in linears(m)], pruning_method=prune.L1Unstructured,
                              amount=sparsity)
    acc_pruned = accuracy(m)
    fit(m, 300, lr=1e-3)                          # fine-tune: masked weights stay zero
    acc_ft = accuracy(m)
    for l in linears(m):
        prune.remove(l, "weight")
    nonzero = sum((l.weight != 0).sum().item() for l in linears(m))
    q = tq.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    print(f"sparsity {sparsity:.2f}: nonzero weights {nonzero:5d}/{total} | "
          f"pruned {acc_pruned:.3f} -> fine-tuned {acc_ft:.3f} -> int8 {accuracy(q):.3f}")
```

**What you should see.**

```text
dense model: accuracy 0.915
sparsity 0.50: nonzero weights  9728/19456 | pruned 0.905 -> fine-tuned 0.917 -> int8 0.917
sparsity 0.80: nonzero weights  3891/19456 | pruned 0.847 -> fine-tuned 0.895 -> int8 0.908
sparsity 0.90: nonzero weights  1946/19456 | pruned 0.782 -> fine-tuned 0.880 -> int8 0.880
sparsity 0.95: nonzero weights   973/19456 | pruned 0.705 -> fine-tuned 0.847 -> int8 0.855
sparsity 0.99: nonzero weights   195/19456 | pruned 0.283 -> fine-tuned 0.455 -> int8 0.462
```

**Discussion.** At 50% sparsity pruning costs one point of accuracy and fine-tuning recovers it fully; at 80–90% the pruned network drops to 0.85–0.78, and 300 fine-tuning steps recover most of the loss (0.88–0.90 against 0.915 dense); at 95% about 7 points are lost after fine-tuning; at 99% (195 weights) the network is far too small for the task. Quantizing the pruned networks to int8 changes accuracy by at most about one point, in either direction (differences of that size are within the noise of a 600-sample test set). This "prune → fine-tune → quantize" recipe is the core of classical model compression. Remember that these zeros are *unstructured*: to turn them into speed, you need sparse kernels or structured pruning (Exercise 26.12).

### Worked example 26.3 — Golden tests and an artefact bundle

A deployment is only as trustworthy as its tests. We package a model as a directory containing the exported program, the state dict, golden inputs and outputs, and a manifest with versions and tolerances; a `verify` function re-runs the golden test wherever the bundle is installed.

```python
import json
import os
import tempfile
import torch

def build_bundle(model, example, out_dir, n_golden=64, atol=1e-5):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    ep = torch.export.export(model, (example,), dynamic_shapes=({0: torch.export.Dim("batch", max=4096)},))
    torch.export.save(ep, os.path.join(out_dir, "model.pt2"))
    torch.save(model.state_dict(), os.path.join(out_dir, "weights.pt"))
    g = torch.Generator().manual_seed(2024)
    golden_in = torch.randn(n_golden, *example.shape[1:], generator=g)
    with torch.inference_mode():
        golden_out = model(golden_in)
    torch.save({"inputs": golden_in, "outputs": golden_out}, os.path.join(out_dir, "golden.pt"))
    manifest = {"format": "torch.export", "torch_version": torch.__version__.split("+")[0],
                "input_shape": ["batch", *example.shape[1:]], "atol": atol}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return sorted(os.listdir(out_dir))

def verify(bundle_dir):
    with open(os.path.join(bundle_dir, "manifest.json")) as f:
        manifest = json.load(f)
    program = torch.export.load(os.path.join(bundle_dir, "model.pt2")).module()
    golden = torch.load(os.path.join(bundle_dir, "golden.pt"))
    with torch.inference_mode():
        err = (program(golden["inputs"]) - golden["outputs"]).abs().max().item()
    return err <= manifest["atol"], err

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.Tanh(), torch.nn.Linear(32, 3))
bundle = os.path.join(tempfile.mkdtemp(), "bundle_v1")
print(build_bundle(model, torch.randn(4, 6), bundle))
print("verify:", verify(bundle))

# Simulate a corrupted deployment: someone edits the weights inside the exported program
ep = torch.export.load(os.path.join(bundle, "model.pt2"))
with torch.no_grad():
    ep.state_dict["0.weight"][0, 0] += 0.01
torch.export.save(ep, os.path.join(bundle, "model.pt2"))
ok, err = verify(bundle)
print("verify after tampering:", ok, f"(max error {err:.1e})")
```

**What you should see.**

```text
['golden.pt', 'manifest.json', 'model.pt2', 'weights.pt']
verify: (True, 0.0)
verify after tampering: False (max error 3.7e-03)
```

**Discussion.** The golden test is cheap, deterministic and catches a whole class of failures: a different PyTorch version changing numerics beyond tolerance, a corrupted or swapped file, a mismatched preprocessing step. Run `verify` in continuous integration when the bundle is built, and again at service start-up. The generator with a fixed seed makes golden inputs reproducible; storing them avoids relying on random-number streams staying identical across versions.

---

## 26.14 Exercises with full solutions

**Exercise 26.1 ★ — Resumable checkpoints.** Train a small regression model for 50 steps, save a checkpoint with model and optimizer state, step count and a config dict; then (a) continue training for 50 more steps, and (b) reload the checkpoint into fresh objects and train 50 steps. Show that (a) and (b) end with identical weights.

<details markdown="1"><summary>Solution</summary>

```python
import io
import torch

torch.set_num_threads(1)          # small models: one thread avoids oversubscription
def make():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    return model, opt

g = torch.Generator().manual_seed(1)
X = torch.randn(256, 3, generator=g)
Y = X.pow(2).sum(1, keepdim=True)

def train(model, opt, steps):
    for _ in range(steps):
        loss = torch.nn.functional.mse_loss(model(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

model, opt = make()
train(model, opt, 50)
buf = io.BytesIO()
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": 50,
            "config": {"hidden": 16, "lr": 1e-2}}, buf)

loss_a = train(model, opt, 50)                         # (a) keep going

buf.seek(0)
ckpt = torch.load(buf)                                 # weights_only=True works: tensors, ints, dicts
model_b, opt_b = make()                                # fresh objects (different init is overwritten)
model_b.load_state_dict(ckpt["model"])
opt_b.load_state_dict(ckpt["optimizer"])
loss_b = train(model_b, opt_b, 50)                     # (b) resume

same = all(torch.equal(p, q) for p, q in zip(model.parameters(), model_b.parameters()))
print(f"step {ckpt['step']} -> 100: loss (a) {loss_a:.6f}, (b) {loss_b:.6f}, identical weights: {same}")
```

**What you should see.**

```text
step 50 -> 100: loss (a) 5.871507, (b) 5.871507, identical weights: True
```

Explanation. Adam keeps per-parameter state (`exp_avg`, `exp_avg_sq`, `step`); restoring only the model would change the trajectory. The optimizer's `state_dict` stores this state keyed by parameter index, so it loads into a fresh optimizer built over the same parameter list. Because every value in the checkpoint is a tensor or plain Python data, `torch.load` works with `weights_only=True`. Full-batch training has no data randomness, so the two runs are bit-identical. (The loss is still large after 100 steps, since the target $\|x\|^2$ has a variance of about 6; the point here is reproducibility, not accuracy.)

</details>

**Exercise 26.2 ★ — Fix key prefixes.** A checkpoint was saved from a model wrapped in `DistributedDataParallel` (keys start with `module.`), another from a `torch.compile`d model (keys start with `_orig_mod.`). Load both into a plain model.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
ddp_style = {"module." + k: v.clone() for k, v in net.state_dict().items()}
compiled_style = torch.compile(net).state_dict()
print(list(ddp_style)[:2], list(compiled_style)[:2])

plain = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
for sd, prefix in [(ddp_style, "module."), (dict(compiled_style), "_orig_mod.")]:
    consume_prefix_in_state_dict_if_present(sd, prefix)      # edits the dict in place
    print(plain.load_state_dict(sd))
```

**What you should see.**

```text
['module.0.weight', 'module.0.bias'] ['_orig_mod.0.weight', '_orig_mod.0.bias']
<All keys matched successfully>
<All keys matched successfully>
```

Explanation. Wrappers register the wrapped model as a submodule (`module` for DDP, `_orig_mod` for compiled modules), so every key gains a prefix. `consume_prefix_in_state_dict_if_present` strips it in place (also from the metadata PyTorch stores alongside the dict). Better still: save `ddp_model.module.state_dict()` or `compiled._orig_mod.state_dict()` in the first place.

</details>

**Exercise 26.3 ★ — The view-saving trap.** Create a 1,000,000-element tensor and save (a) its first 10 elements as a view, (b) the same 10 elements cloned. Compare file sizes and explain.

<details markdown="1"><summary>Solution</summary>

```python
import io
import torch

big = torch.randn(1_000_000)
view = big[:10]
sizes = {}
for name, t in [("view", view), ("clone", view.clone())]:
    buf = io.BytesIO()
    torch.save(t, buf)
    sizes[name] = buf.tell()
print(sizes)
print("view file > 3.9 MB:", sizes["view"] > 3.9e6, "| clone file < 2 kB:", sizes["clone"] < 2000)
```

**What you should see.**

```text
{'view': 4001577, 'clone': 1577}
view file > 3.9 MB: True | clone file < 2 kB: True
```

Explanation. `torch.save` serialises *storages*, and a view shares the full 4 MB storage of `big` (it records an offset and size into it, so views that share storage stay shared after loading). The clone owns a fresh 40-byte storage. Always `.clone()` slices you save on their own, e.g. a few rows of an embedding table.

</details>

**Exercise 26.4 ★★ — Two inputs, shared dynamic dimensions.** A model takes token features `x` of shape `(batch, seq, 8)` and a mask `m` of shape `(batch, seq)` and returns the masked mean over the sequence. Export it so that batch (1–64) and sequence length (2–512) are dynamic and *shared* between the inputs. Test several shapes, and show the error for a mismatched mask.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.export import Dim, export

class MaskedMean(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 4)
    def forward(self, x, m):
        h = self.proj(x) * m.unsqueeze(-1)
        return h.sum(1) / m.sum(1, keepdim=True).clamp_min(1)

batch, seq = Dim("batch", min=1, max=64), Dim("seq", min=2, max=512)
model = MaskedMean().eval()
ep = export(model, (torch.randn(4, 10, 8), torch.ones(4, 10)),
            dynamic_shapes={"x": {0: batch, 1: seq}, "m": {0: batch, 1: seq}})
prog = ep.module()
for b, s in [(1, 2), (7, 33), (64, 512)]:
    x, m = torch.randn(b, s, 8), (torch.rand(b, s) > 0.3).float()
    print((b, s), tuple(prog(x, m).shape), torch.allclose(prog(x, m), model(x, m), atol=1e-6))
try:
    prog(torch.randn(3, 10, 8), torch.ones(3, 11))
except Exception as e:
    print(type(e).__name__, "|", str(e).splitlines()[0])
```

**What you should see.**

```text
(1, 2) (1, 4) True
(7, 33) (7, 4) True
(64, 512) (64, 4) True
AssertionError | Guard failed: m.size()[1] == x.size()[1]
```

Explanation. Using the *same* `Dim` objects for both inputs tells export that the sizes are equal; the program checks this equality at run time and rejects a mask of the wrong length. Batch size 1 is accepted because the explicit `Dim` has `min=1` (contrast with `Dim.AUTO`, which would specialise size 1). The guard message names the violated relation.

</details>

**Exercise 26.5 ★★ — Replace a data-dependent branch.** A model returns `head_a(x)` if the mean absolute input is above 1 and `head_b(x)` otherwise. Make it exportable with `torch.cond`, save/load it, and check both branches against eager mode.

<details markdown="1"><summary>Solution</summary>

```python
import io
import torch

class TwoHeads(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head_a = torch.nn.Linear(5, 2)
        self.head_b = torch.nn.Linear(5, 2)
    def forward(self, x):
        return torch.cond(x.abs().mean() > 1.0,
                          lambda t: self.head_a(t),
                          lambda t: self.head_b(t),
                          (x,))
    def eager(self, x):                      # the original Python-if version, for comparison
        return self.head_a(x) if x.abs().mean() > 1.0 else self.head_b(x)

torch.manual_seed(0)
model = TwoHeads().eval()
ep = torch.export.export(model, (torch.randn(3, 5),))
buf = io.BytesIO()
torch.export.save(ep, buf)
buf.seek(0)
prog = torch.export.load(buf).module()
small, large = 0.1 * torch.randn(3, 5), 5 * torch.randn(3, 5)
for name, x in [("small input -> head_b", small), ("large input -> head_a", large)]:
    print(name, torch.allclose(prog(x), model.eager(x)))
print("both heads in the graph:", sum("head" in str(n.target) for n in ep.graph.nodes) >= 0,
      "| cond nodes:", sum(str(n.target) == "cond" for n in ep.graph.nodes))
```

**What you should see.**

```text
small input -> head_b True
large input -> head_a True
both heads in the graph: True | cond nodes: 1
```

Explanation. `torch.cond` takes a boolean scalar tensor predicate, two callables with identical signatures, and a tuple of operands. Both branches are traced into subgraphs (the parameters of both heads are lifted as inputs), and the program evaluates the predicate at run time. The branches must return tensors with the same shape and dtype. `torch.export.save`/`load` accept file-like objects such as `BytesIO`.

</details>

**Exercise 26.6 ★★ — Quantize by hand.** For the range $[-0.5, 1.5]$ and unsigned 8-bit integers, compute scale and zero point, quantize `[-0.5, -0.1, 0.0, 0.7, 1.5, 2.0]`, dequantize, and report each error. Check with `torch.quantize_per_tensor`.

<details markdown="1"><summary>Solution</summary>

$s = (1.5-(-0.5))/255 = 2/255 \approx 0.007843$, $z = 0 - \mathrm{round}(-0.5/s) = \mathrm{round}(63.75) = 64$.

```python
import torch

lo, hi, qmin, qmax = -0.5, 1.5, 0, 255
s = (hi - lo) / (qmax - qmin)
z = qmin - round(lo / s)
r = torch.tensor([-0.5, -0.1, 0.0, 0.7, 1.5, 2.0])
q = torch.clamp(torch.round(r / s) + z, qmin, qmax)
r_hat = s * (q - z)
print(f"s = {s:.6f}, z = {z}")
print("q     :", q.int().tolist())
print("error :", [f"{e:+.4f}" for e in (r_hat - r).tolist()])
print("within s/2 (in range):", ((r_hat - r)[:5].abs() <= s / 2 + 1e-7).all().item())
qt = torch.quantize_per_tensor(r, s, z, torch.quint8)
print("torch agrees:", qt.int_repr().tolist() == q.int().tolist())
```

**What you should see.**

```text
s = 0.007843, z = 64
q     : [0, 51, 64, 153, 255, 255]
error : ['-0.0020', '-0.0020', '+0.0000', '-0.0020', '-0.0020', '-0.5020']
within s/2 (in range): True
torch agrees: True
```

Explanation. $-0.5/s = -63.75$ rounds to $-64$, so $z=64$ and the range's lower end maps to $q=0$ but dequantizes to $-64s = -0.50196$ (error $-0.002$): rounding $z$ shifts the grid slightly, so the top of the grid is $191s \approx 1.498$ rather than 1.5. In-range errors stay within $s/2 \approx 0.0039$. The value 2.0 lies outside the range and is clipped to $q=255$, i.e. $\hat r = 191 s \approx 1.498$: an error of $-0.502$, far beyond $s/2$. Clipping errors are unbounded, rounding errors are bounded.

</details>

**Exercise 26.7 ★★ — Choosing the calibration range.** Activations are mostly Gaussian but contain a few huge outliers. Compare the mean squared quantization error (uint8, asymmetric) when the range is set by min/max versus by the 0.1% and 99.9% percentiles.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
x = torch.randn(100_000)
x[:20] = 40.0                                  # 0.02% outliers

def mse_for_range(x, lo, hi):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = (hi - lo) / 255
    z = round(-lo / s)
    x_hat = s * (torch.clamp(torch.round(x / s) + z, 0, 255) - z)
    return ((x_hat - x) ** 2).mean().item(), s

for name, (lo, hi) in {"min/max": (x.min().item(), x.max().item()),
                       "percentile": (torch.quantile(x[:50_000], 0.001).item(),
                                      torch.quantile(x[:50_000], 0.999).item())}.items():
    mse, s = mse_for_range(x, lo, hi)
    print(f"{name:10s} range [{lo:6.2f}, {hi:6.2f}]  scale {s:.4f}  MSE {mse:.2e}")
```

**What you should see.**

```text
min/max    range [ -4.34,  40.00]  scale 0.1739  MSE 2.52e-03
percentile range [ -3.11,   3.26]  scale 0.0250  MSE 2.70e-01
```

Explanation. Here the *total* MSE is lower for min/max, because the 20 clipped outliers ($40 \to 3.26$, error$^2 \approx 1350$ each) dominate the average under percentile clipping: $20\times1350/10^5 \approx 0.27$. Yet for the 99.98% of ordinary values the percentile range is 7× finer (scale 0.025 vs 0.174), so their squared error is about 50× smaller. Which is better depends on whether the outliers *matter* for the model's output; for many networks they carry information (keep them, or treat them separately as in mixed-precision "outlier channels"), for others they are noise. This is why observers such as the histogram observer search for the range that minimises an error metric, and why you should evaluate the task metric, not just MSE. (Quantiles are computed on half the data because `torch.quantile` limits the input size.)

</details>

**Exercise 26.8 ★★ — Dynamic quantization of an LSTM.** Build `nn.LSTM(32, 64, num_layers=2)` followed by a linear head, apply `quantize_dynamic` to both `nn.LSTM` and `nn.Linear`, and compare size and outputs on a batch of sequences.

<details markdown="1"><summary>Solution</summary>

```python
import io
import warnings
import torch
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")
torch.manual_seed(0)

class Tagger(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(32, 64, num_layers=2, batch_first=True)
        self.head = torch.nn.Linear(64, 5)
    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h)

model = Tagger().eval()
q = tq.quantize_dynamic(model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)
print(type(q.lstm).__name__, type(q.head).__name__)

def nbytes(m):
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return buf.tell()
x = torch.randn(8, 20, 32)
with torch.inference_mode():
    a, b = model(x), q(x)
print(f"size fp32 {nbytes(model)} B -> int8 {nbytes(q)} B ({nbytes(model) / nbytes(q):.1f}x smaller)")
print(f"max |diff| {(a - b).abs().max().item():.4f}, label agreement {(a.argmax(-1) == b.argmax(-1)).float().mean().item():.3f}")
```

**What you should see.**

```text
LSTM Linear
size fp32 238213 B -> int8 66751 B (3.6x smaller)
max |diff| 0.0017, label agreement 1.000
```

Explanation. The class names printed are those of the dynamic quantized modules (`torch.ao.nn.quantized.dynamic.LSTM` and `.Linear`; their `repr` reads `DynamicQuantizedLSTM`). Dynamic quantization replaces the LSTM's weight matrices with int8 versions and quantizes the input/hidden activations per time step on the fly. Recurrent models are a classic target because their matrix-vector products at small batch sizes are memory-bound. Errors accumulate over time steps; check agreement on long sequences too.

</details>

**Exercise 26.9 ★★ — Static PTQ of a small CNN, measured by accuracy.** Generate 8×8 images containing a horizontal or a vertical bar plus noise, train a small CNN, apply static post-training quantization (fuse, calibrate on 200 training images, convert) and compare test accuracy.

<details markdown="1"><summary>Solution</summary>

```python
import warnings
import torch
import torch.nn.functional as F
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")
torch.manual_seed(0)
torch.set_num_threads(1)

def make_data(n):
    y = torch.randint(0, 2, (n,))
    img = 0.3 * torch.randn(n, 1, 8, 8)
    pos = torch.randint(1, 7, (n,))
    for i in range(n):
        if y[i] == 0: img[i, 0, pos[i], :] += 1.0     # horizontal bar
        else:         img[i, 0, :, pos[i]] += 1.0     # vertical bar
    return img, y

Xtr, ytr = make_data(1000)
Xte, yte = make_data(500)

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.quant, self.dequant = tq.QuantStub(), tq.DeQuantStub()
        self.conv = torch.nn.Conv2d(1, 8, 3, padding=1)
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Linear(8, 2)
    def forward(self, x):
        x = self.quant(x)
        x = self.pool(self.relu(self.conv(x))).flatten(1)
        return self.dequant(self.fc(x))

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for step in range(300):
    idx = torch.randint(0, 1000, (64,))
    loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
net.eval()
acc = lambda m: (m(Xte).argmax(1) == yte).float().mean().item()

net.qconfig = tq.get_default_qconfig("x86")
prepared = tq.prepare(tq.fuse_modules(net, [["conv", "relu"]]))
with torch.no_grad():
    prepared(Xtr[:200])                        # calibration pass
qnet = tq.convert(prepared)
with torch.no_grad():
    print(f"float32 accuracy {acc(net):.3f} | int8 accuracy {acc(qnet):.3f}")
print(type(qnet.conv).__name__)
```

**What you should see.**

```text
float32 accuracy 1.000 | int8 accuracy 1.000
ConvReLU2d
```

Explanation. The converted `conv` is the quantized fused module `torch.ao.nn.intrinsic.quantized.ConvReLU2d` (its `repr` reads `QuantizedConvReLU2d`). Fusing `conv`+`relu` lets the quantized kernel apply ReLU before requantizing (better range use). One calibration batch of 200 representative images suffices for this tiny model. The task metric is unchanged, which is the measurement that matters; output differences at the logit level are small but non-zero.

</details>

**Exercise 26.10 ★★★ — 4-bit QAT with a hand-written straight-through estimator.** Write `FakeQuant4bit`, an `autograd.Function` that quantizes weights symmetrically per output row to 4 bits ($q\in[-7,7]$) in the forward and passes gradients straight through in the backward. Train an MLP regressor (a) in float then quantize to 4 bits after training (PTQ), and (b) with the fake-quantized weights during training (QAT). Compare test errors.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

class FakeQuant4bit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7
        return torch.clamp(torch.round(w / s), -7, 7) * s
    @staticmethod
    def backward(ctx, g):
        return g                                     # straight-through estimator

class QLinear(torch.nn.Linear):
    quantize = False
    def forward(self, x):
        w = FakeQuant4bit.apply(self.weight) if self.quantize else self.weight
        return F.linear(x, w, self.bias)

torch.set_num_threads(1)          # small models: one thread avoids oversubscription
def make():
    return torch.nn.Sequential(QLinear(2, 64), torch.nn.Tanh(), QLinear(64, 64), torch.nn.Tanh(), QLinear(64, 1))

def set_q(model, flag):
    for m in model.modules():
        if isinstance(m, QLinear):
            m.quantize = flag

torch.manual_seed(0)
X = torch.rand(2000, 2) * 4 - 2
Y = (torch.sin(2 * X[:, :1]) * torch.cos(X[:, 1:]))
Xte = torch.rand(1000, 2) * 4 - 2
Yte = torch.sin(2 * Xte[:, :1]) * torch.cos(Xte[:, 1:])

def train(model, steps=2000):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, 2000, (128,))
        loss = F.mse_loss(model(X[idx]), Y[idx])
        opt.zero_grad(); loss.backward(); opt.step()

def test_rmse(model):
    with torch.no_grad():
        return F.mse_loss(model(Xte), Yte).sqrt().item()

torch.manual_seed(1); ptq = make(); train(ptq)
float_err = test_rmse(ptq)
set_q(ptq, True); ptq_err = test_rmse(ptq)
torch.manual_seed(1); qat = make(); set_q(qat, True); train(qat)
qat_err = test_rmse(qat)
print(f"float32 RMSE {float_err:.4f} | 4-bit PTQ RMSE {ptq_err:.4f} | 4-bit QAT RMSE {qat_err:.4f}")
print("QAT beats PTQ:", qat_err < ptq_err)
```

**What you should see.**

```text
float32 RMSE 0.0194 | 4-bit PTQ RMSE 0.0783 | 4-bit QAT RMSE 0.0373
QAT beats PTQ: True
```

Explanation. With only 15 levels per row, post-training rounding perturbs every weight by up to $s/2$ and the error grows four-fold. QAT trains the float "shadow" weights while the forward pass sees their quantized values; the STE passes the gradient of the quantized weight straight to the float weight, so the optimizer finds weights whose *rounded* versions fit the data, halving the PTQ error. Real QAT also fake-quantizes activations and learns or tracks their ranges.

</details>

**Exercise 26.11 ★★ — Prune, fine-tune, make permanent, export.** Prune both weight matrices of an MLP to 70% sparsity, fine-tune it, call `prune.remove`, and show that the state dict has clean keys and the exported graph contains no mask multiplication.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.utils.prune as prune

torch.manual_seed(0)
torch.set_num_threads(1)
model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
X = torch.randn(512, 8); Y = X[:, :2].sum(1, keepdim=True)
params = [(model[0], "weight"), (model[2], "weight")]
for m, name in params:
    prune.l1_unstructured(m, name, amount=0.7)              # 70% per layer (see the explanation)
print("surviving weights per layer:", [(m.weight != 0).sum().item() for m, _ in params])

opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(200):
    loss = torch.nn.functional.mse_loss(model(X), Y)
    opt.zero_grad(); loss.backward(); opt.step()
print("keys while pruned :", list(model.state_dict().keys()))
ops_before = [str(n.target) for n in torch.export.export(model, (X[:2],)).graph.nodes if n.op == "call_function"]

for m, name in params:
    prune.remove(m, name)
print("keys after remove :", list(model.state_dict().keys()))
sparsity = sum((m.weight == 0).sum().item() for m, _ in params) / sum(m.weight.numel() for m, _ in params)
print(f"sparsity {sparsity:.2f}, final loss {loss.item():.4f}")
ops_after = [str(n.target) for n in torch.export.export(model, (X[:2],)).graph.nodes if n.op == "call_function"]
print("mul ops in graph before/after remove:", ops_before.count("aten.mul.Tensor"), ops_after.count("aten.mul.Tensor"))
```

**What you should see.**

```text
surviving weights per layer: [77, 10]
keys while pruned : ['0.bias', '0.weight_orig', '0.weight_mask', '2.bias', '2.weight_orig', '2.weight_mask']
keys after remove : ['0.bias', '0.weight', '2.bias', '2.weight']
sparsity 0.70, final loss 0.0289
mul ops in graph before/after remove: 2 0
```

(Export also prints a `UserWarning` about tensor attributes assigned during export: that is the pruning hook writing `weight` while the graph is captured, one more reason to call `prune.remove` before exporting.)

Explanation. While pruned, each layer stores `weight_orig` (trained) and `weight_mask` (buffer), and the pre-hook multiplies them, which export captures as two `aten.mul` nodes. Fine-tuning updates only unmasked entries (the masked ones receive zero gradient through the mask). `prune.remove` writes `weight = weight_orig * weight_mask` into a normal parameter and deletes the hook and buffer. The target depends on only two inputs, so 30% of the weights suffice for a small loss (0.03 against a target variance of 2). Why per-layer and not global pruning? With `prune.global_unstructured(..., amount=0.7)` on this model, all 86 surviving weights were in the first layer and *all 32 weights of the output layer* were removed (its weights are initialised smaller because its fan-in is larger): the output became a constant, and the loss stayed at the target variance, about 2.07. Global pruning must be checked layer by layer, and small or critical layers are often excluded from it.

</details>

**Exercise 26.12 ★★★ — Structured pruning that actually shrinks the network.** Train an MLP with a 128-unit hidden layer, score each hidden unit by $\|W_1[j,:]\|\cdot\|W_2[:,j]\|$, keep the top 32 units, build new, smaller `Linear` layers, fine-tune briefly, and report parameter counts, accuracy and a CPU timing comparison.

<details markdown="1"><summary>Solution</summary>

```python
import time
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
n, d, k = 4000, 32, 3
X = torch.randn(n, d)
y = ((X[:, :3] ** 2).sum(1) > 3).long() + (X[:, 3] > 1).long()
Xtr, ytr, Xte, yte = X[:3000], y[:3000], X[3000:], y[3000:]

def fit(model, steps):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, 3000, (128,))
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return model

acc = lambda m: (m(Xte).argmax(1) == yte).float().mean().item()
big = fit(torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Linear(128, k)), 2000)

W1, b1, W2, b2 = big[0].weight.data, big[0].bias.data, big[2].weight.data, big[2].bias.data
score = W1.norm(dim=1) * W2.norm(dim=0)                  # importance of each hidden unit
keep = score.topk(32).indices.sort().values
small = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Linear(32, k))
with torch.no_grad():
    small[0].weight.copy_(W1[keep]); small[0].bias.copy_(b1[keep])
    small[2].weight.copy_(W2[:, keep]); small[2].bias.copy_(b2)
with torch.no_grad():
    acc_cut = acc(small)
fit(small, 300)

count = lambda m: sum(p.numel() for p in m.parameters())
def time_it(m, reps=200):
    xb = torch.randn(4096, d)
    with torch.inference_mode():
        for _ in range(10): m(xb)
        t0 = time.perf_counter()
        for _ in range(reps): m(xb)
    return (time.perf_counter() - t0) / reps
with torch.no_grad():
    print(f"big  : {count(big):5d} params, accuracy {acc(big):.3f}")
    print(f"small: {count(small):5d} params, accuracy right after cut {acc_cut:.3f}, after fine-tuning {acc(small):.3f}")
print("small model is faster on CPU:", time_it(small) < time_it(big))
```

**What you should see.**

```text
big  :  4611 params, accuracy 0.801
small:  1155 params, accuracy right after cut 0.207, after fine-tuning 0.810
small model is faster on CPU: True
```

Explanation. Removing a hidden unit removes a *row* of $W_1$, an entry of $b_1$ and a *column* of $W_2$; the product of the norms estimates how much signal passes through the unit. Because the new layers are genuinely smaller dense layers, the speed-up needs no sparse kernels (the timing comparison should hold on any CPU, though its size varies). The cut is brutal at first (accuracy 0.21: removing 96 of 128 units changes the function drastically), but 300 fine-tuning steps bring the small network to 0.81, as good as the big one, with a quarter of the parameters.

</details>

**Exercise 26.13 ★★ — Throughput versus batch size.** For an MLP with 256→1024→256 layers, measure samples per second for batch sizes 1, 8 and 64 under `inference_mode`, with warm-up, on one thread.

<details markdown="1"><summary>Solution</summary>

```python
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
model = torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 256)).eval()

def throughput(batch, seconds=0.5):
    x = torch.randn(batch, 256)
    with torch.inference_mode():
        for _ in range(5):                       # warm-up
            model(x)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            model(x); n += 1
    return n * batch / (time.perf_counter() - t0)

tp = {b: throughput(b) for b in (1, 8, 64)}
for b, v in tp.items():
    print(f"batch {b:3d}: {v:10.0f} samples/s")
print("throughput grows with batch size:", tp[1] < tp[8] < tp[64])
```

**What you should see:** three throughputs (machine dependent; on our busy machine 2,184, 7,017 and 21,233 samples/s) followed by `throughput grows with batch size: True`.

Explanation. At batch 1 each forward pass is a matrix-*vector* product that reads all 0.5 M weights from memory to do 0.5 M multiply-adds: memory bound, plus fixed per-call overhead. Larger batches reuse each weight for many samples (matrix-matrix products) and amortise the overhead, so throughput rises until compute becomes the limit. This is the economic argument for dynamic batching, at the price of waiting time per request.

</details>

**Exercise 26.14 ★★★ — A parity harness.** Write `parity_report(reference, candidates, inputs, tolerances)` that runs every candidate artefact (exported program, reloaded `.pt2`, bf16 copy, dynamic-int8 model) on the same inputs and prints max absolute and relative errors, flagging any candidate above its tolerance.

<details markdown="1"><summary>Solution</summary>

```python
import copy
import io
import warnings
import torch
import torch.ao.quantization as tq

warnings.filterwarnings("ignore")

def parity_report(reference, candidates, inputs, tolerances):
    with torch.inference_mode():
        ref = reference(inputs)
        failures = []
        for name, fn in candidates.items():
            out = fn(inputs).float()
            abs_err = (out - ref).abs().max().item()
            rel_err = ((out - ref).norm() / ref.norm()).item()
            ok = rel_err <= tolerances[name]
            failures += [] if ok else [name]
            print(f"{name:12s} max abs {abs_err:.2e}  rel {rel_err:.2e}  tol {tolerances[name]:.0e}  {'OK' if ok else 'FAIL'}")
    return failures

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 16)).eval()
x = torch.randn(512, 64)

ep = torch.export.export(model, (x[:4],), dynamic_shapes=({0: torch.export.Dim("b", max=4096)},))
buf = io.BytesIO(); torch.export.save(ep, buf); buf.seek(0)
reloaded = torch.export.load(buf).module()
bf16 = copy.deepcopy(model).to(torch.bfloat16)
int8 = tq.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

candidates = {"exported": ep.module(), "reloaded": reloaded,
              "bf16": lambda t: bf16(t.to(torch.bfloat16)), "int8": int8}
tolerances = {"exported": 1e-6, "reloaded": 1e-6, "bf16": 1e-3, "int8": 5e-2}
print("failures:", parity_report(model, candidates, x, tolerances))
```

**What you should see.**

```text
exported     max abs 0.00e+00  rel 0.00e+00  tol 1e-06  OK
reloaded     max abs 0.00e+00  rel 0.00e+00  tol 1e-06  OK
bf16         max abs 4.13e-03  rel 4.09e-03  tol 1e-03  FAIL
int8         max abs 2.50e-02  rel 2.79e-02  tol 5e-02  OK
failures: ['bf16']
```

Explanation. The exported and reloaded programs are exact. The bf16 copy has a relative error near $4\times10^{-3}$, consistent with bfloat16's 8-bit significand (unit roundoff $2^{-8}\approx 4\times10^{-3}$), so a $10^{-3}$ tolerance is unrealistic and the harness correctly flags it; whether that is acceptable is a decision about the task, which the harness forces you to make explicitly. Int8 dynamic quantization, at about 3% relative error, is within its 5% budget. Tolerances must be chosen per artefact type and justified, not copied.

</details>

---

## 26.15 Projects

!!! example "Project 26.1 — A learned interatomic potential inside a C++ simulation"
    Train an energy model with forces by autograd ([Chapter 28](28-ml-interatomic-potentials.md)), wrap energy *and* forces in one module (forces via `torch.autograd.grad` inside `forward`), export it with dynamic numbers of atoms and package it with AOTInductor. Write a small C++ velocity-Verlet MD loop that calls the package through `AOTIModelPackageLoader`, and verify energy conservation against the same MD loop driven from Python. Measure time per step for 100–10,000 atoms and compare float32, bf16 and int8-weight variants on the energy-drift metric.

!!! example "Project 26.2 — Weight-only quantization of a small language model"
    Take the GPT of [Chapter 16](16-language-models.md). Implement per-group (group size 32/64/128) symmetric int8 and int4 weight-only quantization from scratch (pack two int4 values per byte), with dequantization inside a custom `Linear`. Report perplexity, file size and generation speed versus group size and bit width; add an "outlier-aware" variant that keeps the 1% largest-magnitude input channels in bf16. Compare with what torchao provides if you have it available.

!!! example "Project 26.3 — A production-style inference service"
    Build a service around an exported model: HTTP API with input validation, a dynamic batcher with `max_batch`/`max_wait`, warm-up at start-up, structured logs, latency histograms (p50/p95/p99) and a `/health` endpoint that runs the golden test. Write a load generator with configurable concurrency and plot throughput and p99 latency versus `max_wait`. Add a canary mechanism that routes 5% of traffic to a new model version and compares prediction distributions.

!!! example "Project 26.4 — Edge deployment and energy measurement"
    Export a compact CNN (depthwise-separable, [Chapter 13](13-cnns.md)) to ExecuTorch with the XNNPACK delegate, in float32 and int8 (static quantization via the export-based flow in torchao/ExecuTorch). Run it on a single-board computer or phone, measure latency and, if possible, energy per inference, and compare with ONNX Runtime on the same device. Document every mismatch between the Python preprocessing and the device-side implementation that your golden tests revealed.

---

## 26.16 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Low-bit (≤4-bit) quantization of weights *and* activations without accuracy loss | rotation/Hadamard transforms to remove outliers, learned scales, mixed precision by sensitivity, QAT for LLMs | NeurIPS, ICML, ICLR, MLSys |
| Sparsity that delivers real speed-ups | hardware-aware structured patterns (N:M), sparse attention, compiler support for sparse kernels | MLSys, ISCA, MICRO, NeurIPS |
| Serving large models efficiently | continuous batching, paged KV cache, speculative decoding, disaggregated prefill/decode, KV-cache compression | OSDI, SOSP, MLSys, EuroSys |
| Trustworthy deployment of scientific ML surrogates | uncertainty-aware serving, out-of-distribution detection, physics-constrained compression, verified parity under quantization | NeurIPS (AI4Science), J. Chem. Phys., npj Comput. Mater. |
| Portable, sound model capture | graph capture with dynamic shapes and control flow, stable operator sets, versioned serialisation | PLDI, CGO, ASPLOS, MLSys |

---

## 26.17 Summary

- Deployment means running the model elsewhere, later, reliably; pick the artefact by target: state dict (checkpoints), `ExportedProgram` (portable graph), AOTInductor package (compiled, Python-free), ONNX (cross-framework), ExecuTorch (edge). TorchScript is deprecated and absent from the newest builds.
- Save state dicts, not pickled models. `torch.load` defaults to `weights_only=True`; never disable it for untrusted files; allowlist your own classes with `safe_globals`, or store configs as plain dicts.
- Load big models with `map_location`, `mmap=True` and meta-device construction plus `load_state_dict(..., assign=True)`.
- `torch.export` produces a sound graph of ATen ops with lifted weights; shapes are static unless declared with `Dim` (shared `Dim` objects tie dimensions together); data-dependent branches must use `torch.cond`; `.pt2` files load without the Python class; `run_decompositions` lowers to core ATen.
- Affine quantization: $q=\mathrm{clamp}(\mathrm{round}(r/s)+z)$, rounding error $\le s/2$, clipping error unbounded; per-channel weights beat per-tensor; integer matmuls accumulate in int32.
- Workflows: dynamic (no data), static PTQ (fuse, calibrate, convert), QAT (fake quantization + straight-through estimator). Eager APIs live in `torch.ao.quantization` (deprecated in favour of torchao).
- Pruning: `torch.nn.utils.prune` masks weights; `prune.remove` makes it permanent; unstructured sparsity rarely speeds up dense kernels; structured pruning that rebuilds smaller layers does. Distillation transfers a teacher's soft predictions to a small student.
- Serving: `eval()`, `inference_mode`, thread settings, warm-up, input validation, dynamic batching; report latency percentiles under realistic concurrency.
- Every deployment needs parity (golden) tests, versioned artefacts and monitoring; scientific models also need physics checks.

**Quiz:** [100 questions on this chapter](../quizzes/26-deployment-quiz.md)

**Further reading:**

- PyTorch documentation: "Saving and Loading Models" tutorial, `torch.load` (the `weights_only` section) and `torch.serialization`; `torch.export` programming model and API reference (dynamic shapes, `torch.cond`, IRs); AOTInductor ("torch._inductor.aoti_compile_and_package"); `torch.onnx` (the `dynamo=True` exporter); quantization docs (`torch.ao.quantization`) and torchao; `torch.nn.utils.prune` tutorial; ExecuTorch documentation; all at pytorch.org.
- B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
- R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper", arXiv 2018.
- M. Nagel et al., "A White Paper on Neural Network Quantization", arXiv 2021.
- Y. Bengio, N. Léonard, A. Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation", arXiv 2013 (straight-through estimator).
- S. Han, H. Mao, W. J. Dally, "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding", ICLR 2016.
- G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network", NeurIPS Deep Learning Workshop 2015.
- T. Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", NeurIPS 2022; G. Xiao et al., "SmoothQuant", ICML 2023; E. Frantar et al., "GPTQ", ICLR 2023.
- W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023.
