# Chapter 12 — Debugging and profiling

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Follow a systematic workflow for a model that "does not learn": reproduce, reduce, check the data, check shapes, check the loss at initialization, overfit one batch, then scale up.
    2. Find shape bugs that do not raise errors (silent broadcasting, wrong reduction axes, `view` versus `permute`) with assertions, shape-tracing hooks and the batch-independence test.
    3. Locate the origin of NaNs and infinities in the forward and backward pass with finiteness checks, hooks and anomaly detection, and fix them with numerically safe formulations (log-sum-exp, the double-`where` trick, clamping).
    4. Inspect gradient flow: per-layer gradient norms, update-to-weight ratios, dead units, unused and frozen parameters, and verify gradients against finite differences.
    5. Measure performance correctly (warm-up, synchronization, `torch.utils.benchmark`) and read `torch.profiler` output to find the bottleneck of a training step, including data loading and Python overhead.
    6. Diagnose memory growth (graphs kept alive by stored tensors, hooks, caches, `retain_graph`) on CPU and GPU.
    7. Recognize and fix the most common *silent* bugs of PyTorch code, each from a minimal reproducer.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) and [Chapter 5](05-autograd-advanced.md) (autograd, hooks, `gradcheck`), [Chapter 7](07-nn-module.md) (module hooks), [Chapter 10](10-training-loop.md) (training loop), [Chapter 11](11-init-norm-regularization.md) (initialization and normalization).

---

Deep learning code fails quietly. A wrong axis in a softmax, a broadcast in a loss, a forgotten `eval()` or a label array shuffled separately from its inputs all produce a model that trains, prints decreasing losses and is wrong. Unlike a segmentation fault, these bugs are found only by *testing hypotheses*: you predict what a correct program would do in a situation you control, and check. This chapter collects those tests, the tools PyTorch offers for the harder cases (anomaly detection, hooks, the profiler) and a catalog of silent bugs with reproducers. Every code block is self-contained and calls `torch.set_num_threads(1)`, which is the fastest setting for the tiny models used here.

## 12.1 A debugging workflow

When a model does not learn, or learns worse than expected, resist the urge to tune hyperparameters. Work through the following steps, each of which either finds the bug or rules out a large class of causes.

1. **Make it reproducible.** Fix all seeds and use deterministic settings ([Chapter 10](10-training-loop.md)), so that a change in behavior is caused by your change.
2. **Reduce.** Shrink the dataset to a few batches, the model to a few layers, the run to a few seconds. Bugs survive reduction; noise does not.
3. **Look at the data.** Print shapes, dtypes, ranges, class balance; plot a few inputs with their labels *after* the full data pipeline (augmentation, normalization, collation). A large share of "model" bugs are data bugs.
4. **Check the loss at initialization.** For $K$ balanced classes the initial cross-entropy should be about $\log K$; for standardized regression targets the initial MSE should be about 1 (plus the variance of the initial predictions).
5. **Overfit one batch.** A correct model and loop can drive the loss on a single small batch close to zero. If it cannot, the bug is in the model, the loss or the optimizer step, not in generalization.
6. **Check gradients.** Every parameter that should learn has a non-zero, finite gradient of reasonable size; nothing that should be frozen is learning.
7. **Compare with a baseline.** A linear model, a known-good implementation, or the published number. Large gaps with a simple baseline indicate bugs, not "the need for a bigger model".
8. **Change one thing at a time** and keep a log of what you tried ([Chapter 10](10-training-loop.md), logging).

| Symptom | First suspects |
|---|---|
| Loss is NaN or inf | learning rate too high, `log(0)`, division by zero, `sqrt` at 0 in backward, fp16 overflow, bad input values (12.4–12.5) |
| Loss does not decrease at all | `zero_grad`/`step` missing or misplaced, parameters not in the optimizer, `requires_grad=False`, learning rate far too small, detached graph, labels misaligned with inputs |
| Loss decreases, but accuracy stays at chance | labels shuffled separately from inputs, wrong metric axis, softmax over the batch axis, evaluation in the wrong mode |
| Training good, validation bad from the first epoch | train/eval mode bugs (BatchNorm, dropout), different preprocessing for validation, leakage in the other direction |
| Loss decreases then explodes | learning rate or warmup, missing gradient clipping, unstable loss formulation, BatchNorm with tiny batches |
| Results change with batch size or worker count | statistics computed across the batch (a "batch-mixing" bug, 12.3), non-weighted metric averaging, worker seeding |
| Training is slow | data loading, per-step `.item()`/printing, Python loops over examples, unnecessary synchronization (12.8) |
| Memory grows every step | tensors with graphs stored in lists, hooks never removed, `retain_graph=True`, caches (12.9) |

## 12.2 Shape bugs

Shape errors that raise are easy. The dangerous ones are those that broadcasting turns into valid but wrong computations.

### Silent broadcasting in a loss

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
pred = torch.randn(4, 1)            # model output, shape (N, 1)
target = torch.randn(4)             # target, shape (N,)
diff = pred - target                # broadcasts to (4, 4)!
print("pred - target shape:", tuple(diff.shape))
wrong = nn.functional.mse_loss(pred, target)          # warns, then broadcasts
right = nn.functional.mse_loss(pred.squeeze(1), target)
print(f"wrong loss {wrong.item():.4f}   right loss {right.item():.4f}")
print(f"wrong loss equals mean over all pairs: {torch.allclose(wrong, ((pred - target[None, :]) ** 2).mean())}")
```

What you should see:

```text
pred - target shape: (4, 4)
wrong loss 2.8257   right loss 3.7137
wrong loss equals mean over all pairs: True
```

`(N, 1) - (N,)` broadcasts to `(N, N)`: every prediction is compared with every target. `mse_loss` emits a `UserWarning` ("Using a target size ... that is different to the input size ...") but continues, and the loss still decreases during training, because the network learns to predict the *mean* target. Treat that warning as an error: `python -W error::UserWarning` or `warnings.filterwarnings("error", ...)` turns it into an exception during development.

### Defensive shape assertions

Cheap assertions at module boundaries catch most shape bugs at their source. A small helper documents the expected layout too:

```python
import torch
from torch import nn
torch.set_num_threads(1)

def expect(t, *shape, name="tensor"):
    """Assert t.shape matches `shape`; use None for 'any size', and ints for fixed sizes."""
    if t.dim() != len(shape) or any(s is not None and s != d for s, d in zip(shape, t.shape)):
        raise ValueError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")
    return t

class Encoder(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.d_in, self.proj = d_in, nn.Linear(d_in, d_model)
    def forward(self, x):                           # x: (B, T, d_in)
        expect(x, None, None, self.d_in, name="Encoder input")
        h = self.proj(x)
        return expect(h, x.shape[0], x.shape[1], None, name="Encoder output")

enc = Encoder(8, 16)
print(enc(torch.randn(2, 5, 8)).shape)
try:
    enc(torch.randn(2, 8, 5))                       # time and feature axes swapped
except ValueError as e:
    print("caught:", e)
```

What you should see:

```text
torch.Size([2, 5, 16])
caught: Encoder input: expected shape (None, None, 8), got (2, 8, 5)
```

Assertions cost microseconds and are compiled away by nothing — if you need zero overhead in production, guard them with a module-level `DEBUG` flag. `torch.compile` ([Chapter 23](23-performance.md)) handles shape assertions on known shapes without graph breaks in most cases.

### Tracing shapes through a model with forward hooks

For an unfamiliar model, print every submodule's output shape with a forward hook ([Chapter 7](07-nn-module.md)). Remember to remove the hooks afterwards: the handles returned by `register_forward_hook` keep them alive otherwise.

```python
import torch
from torch import nn
torch.set_num_threads(1)

net = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(16, 10))

def shape_hook(name):
    def hook(module, inputs, output):
        print(f"{name:3s} {type(module).__name__:18s} {str(tuple(inputs[0].shape)):18s} -> {tuple(output.shape)}")
    return hook

handles = [m.register_forward_hook(shape_hook(n)) for n, m in net.named_children()]
net(torch.randn(2, 3, 32, 32))
for h in handles:
    h.remove()
print("hooks removed:", len(net[0]._forward_hooks) == 0)
```

What you should see:

```text
0   Conv2d             (2, 3, 32, 32)     -> (2, 8, 32, 32)
1   ReLU               (2, 8, 32, 32)     -> (2, 8, 32, 32)
2   MaxPool2d          (2, 8, 32, 32)     -> (2, 8, 16, 16)
3   Conv2d             (2, 8, 16, 16)     -> (2, 16, 16, 16)
4   ReLU               (2, 16, 16, 16)    -> (2, 16, 16, 16)
5   AdaptiveAvgPool2d  (2, 16, 16, 16)    -> (2, 16, 1, 1)
6   Flatten            (2, 16, 1, 1)      -> (2, 16)
7   Linear             (2, 16)            -> (2, 10)
hooks removed: True
```

### `view` versus `permute`, and the wrong reduction axis

`x.view(B, C, H*W)` and `x.permute(0, 2, 1)` both produce tensors of the "right" shape, but only `permute` moves data between axes. Reshaping a `(B, T, D)` tensor to `(B, D, T)` with `view`/`reshape` silently scrambles time and features. Similarly, `softmax(dim=0)` on a `(batch, classes)` tensor normalizes over the batch. Both errors leave every shape correct:

```python
import torch
torch.set_num_threads(1)

B, T, D = 2, 3, 4
x = torch.arange(B * T * D).view(B, T, D)
right = x.permute(0, 2, 1)          # (B, D, T): element [b, d, t] = x[b, t, d]
wrong = x.reshape(B, D, T)          # same shape, scrambled contents
print("same shape:", right.shape == wrong.shape, " same values:", torch.equal(right, wrong))
print("x[0, :, 0] (feature 0 over time):", x[0, :, 0].tolist())
print("right[0, 0]:", right[0, 0].tolist(), "  wrong[0, 0]:", wrong[0, 0].tolist())

logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
print("softmax over classes rows sum:", [round(v, 3) for v in logits.softmax(dim=1).sum(1).tolist()])
print("softmax over batch   rows sum:", [round(v, 3) for v in logits.softmax(dim=0).sum(1).tolist()])
```

What you should see:

```text
same shape: True  same values: False
x[0, :, 0] (feature 0 over time): [0, 4, 8]
right[0, 0]: [0, 4, 8]   wrong[0, 0]: [0, 1, 2]
softmax over classes rows sum: [1.0, 1.0, 1.0]
softmax over batch   rows sum: [0.755, 0.755, 0.489]
```

!!! tip "Write the layout down"
    Put the expected layout in a comment on every tensor-producing line (`# (B, T, D)`), name dimensions in `einsum` strings (`"btd,de->bte"`), and prefer negative axes (`dim=-1`) for feature dimensions so that adding a batch axis cannot shift them.

## 12.3 Sanity checks that catch most bugs

### The loss at initialization

With a reasonable initialization the logits are small, so softmax is close to uniform and the cross-entropy is close to $\log K$. A much larger initial loss means huge initial logits (bad init, unnormalized inputs, a missing normalization layer); a value much smaller than $\log K$ on balanced data means the labels leak into the inputs.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
K = 10
X, y = torch.randn(512, 20), torch.randint(0, K, (512,))
good = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, K))
with torch.no_grad():
    print(f"initial loss {nn.functional.cross_entropy(good(X), y).item():.3f}  vs log K = {math.log(K):.3f}")
    print(f"unnormalized inputs (x * 100): {nn.functional.cross_entropy(good(X * 100), y).item():.1f}")
```

What you should see:

```text
initial loss 2.332  vs log K = 2.303
unnormalized inputs (x * 100): 35.2
```

### Overfit a single batch

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X, y = torch.randn(64, 8), torch.randint(0, 10, (64,))        # one fixed batch, random labels
def overfit(model, steps=500, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

torch.manual_seed(1)
ok = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 10))
print(f"correct model: final loss {overfit(ok):.5f}")

class Buggy(nn.Module):                       # forgets to use the hidden layer's output
    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.Linear(8, 128), nn.Linear(128, 10)
        self.skip = nn.Linear(8, 10)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        return self.skip(x) + 0 * self.l2(h)   # bug: hidden path multiplied away
torch.manual_seed(1)
print(f"buggy model:   final loss {overfit(Buggy()):.5f}")
```

What you should see:

```text
correct model: final loss 0.00054
buggy model:   final loss 1.41593
```

Sixty-four random labels are easy to memorize for a 128-unit MLP; the buggy model only has a linear path from 8 inputs to 10 classes, which cannot separate 64 randomly labeled points, so its loss stalls far from zero. When even this test fails, the bug is in the model, the loss or the update, and no amount of data or tuning will fix it.

### The batch-independence test

In almost every model, the output for example $i$ must not depend on example $j\neq i$. A `view` that mixes the batch axis, a normalization over the wrong axis or a broadcasting error usually breaks this. Test it with gradients: backpropagate the output of one example and check that only that example's input receives a gradient (in eval mode, since BatchNorm legitimately mixes examples in train mode).

```python
import torch
from torch import nn
torch.set_num_threads(1)

class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 3))
    def forward(self, x):                    # x: (B, T, 6) -> (B, 3)
        return self.net(x).mean(1)

class Mixing(Good):
    def forward(self, x):
        B, T, F = x.shape
        h = self.net(x.reshape(T, B, F))     # bug: reshape instead of transpose mixes the batch
        return h.mean(0)

def batch_leak(model, B=4, T=5, i=2):
    model.eval()
    x = torch.randn(B, T, 6, requires_grad=True)
    model(x)[i].sum().backward()
    g = x.grad.abs().sum((1, 2))
    return [j for j in range(B) if j != i and g[j] > 0]

torch.manual_seed(0)
print("good model, other examples with gradient:  ", batch_leak(Good()))
print("mixing model, other examples with gradient:", batch_leak(Mixing()))
```

What you should see:

```text
good model, other examples with gradient:   []
mixing model, other examples with gradient: [0, 1, 3]
```

The buggy model's output for example 2 depends on other examples: the reshape interleaved batch and time. This single test catches a whole class of bugs that leave every shape correct and every loss finite.

## 12.4 NaN and Inf hunting

Non-finite values propagate: one `inf` in a forward pass becomes `nan` after `inf - inf` or `0 * inf`, and one NaN gradient poisons every parameter it reaches through the optimizer. The common sources are:

| Source | Example | Remedy |
|---|---|---|
| `log` of 0 or of a negative number | `torch.log(p)` with `p = softmax(...)` underflowing to 0 | work in log space: `log_softmax`, `logsumexp`, `F.cross_entropy` on logits, `clamp_min(eps)` |
| `exp` overflow | `torch.exp(100.0)` is `inf` in float32 | subtract the max (log-sum-exp trick), use `softplus` |
| division by zero | normalizing a zero vector | `x / x.norm().clamp_min(eps)`, `F.normalize` |
| derivative singularities | $\frac{d}{dx}\sqrt{x}$ at 0 is $\infty$; $\frac{d}{dx}\|x\|$ at 0 | add `eps` inside, or the double-`where` trick |
| reduced precision overflow | float16 max is 65504 | bf16, loss scaling, keep reductions in fp32 ([Chapter 23](23-performance.md)) |
| learning rate too large | parameters grow until activations overflow | lower LR, warmup, clipping |
| bad data | NaN in an input file | check data once with `torch.isfinite(x).all()` |

```python
import torch
torch.set_num_threads(1)

print("log(0) =", torch.log(torch.tensor(0.0)).item(), "  exp(100) =", torch.exp(torch.tensor(100.0)).item())
print("float16(70000) =", torch.tensor(70000.0).half().item(), "  float16(1e-8) =", torch.tensor(1e-8).half().item())

logits = torch.tensor([1000.0, 0.0])
naive = torch.log(torch.exp(logits) / torch.exp(logits).sum())
stable = torch.log_softmax(logits, 0)
print("naive log-softmax :", naive.tolist())
print("stable log-softmax:", stable.tolist())

x = torch.zeros(3, requires_grad=True)
torch.sqrt(x).sum().backward()
print("d sqrt(x)/dx at 0:", x.grad.tolist())
```

What you should see:

```text
log(0) = -inf   exp(100) = inf
float16(70000) = inf   float16(1e-8) = 0.0
naive log-softmax : [nan, -inf]
stable log-softmax: [0.0, -1000.0]
d sqrt(x)/dx at 0: [inf, inf, inf]
```

### The `where` trap and the double-`where` trick

`torch.where(cond, a, b)` selects values in the forward pass, but the backward pass of *both* branches is evaluated everywhere and then multiplied by the mask. If the unselected branch has an infinite derivative, $0\times\infty=\mathrm{NaN}$ leaks into the gradient. The fix is to make the unselected branch harmless *before* the dangerous function sees it:

```python
import torch
torch.set_num_threads(1)

x = torch.tensor([0.0, 4.0], requires_grad=True)
y = torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))       # forward is fine ...
y.sum().backward()
print("single where:", "forward", y.tolist(), " grad", x.grad.tolist())   # ... gradient is NaN

x.grad = None
safe_x = torch.where(x > 0, x, torch.ones_like(x))               # 1st where: sanitize the input
y = torch.where(x > 0, torch.sqrt(safe_x), torch.zeros_like(x))  # 2nd where: select the output
y.sum().backward()
print("double where:", "forward", y.tolist(), " grad", x.grad.tolist())
```

What you should see:

```text
single where: forward [0.0, 2.0]  grad [nan, 0.25]
double where: forward [0.0, 2.0]  grad [0.0, 0.25]
```

This pattern appears constantly in scientific models: distances $\|r_i-r_j\|$ including the self-pair $i=j$, cutoff functions, $\log$ of a quantity that is zero on some entries, normalized vectors of zero length. Worked example 12.12.2 debugs exactly this in an interatomic-potential-style energy.

### Locating the first non-finite activation with hooks

When a NaN appears somewhere deep in a model, register a forward hook on every module that raises at the first non-finite output, naming the module:

```python
import torch
from torch import nn
torch.set_num_threads(1)

class LogLayer(nn.Module):              # a layer that produces -inf/NaN for non-positive inputs
    def forward(self, x):
        return torch.log(x)

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), LogLayer(), nn.Linear(8, 2))

def install_nan_hooks(model):
    handles = []
    for name, m in model.named_modules():
        def hook(mod, inp, out, name=name):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:
                if torch.is_tensor(o) and not torch.isfinite(o).all():
                    bad = (~torch.isfinite(o)).sum().item()
                    raise RuntimeError(f"non-finite output in '{name}' ({type(mod).__name__}): {bad} entries")
        handles.append(m.register_forward_hook(hook))
    return handles

handles = install_nan_hooks(net)
try:
    net(torch.randn(5, 4))
except RuntimeError as e:
    print(e)
for h in handles:
    h.remove()
```

What you should see:

```text
non-finite output in '2' (LogLayer): 23 entries
```

The hook fires on `'2'` (the `LogLayer`), not on the later `Linear` that would have propagated the infinities; ReLU produced exact zeros and `log(0) = -inf`. Because module hooks fire in execution order, the first hook that raises names the culprit.

!!! tip "A minimal NaN guard for training loops"
    Check `torch.isfinite(loss)` every step (it costs one tiny reduction; on GPU, check it every $k$ steps or at the logging interval to avoid synchronization). On the first non-finite loss: save the batch, the model and optimizer state, and the step number, then stop. Reproducing a NaN offline from a saved batch is much easier than catching it live.

## 12.5 Anomaly detection

For NaNs that originate in the **backward** pass, forward hooks do not help: the forward pass was finite. `torch.autograd.detect_anomaly()` (a context manager) or `torch.autograd.set_detect_anomaly(True)` (a global switch) makes autograd

1. record, for every operation in the forward pass, the Python stack trace that created it, and
2. check the output of every backward function for NaN, raising an error that names the backward function and prints the forward trace.

```python
import torch
torch.set_num_threads(1)

x = torch.tensor([0.0, 1.0], requires_grad=True)
with torch.autograd.detect_anomaly():
    try:
        y = torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x)).sum()
        y.backward()
    except RuntimeError as e:
        print("RuntimeError:", e)
print("anomaly mode still on after the block:", torch.is_anomaly_enabled())
```

What you should see:

```text
RuntimeError: Function 'SqrtBackward0' returned nan values in its 0th output.
anomaly mode still on after the block: False
```

PyTorch also prints a `UserWarning` to standard error containing the traceback of the forward call (`torch.sqrt(x)` on our line), which is the actual information you need. Two caveats:

* Anomaly mode only raises on **NaN**, not on `inf`: a plain `torch.sqrt(x).sum().backward()` at $x=0$ produces infinite gradients silently. Check `torch.isfinite(p.grad).all()` for each parameter if you suspect infinities.
* It is **slow** (stack traces for every operation, a check after every backward node). Enable it only while reproducing a known failure on a small input, never for full training runs.

## 12.6 Inspecting gradient flow

A model can be correct and still train badly because gradients do not reach some layers, or reach them at the wrong scale. Four inexpensive diagnostics:

1. **Per-layer gradient norms** after `backward()`: vanishing (tiny norms in early layers), exploding (huge norms), or exactly zero (disconnected parameters).
2. **Update-to-weight ratio** $\|\Delta\theta\|/\|\theta\|$ per parameter tensor after `optimizer.step()`. Around $10^{-3}$ per step is a common healthy range for SGD/Adam; $10^{-1}$ means the layer is being rewritten each step, $10^{-6}$ means it is effectively frozen.
3. **Activation statistics**: mean, standard deviation, fraction of exact zeros after ReLU (dead units), fraction saturated after tanh/sigmoid.
4. **Parameters without gradient**: `p.grad is None` after `backward()` means the parameter did not participate in the loss (unused branch, detached path, `requires_grad=False`) — or that it is not even in the optimizer.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
model.add_module("unused", nn.Linear(64, 64))                 # registered but never called in forward
model[0].bias.requires_grad_(False)                           # accidentally frozen
opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)

class Seq(nn.Module):                                         # forward that skips the 'unused' layer
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        for i in range(5):
            x = self.m[i](x)
        return x
net = Seq(model)
X, y = torch.randn(256, 10), torch.randn(256, 1)

dead = {}
handles = [model[i].register_forward_hook(lambda m, i_, o, k=i: dead.__setitem__(k, (o == 0).float().mean().item()))
           for i in (1, 3)]
before = {n: p.detach().clone() for n, p in model.named_parameters()}
loss = nn.functional.mse_loss(net(X), y)
opt.zero_grad(); loss.backward(); opt.step()
for h in handles:
    h.remove()

print(f"{'parameter':14s} {'requires_grad':>13s} {'grad norm':>10s} {'update/weight':>14s}")
for n, p in model.named_parameters():
    g = "None" if p.grad is None else f"{p.grad.norm().item():.2e}"
    ratio = ((p.detach() - before[n]).norm() / before[n].norm()).item()
    print(f"{n:14s} {str(p.requires_grad):>13s} {g:>10s} {ratio:14.2e}")
print("fraction of dead ReLU outputs:", {k: round(v, 3) for k, v in dead.items()})
```

What you should see:

```text
parameter      requires_grad  grad norm  update/weight
0.weight                True   8.64e-02       5.39e-03
0.bias                 False       None       0.00e+00
2.weight                True   2.83e-01       1.39e-02
2.bias                  True   9.81e-02       1.33e-02
4.weight                True   3.24e-01       1.30e-02
4.bias                  True   2.50e-01       2.35e-02
unused.weight           True       None       0.00e+00
unused.bias             True       None       0.00e+00
fraction of dead ReLU outputs: {1: 0.496, 3: 0.505}
```

Read the table row by row: the trainable layers have finite gradients and update ratios around $10^{-2}$ (Adam's first step moves every weight by about the learning rate, $10^{-3}$, and these weights are of order $0.1$; the first layer's ratio is smaller because its inputs have 10 features and its weights are larger); `0.bias` has `requires_grad=False` and no gradient; `unused.*` have no gradient because the forward never calls them. About half of the ReLU outputs are zero at initialization, as expected for symmetric pre-activations; a fraction close to 1 would indicate dead units.

!!! warning "Unused parameters and frozen layers are silent"
    PyTorch does not warn when a parameter receives no gradient. In distributed training, DDP *does* complain ("Expected to have finished reduction ... parameters that were not used"), and `find_unused_parameters=True` hides the symptom at a cost ([Chapter 24](24-distributed-training.md)). Print the list of parameters with `p.grad is None` after the first backward of every new model.

### Gradient norms per layer over training

Logging the per-layer gradient norm over the first steps makes vanishing or exploding gradients visible immediately. Here we compare a deep sigmoid MLP (whose gradients vanish towards the input) with the same network using ReLU and Kaiming initialization ([Chapter 11](11-init-norm-regularization.md)):

```python
import torch
from torch import nn
torch.set_num_threads(1)

def deep(act, init):
    layers = []
    for i in range(8):
        lin = nn.Linear(32, 32)
        if init:
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu"); nn.init.zeros_(lin.bias)
        layers += [lin, act()]
    return nn.Sequential(*layers, nn.Linear(32, 1))

torch.manual_seed(0)
X, y = torch.randn(256, 32), torch.randn(256, 1)
for name, model in [("sigmoid, default init", deep(nn.Sigmoid, False)), ("relu, kaiming init", deep(nn.ReLU, True))]:
    nn.functional.mse_loss(model(X), y).backward()
    norms = [model[2 * i].weight.grad.norm().item() for i in range(8)]
    print(f"{name:22s} grad norm layer 1 {norms[0]:.1e} ... layer 8 {norms[-1]:.1e}   ratio {norms[0] / norms[-1]:.1e}")
```

What you should see:

```text
sigmoid, default init  grad norm layer 1 4.9e-08 ... layer 8 8.6e-02   ratio 5.7e-07
relu, kaiming init     grad norm layer 1 1.6e-01 ... layer 8 1.1e-01   ratio 1.5e+00
```

With sigmoids ($\sigma'\le1/4$) and default initialization the first layer receives a gradient several orders of magnitude smaller than the last one; with ReLU and Kaiming initialization the gradient norms are of comparable size across depth.

## 12.7 Verifying gradients

When you write a custom loss, a custom `autograd.Function` ([Chapter 5](05-autograd-advanced.md)) or a hand-derived update, compare its gradient against finite differences. `torch.autograd.gradcheck` does this for every input element in double precision; for a quick check of a scalar loss with respect to a few parameters, a central difference along a random direction $v$ is enough:
$$
\frac{\mathcal L(\theta+hv)-\mathcal L(\theta-hv)}{2h}\approx\nabla\mathcal L(\theta)\cdot v,\qquad\text{error }O(h^2).
$$

```python
import torch
torch.set_num_threads(1)

def directional_check(loss_fn, params, h=1e-6, seed=0):
    g = torch.Generator().manual_seed(seed)
    vs = [torch.randn(p.shape, generator=g, dtype=p.dtype) for p in params]
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params)
    analytic = sum((gr * v).sum() for gr, v in zip(grads, vs)).item()
    with torch.no_grad():
        for p, v in zip(params, vs): p.add_(h * v)
        lp = loss_fn().item()
        for p, v in zip(params, vs): p.sub_(2 * h * v)
        lm = loss_fn().item()
        for p, v in zip(params, vs): p.add_(h * v)          # restore
    numeric = (lp - lm) / (2 * h)
    return analytic, numeric

torch.manual_seed(0)
W = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
x = torch.randn(20, 3, dtype=torch.float64)
t = torch.randn(20, 5, dtype=torch.float64)

def huber_like(z, delta=0.5):                     # a hand-written robust loss
    a = z.abs()
    return torch.where(a < delta, 0.5 * z ** 2, delta * (a - 0.5 * delta)).mean()

a, n = directional_check(lambda: huber_like(x @ W.T - t), [W])
print(f"analytic {a:.10f}  numeric {n:.10f}  rel. error {abs(a - n) / abs(n):.1e}")
print("gradcheck:", torch.autograd.gradcheck(lambda w: huber_like(x @ w.T - t), (W,)))
```

What you should see:

```text
analytic 0.5721901434  numeric 0.5721901434  rel. error 5.5e-11
gradcheck: True
```

In float64 the two agree to about $10^{-9}$ relative error. In float32 use $h\approx10^{-3}$ and expect only 3–4 matching digits. A disagreement of more than a few percent means a genuine bug — or a kink of the function exactly at the evaluation point (`abs`, `relu`, `max`), which is why checks should use random points.

## 12.8 Profiling and benchmarking

### Measuring time correctly

Three rules for timing PyTorch code:

1. **Warm up.** The first calls include one-off costs: memory allocation, kernel selection, lazy initialization, `torch.compile` compilation.
2. **Synchronize** before reading the clock on a GPU: CUDA kernels are asynchronous, so `time.perf_counter()` around a GPU operation measures only the launch. Call `torch.cuda.synchronize()` before both clock reads, or use CUDA events.
3. **Repeat** and report a robust statistic (median, interquartile range), since timings are noisy, especially on shared machines.

`torch.utils.benchmark.Timer` does warm-up, repetition, thread control and CUDA synchronization for you:

```python
import torch
import torch.utils.benchmark as benchmark
torch.set_num_threads(1)

torch.manual_seed(0)
x = torch.randn(256, 256)
w = torch.randn(256, 256)

def loop_matmul(x, w):                     # a deliberately slow Python loop over rows
    return torch.stack([row @ w for row in x])

t_vec = benchmark.Timer(stmt="x @ w", globals={"x": x, "w": w}, num_threads=1, label="matmul", sub_label="vectorized")
t_loop = benchmark.Timer(stmt="loop_matmul(x, w)", globals={"x": x, "w": w, "loop_matmul": loop_matmul},
                         num_threads=1, label="matmul", sub_label="python loop")
m_vec, m_loop = t_vec.blocked_autorange(min_run_time=0.3), t_loop.blocked_autorange(min_run_time=0.3)
print("same result:", torch.allclose(x @ w, loop_matmul(x, w), atol=1e-4))
print(f"python loop is {m_loop.median / m_vec.median:.0f}x slower than the vectorized matmul")
```

What you should see: `same result: True`, followed by a slowdown factor for the Python loop that typically lies between 5× and 50× depending on the machine (the timings themselves vary from run to run, which is why we print only the ratio). `blocked_autorange` runs the statement in blocks until at least `min_run_time` seconds have been measured; the returned `Measurement` holds `median`, `mean`, `iqr` and pretty-prints itself. On a GPU the timer synchronizes automatically.

```python
# gpu-only
import torch
x = torch.randn(4096, 4096, device="cuda")
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for _ in range(3):                         # warm-up
    x @ x
torch.cuda.synchronize()
start.record()
for _ in range(10):
    x @ x
end.record()
torch.cuda.synchronize()                   # wait until 'end' has actually happened
print(f"{start.elapsed_time(end) / 10:.2f} ms per matmul")
```

### `torch.profiler`

The profiler records every operator call (and, on GPU, every kernel), with CPU/GPU time, input shapes, memory and optionally Python stack traces. `record_function` adds your own labeled ranges. The summary table aggregates by operator:

```python
import torch
from torch import nn
from torch.profiler import profile, record_function, ProfilerActivity
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512), nn.LayerNorm(512))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x, y = torch.randn(128, 512), torch.randn(128, 512)

with profile(activities=[ProfilerActivity.CPU], record_shapes=True, profile_memory=True) as prof:
    for _ in range(3):
        with record_function("forward"):
            loss = nn.functional.mse_loss(model(x), y)
        with record_function("backward"):
            opt.zero_grad(); loss.backward()
        with record_function("optimizer"):
            opt.step()

table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=8)
print(table.splitlines()[1])                     # column headers
events = {e.key: e for e in prof.key_averages()}
for name in ("forward", "backward", "optimizer", "aten::addmm", "aten::mm"):
    if name in events:
        print(f"{name:12s} calls {events[name].count:3d}")
print("matmul-type ops dominate:", any(k in events for k in ("aten::addmm", "aten::mm")))
```

What you should see: the header line of the table (`Name  Self CPU %  Self CPU  CPU total %  CPU total  CPU time avg  CPU Mem  Self CPU Mem  # of Calls`), then the call counts — `forward`, `backward` and `optimizer` 3 calls each (one per iteration) and the matrix-multiply operators `aten::addmm`/`aten::mm` called several times per iteration — and finally `matmul-type ops dominate: True`. Printing the full `table` (do it yourself) shows the times; they vary between machines and runs. How to read the table:

* **Self CPU** is time spent in the operator itself; **CPU total** includes its children. Sort by self time to find the operators that do the work, by total time to find expensive *regions* (your `record_function` labels).
* **CPU Mem / Self CPU Mem** (with `profile_memory=True`) are memory allocated (positive) and freed (negative) by each operator.
* `group_by_input_shape=True` in `key_averages` separates calls of the same operator with different shapes — useful to spot an unexpectedly large matmul.
* With `with_stack=True` and `group_by_stack_n=5`, each row is attributed to the Python lines that called it.

For long runs, profile a few steps only, using a schedule, and export a trace viewable in Perfetto (`ui.perfetto.dev`) or `chrome://tracing`:

```python
import os, tempfile
import torch
from torch import nn
from torch.profiler import profile, schedule, ProfilerActivity
torch.set_num_threads(1)

model = nn.Linear(256, 256)
x = torch.randn(64, 256)
outdir = tempfile.mkdtemp()
def on_ready(p):
    p.export_chrome_trace(os.path.join(outdir, f"trace_step{p.step_num}.json"))

sched = schedule(wait=1, warmup=1, active=2, repeat=1)   # skip 1 step, warm up 1, record 2
with profile(activities=[ProfilerActivity.CPU], schedule=sched, on_trace_ready=on_ready) as prof:
    for step in range(6):
        model(x).sum().backward()
        prof.step()                                       # tell the profiler a step has ended
print(sorted(os.listdir(outdir)))
```

What you should see:

```text
['trace_step4.json']
```

The trace is written once, after the two active steps (the step number in the file name is the profiler's step counter when the trace became ready). On GPU, add `ProfilerActivity.CUDA` to see kernels on a timeline; gaps between kernels are where the GPU waits for the CPU (Python overhead, data loading, synchronization).

### Is the data loader the bottleneck?

Time how long the training loop waits for the next batch versus how long it computes. If waiting dominates, more workers, pinned memory, prefetching or cheaper transforms help ([Chapter 9](09-data-pipelines.md)); a faster model does not.

```python
import time
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
torch.set_num_threads(1)

class SlowDataset(Dataset):
    def __len__(self):
        return 256
    def __getitem__(self, i):
        time.sleep(0.002)                      # e.g. decoding a file or running augmentation
        return torch.randn(64), torch.randn(1)

model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.01)
wait = compute = 0.0
t0 = time.perf_counter()
for xb, yb in DataLoader(SlowDataset(), batch_size=32):
    t1 = time.perf_counter(); wait += t1 - t0
    opt.zero_grad(); nn.functional.mse_loss(model(xb), yb).backward(); opt.step()
    t0 = time.perf_counter(); compute += t0 - t1
print(f"waiting for data: {wait / (wait + compute):.0%} of the loop time")
```

What you should see: a single line reporting that waiting for data takes most of the loop time (typically more than 80 %, the exact share depends on the machine). With `num_workers > 0` the waiting share drops because batches are prepared in parallel processes while the model computes.

!!! warning "Profiling pitfalls"
    * Profiling the first iteration measures warm-up, not steady state.
    * On GPU, timings taken without synchronization measure kernel *launch*, and a later `.item()` absorbs all the queued work — the "slow line" moves to wherever the sync happens.
    * The profiler adds overhead, especially with `record_shapes`, `profile_memory` and `with_stack`; compare variants under the same profiler settings, and confirm final speedups with `torch.utils.benchmark`.
    * `cProfile` (`python -m cProfile -s cumtime train.py`) is the right tool for Python-side overhead (data preparation, logging, metric code), which the PyTorch profiler shows only as gaps.

## 12.9 Memory problems

### The classic leak: keeping the graph alive

Every tensor that has a `grad_fn` holds the autograd graph that produced it, and the graph holds the activations saved for backward. Storing such tensors across iterations — `total_loss += loss`, `history.append(loss)`, `outputs.append(model(x))` during training — keeps every step's graph alive. On GPU this ends in an out-of-memory error after some hundreds of steps; on CPU, in swapping.

```python
import gc
import torch
from torch import nn
torch.set_num_threads(1)

def rss_mb():
    with open("/proc/self/statm") as f:               # Linux: resident pages
        return int(f.read().split()[1]) * 4096 / 2 ** 20

def graph_size(t):
    seen, stack = set(), [t.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        stack.extend(f for f, _ in fn.next_functions)
    return len(seen)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 1))
x = torch.randn(256, 512)
for mode in ("fixed", "leaky"):
    gc.collect()
    start, total = rss_mb(), 0.0
    for step in range(30):
        loss = model(x).pow(2).mean()          # no backward: e.g. a validation loop without no_grad
        total = total + (loss if mode == "leaky" else loss.item())
    grown = rss_mb() - start
    nodes = graph_size(total) if torch.is_tensor(total) else 0
    print(f"{mode}: resident memory grew by more than 40 MB: {grown > 40};  graph nodes reachable from 'total': {nodes}")
    del total
```

What you should see:

```text
fixed: resident memory grew by more than 40 MB: False;  graph nodes reachable from 'total': 0
leaky: resident memory grew by more than 40 MB: True;  graph nodes reachable from 'total': 244
```

In the leaky version `total` is a tensor whose graph reaches all 30 forward passes, each holding at least one `(256, 2048)` activation (2 MB) saved for backward, so resident memory grows by roughly 60–120 MB (the exact number depends on the allocator, which is why we only print a threshold); with `loss.item()` (or `loss.detach()`) nothing survives an iteration. The graph-node count — 244 nodes, about 8 per forward pass — is a reliable, platform-independent way to see the problem.

### Other sources of memory growth

* **`retain_graph=True`** used to "fix" a "Trying to backward through the graph a second time" error keeps graphs alive; usually the real fix is to recompute the forward pass or to `detach()` the part that should not be differentiated twice.
* **Hooks** that store activations (`self.cache.append(out)`) and handles that are never removed.
* **Caches and attributes** on modules (`self.last_attention = attn` without `detach()`).
* **Closures and exceptions**: an exception traceback references the frames that hold large tensors; in an interactive session, `sys.last_traceback` keeps them alive.
* **Data-loader workers**: Python lists of many Python objects in a `Dataset` are copied page by page into each worker as reference counts change ("copy-on-read"); store large data in NumPy arrays or tensors instead ([Chapter 9](09-data-pipelines.md)).
* **Fragmentation and caching on GPU**: PyTorch's caching allocator keeps freed blocks for reuse, so `nvidia-smi` shows reserved, not used, memory. Use the CUDA memory API to see the truth.

```python
# gpu-only
import torch
torch.cuda.reset_peak_memory_stats()
# ... run one training step ...
print(f"allocated now   {torch.cuda.memory_allocated() / 2**20:.1f} MB")
print(f"peak allocated  {torch.cuda.max_memory_allocated() / 2**20:.1f} MB")
print(f"reserved (cache) {torch.cuda.memory_reserved() / 2**20:.1f} MB")
print(torch.cuda.memory_summary(abbreviated=True))
# Record allocation history and dump a snapshot for https://pytorch.org/memory_viz
torch.cuda.memory._record_memory_history(max_entries=100000)
# ... run a few steps ...
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

The memory snapshot shows every live allocation with the Python stack that created it, which is the fastest way to find out *what* is holding memory at the peak. For reducing peak memory (activation checkpointing, mixed precision, smaller batches with accumulation), see [Chapter 23](23-performance.md) and [Chapter 10](10-training-loop.md).

## 12.10 A catalog of silent bugs

Each item below runs without an error and produces a plausible-looking but wrong result. The reproducers are deliberately tiny.

### Bug 1 — Softmax before `CrossEntropyLoss`

`nn.CrossEntropyLoss` expects **logits**; it applies `log_softmax` itself. Applying softmax first squashes the inputs into $[0,1]$, so the loss can never approach zero and gradients shrink.

```python
import torch
from torch import nn
torch.set_num_threads(1)

logits = torch.tensor([[8.0, 0.0, 0.0]])
y = torch.tensor([0])
print(f"correct (logits):        {nn.functional.cross_entropy(logits, y).item():.4f}")
print(f"bug (softmax first):     {nn.functional.cross_entropy(logits.softmax(1), y).item():.4f}")
print(f"best possible with bug:  {nn.functional.cross_entropy(torch.tensor([[1.0, 0.0, 0.0]]), y).item():.4f}")
```

What you should see:

```text
correct (logits):        0.0007
bug (softmax first):     0.5519
best possible with bug:  0.5514
```

Even a perfectly confident model has loss 0.5514 with the extra softmax (for $K=3$). The same bug exists for `BCEWithLogitsLoss` with a `sigmoid` applied first, and its mirror image is applying `nn.BCELoss` to raw logits (which raises if values leave $[0,1]$ — or silently misbehaves if they happen to lie inside).

### Bug 2 — Inputs and labels shuffled separately

```python
import torch
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(1000, 5)
y = (X[:, 0] > 0).long()
perm_x, perm_y = torch.randperm(1000), torch.randperm(1000)
X_bug, y_bug = X[perm_x], y[perm_y]                    # bug: two different permutations
perm = torch.randperm(1000)
X_ok, y_ok = X[perm], y[perm]                          # correct: one permutation for both
agree = lambda A, b: ((A[:, 0] > 0).long() == b).float().mean().item()
print(f"label consistency, correct shuffle: {agree(X_ok, y_ok):.3f}   buggy shuffle: {agree(X_bug, y_bug):.3f}")
```

What you should see:

```text
label consistency, correct shuffle: 1.000   buggy shuffle: 0.478
```

After the buggy shuffle the labels are independent of the inputs (agreement about 0.5): the model can only learn the class prior. Training loss still decreases a little (the prior), which makes the bug easy to miss. Prefer `TensorDataset` + `DataLoader(shuffle=True)`, which index inputs and labels together.

### Bug 3 — Parameters replaced after the optimizer was created

The optimizer holds references to the parameter tensors that existed when it was built. Replacing a submodule afterwards (a new head for fine-tuning, re-creating a layer to change its size) leaves the optimizer updating the *old*, now unused tensors.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
model[2] = nn.Linear(8, 3)                              # bug: new head after creating the optimizer
head_before = model[2].weight.detach().clone()
loss = nn.functional.cross_entropy(model(torch.randn(16, 4)), torch.randint(0, 3, (16,)))
opt.zero_grad(); loss.backward(); opt.step()
print("new head has a gradient:", model[2].weight.grad is not None)
print("new head was updated:   ", not torch.equal(head_before, model[2].weight))
in_opt = any(p is model[2].weight for g in opt.param_groups for p in g["params"])
print("new head is in the optimizer:", in_opt)
```

What you should see:

```text
new head has a gradient: True
new head was updated:    False
new head is in the optimizer: False
```

The new head receives gradients but is never updated. Build the optimizer after the final model structure (and after `.to(device)`), or add the new parameters with `opt.add_param_group`.

### Bug 4 — Non-symmetric losses with swapped arguments

`nn.KLDivLoss` expects `input` = **log**-probabilities of the model and `target` = probabilities (or log-probabilities with `log_target=True`); `F.binary_cross_entropy(input, target)` expects predictions first. Swapping arguments often still produces a number.

```python
import torch
import torch.nn.functional as F
torch.set_num_threads(1)

p = torch.tensor([[0.7, 0.2, 0.1]])                     # target distribution
q = torch.tensor([[0.5, 0.3, 0.2]])                     # model distribution
kl_true = (p * (p / q).log()).sum()
print(f"KL(p||q) by definition                 {kl_true.item():.4f}")
print(f"F.kl_div(q.log(), p, 'batchmean')      {F.kl_div(q.log(), p, reduction='batchmean').item():.4f}")
print(f"swapped: F.kl_div(p.log(), q, ...)     {F.kl_div(p.log(), q, reduction='batchmean').item():.4f}")
print(f"probabilities instead of log: F.kl_div(q, p) {F.kl_div(q, p, reduction='batchmean').item():.4f}")
```

What you should see:

```text
KL(p||q) by definition                 0.0851
F.kl_div(q.log(), p, 'batchmean')      0.0851
swapped: F.kl_div(p.log(), q, ...)     0.0920
probabilities instead of log: F.kl_div(q, p) -1.2318
```

Only the second line equals the definition. The swapped version computes $\mathrm{KL}(q\|p)$, a different quantity; passing probabilities instead of log-probabilities gives a meaningless (here negative) number. Also note `reduction="batchmean"`: the default `"mean"` divides by the number of *elements*, not the batch size, and PyTorch warns about it.

### Bug 5 — Integer targets for regression, float targets for classification

```python
import torch
import torch.nn.functional as F
torch.set_num_threads(1)

y_float = torch.tensor([0.4, 1.6, 2.5])
y_int = y_float.long()                                    # truncation toward zero, not rounding
print("long() of", [round(v, 2) for v in y_float.tolist()], "->", y_int.tolist())
logits = torch.zeros(3, 3)
try:
    F.cross_entropy(logits, y_float)                      # float targets of the wrong shape
except RuntimeError as e:
    print("cross_entropy with float class labels raises:", type(e).__name__)
probs_target = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
print("float targets of shape (N, K) are *probabilities* and are accepted:",
      round(F.cross_entropy(logits, probs_target).item(), 4))
```

What you should see:

```text
long() of [0.4, 1.6, 2.5] -> [0, 1, 2]
cross_entropy with float class labels raises: RuntimeError
float targets of shape (N, K) are *probabilities* and are accepted: 1.0986
```

Two traps: `.long()` truncates, so converting continuous targets to class indices must round or bin explicitly; and float targets of shape `(N, K)` are interpreted as class *probabilities* ([Chapter 11](11-init-norm-regularization.md)), so passing one-hot floats works but passing float class indices of shape `(N,)` fails.

### Bug 6 — In-place modification and `.data`

Modifying a tensor in place after autograd saved it raises an error thanks to version counters ([Chapter 3](03-tensors-advanced.md)) — that is the good case. Bypassing the version counter with `.data` makes the same mistake silent:

```python
import torch
torch.set_num_threads(1)

a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.exp()
b.add_(1)                                                  # b was saved by exp's backward
try:
    b.sum().backward()
except RuntimeError as e:
    print("in-place on a saved tensor raises:", str(e)[:70], "...")

a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.exp()
b.data.add_(1)                                             # same change, hidden from autograd
b.sum().backward()
print("with .data the gradient is silently wrong:", [round(v, 4) for v in a.grad.tolist()],
      " correct:", [round(v, 4) for v in torch.tensor([1.0, 2.0]).exp().tolist()])
```

What you should see:

```text
in-place on a saved tensor raises: one of the variables needed for gradient computation has been modified ...
with .data the gradient is silently wrong: [3.7183, 8.3891]  correct: [2.7183, 7.3891]
```

The backward of `exp` uses its saved output; after the hidden in-place change, it returns $e^a+1$ instead of $e^a$. Use `with torch.no_grad():` and `.detach()`, never `.data`.

### Bug 7 — A target that should be constant is not detached (or vice versa)

In bootstrapped targets (TD learning, [Chapter 22](22-reinforcement-learning.md)), teacher outputs in distillation, or EMA targets in self-supervised learning ([Chapter 21](21-self-supervised-finetuning.md)), the target must be a constant. Forgetting `detach()` lets the gradient flow into the target network and changes the algorithm:

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
online, target_net = nn.Linear(4, 1), nn.Linear(4, 1)
x, r = torch.randn(8, 4), torch.randn(8, 1)
for detach in (False, True):
    online.zero_grad(); target_net.zero_grad()
    tgt = r + 0.9 * target_net(x)
    if detach:
        tgt = tgt.detach()
    nn.functional.mse_loss(online(x), tgt).backward()
    print(f"detach={detach}: target network receives gradient: {target_net.weight.grad is not None}")
```

What you should see:

```text
detach=False: target network receives gradient: True
detach=True: target network receives gradient: False
```

The opposite error — calling `detach()` (or `.item()`, `.numpy()`, `torch.tensor(x)`) on something that *should* be differentiated — silently cuts the graph: the upstream layers get no gradient. The gradient-flow table of 12.6 reveals both.

### Bug 8 — Evaluation-time augmentation and statistics from the wrong split

Validation data that passes through the training transform (random crops, noise) gives noisy, pessimistic metrics; normalization statistics computed on validation or test data leak information ([Chapter 10](10-training-loop.md)). Keep two explicit pipelines, `train_transform` and `eval_transform`, and fit every statistic on the training split only.

### More bugs in one table

| Bug | Symptom | Fix |
|---|---|---|
| `scheduler.step()` per batch for an epoch-based schedule | LR decays almost immediately | step per epoch, or define the schedule in steps ([Chapter 10](10-training-loop.md)) |
| `torch.no_grad()` left around part of the training forward | those layers never learn | check the gradient table (12.6) |
| `model.eval()` never switched back to `train()` | dropout off, BatchNorm frozen | call `model.train()` at every epoch start |
| `x.view(-1)` on the batch axis in a loss | batch mixing, broadcasting | keep the batch axis; use the batch-independence test (12.3) |
| class weights or `ignore_index` with mean reduction | loss scale depends on batch composition | understand the weighted mean; use `reduction="sum"` and normalize yourself if needed |
| `requires_grad=False` set on a pretrained backbone and forgotten | fine-tuning trains only the head | print trainable parameter counts |
| comparing tensors with `==` in floating point | flaky tests | `torch.testing.assert_close` with tolerances |
| same random augmentation in every worker | reduced augmentation diversity | worker seeding ([Chapter 10](10-training-loop.md)) |
| `nn.ModuleList` replaced by a Python list | parameters not registered, not trained, not saved | use `nn.ModuleList`/`nn.ModuleDict` ([Chapter 7](07-nn-module.md)) |

The last row deserves a reproducer, because it is one of the most common silent bugs in research code:

```python
import torch
from torch import nn
torch.set_num_threads(1)

class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]          # plain list: not registered
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

for cls in (Bad, Good):
    m = cls()
    print(f"{cls.__name__}: parameters seen by optimizer/state_dict: {len(list(m.parameters()))}, "
          f"state_dict keys: {len(m.state_dict())}")
```

What you should see:

```text
Bad: parameters seen by optimizer/state_dict: 0, state_dict keys: 0
Good: parameters seen by optimizer/state_dict: 6, state_dict keys: 6
```

`Bad` has zero registered parameters: an optimizer built from `m.parameters()` would raise "optimizer got an empty parameter list" here, but in a bigger model with other registered layers it silently trains only those, and `state_dict()` silently omits the list's weights, so saved checkpoints lose them.

## 12.11 More tools of the trade

* **`torch.testing.assert_close(actual, expected, rtol=..., atol=...)`** — the right way to compare tensors in tests; it reports the largest mismatch and its index.
* **Python debugger** — put `breakpoint()` inside `forward` to inspect tensors interactively (`p x.shape`, `p x.isfinite().all()`); in a DataLoader worker, set `num_workers=0` first. Post-mortem debugging with `python -m pdb -c continue train.py` stops at the line that raised.
* **`TORCH_SHOW_CPP_STACKTRACES=1`** shows C++ frames in errors raised from inside PyTorch; **`CUDA_LAUNCH_BLOCKING=1`** makes CUDA errors (device-side asserts such as an out-of-range class index in `cross_entropy`) appear at the line that caused them instead of at a later synchronization point.
* **Reproduce on CPU** — a device-side assert on GPU ("CUDA error: device-side assert triggered") is almost always an index out of range; the same code on CPU raises a readable `IndexError`.
* **`torch.set_printoptions(precision=..., sci_mode=False)`** for readable prints; `tensor.to(torch.float64)` to rule out precision as a cause.
* **Deterministic mode** (`torch.use_deterministic_algorithms(True)`) to turn a flaky bug into a reproducible one ([Chapter 10](10-training-loop.md)).
* **`torch.compile` diagnostics** (`torch._dynamo.explain`, `TORCH_LOGS=graph_breaks`) are covered in [Chapter 23](23-performance.md).

```python
import torch
torch.set_num_threads(1)

a = torch.tensor([1.0, 2.0, 3.0])
b = a + torch.tensor([0.0, 1e-7, 1e-2])
try:
    torch.testing.assert_close(b, a)
except AssertionError as e:
    print(str(e).splitlines()[0])
    print([l.strip() for l in str(e).splitlines() if "Greatest absolute difference" in l][0])
torch.testing.assert_close(b[:2], a[:2])              # within default float32 tolerances
print("first two elements are close")
```

What you should see:

```text
Tensor-likes are not close!
Greatest absolute difference: 0.009999990463256836 at index (2,) (up to 1e-05 allowed)
first two elements are close
```

## 12.12 Worked examples

### 12.12.1 A training script with four bugs

The script below trains an MLP on a synthetic 4-class problem. It runs, the loss decreases, and the validation accuracy is poor. We find the four planted bugs one at a time with the checks of this chapter; `train(bugs)` lets us switch each bug on or off.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(2000, 10)
W_true = torch.randn(10, 4)
y = (X @ W_true).argmax(1)
Xtr, ytr, Xva, yva = X[:1500], y[:1500], X[1500:], y[1500:]

def train(bugs, epochs=15, report=False):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 4))
    if "softmax" in bugs:                                  # bug A: softmax before CrossEntropyLoss
        model.append(nn.Softmax(dim=1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    if "new_head" in bugs:                                 # bug B: head replaced after optimizer creation
        model[3] = nn.Linear(64, 4)
    g = torch.Generator().manual_seed(2)
    xs, ys = Xtr, ytr
    if "shuffle" in bugs:                                  # bug C: labels permuted independently
        ys = ytr[torch.randperm(1500, generator=g)]
    model.train()                                          # bug D (below): never switched back
    for epoch in range(epochs):
        if "mode" not in bugs:
            model.train()
        perm = torch.randperm(1500, generator=g)
        for idx in perm.split(100):
            loss = nn.functional.cross_entropy(model(xs[idx]), ys[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
    if report:
        with torch.no_grad():
            torch.manual_seed(1)
            fresh = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 4))
            if "softmax" in bugs:
                fresh.append(nn.Softmax(dim=1))
            init_loss = nn.functional.cross_entropy(fresh(Xtr), ytr).item()
        frozen = [n for n, p in model.named_parameters() if not any(p is q for gr in opt.param_groups for q in gr["params"])]
        print(f"   initial loss {init_loss:.3f} (log 4 = {math.log(4):.3f}); final train loss {loss.item():.3f}; "
              f"params not in optimizer: {frozen}")
    return acc

all_bugs = ["softmax", "new_head", "shuffle", "mode"]
print(f"all bugs:            val acc {train(set(all_bugs), report=True):.3f}")
remaining = set(all_bugs)
for fix in ["shuffle", "new_head", "softmax", "mode"]:
    remaining.discard(fix)
    print(f"fixed {fix:9s} -> val acc {train(remaining, report=True):.3f}")
```

What you should see:

```text
   initial loss 1.392 (log 4 = 1.386); final train loss 1.363; params not in optimizer: ['3.weight', '3.bias']
all bugs:            val acc 0.092
   initial loss 1.392 (log 4 = 1.386); final train loss 0.865; params not in optimizer: ['3.weight', '3.bias']
fixed shuffle   -> val acc 0.946
   initial loss 1.392 (log 4 = 1.386); final train loss 0.773; params not in optimizer: []
fixed new_head  -> val acc 0.964
   initial loss 1.432 (log 4 = 1.386); final train loss 0.060; params not in optimizer: []
fixed softmax   -> val acc 0.964
   initial loss 1.432 (log 4 = 1.386); final train loss 0.088; params not in optimizer: []
fixed mode      -> val acc 0.954
```

How each check exposed a bug:

* **Data check (bug C).** With all bugs on, the final training loss is about $\log 4$ and the validation accuracy is at or below chance: the model learned nothing beyond the prior. Checking label consistency on a few rows (or simply plotting inputs coloured by label) shows that the labels do not match the inputs; fixing the shuffle is the biggest single improvement.
* **Parameter audit (bug B).** The report lists `3.weight` and `3.bias` as parameters not in the optimizer: the replaced head is never trained, so the network learns only its first layer on top of a random, fixed output layer.
* **Initial-loss and loss-floor check (bug A).** The initial loss is close to $\log 4$ in both versions, so it does not reveal this bug, but the training loss cannot fall much below about 0.75 with an extra softmax (the best possible value with 4 classes is $-\log\frac{e}{e+3}=0.7437$ for a perfectly confident model). A loss plateau at a "magic" value is a strong hint; so is overfitting one batch (12.3), which fails.
* **Mode check (bug D).** The last bug is mild here: after the first validation pass the model stays in eval mode, so dropout is silently off for the remaining epochs. With $p=0.1$ on this easy problem, removing the bug changes the accuracy by only a point (here it is even slightly lower with dropout active, which is within run-to-run noise); with stronger dropout or with BatchNorm the effect is much larger. The fix is one line at the top of each epoch, and it is a bug regardless of whether one run happens to look better.

### 12.12.2 NaN forces in a pair-potential energy

ML interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)) compute energies from interatomic distances and forces as $F=-\nabla_r E$ by autograd. A tempting vectorized implementation computes the full distance matrix, including the zero diagonal, and masks the self-pairs afterwards. The energy is finite; the forces are NaN.

```python
import torch
torch.set_num_threads(1)

def energy_naive(pos):                                   # pos: (N, 3)
    diff = pos[:, None, :] - pos[None, :, :]
    r = torch.sqrt((diff ** 2).sum(-1))                  # includes r_ii = 0
    mask = ~torch.eye(len(pos), dtype=torch.bool)
    pair = torch.where(mask, torch.exp(-r) / r.clamp_min(1e-12), torch.zeros_like(r))   # screened Coulomb
    return 0.5 * pair.sum()

def energy_safe(pos):
    diff = pos[:, None, :] - pos[None, :, :]
    mask = ~torch.eye(len(pos), dtype=torch.bool)
    d2 = (diff ** 2).sum(-1)
    d2 = torch.where(mask, d2, torch.ones_like(d2))      # sanitize BEFORE the sqrt (double-where trick)
    r = torch.sqrt(d2)
    pair = torch.where(mask, torch.exp(-r) / r, torch.zeros_like(r))
    return 0.5 * pair.sum()

torch.manual_seed(0)
pos = (torch.randn(5, 3, dtype=torch.float64) * 1.5).requires_grad_()
for name, fn in [("naive", energy_naive), ("safe", energy_safe)]:
    E = fn(pos)
    (F,) = torch.autograd.grad(-E, pos)
    print(f"{name:5s}: energy {E.item():.6f}   forces finite: {torch.isfinite(F).all().item()}")

with torch.autograd.detect_anomaly():
    try:
        torch.autograd.grad(-energy_naive(pos), pos)
    except RuntimeError as e:
        print("anomaly mode:", e)

# verify the safe forces against finite differences on one coordinate
E0 = energy_safe(pos)
(F,) = torch.autograd.grad(-E0, pos)
h = 1e-6
with torch.no_grad():
    p_plus, p_minus = pos.clone(), pos.clone()
    p_plus[2, 1] += h; p_minus[2, 1] -= h
    fd = -(energy_safe(p_plus) - energy_safe(p_minus)) / (2 * h)
print(f"force on atom 2, y: autograd {F[2, 1].item():.8f}   finite difference {fd.item():.8f}")
print("sum of forces (Newton's third law):", [f"{v:.1e}" for v in F.sum(0).tolist()])
```

What you should see:

```text
naive: energy 0.206398   forces finite: False
safe : energy 0.206398   forces finite: True
anomaly mode: Function 'SqrtBackward0' returned nan values in its 0th output.
force on atom 2, y: autograd 0.02910828   finite difference 0.02910828
sum of forces (Newton's third law): ['-1.4e-17', '0.0e+00', '1.4e-17']
```

The forward values are identical; only the gradient differs. The backward of `sqrt` at $d^2=0$ is infinite and is multiplied by the zero gradient coming from the masked `where`, giving NaN, which anomaly mode attributes to `SqrtBackward0`. Sanitizing the squared distances on the diagonal before the square root removes the singularity from the computation entirely. Two physics checks confirm the fix: the forces agree with a finite difference, and they sum to zero (translation invariance implies Newton's third law), to rounding error.

### 12.12.3 Profiling: from a Python loop to a vectorized loss

A loss term that loops over the examples in Python launches many tiny operators. The profiler's operator *counts* (which, unlike times, are deterministic) show the problem immediately:

```python
import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 3))
X, Y = torch.randn(128, 16), torch.randn(128, 3)

def loss_loop(pred, target):                      # cosine-distance loss written one example at a time
    total = 0.0
    for p, t in zip(pred, target):
        total = total + (1 - torch.dot(p, t) / (p.norm() * t.norm()))
    return total / len(pred)

def loss_vec(pred, target):
    return (1 - nn.functional.cosine_similarity(pred, target, dim=1, eps=0.0)).mean()

pred = model(X)
print("losses agree:", torch.allclose(loss_loop(pred, Y), loss_vec(pred, Y), atol=1e-6))
for name, fn in [("loop", loss_loop), ("vectorized", loss_vec)]:
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn(model(X), Y).backward()
    ops = prof.key_averages()
    n_calls = sum(e.count for e in ops if e.key.startswith("aten::"))
    top = sorted(ops, key=lambda e: e.count, reverse=True)[0]
    print(f"{name:10s}: {n_calls:6d} aten operator calls; most frequent: {top.key} x{top.count}")
```

What you should see:

```text
losses agree: True
loop      :   4822 aten operator calls; most frequent: aten::div x642
vectorized:    132 aten operator calls; most frequent: aten::as_strided x16
```

The loop version issues thousands of operator calls (each with dispatcher overhead of a few microseconds, plus an autograd node), the vectorized version a few dozen. On a GPU each of those calls is also a kernel launch, so the loop version is launch-bound. Whenever the profiler shows a huge count for elementary operators like `aten::select`, `aten::dot` or `aten::mul`, look for a Python loop over tensor elements.

### 12.12.4 A memory leak through a forward hook

A researcher registers a forward hook to keep the last activations for visualization, but appends instead of overwriting and forgets `detach()`. Memory grows with every training step. We measure how much tensor data the cache holds and whether it keeps autograd graphs alive.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Linear(512, 1))
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
X, y = torch.randn(256, 64), torch.randn(256, 1)

def run(fixed, steps=20):
    cache = []
    def hook(mod, inp, out):
        if fixed:
            cache[:] = [out.detach()]          # keep only the latest, without its graph
        else:
            cache.append(out)                  # leak: every step, with its graph
    h = model[1].register_forward_hook(hook)
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    h.remove()
    held_mb = sum(t.numel() * t.element_size() for t in cache) / 2 ** 20
    with_graph = sum(t.grad_fn is not None for t in cache)
    return len(cache), held_mb, with_graph

for fixed in (False, True):
    n, mb, g = run(fixed)
    print(f"fixed={fixed}: cached tensors {n:2d}, holding {mb:5.1f} MB of activations, {g} still attached to a graph")
```

What you should see:

```text
fixed=False: cached tensors 20, holding  10.0 MB of activations, 20 still attached to a graph
fixed=True: cached tensors  1, holding   0.5 MB of activations, 0 still attached to a graph
```

After `backward()` the graph's *saved* tensors are freed, but every cached output is itself a 0.5 MB activation that also keeps its `grad_fn` node (and through it, references to parameters' gradient-accumulation nodes) alive. Without `backward()` — in a validation loop without `no_grad` — the whole graph, including the inputs saved by each layer, would be retained as well. The fix keeps one detached tensor. In real projects, track `len(cache)`, `torch.cuda.memory_allocated()` (GPU) or the process RSS (CPU) at the logging interval: a quantity that grows linearly with steps is a leak.

## 12.13 Exercises with full solutions

### Exercise 12.13.1 ★ — The broadcasting regression bug in training

Train `nn.Linear(3, 1)` on $y=x_0-2x_1+0.5x_2$ (target shape `(N,)`) for 300 Adam steps twice: once with `mse_loss(model(X), y)` and once with `mse_loss(model(X).squeeze(1), y)`. Report the learned weights and explain the buggy result.

<details markdown="1"><summary>Solution</summary>

```python
import warnings
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(512, 3)
y = X @ torch.tensor([1.0, -2.0, 0.5])                     # shape (512,)
for fix in (False, True):
    torch.manual_seed(1)
    model = nn.Linear(3, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # the buggy version warns every step
        for _ in range(300):
            pred = model(X).squeeze(1) if fix else model(X)
            loss = nn.functional.mse_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
    print(f"fix={fix}: weights {[round(v, 3) for v in model.weight.flatten().tolist()]}, "
          f"bias {model.bias.item():.3f}, loss {loss.item():.4f}")
print(f"target mean {y.mean().item():.3f}, target variance {y.var(unbiased=False).item():.3f}")
```

What you should see:

```text
fix=False: weights [-0.0, 0.0, -0.0], bias 0.000, loss 5.4555
fix=True: weights [1.0, -2.0, 0.5], bias 0.000, loss 0.0000
target mean 0.000, target variance 5.455
```

With the bug the loss is $\frac1{N^2}\sum_{i,j}(\hat y_i-y_j)^2=\frac1N\sum_i\big[(\hat y_i-\bar y)^2\big]+\operatorname{Var}(y)$, minimized by predicting the constant $\bar y$ for every input: the weights go to zero, the bias to the target mean, and the loss to the target variance. A loss that converges to the target variance is the fingerprint of this bug.

</details>

### Exercise 12.13.2 ★ — An initial-loss check

Write `check_initial_loss(model, X, y, K, tol=0.5)` that returns `True` if the initial cross-entropy is within `tol` of $\log K$. Apply it to a normally initialized MLP and to the same MLP with its last layer's weights multiplied by 50.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

@torch.no_grad()
def check_initial_loss(model, X, y, K, tol=0.5):
    model.eval()
    loss = nn.functional.cross_entropy(model(X), y).item()
    ok = abs(loss - math.log(K)) < tol
    print(f"initial loss {loss:.3f}, log K {math.log(K):.3f} -> {'OK' if ok else 'SUSPICIOUS'}")
    return ok

torch.manual_seed(0)
K = 5
X, y = torch.randn(1000, 12), torch.randint(0, K, (1000,))
model = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, K))
check_initial_loss(model, X, y, K)
with torch.no_grad():
    model[2].weight.mul_(50)
check_initial_loss(model, X, y, K)
```

What you should see:

```text
initial loss 1.637, log K 1.609 -> OK
initial loss 12.603, log K 1.609 -> SUSPICIOUS
```

Large initial logits make the softmax nearly one-hot on a random class, so the expected loss is roughly the typical logit gap — far above $\log K$. Such a model starts with huge gradients and often diverges or wastes the first epochs.

</details>

### Exercise 12.13.3 ★ — Checking every parameter and gradient for finiteness

Write `report_nonfinite(model)` that lists the names of parameters with non-finite values and of gradients with non-finite entries. Plant an `inf` in one weight and a NaN in one gradient and test it.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

def report_nonfinite(model):
    bad_p = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    bad_g = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    return {"params": bad_p, "grads": bad_g}

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
model(torch.randn(8, 4)).sum().backward()
print("clean:", report_nonfinite(model))
with torch.no_grad():
    model[0].weight[1, 2] = float("inf")
model[2].bias.grad[0] = float("nan")
print("planted:", report_nonfinite(model))
```

What you should see:

```text
clean: {'params': [], 'grads': []}
planted: {'params': ['0.weight'], 'grads': ['2.bias']}
```

`torch.isfinite` is `False` for both `inf` and `nan`. In a training loop, call such a check only when the loss is non-finite or at the logging interval, since it synchronizes on GPU.

</details>

### Exercise 12.13.4 ★ — Which implementation mixes the batch?

Three implementations of "normalize each example's feature vector to unit length" are given below. Use the batch-independence test to find the buggy ones, and explain each.

```python
# no-check
def norm_a(x): return x / x.norm(dim=1, keepdim=True)
def norm_b(x): return x / x.norm(dim=0, keepdim=True)
def norm_c(x): return x / x.norm()
```

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

def norm_a(x): return x / x.norm(dim=1, keepdim=True)
def norm_b(x): return x / x.norm(dim=0, keepdim=True)
def norm_c(x): return x / x.norm()

def leaks(fn, B=5, D=3, i=1):
    x = torch.randn(B, D, requires_grad=True)
    fn(x)[i].sum().backward()
    g = x.grad.abs().sum(1)
    return [j for j in range(B) if j != i and g[j] > 1e-12]

torch.manual_seed(0)
for fn in (norm_a, norm_b, norm_c):
    print(f"{fn.__name__}: examples influencing example 1 -> {leaks(fn)}")
```

What you should see:

```text
norm_a: examples influencing example 1 -> []
norm_b: examples influencing example 1 -> [0, 2, 3, 4]
norm_c: examples influencing example 1 -> [0, 2, 3, 4]
```

`norm_a` normalizes each row (correct). `norm_b` normalizes each *feature* over the batch, so every example's output depends on every other example. `norm_c` divides by the norm of the whole batch: again every example matters. All three give outputs of the same shape.

</details>

### Exercise 12.13.5 ★ — Anomaly detection on a custom loss

A binary loss is written as `-(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()` with `p = torch.sigmoid(z)`. For a confident logit `z = 40.` in float32 the loss becomes non-finite. Show which operation fails (forward and backward), and give a stable replacement.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F
torch.set_num_threads(1)

z = torch.tensor([40.0, -3.0], requires_grad=True)
y = torch.tensor([0.0, 1.0])
p = torch.sigmoid(z)
print("sigmoid(40) == 1 in float32:", p[0].item() == 1.0)
loss = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()
print("naive loss:", loss.item())
with torch.autograd.detect_anomaly():
    try:
        p = torch.sigmoid(z)
        (-(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()).backward()
    except RuntimeError as e:
        print("backward:", e)
z.grad = None
stable = F.binary_cross_entropy_with_logits(z, y)
stable.backward()
print(f"stable loss {stable.item():.4f}, grad {[round(v, 4) for v in z.grad.tolist()]}")
```

What you should see:

```text
sigmoid(40) == 1 in float32: True
naive loss: inf
backward: Function 'SigmoidBackward0' returned nan values in its 0th output.
stable loss 21.5243, grad [0.5, -0.4763]
```

`sigmoid(40)` rounds to exactly 1 in float32, so `log(1 - p) = log(0) = -inf` and the loss is infinite. In the backward pass, $0\cdot\infty$ terms produce NaN, which anomaly mode attributes to the first backward node that emits NaN. `binary_cross_entropy_with_logits` computes $\max(z,0)-zy+\log(1+e^{-|z|})$ directly from the logit and is finite for any $z$; its gradient is simply $\sigma(z)-y$ (divided by the batch size).

</details>

### Exercise 12.13.6 ★★ — A norm with a safe gradient at zero

`torch.linalg.vector_norm` has gradient 0 at the zero vector (PyTorch's chosen subgradient), but a hand-written `torch.sqrt((v ** 2).sum())` gives NaN there. Write `safe_norm(v, dim=-1)` that matches `vector_norm` in value, has gradient 0 at zero, and the correct gradient $v/\|v\|$ elsewhere.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

def safe_norm(v, dim=-1):
    sq = (v ** 2).sum(dim)
    nonzero = sq > 0
    safe_sq = torch.where(nonzero, sq, torch.ones_like(sq))        # 1st where
    return torch.where(nonzero, torch.sqrt(safe_sq), torch.zeros_like(sq))   # 2nd where

v = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], requires_grad=True)
naive = torch.sqrt((v ** 2).sum(-1))
naive.sum().backward()
print("naive grad:", v.grad.tolist())
v.grad = None
safe_norm(v).sum().backward()
print("safe grad: ", v.grad.tolist())
v2 = v.detach().clone().requires_grad_()
torch.linalg.vector_norm(v2, dim=-1).sum().backward()
print("torch grad:", v2.grad.tolist())
print("values equal:", torch.allclose(safe_norm(v), torch.linalg.vector_norm(v, dim=-1)))
```

What you should see:

```text
naive grad: [[nan, nan, nan], [0.6000000238418579, 0.800000011920929, 0.0]]
safe grad:  [[0.0, 0.0, 0.0], [0.6000000238418579, 0.800000011920929, 0.0]]
torch grad: [[0.0, 0.0, 0.0], [0.6000000238418579, 0.800000011920929, 0.0]]
values equal: True
```

The naive gradient at zero is $0\cdot\infty=$ NaN. The double-`where` version never evaluates `sqrt` at zero; the gradient of the row $(3,4,0)$ is $(0.6,0.8,0)$, as expected.

</details>

### Exercise 12.13.7 ★★ — A gradient-flow monitor

Write a class `GradMonitor(model)` with a method `record()` (call it after `backward()`) that stores the gradient norm of every weight matrix, and `report(threshold=1e-4)` that returns the layers whose median recorded norm is below `threshold` times the largest median. Test it on an 8-layer sigmoid network for 20 steps.

<details markdown="1"><summary>Solution</summary>

```python
import statistics
import torch
from torch import nn
torch.set_num_threads(1)

class GradMonitor:
    def __init__(self, model):
        self.params = {n: p for n, p in model.named_parameters() if p.dim() >= 2}
        self.history = {n: [] for n in self.params}
    def record(self):
        for n, p in self.params.items():
            if p.grad is not None:
                self.history[n].append(p.grad.norm().item())
    def report(self, threshold=1e-4):
        med = {n: statistics.median(h) for n, h in self.history.items() if h}
        top = max(med.values())
        return {n: f"{m:.1e}" for n, m in med.items() if m < threshold * top}

torch.manual_seed(0)
layers = []
for _ in range(8):
    layers += [nn.Linear(32, 32), nn.Sigmoid()]
model = nn.Sequential(*layers, nn.Linear(32, 1))
mon = GradMonitor(model)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
X, y = torch.randn(128, 32), torch.randn(128, 1)
for _ in range(20):
    opt.zero_grad(); nn.functional.mse_loss(model(X), y).backward(); mon.record(); opt.step()
print("layers with vanishing gradients:", mon.report())
```

What you should see:

```text
layers with vanishing gradients: {'0.weight': '1.1e-07', '2.weight': '1.2e-07', '4.weight': '3.6e-07', '6.weight': '2.2e-06'}
```

The monitor flags the first layers, whose gradients are several orders of magnitude below the last layer's — the signature of vanishing gradients through saturating activations ([Chapter 11](11-init-norm-regularization.md)).

</details>

### Exercise 12.13.8 ★★ — A NaN guard that saves the offending batch

Write a training loop that, on a non-finite loss, skips the update, saves the batch and the step number to a file in a temporary directory, and continues. Plant a NaN in one input batch and show that the model's parameters stay finite and the batch is saved.

<details markdown="1"><summary>Solution</summary>

```python
import os, tempfile
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Linear(5, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.05)
batches = [(torch.randn(16, 5), torch.randn(16, 1)) for _ in range(10)]
batches[6][0][3, 2] = float("nan")                       # corrupted input
outdir = tempfile.mkdtemp()
skipped = []
for step, (xb, yb) in enumerate(batches):
    loss = nn.functional.mse_loss(model(xb), yb)
    if not torch.isfinite(loss):
        path = os.path.join(outdir, f"bad_batch_step{step}.pt")
        torch.save({"step": step, "x": xb, "y": yb}, path)
        skipped.append(step)
        continue                                         # no backward, no update
    opt.zero_grad(); loss.backward(); opt.step()
print("skipped steps:", skipped)
print("parameters finite:", all(torch.isfinite(p).all() for p in model.parameters()))
saved = torch.load(os.path.join(outdir, "bad_batch_step6.pt"), weights_only=True)
print("NaN located at:", torch.nonzero(torch.isnan(saved["x"])).tolist())
```

What you should see:

```text
skipped steps: [6]
parameters finite: True
NaN located at: [[3, 2]]
```

Skipping is a stopgap that keeps a long run alive; the saved batch is what lets you find the cause (here, a corrupted input row). With mixed precision, `GradScaler` already skips steps with non-finite gradients ([Chapter 23](23-performance.md)).

</details>

### Exercise 12.13.9 ★★ — Counting operator calls

Using `torch.profiler`, count the `aten::` operator calls of the forward+backward of (a) a pairwise-distance matrix computed with two nested Python loops over 20 points and (b) `torch.cdist`. Verify the results agree.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.profiler import profile, ProfilerActivity
torch.set_num_threads(1)

torch.manual_seed(0)
pts = torch.randn(20, 3, requires_grad=True)

def loops(p):
    n = len(p)
    rows = []
    for i in range(n):
        rows.append(torch.stack([((p[i] - p[j]) ** 2).sum() for j in range(n)]))
    d2 = torch.stack(rows)
    return torch.sqrt(d2 + 1e-12)

def vec(p):
    return torch.cdist(p, p)

print("agree:", torch.allclose(loops(pts), vec(pts), atol=1e-5))
for name, fn in [("python loops", loops), ("cdist", vec)]:
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn(pts).sum().backward()
    n = sum(e.count for e in prof.key_averages() if e.key.startswith("aten::"))
    print(f"{name:12s}: {n} aten calls")
```

What you should see:

```text
agree: True
python loops: 17704 aten calls
cdist       : 49 aten calls
```

The loop version issues thousands of calls for a 20×20 matrix and grows quadratically with the number of points; `cdist` issues a handful. (We added `1e-12` inside the square root of the loop version to avoid the diagonal singularity of 12.12.2; `cdist` handles it internally.)

</details>

### Exercise 12.13.10 ★★ — Detecting unregistered parameters

Write `find_unregistered(model)` that walks every module's attributes and reports tensors with `requires_grad=True`, and modules stored in plain lists, dicts or tuples, that are *not* registered as parameters or submodules. Test it on the `Bad` class of 12.10 extended with a raw tensor attribute.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

def find_unregistered(model):
    registered = {id(p) for p in model.parameters()}
    registered_mods = {id(m) for m in model.modules()}
    problems = []
    for mname, mod in model.named_modules():
        for attr, val in vars(mod).items():
            if attr.startswith("_"):
                continue
            items = val if isinstance(val, (list, tuple)) else list(val.values()) if isinstance(val, dict) else [val]
            for k, item in enumerate(items):
                where = f"{mname or '<root>'}.{attr}" + (f"[{k}]" if isinstance(val, (list, tuple, dict)) else "")
                if torch.is_tensor(item) and item.requires_grad and id(item) not in registered:
                    problems.append(f"tensor {where}")
                elif isinstance(item, nn.Module) and id(item) not in registered_mods:
                    problems.append(f"module {where}")
    return problems

class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(2)]     # plain list
        self.scale = torch.ones(4, requires_grad=True)         # raw tensor, not nn.Parameter
        self.head = nn.Linear(4, 1)                            # properly registered
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return self.head(x * self.scale)

print(find_unregistered(Bad()))
print("registered parameter names:", [n for n, _ in Bad().named_parameters()])
```

What you should see:

```text
['module <root>.layers[0]', 'module <root>.layers[1]', 'tensor <root>.scale']
registered parameter names: ['head.weight', 'head.bias']
```

The checker finds the two linear layers hidden in a list and the raw tensor; only `head` is registered. Fixes: `nn.ModuleList` and `nn.Parameter`. Note that attributes set through `nn.Module.__setattr__` for real parameters and submodules live in `_parameters` and `_modules`, which is why plain `vars(mod)` sees only the unregistered ones.

</details>

### Exercise 12.13.11 ★★ — Batch-size invariance of evaluation

In eval mode, a model's prediction for an example must not depend on the batch it is evaluated in. Write `check_batch_invariance(model, X)` comparing predictions computed in one batch with predictions computed in pairs (each example together with a different neighbor). Show that it passes for a model with BatchNorm in eval mode and fails when the model is accidentally left in train mode.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

@torch.no_grad()
def check_batch_invariance(model, X, atol=1e-5):
    full = model(X)
    # evaluate every example again, paired with a different neighbor (pairs also work for BN in train mode)
    pairs = torch.cat([model(X[[i, (i + 1) % len(X)]])[:1] for i in range(len(X))])
    return torch.allclose(full, pairs, atol=atol)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(6, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 2))
X = torch.randn(64, 6) * 2 + 1
model.train()
for _ in range(50):                         # give BN some running statistics
    model(X[torch.randint(0, 64, (16,))])
model.eval()
print("eval mode, batch-invariant: ", check_batch_invariance(model, X))
model.train()
print("train mode, batch-invariant:", check_batch_invariance(model, X))
```

What you should see:

```text
eval mode, batch-invariant:  True
train mode, batch-invariant: False
```

In train mode, BatchNorm normalizes with the statistics of whatever batch it receives, so the prediction for an example changes with its batch-mates and the check fails. (We use pairs rather than single examples because BatchNorm refuses a batch of one in train mode.) Running this check on a validation pipeline catches the "forgot `model.eval()`" bug in one line.

</details>

### Exercise 12.13.12 ★★★ — Finding the bug in a hand-written backward

The custom `autograd.Function` below implements the softplus $\log(1+e^x)$ with a hand-written backward that contains a bug. Use `torch.autograd.gradcheck` to detect it, find it, and fix it.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

class SoftplusBuggy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.nn.functional.softplus(x)
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.sigmoid(-x)            # bug: should be sigmoid(x)

class SoftplusFixed(SoftplusBuggy):
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.sigmoid(x)             # d/dx log(1 + e^x) = e^x / (1 + e^x)

x = torch.randn(6, dtype=torch.float64, requires_grad=True)
for fn in (SoftplusBuggy, SoftplusFixed):
    try:
        ok = torch.autograd.gradcheck(fn.apply, (x,), raise_exception=True)
        print(f"{fn.__name__}: gradcheck passed")
    except Exception as e:
        print(f"{fn.__name__}: gradcheck failed -> {str(e).splitlines()[0]}")
```

What you should see:

```text
SoftplusBuggy: gradcheck failed -> Jacobian mismatch for output 0 with respect to input 0,
SoftplusFixed: gradcheck passed
```

`gradcheck` compares the analytic Jacobian (from `backward`) with a numerical one from finite differences in float64 and reports the mismatch. The bug is a sign error inside the sigmoid; $\sigma(-x)=1-\sigma(x)$, so the buggy gradient is exactly right only at $x=0$ — another reason to test at random points.

</details>

### Exercise 12.13.13 ★★★ — Measuring memory saved for backward

Using `torch.autograd.graph.saved_tensors_hooks`, write a context manager that counts how many bytes autograd saves for backward during a forward pass. Compare an MLP with `nn.ReLU()` and with `nn.ReLU(inplace=True)`, and a version that recomputes activations with `torch.utils.checkpoint.checkpoint`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
torch.set_num_threads(1)

class SavedBytes:
    def __init__(self):
        self.bytes = 0
    def pack(self, t):
        self.bytes += t.numel() * t.element_size()
        return t
    def __enter__(self):
        self.ctx = torch.autograd.graph.saved_tensors_hooks(self.pack, lambda t: t)
        self.ctx.__enter__()
        return self
    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)

def mlp(inplace):
    return nn.Sequential(nn.Linear(256, 1024), nn.ReLU(inplace=inplace), nn.Linear(1024, 1024),
                         nn.ReLU(inplace=inplace), nn.Linear(1024, 1))

torch.manual_seed(0)
x = torch.randn(128, 256)
for name, model, ckpt in [("ReLU", mlp(False), False), ("ReLU(inplace)", mlp(True), False),
                          ("checkpointed", mlp(False), True)]:
    with SavedBytes() as sb:
        out = checkpoint(model, x, use_reentrant=False) if ckpt else model(x)
    out.sum().backward()
    print(f"{name:14s} saved for backward: {sb.bytes / 2 ** 20:6.2f} MB")
```

What you should see:

```text
ReLU           saved for backward:   6.13 MB
ReLU(inplace)  saved for backward:   6.13 MB
checkpointed   saved for backward:   0.12 MB
```

Counting saved tensors measures the activation memory that a forward pass pins until backward. The in-place ReLU shows the *same* saved bytes: ReLU's backward needs its output in both variants, and the next `Linear` saves that same tensor (the hook counts a tensor once per save, so shared storage is counted twice, overstating the true memory). In-place ReLU only avoids allocating a separate output buffer during the forward pass, which this hook does not see. With non-reentrant checkpointing, only the input of the checkpointed segment is saved during the forward pass and the rest is recomputed during backward ([Chapter 23](23-performance.md)).

</details>

### Exercise 12.13.14 ★★★ — Three silent bugs in one function

The function below trains a classifier and reports validation accuracy. It contains three silent bugs from 12.10. Find them, fix them, and compare the accuracies.

<details markdown="1"><summary>Solution</summary>

The bugs: (1) the scheduler is stepped every batch although its `step_size` is meant in epochs; (2) the model is never put back into train mode after validation; (3) inputs and labels are shuffled with different permutations.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(3000, 20)
y = (X[:, :5].sum(1) > 0).long() + (X[:, 5:10].sum(1) > 0).long()     # 3 classes
Xtr, ytr, Xva, yva = X[:2400], y[:2400], X[2400:], y[2400:]

def train(fixed, epochs=10):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.1)      # meant: decay after 5 epochs
    g = torch.Generator().manual_seed(2)
    for epoch in range(epochs):
        if fixed or epoch == 0:
            model.train()                                                     # bug 2 when not fixed
        px = torch.randperm(2400, generator=g)
        py = px if fixed else torch.randperm(2400, generator=g)               # bug 3 when not fixed
        for bx, by in zip(px.split(64), py.split(64)):
            loss = nn.functional.cross_entropy(model(Xtr[bx]), ytr[by])
            opt.zero_grad(); loss.backward(); opt.step()
            if not fixed:
                sched.step()                                                  # bug 1: per batch
        if fixed:
            sched.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
    return acc, opt.param_groups[0]["lr"]

for fixed in (False, True):
    acc, lr = train(fixed)
    print(f"fixed={fixed}: val acc {acc:.3f}, final lr {lr:.1e}")
```

What you should see:

```text
fixed=False: val acc 0.492, final lr 1.0e-77
fixed=True: val acc 0.940, final lr 1.0e-03
```

With the bugs, the separate shuffle destroys the input–label correspondence (accuracy near the majority-class rate) and the per-batch scheduler decays the learning rate by $0.1$ every 5 *batches*, i.e. to essentially zero within the first epoch. After the fixes, accuracy is high and the learning rate has been decayed twice, after epochs 5 and 10.

</details>

### Exercise 12.13.15 ★★★ — A minimal "model doctor"

Combine the checks of this chapter into `diagnose(model_fn, X, y, K)` returning a dictionary with: initial loss versus $\log K$, final loss after overfitting one batch of 32 examples, batch independence (eval mode), and the list of parameters without gradient. Run it on a correct model and on a model with two planted bugs.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

def diagnose(model_fn, X, y, K, steps=400):
    report = {}
    torch.manual_seed(0)
    model = model_fn()
    with torch.no_grad():
        model.eval()
        report["init_loss"] = round(nn.functional.cross_entropy(model(X), y).item(), 3)
    report["log_K"] = round(math.log(K), 3)
    # batch independence in eval mode
    xg = X[:6].clone().requires_grad_()
    model(xg)[2].sum().backward()
    report["batch_independent"] = bool((xg.grad.abs().sum(1)[[0, 1, 3, 4, 5]] == 0).all())
    # gradient audit
    model.zero_grad(set_to_none=True)
    model.train()
    nn.functional.cross_entropy(model(X[:32]), y[:32]).backward()
    report["no_grad_params"] = [n for n, p in model.named_parameters() if p.grad is None]
    # overfit one batch
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(X[:32]), y[:32])
        opt.zero_grad(); loss.backward(); opt.step()
    report["overfit_loss"] = round(loss.item(), 4)
    return report

class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 4))
    def forward(self, x):
        return self.body(x)

class Buggy(Good):
    def __init__(self):
        super().__init__()
        self.extra = nn.Linear(64, 64)                          # never used
    def forward(self, x):
        h = self.body(x)
        return h - h.mean(0, keepdim=True)                      # mixes the batch

torch.manual_seed(0)
X, y = torch.randn(256, 10), torch.randint(0, 4, (256,))
print("good :", diagnose(Good, X, y, 4))
print("buggy:", diagnose(Buggy, X, y, 4))
```

What you should see:

```text
good : {'init_loss': 1.417, 'log_K': 1.386, 'batch_independent': True, 'no_grad_params': [], 'overfit_loss': 0.0003}
buggy: {'init_loss': 1.407, 'log_K': 1.386, 'batch_independent': False, 'no_grad_params': ['extra.weight', 'extra.bias'], 'overfit_loss': 0.0003}
```

The good model passes all checks: initial loss near $\log 4$, batch independence, every parameter has a gradient, and it memorizes 32 random labels. The buggy model is flagged twice: it is not batch-independent (subtracting the batch mean couples examples) and `extra.*` never receives a gradient. Note that it still overfits the single batch — no single check catches everything, which is why the doctor runs several. Make such a function part of your project's test suite ([Chapter 31](31-research-engineering.md)).

</details>

## 12.14 Projects

!!! example "Project 12.1 — A bug zoo"
    Collect 25 silent bugs (start from 12.10 and the table of symptoms in 12.1), each as a minimal reproducer, a test that detects it, and a fix. Organize them by the check that catches them (data, shapes, initial loss, overfit-one-batch, gradient audit, mode, batch independence). Measure which checks have the highest "catch rate" over your zoo.

!!! example "Project 12.2 — A training-health dashboard"
    Build a callback for the `Trainer` of [Chapter 10](10-training-loop.md) that logs, every $k$ steps: per-layer gradient norms, update-to-weight ratios, fraction of dead units, activation statistics, the loss scale (if mixed precision is used), and the number of non-finite values. Write rules that raise warnings (vanishing gradients, exploding updates, dead layers) and test them on deliberately broken models.

!!! example "Project 12.3 — Numerically robust scientific losses (science angle)"
    Take three physics-inspired models — a pair potential with a cutoff function, a variational wavefunction whose loss contains $\log|\psi|^2$ ([Chapter 29](29-quantum-differentiable-physics.md)), and a PINN loss with second derivatives ([Chapter 27](27-physics-informed-operators.md)) — and find all inputs that produce non-finite values or gradients (zero distances, nodes of $\psi$, extreme coordinates). Make each implementation robust, prove it with tests (gradcheck, finite differences, symmetry checks such as $\sum_i F_i=0$) and measure the cost of the safeguards.

!!! example "Project 12.4 — Profile and accelerate a real step"
    Profile one training step of a model from Part III of the course (forward, backward, optimizer, data). Produce a breakdown table, identify the top three costs, remove them (vectorization, fewer synchronizations, better data loading, fused optimizer `foreach=True`/`fused=True`, `torch.compile` from [Chapter 23](23-performance.md)) and report the speedup with `torch.utils.benchmark` and confidence intervals.

## 12.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Automatic detection of silent bugs in ML code | Static analysis of tensor shapes, property-based testing of models, invariant mining from training traces | ICSE, FSE, MLSys |
| Diagnosing training instabilities at scale | Spectral and curvature monitoring, loss-spike prediction, logit and attention-entropy tracking | ICML, NeurIPS, ICLR |
| Numerically robust differentiable programs | Automatic detection of non-differentiable points, safe-gradient transformations, mixed-precision error analysis | PLDI, OOPSLA, SIAM J. Sci. Comput. |
| Performance debugging of compiled and distributed programs | Holistic tracing across Python, compiler and kernels; automatic bottleneck attribution | MLSys, OSDI, SC |
| Reproducibility audits of scientific ML | Re-running published pipelines, unit tests for physical invariants, data-leakage detection | Patterns, Digital Discovery, npj Comput. Mater. |

## 12.16 Summary

* Debug by testing hypotheses: reproduce, reduce, look at the data, check the initial loss, overfit one batch, audit gradients, compare with a baseline, change one thing at a time.
* Silent shape bugs come from broadcasting (`(N,1)` vs `(N,)`), wrong reduction axes, and `view`/`reshape` where `permute` was needed. Assert shapes at module boundaries, trace shapes with hooks, and run the batch-independence test.
* NaNs come from `log(0)`, overflow, division by zero, derivative singularities (`sqrt` at 0) and too-large learning rates. Work in log space, clamp, use the double-`where` trick, locate the first non-finite activation with forward hooks, and use anomaly detection (slow, NaN-only) for backward-pass NaNs.
* Gradient audits catch unused, frozen and disconnected parameters, vanishing and exploding gradients, and unhealthy update-to-weight ratios. Verify hand-written gradients with finite differences and `gradcheck`.
* Time code with warm-up, synchronization and repetition (`torch.utils.benchmark`); read `torch.profiler` tables (self vs total time, call counts, memory) and traces; check whether the loop waits for data.
* Memory grows when tensors with graphs survive an iteration (loss accumulators, hooks, caches, `retain_graph`); measure with graph sizes, saved-tensor hooks, RSS or the CUDA memory API and snapshots.
* Know the classic silent bugs: softmax before cross-entropy, separately shuffled labels, parameters missing from the optimizer, swapped loss arguments, `.data` and in-place edits, missing or extra `detach()`, `eval()` never undone, plain Python lists of modules.

**Quiz:** [100 questions on this chapter](../quizzes/12-debugging-profiling-quiz.md)

**Further reading:**

* PyTorch documentation: "Autograd mechanics" (anomaly detection, saved tensors hooks), `torch.autograd.gradcheck`, `torch.profiler` and the profiler recipe, `torch.utils.benchmark`, "Understanding CUDA memory usage" (memory snapshots), `torch.testing` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
* A. Karpathy, "A Recipe for Training Neural Networks" (2019) — the overfit-one-batch and batch-independence checks.
* E. Breck et al., "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction", IEEE Big Data (2017).
* Y. Zhang, Y. Chen, S.-C. Cheung, Y. Xiong and L. Zhang, "An Empirical Study on TensorFlow Program Bugs", ISSTA (2018); N. Humbatova et al., "Taxonomy of Real Faults in Deep Learning Systems", ICSE (2020).
* M. Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities", ICLR (2024).
* N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002) — floating-point error analysis behind the stable formulations used here.
