# Appendix B — Common PyTorch errors and silent bugs

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This appendix is a catalogue of the errors and silent bugs that every PyTorch user meets, from the first shape mismatch to subtle gradient and numerics problems. Each entry has:

- a **minimal runnable reproducer** that triggers the problem, catches the exception with `try/except` and prints its first line (or, for silent bugs, prints the wrong result);
- **what you should see** when you run it with PyTorch 2.x on a CPU (error messages can change slightly between versions; the first words are stable);
- **why** it happens, and the **fix**, which the same block demonstrates.

Entries are grouped by theme. Search this page for the first words of your error message. The chapters that discuss each topic in depth are linked from the entries; [Chapter 12](../chapters/12-debugging-profiling.md) covers the general debugging workflow.

Every block defines the same two-line helper `show(e)`, which prints the exception type and the first line of its message.

!!! tip "Five habits that prevent most entries below"
    1. Print shapes and dtypes at every new step (`print(x.shape, x.dtype, x.device)`), or assert them.
    2. Overfit one small batch before training for real ([Chapter 12](../chapters/12-debugging-profiling.md)).
    3. Call `model.train()` / `model.eval()` explicitly, and `optimizer.zero_grad()` every step.
    4. Turn warnings into errors while debugging: `python -W error train.py`.
    5. Keep a tiny CPU test suite ([Chapter 31](../chapters/31-research-engineering.md)) and run it after every change.

---

## Shapes and broadcasting

### B.1 Matrix shapes cannot be multiplied

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
layer = torch.nn.Linear(10, 4)
x = torch.randn(8, 12)                      # 12 features, but the layer expects 10
try:
    layer(x)
except RuntimeError as e:
    show(e)
print("fixed:", layer(torch.randn(8, 10)).shape)
```

**What you should see:** `RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (8x12 and 10x4)` and then `fixed: torch.Size([8, 4])`. The message gives both shapes: the input as `8x12` and the transposed weight as `10x4`; the two inner numbers (12 and 10) must agree.

**Why:** `nn.Linear(in_features, out_features)` computes `x @ W.T` with `W` of shape `(out, in)`, so the last dimension of `x` must equal `in_features`. **Fix:** make the layer's `in_features` match the data (print `x.shape` just before the layer), or use `nn.LazyLinear(4)`, which infers it on the first call. After a convolutional stack, compute the flattened size with a dummy forward pass rather than by hand.

### B.2 Sizes must match at a non-singleton dimension

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
a, b = torch.randn(4, 3), torch.randn(4)
try:
    a + b                                   # trailing dims 3 and 4 do not broadcast
except RuntimeError as e:
    show(e)
print("fixed:", (a + b[:, None]).shape)     # make b a column: (4, 1) broadcasts against (4, 3)
```

**What you should see:** `RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 1` and `fixed: torch.Size([4, 3])`.

**Why:** broadcasting aligns shapes from the *right*: `(4, 3)` and `(4,)` compare 3 with 4. **Fix:** insert the missing axis explicitly (`b[:, None]` or `b.unsqueeze(1)`). See [Chapter 3](../chapters/03-tensors-advanced.md) for the rules.

### B.3 `view` on a non-contiguous tensor

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.randn(4, 6).t()                   # transposed: strides no longer row-major
try:
    x.view(24)
except RuntimeError as e:
    show(e)
print("fixed:", x.reshape(24).shape, x.contiguous().view(24).shape)
```

**What you should see:** `RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.` and `fixed: torch.Size([24]) torch.Size([24])`.

**Why:** `view` never copies; it can only reinterpret memory whose layout is compatible with the new shape. **Fix:** use `reshape` (which copies only when needed) or call `.contiguous()` first.

### B.4 Concatenating tensors of different sizes

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
a, b = torch.randn(2, 3), torch.randn(2, 4)
try:
    torch.cat([a, b], dim=0)                # dim 1 differs (3 vs 4), so rows cannot be stacked
except RuntimeError as e:
    show(e)
print("fixed:", torch.cat([a, b], dim=1).shape)
```

**What you should see:** `RuntimeError: Sizes of tensors must match except in dimension 0. Expected size 3 but got size 4 for tensor number 1 in the list.` and `fixed: torch.Size([2, 7])`.

**Why:** `torch.cat` requires equal sizes in every dimension except the one being concatenated (`torch.stack` requires *all* sizes equal). **Fix:** concatenate along the dimension that differs, or pad/project the tensors to a common size.

### B.5 Silent bug: the `(N, 1)` vs `(N,)` loss broadcast

```python
import warnings, torch
torch.set_num_threads(1)
torch.manual_seed(0)
pred = torch.randn(5, 1)                    # model output with a trailing dimension of 1
target = torch.randn(5)                     # targets without it
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    wrong = torch.nn.functional.mse_loss(pred, target)
print("warning:", str(w[0].message)[:70] if w else None)
print("broadcast shape:", (pred - target).shape)
right = torch.nn.functional.mse_loss(pred.squeeze(-1), target)
print(f"wrong loss {wrong.item():.4f}  vs  right loss {right.item():.4f}")
```

**What you should see:** the warning `Using a target size (torch.Size([5])) that is different to the input s...` (cut by the print), the broadcast shape `torch.Size([5, 5])`, and two different losses: about 2.29 for the broadcast version and 4.07 for the correct one.

**Why:** `(5, 1) - (5,)` broadcasts to `(5, 5)`: every prediction is compared with every target. The loss is a plausible number and training "works", but it optimizes the wrong objective. PyTorch warns, but warnings are easy to miss. **Fix:** make shapes identical (`squeeze(-1)` the prediction or `unsqueeze(-1)` the target), and assert `pred.shape == target.shape` in your training step.

### B.6 Silent bug: softmax over the wrong dimension

```python
import torch
torch.set_num_threads(1)
logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])   # (batch=2, classes=3)
wrong = logits.softmax(dim=0)               # normalizes across the batch
right = logits.softmax(dim=-1)              # normalizes across classes
print("row sums wrong:", wrong.sum(-1).tolist())
print("row sums right:", right.sum(-1).tolist())
```

**What you should see:** row sums of about 1.45 and 1.55 for the wrong dimension, and 1.0 (to float32 round-off) for `dim=-1`.

**Why:** with `dim=0` each *column* sums to one, so each example's "probabilities" depend on the other examples in the batch. **Fix:** always pass `dim=-1` (classes last), and test that rows sum to one.

### B.7 Silent bug: an LSTM fed `(batch, seq, feature)` without `batch_first=True`

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
x = torch.randn(4, 7, 3)                    # (batch=4, seq=7, features=3)
lstm = torch.nn.LSTM(3, 5)                  # default batch_first=False expects (seq, batch, feat)
out, (h, c) = lstm(x)                       # runs without error ...
print("output", tuple(out.shape), "final hidden", tuple(h.shape))   # ... but treats 4 as the time axis
lstm_bf = torch.nn.LSTM(3, 5, batch_first=True)
out, (h, c) = lstm_bf(x)
print("fixed: output", tuple(out.shape), "final hidden", tuple(h.shape))
```

**What you should see:** `output (4, 7, 5) final hidden (1, 7, 5)` — a final hidden state for 7 "sequences" although the batch has 4 — and, with `batch_first=True`, `output (4, 7, 5) final hidden (1, 4, 5)`.

**Why:** recurrent layers default to `(seq, batch, feature)`. A batch-first tensor is silently interpreted as a sequence of length 4 with batch size 7; the final hidden state then has the wrong batch size or, worse, mixes examples over "time". **Fix:** pass `batch_first=True` (also for `nn.TransformerEncoderLayer` and `nn.MultiheadAttention`) and check the hidden-state shape ([Chapter 14](../chapters/14-rnns.md)).

---

## Dtypes and devices

### B.8 Float and double in the same operation

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
import numpy as np
x = torch.from_numpy(np.random.rand(4, 3))  # NumPy defaults to float64
layer = torch.nn.Linear(3, 2)               # parameters are float32
try:
    layer(x)
except RuntimeError as e:
    show(e)
print("fixed:", layer(x.float()).dtype)
```

**What you should see:** `RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float` and `fixed: torch.float32`.

**Why:** NumPy arrays are `float64` by default and `torch.from_numpy` keeps the dtype, while modules are `float32`. **Fix:** convert inputs with `.float()` (or `torch.as_tensor(arr, dtype=torch.float32)`), or convert the model with `.double()` for high-precision work ([Chapter 2](../chapters/02-tensors-basics.md)).

### B.9 Integer inputs to a floating-point layer

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.tensor([[1, 2, 3]])               # int64
try:
    torch.nn.Linear(3, 1)(x)
except RuntimeError as e:
    show(e)
print("fixed:", torch.nn.Linear(3, 1)(x.float()).shape)
```

**What you should see:** `RuntimeError: mat1 and mat2 must have the same dtype, but got Long and Float` and `fixed: torch.Size([1, 1])`.

**Why:** `torch.tensor` of Python integers gives `int64`, and matrix multiplication needs matching floating dtypes. **Fix:** create features as floats (`torch.tensor([[1., 2., 3.]])` or `.float()`). Integer tensors are for indices and labels.

### B.10 In-place float update of an integer tensor

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
counts = torch.tensor([1, 2, 3])
try:
    counts += 0.5                           # result is float but the tensor is int64
except RuntimeError as e:
    show(e)
counts = counts + 0.5                       # out-of-place: type promotion to float
print("fixed:", counts, counts.dtype)
```

**What you should see:** `RuntimeError: result type Float can't be cast to the desired output type Long` and `fixed: tensor([1.5000, 2.5000, 3.5000]) torch.float32`.

**Why:** in-place operations cannot change a tensor's dtype, and type promotion would require a float result. **Fix:** use the out-of-place form, or create the tensor with a float dtype from the start.

### B.11 Tensors on different devices

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
# The "meta" device stands in for a GPU here, so the block runs on any machine.
model = torch.nn.Linear(2, 2).to("meta")
x = torch.randn(1, 2)                       # still on the CPU
try:
    model(x)
except RuntimeError as e:
    show(e)
print("fixed: move the input to the model's device ->", x.to("meta").device)
```

**What you should see:** `RuntimeError: Tensor on device meta is not on the expected device cpu!` (the wording on a GPU is given below) and `fixed: move the input to the model's device -> meta`.

**Why:** every tensor in an operation must live on the same device; `model.to(device)` moves parameters and buffers, not your data. On a GPU the message reads "Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!". **Fix:** move each batch with `x = x.to(device)` (and targets too), and create new tensors with `device=x.device` inside `forward`.

### B.12 Converting a tensor that requires grad to NumPy

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
w = torch.randn(3, requires_grad=True)
try:
    w.numpy()
except RuntimeError as e:
    show(e)
print("fixed:", w.detach().numpy().shape)   # on a GPU: w.detach().cpu().numpy()
```

**What you should see:** `RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.` and `fixed: (3,)`.

**Why:** a NumPy array shares memory but not the autograd graph, so PyTorch refuses to silently drop gradient tracking. **Fix:** `.detach()` first (and `.cpu()` for GPU tensors).

### B.13 Asking for gradients of an integer tensor

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
try:
    torch.tensor([1, 2, 3], requires_grad=True)
except RuntimeError as e:
    show(e)
print("fixed:", torch.tensor([1.0, 2.0, 3.0], requires_grad=True).requires_grad)
```

**What you should see:** `RuntimeError: Only Tensors of floating point and complex dtype can require gradients` and `fixed: True`.

**Why:** gradients are only defined for floating-point and complex tensors. **Fix:** use a float dtype; integer quantities (indices, counts) are never differentiated.

### B.14 Silent bug: catastrophic absorption in float32

```python
import torch
torch.set_num_threads(1)
big = torch.tensor(1e8, dtype=torch.float32)
print("float32: (1e8 + 1) - 1e8 =", ((big + 1) - big).item())
print("float64: (1e8 + 1) - 1e8 =", ((big.double() + 1) - big.double()).item())
x = torch.full((10_000_000,), 0.1)
print(f"float32 sum of 1e7 x 0.1 = {x.sum().item():.4f}   float64 = {x.double().sum().item():.4f}")
```

**What you should see:** `(1e8 + 1) - 1e8` is `0.0` in float32 and `1.0` in float64; the float32 sum of ten million 0.1s is about 999999.44 instead of 1,000,000 (the float64 sum is 1000000.0149, itself not exact because 0.1 is not representable in binary).

**Why:** `float32` has 24 significant bits (about 7 decimal digits); adding 1 to $10^8$ is below the spacing of representable numbers there (8). Long sums accumulate rounding error, and 0.1 is not exactly representable in binary. **Fix:** subtract large offsets before computing (centre your data, use energies relative to a reference), use `float64` for sensitive scientific quantities, and prefer library reductions over Python loops ([Chapter 6](../chapters/06-numerics-linalg.md)).

---

## Autograd

### B.15 Backward through the graph a second time

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.randn(3, requires_grad=True)
y = (x.exp() * 2).sum()
y.backward()
try:
    y.backward()                            # the saved tensors of the graph were freed
except RuntimeError as e:
    show(e)
y = (x.exp() * 2).sum()                     # fix 1: rebuild the graph (normal training loop)
y.backward(retain_graph=True); y.backward() # fix 2: keep it, if you really need two passes
print("fixed: x.grad accumulated over 3 backward passes:", x.grad.shape)
```

**What you should see:** `RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). ...` (one long line that continues with the advice about `retain_graph=True`), then the `fixed:` line.

**Why:** to save memory, autograd frees intermediate values once `backward` has used them. A common cause is reusing a tensor computed *outside* the loop (e.g. a normalization statistic or a target computed with a graph). **Fix:** recompute the forward pass each iteration, `.detach()` tensors that should be constants, or pass `retain_graph=True` only when a second backward is really intended.

### B.16 In-place modification of a value needed for the gradient

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.randn(3, requires_grad=True)
y = x.sigmoid()                             # sigmoid's backward needs its own output y
z = y * 2
y.mul_(3)                                   # in-place change bumps y's version counter
try:
    z.sum().backward()
except RuntimeError as e:
    show(e)
y = x.sigmoid(); z = y * 2; y = y * 3       # fix: out-of-place
z.sum().backward(); print("fixed:", x.grad.shape)
```

**What you should see:** `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [3]], which is output 0 of Sigmoid, is at version 1; expected version 0 instead. Hint: ...` and `fixed: torch.Size([3])`. The message names the tensor (output of `Sigmoid`) and its version numbers, which points straight at the in-place operation.

**Why:** autograd stores tensors it needs for the backward pass and checks their *version counter*; an in-place op invalidates them. **Fix:** use out-of-place operations (`y = y * 3`, `F.relu(x)` instead of `inplace=True`) where the value is needed later ([Chapter 3](../chapters/03-tensors-advanced.md)).

### B.17 In-place operation on a leaf that requires grad

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
w = torch.randn(3, requires_grad=True)
try:
    w -= 0.1 * torch.ones(3)                # e.g. a hand-written SGD step outside no_grad
except RuntimeError as e:
    show(e)
with torch.no_grad():                       # fix: parameter updates are not part of the graph
    w -= 0.1 * torch.ones(3)
print("fixed: still a leaf that requires grad:", w.is_leaf, w.requires_grad)
```

**What you should see:** `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.` and `fixed: still a leaf that requires grad: True True`.

**Why:** modifying a leaf in place would make the recorded graph refer to a value that no longer exists. **Fix:** wrap manual updates in `torch.no_grad()` (this is what optimizers do internally).

### B.18 `grad` can be implicitly created only for scalar outputs

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.randn(3, requires_grad=True)
y = x ** 2                                  # a vector
try:
    y.backward()
except RuntimeError as e:
    show(e)
y.sum().backward()                          # fix: reduce to a scalar loss
print("fixed:", torch.allclose(x.grad, 2 * x))
```

**What you should see:** `RuntimeError: grad can be implicitly created only for scalar outputs` and `fixed: True`.

**Why:** `backward()` without arguments computes the gradient of a scalar. For a vector output it needs a vector to contract with (a vector–Jacobian product). **Fix:** reduce to a scalar loss, or call `y.backward(gradient=v)`; for full Jacobians use `torch.func.jacrev` ([Chapter 5](../chapters/05-autograd-advanced.md)).

### B.19 "element 0 of tensors does not require grad"

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
model = torch.nn.Linear(2, 1)
x = torch.randn(4, 2)
with torch.no_grad():
    loss = model(x).pow(2).mean()           # computed under no_grad: no graph
try:
    loss.backward()
except RuntimeError as e:
    show(e)
loss = model(x).pow(2).mean(); loss.backward()
print("fixed:", model.weight.grad.shape)
```

**What you should see:** `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn` and `fixed: torch.Size([1, 2])`.

**Why:** the loss has no `grad_fn` because it was computed under `no_grad`/`inference_mode`, from detached tensors, or with all parameters frozen (`requires_grad=False`). **Fix:** compute the training loss with grad enabled; check `loss.requires_grad` and `loss.grad_fn` when debugging.

### B.20 Silent bug: gradients accumulate when `zero_grad` is forgotten

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
w = torch.ones(1, requires_grad=True)
for step in range(3):
    loss = (3 * w).sum()
    loss.backward()                         # no zero_grad: gradients add up
    print(f"step {step}: w.grad = {w.grad.item()}")
w.grad = None                               # fix: optimizer.zero_grad() (set_to_none) every step
(3 * w).sum().backward(); print("fixed:", w.grad.item())
```

**What you should see:** `w.grad` of 3.0, 6.0 and 9.0 over three steps — the gradient of one step is 3 — and 3.0 after clearing.

**Why:** `.grad` accumulates by design (useful for gradient accumulation). Forgetting to clear it makes the effective learning rate grow with the step count and the updates depend on all past batches. **Fix:** call `optimizer.zero_grad()` once per optimizer step ([Chapter 10](../chapters/10-training-loop.md)).

### B.21 Silent bug: a `detach` that cuts the gradient

```python
import torch
torch.set_num_threads(1)
x = torch.randn(3, requires_grad=True)
w = torch.randn(3, requires_grad=True)
h = (x * w).detach()                        # e.g. "to save memory" or copied from a logging line
loss = (h * 2 + w).sum()
loss.backward()
print("grad of w:", w.grad, " grad of x:", x.grad)
w.grad = None
loss = ((x * w) * 2 + w).sum(); loss.backward()
print("fixed grad of w:", w.grad)
```

**What you should see:** the gradient of `w` is all ones (only the direct `+ w` path), the gradient of `x` is `None` (it never entered the graph), and with the detach removed `w` receives the full gradient `2x + 1`.

**Why:** `detach()` (and `.data`, `.item()`, `.numpy()`) produce values with no history; gradients through that path are silently zero, so parts of the model never learn. **Fix:** only detach intentionally (targets, logging, EMA teachers); test that every parameter receives a non-zero gradient ([Chapter 31](../chapters/31-research-engineering.md)).

### B.22 Silent bug: NaN gradient from a hand-written distance at zero

```python
import torch
torch.set_num_threads(1)
pos = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
d = pos[:, None, :] - pos[None, :, :]       # includes the zero self-distance on the diagonal
r = (d ** 2).sum(-1).sqrt()                 # hand-written distance, as in many descriptor codes
energy = (torch.exp(-r) * (1 - torch.eye(2))).sum()   # the diagonal is masked out ...
energy.backward()
print("gradient:", pos.grad)                # ... but its gradient is still NaN
pos.grad = None
r2 = (d ** 2).sum(-1).masked_fill(torch.eye(2, dtype=torch.bool), 1.0)   # fix: fill before sqrt
energy = (torch.exp(-r2.sqrt()) * (1 - torch.eye(2))).sum(); energy.backward()
print("fixed gradient:", pos.grad)
```

**What you should see:** a gradient full of `nan` for both atoms, although the energy itself is finite and correct, and after the fix the expected gradient (±0.7358 along $x$, i.e. $\pm e^{-1}\cdot2$ for the two ordered pairs).

**Why:** the derivative of $\sqrt{s}$ at $s=0$ is infinite; the chain rule multiplies it by $\partial s/\partial\mathbf d=2\mathbf d=0$, and $0\times\infty=\text{NaN}$. Masking *after* the square root does not help, because the NaN is produced inside the backward pass and $0\times\text{NaN}=\text{NaN}$. (`torch.linalg.vector_norm` and `Tensor.norm` define a zero subgradient at the origin in PyTorch 2.x, so they do not show this problem; hand-written square roots, `pow(0.5)` and many custom distance functions do.) **Fix:** replace the problematic entries *before* the non-differentiable operation (as Capstone 1 does), use `torch.linalg.vector_norm`, or add a small epsilon inside the square root ([Chapter 28](../chapters/28-ml-interatomic-potentials.md)).

### B.23 Silent bug: NaN gradients through `torch.where`

```python
import torch
torch.set_num_threads(1)
x = torch.tensor([-1.0, 4.0], requires_grad=True)
y = torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))  # sqrt(-1) = NaN in the unused branch
y.sum().backward()
print("value:", y.detach(), " gradient:", x.grad)
x.grad = None
safe = torch.where(x > 0, x, torch.ones_like(x))            # fix: make the unused branch safe
y = torch.where(x > 0, torch.sqrt(safe), torch.zeros_like(x)); y.sum().backward()
print("fixed gradient:", x.grad)
```

**What you should see:** a correct value `[0., 2.]` but a gradient `[nan, 0.2500]`, and after the fix `[0.0000, 0.2500]`.

**Why:** `torch.where` evaluates both branches and back-propagates into both; the masked branch's gradient is multiplied by zero, but $0\times\text{NaN}=\text{NaN}$. The *value* is correct (0 for the negative entry), which is what makes the bug hard to see. **Fix:** sanitize the *input* of the dangerous branch (the "double where" trick), or use functions that are safe everywhere (`torch.log1p`, `F.softplus`, `torch.xlogy`).

### B.24 Detecting the op that produced a NaN

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.tensor([0.0], requires_grad=True)
with torch.autograd.detect_anomaly(check_nan=True):
    try:
        y = torch.sqrt(x) * 0.0             # forward is fine (0), backward gives 0 * inf = NaN
        y.backward()
    except RuntimeError as e:
        show(e)
```

**What you should see:** `RuntimeError: Function 'SqrtBackward0' returned nan values in its 0th output.` (plus, on standard error, a warning with the forward-pass traceback of the `sqrt` call).

**Why:** NaNs usually appear in the backward pass far from where they are noticed. Anomaly detection checks each backward function's output and names the culprit (here `SqrtBackward0`), and it also prints the forward stack trace of that op as a warning. **Fix:** use it while debugging only (it is slow), then apply B.22/B.23-style fixes ([Chapter 12](../chapters/12-debugging-profiling.md)).

---

## Modules and losses

### B.25 Layers in a Python list are not registered

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]    # plain list: invisible to nn.Module
class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
print("parameters seen by the optimizer: Bad", len(list(Bad().parameters())),
      "| Good", len(list(Good().parameters())))
```

**What you should see:** `parameters seen by the optimizer: Bad 0 | Good 6`.

**Why:** `nn.Module` registers submodules assigned as attributes, but not those hidden inside Python lists or dicts. The optimizer, `.to(device)`, `state_dict` and `train()/eval()` all miss them; the model trains only partially and saves incomplete checkpoints — silently. **Fix:** use `nn.ModuleList` / `nn.ModuleDict` (and `nn.ParameterList` for raw parameters) ([Chapter 7](../chapters/07-nn-module.md)).

### B.26 Assigning a submodule before `super().__init__()`

```python
import torch.nn as nn
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
class Broken(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(2, 2)           # nn.Module.__init__ has not run yet
        super().__init__()
try:
    Broken()
except AttributeError as e:
    show(e)
```

**What you should see:** `AttributeError: cannot assign module before Module.__init__() call`.

**Why:** `nn.Module.__setattr__` needs the internal registries that `nn.Module.__init__` creates. **Fix:** call `super().__init__()` as the first line of every module's `__init__`.

### B.27 An optimizer with no parameters

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
model = torch.nn.Linear(3, 1)
for p in model.parameters():
    p.requires_grad_(False)                 # e.g. "freeze everything" before fine-tuning
try:
    torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
except ValueError as e:
    show(e)
```

**What you should see:** `ValueError: optimizer got an empty parameter list`.

**Why:** the filtered parameter list is empty (everything was frozen, or the generator `model.parameters()` was already consumed by an earlier loop). **Fix:** unfreeze the layers you intend to train before building the optimizer, and pass a list (not an exhausted generator).

### B.28 Cross-entropy with floating-point class indices

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
logits = torch.randn(4, 3)
target = torch.tensor([0.0, 2.0, 1.0, 1.0])  # class indices stored as floats
try:
    torch.nn.functional.cross_entropy(logits, target)
except RuntimeError as e:
    show(e)
print("fixed:", torch.nn.functional.cross_entropy(logits, target.long()).shape)
```

**What you should see:** `RuntimeError: expected target dtype to be Long or Byte, but got Float` and `fixed: torch.Size([])` (a scalar loss).

**Why:** `cross_entropy` accepts either integer class indices of shape `(N,)` or class *probabilities* of shape `(N, C)` (floats). Float indices of shape `(N,)` are neither. **Fix:** `target.long()`; keep labels as `int64` from the dataset onwards.

### B.29 Target class out of range

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
logits = torch.randn(2, 3)                  # 3 classes: valid targets are 0, 1, 2
try:
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 3]))
except IndexError as e:
    show(e)
```

**What you should see:** `IndexError: Target 3 is out of bounds.`

**Why:** a label equals or exceeds the number of output units: labels are 1-based, the output layer is too small, or a padding label like `-1`/`255` was not passed as `ignore_index`. On a GPU this appears as an opaque "device-side assert triggered". **Fix:** check `target.min()`, `target.max()` against `num_classes`, and use `ignore_index` for padding.

### B.30 Batch sizes of input and target differ

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
logits = torch.randn(8, 5)
target = torch.randint(0, 5, (4,))
try:
    torch.nn.functional.cross_entropy(logits, target)
except ValueError as e:
    show(e)
```

**What you should see:** `ValueError: Expected input batch_size (8) to match target batch_size (4).`

**Why:** typically a `view(-1, C)` that merged the wrong dimensions, or sequence models where logits are `(B, T, C)` and targets `(B, T)` but only one of them was flattened. **Fix:** flatten both consistently: `logits.reshape(-1, C)` and `target.reshape(-1)`.

### B.31 Silent bug: softmax before `CrossEntropyLoss`

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
logits = torch.tensor([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0]])
target = torch.tensor([0, 1])
right = torch.nn.functional.cross_entropy(logits, target)
wrong = torch.nn.functional.cross_entropy(logits.softmax(-1), target)   # double softmax
print(f"correct loss {right.item():.4f}   loss on softmax outputs {wrong.item():.4f}")
```

**What you should see:** a correct loss of about 0.0007 for confident correct logits, but about 0.55 when the same predictions are passed through softmax first.

**Why:** `CrossEntropyLoss` applies `log_softmax` itself. Feeding probabilities squashes the logits into $[0,1]$, so even perfect predictions have a large loss and tiny gradients; training is slow and calibration is broken, with no error raised. **Fix:** pass raw logits (and use `NLLLoss` only with `log_softmax` outputs) ([Chapter 8](../chapters/08-losses-optimizers.md)).

### B.32 Conv2d on an image without batch or channel dimension

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
conv = torch.nn.Conv2d(1, 8, 3)
img = torch.randn(28, 28)                   # (H, W) only
try:
    conv(img)
except RuntimeError as e:
    show(e)
print("fixed:", conv(img[None, None]).shape)  # (N=1, C=1, H, W)
```

**What you should see:** `RuntimeError: Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: [28, 28]` and `fixed: torch.Size([1, 8, 26, 26])`.

**Why:** `Conv2d` expects `(N, C, H, W)` (or unbatched `(C, H, W)`). **Fix:** add the missing axes with `unsqueeze`/`None` indexing; for colour images loaded as `(H, W, C)`, use `permute(2, 0, 1)`.

### B.33 Wrong number of input channels

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
conv = torch.nn.Conv2d(3, 8, 3)             # expects RGB
gray = torch.randn(2, 1, 28, 28)
try:
    conv(gray)
except RuntimeError as e:
    show(e)
print("fixed:", conv(gray.expand(-1, 3, -1, -1)).shape)   # or build the conv with in_channels=1
```

**What you should see:** `RuntimeError: Given groups=1, weight of size [8, 3, 3, 3], expected input[2, 1, 28, 28] to have 3 channels, but got 1 channels instead` and `fixed: torch.Size([2, 8, 26, 26])`.

**Why:** the weight has shape `(out, in, kH, kW)` and `in` must equal the input's channel count. Typical with pretrained RGB models on grayscale data, or channels-last images. **Fix:** match `in_channels`, repeat the grayscale channel, or permute `(N, H, W, C)` to `(N, C, H, W)`.

### B.34 BatchNorm with a batch of one in training mode

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
bn = torch.nn.BatchNorm1d(4).train()
try:
    bn(torch.randn(1, 4))
except ValueError as e:
    show(e)
print("fixed (eval mode uses running statistics):", bn.eval()(torch.randn(1, 4)).shape)
```

**What you should see:** `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 4])` and the fixed shape `torch.Size([1, 4])` in eval mode.

**Why:** the batch variance of a single example is undefined. It happens with a last incomplete batch of size one. **Fix:** `DataLoader(..., drop_last=True)` for training, evaluate in `eval()` mode, or use LayerNorm/GroupNorm, which do not depend on the batch.

### B.35 Embedding index out of range

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
emb = torch.nn.Embedding(10, 4)             # valid indices 0..9
try:
    emb(torch.tensor([3, 10]))
except IndexError as e:
    show(e)
```

**What you should see:** `IndexError: index out of range in self`.

**Why:** a token id is at least `num_embeddings`: the vocabulary grew after the model was built, special tokens were added, or positions exceed the context length (Capstone 6 hit exactly this when generating past `CTX`). **Fix:** size the embedding from the tokenizer (`len(vocab)`), crop sequences to the context length, and assert `ids.max() < num_embeddings`.

### B.36 Silent bug: evaluating without `model.eval()`

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 1))
x = torch.randn(3, 4)
with torch.no_grad():
    a, b = model(x), model(x)               # still in training mode: dropout is active
    print("train mode, two calls equal:", torch.equal(a, b))
    model.eval()
    print("eval mode, two calls equal: ", torch.equal(model(x), model(x)))
```

**What you should see:** `train mode, two calls equal: False` and `eval mode, two calls equal:  True`.

**Why:** `no_grad` does not change module behaviour; dropout and BatchNorm follow the `training` flag. Evaluation in train mode is noisy and batch-dependent, and BatchNorm statistics drift towards the evaluation data. **Fix:** call `model.eval()` before evaluating and `model.train()` before training again.

---

## Data, saving and loading

### B.37 Default collate cannot stack variable-length samples

```python
import torch
torch.set_num_threads(1)
from torch.utils.data import DataLoader
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
data = [torch.randn(3), torch.randn(5), torch.randn(2)]          # variable-length sequences
try:
    next(iter(DataLoader(data, batch_size=3)))
except RuntimeError as e:
    show(e)
def pad_collate(batch):
    lengths = torch.tensor([len(x) for x in batch])
    return torch.nn.utils.rnn.pad_sequence(batch, batch_first=True), lengths
padded, lengths = next(iter(DataLoader(data, batch_size=3, collate_fn=pad_collate)))
print("fixed:", tuple(padded.shape), lengths.tolist())
```

**What you should see:** `RuntimeError: stack expects each tensor to be equal size, but got [3] at entry 0 and [5] at entry 1` and `fixed: (3, 5) [3, 5, 2]` (padded batch and original lengths).

**Why:** the default `collate_fn` calls `torch.stack`, which needs equal shapes. **Fix:** a custom `collate_fn` that pads (and returns lengths or a mask), or one that concatenates with offsets for graphs ([Chapter 9](../chapters/09-data-pipelines.md); Capstone 5).

### B.38 `load_state_dict` with a `module.` prefix

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
model = nn.Linear(3, 2)
saved = {"module." + k: v for k, v in model.state_dict().items()}   # saved from a DDP/DataParallel wrapper
try:
    nn.Linear(3, 2).load_state_dict(saved)
except RuntimeError as e:
    show(e)
fixed = {k.removeprefix("module."): v for k, v in saved.items()}
print("fixed:", nn.Linear(3, 2).load_state_dict(fixed))
```

**What you should see:** `RuntimeError: Error(s) in loading state_dict for Linear:` (the following lines list `Missing key(s)` `weight`, `bias` and `Unexpected key(s)` `module.weight`, `module.bias`) and `fixed: <All keys matched successfully>`.

**Why:** `DistributedDataParallel` and `DataParallel` wrap the model as `.module`, so keys gain a prefix (`torch.compile` adds `_orig_mod.`). **Fix:** save `model.module.state_dict()` from the wrapper, or strip the prefix when loading as shown. Avoid `strict=False` as a "fix": it silently skips mismatched weights.

### B.39 Shape mismatch when loading a checkpoint

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
old = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 10)).state_dict()   # 10-class head
new = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 5))                  # fine-tune: 5 classes
try:
    new.load_state_dict(old)
except RuntimeError as e:
    show(e)
partial = {k: v for k, v in old.items() if new.state_dict()[k].shape == v.shape}
result = new.load_state_dict(partial, strict=False)
print("missing keys (left at their fresh initialization):", result.missing_keys)
print("fixed: loaded", len(partial), "of", len(old), "tensors")
```

**What you should see:** `RuntimeError: Error(s) in loading state_dict for Sequential:` (followed by `size mismatch for 2.weight ...` lines), then `missing keys (left at their fresh initialization): ['2.weight', '2.bias']` and `fixed: loaded 2 of 4 tensors`.

**Why:** the architecture changed (a new classification head, a different width). **Fix:** load only the matching tensors with `strict=False` and *check* the returned `missing_keys` (here exactly the new head's weight and bias), or rebuild the model with the checkpoint's configuration.

### B.40 `torch.load` refuses arbitrary objects (`weights_only=True`)

```python
import io, torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
class Config:                                # a custom Python object saved inside a checkpoint
    lr = 0.1
buf = io.BytesIO()
torch.save({"state": torch.ones(2), "cfg": Config()}, buf)
buf.seek(0)
try:
    torch.load(buf)                         # PyTorch 2.x default: weights_only=True
except Exception as e:
    print(f"{type(e).__name__}: {str(e)[:25]}")   # the full message explains the two options
buf = io.BytesIO(); torch.save({"state": torch.ones(2), "cfg": {"lr": 0.1}}, buf); buf.seek(0)
print("fixed:", torch.load(buf)["cfg"])     # store plain dicts / numbers / tensors instead
```

**What you should see:** `UnpicklingError: Weights only load failed.` (the full message then explains the two ways to load a trusted file) and `fixed: {'lr': 0.1}`.

**Why:** unpickling arbitrary objects can execute code, so PyTorch 2.x loads only tensors and plain containers by default. **Fix:** store configurations as dicts of plain values (or JSON next to the checkpoint). For a checkpoint you created yourself and trust, `torch.load(path, weights_only=False)` restores old behaviour; never do that for files from the internet ([Chapter 26](../chapters/26-deployment.md)).

---

## Training-loop and numerics bugs

### B.41 `.item()` on a tensor with more than one element

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
per_example_loss = torch.rand(4)            # reduction="none"
try:
    per_example_loss.item()
except RuntimeError as e:
    show(e)
print("fixed:", round(per_example_loss.mean().item(), 4))
```

**What you should see:** `RuntimeError: a Tensor with 4 elements cannot be converted to Scalar` and a fixed mean (0.5649 in our run).

**Why:** `.item()` converts a one-element tensor to a Python number. **Fix:** reduce first (`mean()`), or use `.tolist()` for all values.

### B.42 Boolean value of a tensor is ambiguous

```python
import torch
torch.set_num_threads(1)
def show(e): print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
x = torch.tensor([0.5, -1.0, 2.0])
try:
    if x > 0:
        print("positive")
except RuntimeError as e:
    show(e)
print("fixed:", bool((x > 0).all()), bool((x > 0).any()), torch.where(x > 0, x, 0.0).tolist())
```

**What you should see:** `RuntimeError: Boolean value of Tensor with more than one value is ambiguous` and `fixed: False True [0.5, 0.0, 2.0]`.

**Why:** a comparison on several elements gives a boolean tensor, and Python's `if` needs one truth value. **Fix:** decide what you mean: `.all()`, `.any()`, or an element-wise `torch.where`. (Inside `torch.compile`d code, value-dependent `if`s also cause graph breaks.)

### B.43 Silent bug: storing loss tensors keeps every graph alive

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
w = torch.randn(1000, 1000, requires_grad=True)
history = []
for step in range(3):
    loss = (w @ torch.randn(1000, 1)).pow(2).mean()
    history.append(loss)                    # keeps the graph (and the saved activations) alive
print("stored item keeps a graph:", history[0].grad_fn is not None)
history = [loss.item()]                     # fix: store Python floats (or loss.detach())
print("fixed: stored", type(history[0]).__name__)
```

**What you should see:** `stored item keeps a graph: True` and `fixed: stored float`.

**Why:** a loss tensor references its whole computational graph, including saved activations. Appending it to a list every step grows memory until the process crashes, slowly enough to look like a "GPU memory leak". **Fix:** log `loss.item()` (or `loss.detach()`), and similarly detach anything you keep across iterations (hidden states in truncated BPTT, EMA targets).

### B.44 Silent bug: `torch.empty` is not zeros

```python
import torch
torch.set_num_threads(1)
acc = torch.empty(5)                        # uninitialized memory: arbitrary values
print("torch.empty may contain anything; is it all zeros here?", bool((acc == 0).all()))
acc = torch.zeros(5)                        # fix: initialize accumulators explicitly
for i in range(3):
    acc += 1
print("fixed:", acc.tolist())
```

**What you should see:** a first line whose answer can be `True` or `False` — it depends on what happened to be in memory (it printed `False` in our run, and the values were garbage) — and `fixed: [3.0, 3.0, 3.0, 3.0, 3.0]`.

**Why:** `torch.empty` allocates without initializing; the contents are whatever was in memory (sometimes zeros, which hides the bug). **Fix:** use `torch.zeros`/`torch.full` for accumulators, and use `empty` only when every element is written before being read.

### B.45 Silent bug: writing into a view changes the original

```python
import torch
torch.set_num_threads(1)
data = torch.arange(6.0)
first_half = data[:3]                       # a view, not a copy
first_half -= first_half.mean()             # in-place normalization of the "copy" ...
print("original was modified:", data.tolist())
data = torch.arange(6.0)
first_half = data[:3].clone()               # fix: clone when you need an independent tensor
first_half -= first_half.mean()
print("fixed original:", data.tolist())
```

**What you should see:** `original was modified: [-1.0, 0.0, 1.0, 3.0, 4.0, 5.0]` and `fixed original: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]`.

**Why:** basic slicing, `view`, `transpose`, `expand` and `narrow` return views that share storage; in-place operations on them write through to the base tensor ([Chapter 3](../chapters/03-tensors-advanced.md)). **Fix:** `.clone()` before in-place edits, or use out-of-place operations.

### B.46 Silent bug: identical "random" ensemble members

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
members = []
for m in range(3):
    torch.manual_seed(0)                    # reseeding inside the loop
    members.append(nn.Linear(4, 1))
print("members identical:", all(torch.equal(members[0].weight, k.weight) for k in members))
torch.manual_seed(0)                        # fix: seed once (or use seed m) before the loop
members = [nn.Linear(4, 1) for _ in range(3)]
print("fixed, members identical:", all(torch.equal(members[0].weight, k.weight) for k in members))
```

**What you should see:** `members identical: True` and `fixed, members identical: False`.

**Why:** the same seed regenerates the same random stream, so every "independent" model starts identical; an ensemble then has zero spread and repeated experiments are copies of one ([Chapter 30](../chapters/30-uncertainty-bayesian.md)). **Fix:** seed once at program start (or use a distinct seed per member/run).

### B.47 Scheduler stepped before the optimizer

```python
import warnings, torch
torch.set_num_threads(1)
model = torch.nn.Linear(2, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    sched.step()                            # before any optimizer.step()
    opt.step()
print("warning:", str(w[0].message)[:65] if w else None)
print("learning rate used by the first optimizer step:", opt.param_groups[0]["lr"])
```

**What you should see:** `warning: Detected call of `lr_scheduler.step()` before `optimizer.step()`.` and a first update that used a learning rate of 0.05 instead of 0.1.

**Why:** since PyTorch 1.1 the scheduler must be stepped *after* `optimizer.step()`. Stepping first skips the initial learning rate: here the first update already used half the intended rate. **Fix:** `loss.backward(); optimizer.step(); scheduler.step()`, with per-iteration or per-epoch stepping exactly as the schedule was designed ([Chapter 8](../chapters/08-losses-optimizers.md)).

### B.48 Silent bug: float16 overflow and underflow

```python
import torch
torch.set_num_threads(1)
x = torch.tensor([70000.0, 1e-8, 300.0])
print("as float16:", x.half().tolist())
print("exp(12) in float16:", torch.tensor(12.0).half().exp().item())
print("as bfloat16:", x.bfloat16().tolist())
```

**What you should see:** `as float16: [inf, 0.0, 300.0]` (70000 overflows, $10^{-8}$ underflows), `exp(12) in float16: inf` ($e^{12}\approx1.6\times10^5$), and `as bfloat16: [70144.0, 1.0011717677116394e-08, 300.0]` — no overflow or underflow, but only about three significant digits (70000 becomes 70144).

**Why:** `float16` overflows above 65504 and flushes values below about $6\times10^{-8}$ to zero; activations, logits or exponentials beyond that range become `inf` and then `NaN`, and small gradients vanish. **Fix:** use `torch.autocast` (which keeps sensitive ops in float32) with a `GradScaler` for fp16, or prefer `bfloat16`, which has float32's range (Exercise 32.12; [Chapter 23](../chapters/23-performance.md)).

---

## Quick index

| Symptom (first words) | Entry |
|---|---|
| `mat1 and mat2 shapes cannot be multiplied` | B.1 |
| `The size of tensor a (...) must match the size of tensor b` | B.2 |
| `view size is not compatible with input tensor's size and stride` | B.3 |
| `Sizes of tensors must match except in dimension` | B.4 |
| `Using a target size ... that is different to the input size` (warning) | B.5 |
| `mat1 and mat2 must have the same dtype` | B.8, B.9 |
| `result type Float can't be cast to the desired output type Long` | B.10 |
| `Expected all tensors to be on the same device` / `not on the expected device` | B.11 |
| `Can't call numpy() on Tensor that requires grad` | B.12 |
| `Only Tensors of floating point and complex dtype can require gradients` | B.13 |
| `Trying to backward through the graph a second time` | B.15 |
| `one of the variables needed for gradient computation has been modified by an inplace operation` | B.16 |
| `a leaf Variable that requires grad is being used in an in-place operation` | B.17 |
| `grad can be implicitly created only for scalar outputs` | B.18 |
| `element 0 of tensors does not require grad and does not have a grad_fn` | B.19 |
| `Function '...Backward0' returned nan values` | B.24 |
| `cannot assign module before Module.__init__() call` | B.26 |
| `optimizer got an empty parameter list` | B.27 |
| `expected target dtype to be Long or Byte, but got Float` | B.28 |
| `Target ... is out of bounds` | B.29 |
| `Expected input batch_size (...) to match target batch_size` | B.30 |
| `Expected 3D (unbatched) or 4D (batched) input to conv2d` | B.32 |
| `expected input[...] to have 3 channels, but got 1 channels` | B.33 |
| `Expected more than 1 value per channel when training` | B.34 |
| `index out of range in self` | B.35 |
| `stack expects each tensor to be equal size` | B.37 |
| `Error(s) in loading state_dict` (missing/unexpected keys, size mismatch) | B.38, B.39 |
| `Weights only load failed` | B.40 |
| `a Tensor with ... elements cannot be converted to Scalar` | B.41 |
| `Boolean value of Tensor with more than one value is ambiguous` | B.42 |
| `Detected call of lr_scheduler.step() before optimizer.step()` (warning) | B.47 |
| Loss goes to `nan` / `inf` | B.22, B.23, B.24, B.48 |
| Training "works" but results are poor or noisy | B.5, B.6, B.7, B.20, B.21, B.25, B.31, B.36 |
| Memory grows every step | B.43 |
