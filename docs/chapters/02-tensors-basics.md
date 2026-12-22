# Chapter 2 — Tensors I: creation, dtypes, devices, shapes and indexing

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. List the attributes that define a tensor (shape, dtype, device, layout, `requires_grad`) and query them, including memory size.
    2. Create tensors from Python data, from NumPy, and with every common factory and random-sampling function, knowing which ones copy and which ones share memory.
    3. Choose dtypes deliberately: know the range and precision of each floating type, integer overflow and casting rules, and the default dtype.
    4. Predict the result dtype of mixed-type expressions using PyTorch's type-promotion rules (categories, dimension priority, Python scalars).
    5. Place tensors on devices (`cpu`, `cuda`, `mps`, `meta`), move them, and write device-agnostic code.
    6. Reshape, combine and split tensors (`reshape`, `view`, `squeeze`, `unsqueeze`, `permute`, `cat`, `stack`, `split`, `chunk`).
    7. Index and slice tensors with integers, slices, ellipsis, `None`, boolean masks and integer lists, and assign through indices.
    8. Convert between PyTorch, NumPy and Python objects safely, and control how tensors are printed.

**Prerequisites:** [Chapter 1](01-getting-started.md). Basic NumPy is helpful but not required.

---

## 2.1 Anatomy of a tensor

A tensor is an $n$-dimensional rectangular array of numbers, all of the same type, stored on one device. Mathematically, a tensor of shape $(d_0, d_1, \dots, d_{n-1})$ is an element of $\mathbb{F}^{d_0\times d_1\times\cdots\times d_{n-1}}$, where $\mathbb{F}$ is the set of values the dtype can represent. The number $n$ is the **rank** (PyTorch calls it `ndim` or `dim()`; do not confuse it with matrix rank), and $\prod_k d_k$ is the number of elements (`numel()`).

| Rank | Name | Typical use | Example shape |
|---|---|---|---|
| 0 | scalar | a loss value, a temperature | `()` |
| 1 | vector | a bias, a time series | `(64,)` |
| 2 | matrix | a weight matrix, a batch of feature vectors | `(32, 128)` |
| 3 | 3-tensor | a batch of sequences, a volumetric field | `(32, 100, 512)` = (batch, time, features) |
| 4 | 4-tensor | a batch of images | `(32, 3, 224, 224)` = (N, C, H, W) |
| 5 | 5-tensor | a batch of videos or 3D volumes | `(8, 1, 64, 64, 64)` = (N, C, D, H, W) |

Every tensor carries a small set of attributes that you should be able to query reflexively:

```python
import torch

x = torch.zeros(2, 3, 4)
print("shape         :", x.shape, "| size():", x.size(), "| size(1):", x.size(1))
print("ndim / dim()  :", x.ndim, x.dim())
print("numel         :", x.numel())
print("dtype         :", x.dtype)
print("device        :", x.device)
print("layout        :", x.layout)
print("requires_grad :", x.requires_grad)
print("element_size  :", x.element_size(), "bytes | itemsize:", x.itemsize, "| nbytes:", x.nbytes)
print("is_floating_point:", x.is_floating_point(), "| is_complex:", x.is_complex())
print("type(x.shape) :", type(x.shape).__name__, "| is a tuple:", isinstance(x.shape, tuple))
print("Tensor.type() :", x.type())
```

**What you should see.**

```text
shape         : torch.Size([2, 3, 4]) | size(): torch.Size([2, 3, 4]) | size(1): 3
ndim / dim()  : 3 3
numel         : 24
dtype         : torch.float32
device        : cpu
layout        : torch.strided
requires_grad : False
element_size  : 4 bytes | itemsize: 4 | nbytes: 96
is_floating_point: True | is_complex: False
type(x.shape) : Size | is a tuple: True
Tensor.type() : torch.FloatTensor
```

Points worth remembering:

- `x.shape` and `x.size()` are the same `torch.Size`, a subclass of `tuple`: you can index it, unpack it (`B, C, H = x.shape`), compare it with a tuple (`x.shape == (2, 3, 4)` is `True`) and concatenate it with tuples.
- `layout` is `torch.strided` for ordinary dense tensors; other layouts include `torch.sparse_coo` and `torch.sparse_csr` ([Chapter 6](06-numerics-linalg.md)). *Strided* means the element $(i_0,\dots,i_{n-1})$ lives at offset $\sum_k i_k s_k$ in a flat storage, with strides $s_k$; [Chapter 3](03-tensors-advanced.md) is devoted to this.
- `nbytes = numel * element_size`. A float32 tensor of shape `(32, 3, 224, 224)` holds 4.8 million numbers, i.e. 19.3 MB. Doing this arithmetic in your head prevents out-of-memory surprises.
- `x.type()` returns a legacy string such as `torch.FloatTensor` (or `torch.cuda.FloatTensor`). Prefer `x.dtype` and `x.device` in new code.

!!! note "Tensor, `torch.Tensor` and `torch.tensor`"
    `torch.Tensor` (capital T) is the *class*. `torch.tensor(...)` (lowercase) is the *function* that creates a tensor from data. Calling the class directly, `torch.Tensor([1, 2])`, also works but is a legacy constructor that always produces the default float dtype; avoid it.

---

## 2.2 Creating tensors from existing data

### 2.2.1 `torch.tensor`: always copies, infers the dtype

`torch.tensor(data)` builds a new tensor from a Python scalar, a (nested) list or tuple, a NumPy array, or another tensor, and **always copies** the data. The dtype is inferred:

- Python `bool` → `torch.bool`;
- Python `int` → `torch.int64`;
- Python `float` → the default dtype (`torch.float32` unless changed);
- Python `complex` → the default complex dtype (`torch.complex64`);
- a mixture takes the "highest" category present (bool < int < float < complex).

```python
import numpy as np
import torch

print(torch.tensor(3).dtype, torch.tensor(3.0).dtype, torch.tensor(True).dtype, torch.tensor(1 + 2j).dtype)
print(torch.tensor([1, 2, 3.5]).dtype, "| from mixed int/float list")
print(torch.tensor([[1, 2], [3, 4]]).shape, "| nested lists give rank 2")
print(torch.tensor(3).shape, torch.tensor(3).ndim, "| a Python number gives a 0-dim tensor")
print(torch.tensor([3]).shape, "| a one-element list gives shape (1,)")
print(torch.tensor(np.array([1.0, 2.0])).dtype, "| NumPy float64 is kept as float64")
print(torch.tensor([1, 2], dtype=torch.float64), "| explicit dtype")
try:
    torch.tensor([[1, 2], [3]])            # ragged
except ValueError as e:
    print("ragged list ->", type(e).__name__)
```

**What you should see.**

```text
torch.int64 torch.float32 torch.bool torch.complex64
torch.float32 | from mixed int/float list
torch.Size([2, 2]) | nested lists give rank 2
torch.Size([]) 0 | a Python number gives a 0-dim tensor
torch.Size([1]) | a one-element list gives shape (1,)
torch.float64 | NumPy float64 is kept as float64
tensor([1., 2.], dtype=torch.float64) | explicit dtype
ragged list -> ValueError
```

The NumPy line matters in practice: NumPy's default is `float64`, so `torch.tensor(np_array)` gives a double-precision tensor, and multiplying it with float32 model weights later raises a dtype error or silently promotes. Pass `dtype=torch.float32` or call `.float()` when importing data. Ragged lists cannot form a rectangular tensor; for variable-length data use padding ([Chapter 9](09-data-pipelines.md)) or nested tensors.

### 2.2.2 `torch.as_tensor` and `torch.from_numpy`: share when possible

| Function | Copies? | Notes |
|---|---|---|
| `torch.tensor(data)` | always | safe default; detaches from autograd if given a tensor (and warns) |
| `torch.as_tensor(data, dtype=None, device=None)` | only if needed | shares memory with a NumPy array or tensor when dtype and device already match |
| `torch.from_numpy(ndarray)` | never | always shares; dtype taken from the array; CPU only |
| `torch.asarray(obj, ...)` | configurable (`copy=`) | Array-API style; also accepts objects implementing DLPack or the buffer protocol |
| `torch.frombuffer(buf, dtype=...)` | never | interprets a Python buffer (e.g. `bytes`, `bytearray`) as a 1-D tensor |

```python
import numpy as np
import torch

a = np.arange(4, dtype=np.float32)
t_copy = torch.tensor(a)            # copy
t_share = torch.from_numpy(a)       # shares memory
t_as = torch.as_tensor(a)           # shares (dtype and device already match)
t_as64 = torch.as_tensor(a, dtype=torch.float64)   # must convert -> copy

a[0] = 100.0                        # mutate the NumPy array
print("tensor   :", t_copy[0].item())
print("from_numpy:", t_share[0].item())
print("as_tensor:", t_as[0].item())
print("as_tensor f64:", t_as64[0].item())
print("same address:", t_share.data_ptr() == a.ctypes.data)
```

**What you should see.** `tensor   : 0.0`, `from_numpy: 100.0`, `as_tensor: 100.0`, `as_tensor f64: 0.0`, and `same address: True`. Sharing avoids a copy (useful for large arrays) but means that mutating one side changes the other. When in doubt, copy.

!!! warning "Creating a tensor from a tensor"
    `torch.tensor(t)` where `t` is already a tensor makes a copy and emits a `UserWarning` recommending `t.clone().detach()` (or `sourceTensor.detach().clone()`). Use those explicit methods: `clone()` copies data, `detach()` cuts it from the autograd graph ([Chapter 4](04-autograd-basics.md)).

---

## 2.3 Factory functions

Most tensors in real code are created by factory functions with a shape, plus the keyword arguments `dtype=`, `device=`, `requires_grad=` (and `layout=`, `pin_memory=`, `generator=` for some). Shapes can be passed as separate integers or as one tuple/`torch.Size`: `torch.zeros(2, 3)` and `torch.zeros((2, 3))` are equivalent.

### 2.3.1 Constant and uninitialized tensors

```python
import torch

print(torch.zeros(2, 3))
print(torch.ones(2, dtype=torch.int32))
print(torch.full((2, 2), 7.5))
print(torch.full((2,), 7).dtype, "| full infers int64 from an int fill value")
e = torch.empty(3)                   # allocated, NOT initialized
print("empty has shape", e.shape, "(its values are whatever was in memory)")
print(torch.eye(3, 2))               # identity-like, rectangular allowed
```

**What you should see.**

```text
tensor([[0., 0., 0.],
        [0., 0., 0.]])
tensor([1, 1], dtype=torch.int32)
tensor([[7.5000, 7.5000],
        [7.5000, 7.5000]])
torch.int64 | full infers int64 from an int fill value
empty has shape torch.Size([3]) (its values are whatever was in memory)
tensor([[1., 0.],
        [0., 1.],
        [0., 0.]])
```

`torch.empty` is the fastest way to allocate because it skips initialization, but its contents are garbage (often zeros, sometimes huge numbers or `nan`). Use it only when every element will be overwritten (e.g. as an `out=` buffer or before `uniform_()`). Printing `empty` in a course would make the output non-reproducible, which is why we print only its shape.

### 2.3.2 Ranges: `arange`, `linspace`, `logspace`

- `torch.arange(start, end, step)` returns values $\text{start}, \text{start}+\text{step}, \dots$ **strictly below** `end` (half-open, like Python's `range`). With integer arguments the dtype is `int64`; with any float argument it is the default float dtype.
- `torch.linspace(start, end, steps)` returns exactly `steps` evenly spaced values **including both end points**.
- `torch.logspace(start, end, steps, base=10)` returns $\text{base}^{\text{linspace}(\text{start},\text{end},\text{steps})}$.

```python
import torch

print(torch.arange(5))
print(torch.arange(1, 2, 0.25))
print(torch.linspace(0, 1, 5))
print(torch.logspace(0, 3, 4))
print("arange(0, 1, 0.1) has", torch.arange(0, 1, 0.1).numel(), "elements")
print("arange(1, 1.3, 0.1) has", torch.arange(1, 1.3, 0.1).numel(), "elements (floating-point rounding!)")
print("linspace(1, 1.3, 4):", torch.linspace(1, 1.3, 4))
```

**What you should see.**

```text
tensor([0, 1, 2, 3, 4])
tensor([1.0000, 1.2500, 1.5000, 1.7500])
tensor([0.0000, 0.2500, 0.5000, 0.7500, 1.0000])
tensor([   1.,   10.,  100., 1000.])
arange(0, 1, 0.1) has 10 elements
arange(1, 1.3, 0.1) has 4 elements (floating-point rounding!)
linspace(1, 1.3, 4): tensor([1.0000, 1.1000, 1.2000, 1.3000])
```

The number of elements of `arange` is $\lceil(\text{end}-\text{start})/\text{step}\rceil$, computed in floating point. Because $0.3/0.1 = 2.9999999999999996$ or $3.0000000000000004$ depending on rounding, a float step can produce one element more or fewer than you expect: `arange(1, 1.3, 0.1)` gives 4 elements including a value just below 1.3. **Rule: use `arange` with integers, and `linspace` when you want a fixed number of points between two float end points.**

### 2.3.3 The `*_like` and `new_*` families

`torch.zeros_like(x)`, `ones_like`, `full_like`, `empty_like`, `rand_like`, `randn_like`, `randint_like` create a tensor with the same shape, dtype, device (and layout) as `x`, unless overridden. The methods `x.new_zeros(shape)`, `x.new_ones`, `x.new_full`, `x.new_empty`, `x.new_tensor(data)` create a tensor with a *new shape* but `x`'s dtype and device. Both are essential for device-agnostic code: inside a function you rarely know where the input lives, and these functions put the new tensor in the right place automatically.

```python
import torch

x = torch.randn(2, 3, dtype=torch.float64)
z = torch.zeros_like(x)
n = x.new_zeros(4)
t = x.new_tensor([1, 2])
print(z.shape, z.dtype, "|", n.shape, n.dtype, "|", t.dtype)
print(torch.ones_like(x, dtype=torch.int32).dtype, "| override dtype")
```

**What you should see.** `torch.Size([2, 3]) torch.float64 | torch.Size([4]) torch.float64 | torch.float64` and `torch.int32 | override dtype`. Note that `new_tensor([1, 2])` converts the integers to `x`'s dtype, `float64`.

### 2.3.4 Random tensors

All random functions draw from a generator: the global default one (seeded by `torch.manual_seed`) or one passed with `generator=`.

| Function | Distribution |
|---|---|
| `torch.rand(*shape)` | uniform on $[0, 1)$ |
| `torch.randn(*shape)` | standard normal $\mathcal{N}(0,1)$ |
| `torch.randint(low, high, shape)` | uniform integers in $[\text{low}, \text{high})$ (int64) |
| `torch.randperm(n)` | random permutation of $0,\dots,n-1$ |
| `torch.normal(mean, std, size)` | normal with given mean and std (tensors allowed, elementwise) |
| `torch.bernoulli(p)` | 0/1 with probabilities `p` (a tensor) |
| `torch.multinomial(weights, k, replacement)` | sample indices proportional to weights |
| `torch.poisson(rates)` | Poisson counts |
| in-place: `x.uniform_(a, b)`, `x.normal_(m, s)`, `x.exponential_()`, `x.geometric_(p)`, `x.cauchy_()`, `x.log_normal_()`, `x.random_(a, b)` | fill an existing tensor |
| `torch.distributions` | full probability distributions with `sample`, `log_prob`, `rsample` |

To get $\mathcal{U}[a,b)$, use `a + (b - a) * torch.rand(...)` or `torch.empty(...).uniform_(a, b)`. To get $\mathcal{N}(\mu,\sigma^2)$, use `mu + sigma * torch.randn(...)`.

```python
import torch

torch.manual_seed(0)
print(torch.rand(3))
print(torch.randn(3))
print(torch.randint(0, 10, (5,)))
print(torch.randperm(5))
print(torch.bernoulli(torch.full((6,), 0.5)))
w = torch.tensor([0.1, 0.0, 0.9])
print(torch.multinomial(w, 5, replacement=True), "| index 1 has weight 0 and never appears")

# statistics of a big sample (law of large numbers)
s = 2.0 + 3.0 * torch.randn(200_000)
print(f"mean {s.mean():.3f} (expect 2), std {s.std():.3f} (expect 3)")
```

**What you should see.** With seed 0 on the CPU generator:

```text
tensor([0.4963, 0.7682, 0.0885])
tensor([0.3643, 0.1344, 0.1642])
tensor([6, 6, 9, 8, 6])
tensor([1, 0, 4, 2, 3])
tensor([0., 0., 1., 0., 1., 0.])
tensor([2, 2, 2, 2, 2]) | index 1 has weight 0 and never appears
mean 1.991 (expect 2), std 3.004 (expect 3)
```

The exact random values depend only on the seed and the sequence of calls, so they are reproducible on any CPU with the same PyTorch version series. They are **not** the same on CUDA (a different generator algorithm) and may differ across major PyTorch versions. Weight 0.9 makes index 2 very likely; that all five draws are 2 is luck ($0.9^5\approx0.59$).

### 2.3.5 Structured matrices and grids

```python
import torch

A = torch.arange(1, 10).reshape(3, 3)
print(torch.diag(torch.tensor([1, 2, 3])))      # vector -> diagonal matrix
print(torch.diag(A), torch.diagonal(A, offset=1))  # matrix -> diagonal (and super-diagonal)
print(torch.triu(A), torch.tril(A, diagonal=-1), sep="\n")
xs, ys = torch.meshgrid(torch.arange(3), torch.arange(2), indexing="ij")
print(xs, ys, sep="\n")
```

**What you should see.** The diagonal matrix with 1, 2, 3; `tensor([1, 5, 9]) tensor([2, 6])`; the upper triangle `[[1,2,3],[0,5,6],[0,0,9]]` and the strictly lower triangle `[[0,0,0],[4,0,0],[7,8,0]]`; then `xs = [[0,0],[1,1],[2,2]]` and `ys = [[0,1],[0,1],[0,1]]`, both of shape `(3, 2)`. With `indexing="ij"` (matrix indexing) the first output varies along the first dimension; with `indexing="xy"` (Cartesian, NumPy's default for `meshgrid`) the first two dimensions are swapped. Always pass `indexing=` explicitly: it removes ambiguity and silences a warning.

---

## 2.4 Dtypes in depth

### 2.4.1 The dtype zoo

| dtype | Aliases | Bits | Range / precision | Typical use |
|---|---|---|---|---|
| `torch.float32` | `torch.float` | 32 | $\pm3.4\times10^{38}$, ~7 decimal digits, $\varepsilon = 1.19\times10^{-7}$ | default for training |
| `torch.float64` | `torch.double` | 64 | $\pm1.8\times10^{308}$, ~16 digits, $\varepsilon = 2.2\times10^{-16}$ | science, gradient checks, linear algebra |
| `torch.float16` | `torch.half` | 16 | $\pm65504$, ~3 digits, $\varepsilon = 9.8\times10^{-4}$ | mixed precision on GPUs (with loss scaling) |
| `torch.bfloat16` | | 16 | $\pm3.4\times10^{38}$ (same exponent as float32), ~2–3 digits, $\varepsilon = 7.8\times10^{-3}$ | mixed precision without loss scaling |
| `torch.float8_e4m3fn`, `torch.float8_e5m2` | | 8 | very limited | low-precision training/inference on recent GPUs |
| `torch.complex64` / `complex128` | `cfloat` / `cdouble` | 64 / 128 | pairs of float32 / float64 | Fourier analysis, quantum states |
| `torch.int64` | `torch.long` | 64 | $\pm9.2\times10^{18}$ | indices, labels, counts |
| `torch.int32` | `torch.int` | 32 | $\pm2.1\times10^{9}$ | indices in some kernels |
| `torch.int16` / `int8` | `short` / – | 16 / 8 | $\pm32767$ / $-128..127$ | quantization |
| `torch.uint8` | | 8 | $0..255$ | images, legacy masks |
| `torch.uint16/32/64` | | | | limited operator support |
| `torch.bool` | | 8 (one byte each) | `True`/`False` | masks |

Three of these deserve special attention:

- **float16 vs bfloat16.** Both use 16 bits but split them differently. float16 has 5 exponent bits and 10 mantissa bits: more precision, tiny range (gradients underflow to 0, large activations overflow to `inf`). bfloat16 has 8 exponent bits (the same range as float32) and 7 mantissa bits: less precision but almost no overflow/underflow problems. Mixed-precision training is in [Chapter 23](23-performance.md); numerical analysis in [Chapter 6](06-numerics-linalg.md).
- **int64 for indices.** Indexing functions (`gather`, `scatter`, `index_select`, embedding lookups) and `nn.CrossEntropyLoss` targets expect `int64` (`long`) index tensors. Labels stored as `int32` or `uint8` are a frequent source of errors.
- **bool for masks.** Boolean tensors index with mask semantics; `uint8` masks are deprecated for indexing.

`torch.finfo` and `torch.iinfo` report the properties of floating and integer dtypes:

```python
import torch

for dt in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
    fi = torch.finfo(dt)
    print(f"{str(dt):15s} bits={fi.bits:2d} eps={fi.eps:.3e} max={fi.max:.3e} tiny={fi.tiny:.3e}")
for dt in [torch.uint8, torch.int8, torch.int32, torch.int64]:
    ii = torch.iinfo(dt)
    print(f"{str(dt):15s} min={ii.min} max={ii.max}")
```

**What you should see.**

```text
torch.float16   bits=16 eps=9.766e-04 max=6.550e+04 tiny=6.104e-05
torch.bfloat16  bits=16 eps=7.812e-03 max=3.390e+38 tiny=1.175e-38
torch.float32   bits=32 eps=1.192e-07 max=3.403e+38 tiny=1.175e-38
torch.float64   bits=64 eps=2.220e-16 max=1.798e+308 tiny=2.225e-308
torch.uint8     min=0 max=255
torch.int8      min=-128 max=127
torch.int32     min=-2147483648 max=2147483647
torch.int64     min=-9223372036854775808 max=9223372036854775807
```

`eps` (machine epsilon) is the gap between 1 and the next representable number: relative precision. `tiny` is the smallest positive *normal* number (subnormals go further down with lost precision). Note that bfloat16 and float32 share `max` and `tiny` (same exponent bits) but bfloat16's `eps` is $2^{16}$ times larger.

### 2.4.2 The default dtype

Floating-point factory functions (`zeros`, `rand`, `linspace`, `tensor(1.0)`...) use the **default dtype**, `torch.float32` unless changed with `torch.set_default_dtype(torch.float64)`. Scientific scripts that need double precision throughout sometimes set it at the top. Do this only in scripts you own (never inside a library), because it changes the behaviour of every other piece of code in the process. Integer factories default to `int64` regardless.

### 2.4.3 Casting

`x.to(dtype)` is the general conversion; shortcuts are `x.float()`, `x.double()`, `x.half()`, `x.bfloat16()`, `x.long()`, `x.int()`, `x.bool()`. Conversions follow C-like rules that you must know:

```python
import torch

f = torch.tensor([-2.7, -0.5, 0.5, 2.7])
print("float -> int truncates toward zero:", f.long().tolist())
print("round, floor, ceil:", f.round().tolist(), f.floor().tolist(), f.ceil().tolist())
print("int -> bool:", torch.tensor([0, 1, -3]).bool().tolist())
print("int64 300 -> uint8:", torch.tensor([300, -1]).to(torch.uint8).tolist(), "(wraps modulo 256)")
i8 = torch.tensor([127], dtype=torch.int8)
print("int8 127 + 1 =", (i8 + 1).tolist(), "| dtype", (i8 + 1).dtype, "(integer overflow wraps silently)")
print("float32 1 + 1e-8 == 1 ?", (torch.tensor(1.0) + 1e-8).item() == 1.0)
print("float16(1000.6):", torch.tensor(1000.6).half().item(), "| float16 spacing at 1000 is 0.5")
print("float32(16777217):", torch.tensor(16777217.0).item(), "| 2^24 + 1 is not representable")
```

**What you should see.**

```text
float -> int truncates toward zero: [-2, 0, 0, 2]
round, floor, ceil: [-3.0, -0.0, 0.0, 3.0] [-3.0, -1.0, 0.0, 2.0] [-2.0, -0.0, 1.0, 3.0]
int -> bool: [False, True, True]
int64 300 -> uint8: [44, 255] (wraps modulo 256)
int8 127 + 1 = [-128] | dtype torch.int8 (integer overflow wraps silently)
float32 1 + 1e-8 == 1 ? True
float16(1000.6): 1000.5 | float16 spacing at 1000 is 0.5
float32(16777217): 16777216.0 | 2^24 + 1 is not representable
```

Each line is a classic trap:

- `.long()` truncates toward zero: $-2.7 \to -2$, not $-3$. Use `floor()`/`round()` first if you need other behaviour.
- `round` uses *round half to even* ("banker's rounding"): $-0.5 \to -0$ and $0.5 \to 0$. The `-0.0` is a signed zero; it compares equal to `0.0`.
- Out-of-range integer conversions and integer overflow **wrap around silently** (no error, no warning). $300 \bmod 256 = 44$; $-1 \to 255$.
- Adding $10^{-8}$ to 1 in float32 does nothing: it is below $\varepsilon/2$.
- float16 has spacing $2^{\lfloor\log_2 1000\rfloor - 10} = 2^{-1} = 0.5$ near 1000, so 1000.6 rounds to 1000.5.
- float32 has a 24-bit significand, so integers above $2^{24} = 16{,}777{,}216$ are not all representable. Never store large integer IDs or counts in float32.

---

## 2.5 Type promotion

When an operation combines tensors (or tensors and Python numbers) of different dtypes, PyTorch computes a common **result dtype** before running the kernel. The rules are designed so that small "scalar-like" operands do not unexpectedly widen big tensors.

### 2.5.1 The rules

1. **Categories.** Each dtype belongs to a category: bool < integer < floating < complex. The result category is the highest category among the operands.
2. **Priority of operand kinds.** Operands are ranked: (a) tensors with one or more dimensions ("dimensioned"), (b) zero-dimensional tensors, (c) Python scalars (`bool`, `int`, `float`, `complex`). The result dtype is decided by the *highest-priority kind that contains the highest category*:
    - if a dimensioned tensor already has the highest category, the result is the promotion of the dimensioned tensors only; 0-dim tensors and Python scalars of the same or lower category are ignored;
    - otherwise, if a 0-dim tensor has the highest category, the result is the promotion of the 0-dim tensors of that category (their actual dtype counts, e.g. `float64`);
    - otherwise a Python scalar has the highest category, and the result is the *default* dtype of that category (`torch.get_default_dtype()` for `float`, the default complex dtype for `complex`).
3. Within a kind, promotion follows a lattice: e.g. `uint8` + `int8` → `int16` (to represent both ranges); `float16` + `bfloat16` → `float32`; `int64` + `float16` → `float16` (category wins, not bit width).

`torch.result_type(a, b)` computes the result dtype without running the operation; `torch.promote_types(dt1, dt2)` applies the lattice to two dtypes; `torch.can_cast(from, to)` tells whether a cast is allowed under the "same kind" rule used by in-place operations.

```python
import torch

i32 = torch.tensor([1, 2], dtype=torch.int32)
f16 = torch.tensor([1.0, 2.0], dtype=torch.float16)
f64_0d = torch.tensor(1.0, dtype=torch.float64)
u8 = torch.tensor([1], dtype=torch.uint8)
i8 = torch.tensor([1], dtype=torch.int8)

cases = {
    "int32 tensor + Python int     ": i32 + 5,
    "int32 tensor + Python float   ": i32 + 2.5,
    "int32 tensor + float64 0-dim  ": i32 + f64_0d,
    "float16 tensor + float64 0-dim": f16 + f64_0d,
    "float16 tensor + Python float ": f16 + 1e5,
    "uint8 + int8                  ": u8 + i8,
    "bool + bool                   ": torch.tensor([True]) + torch.tensor([True]),
    "int64 tensor / int64 tensor   ": torch.tensor([3]) / torch.tensor([2]),
    "int64 tensor // int64 tensor  ": torch.tensor([3]) // torch.tensor([2]),
}
for k, v in cases.items():
    print(k, "->", v.dtype, v.tolist())
print("promote_types(int8, uint8):", torch.promote_types(torch.int8, torch.uint8))
print("promote_types(float16, bfloat16):", torch.promote_types(torch.float16, torch.bfloat16))
print("can_cast(float32 -> int32):", torch.can_cast(torch.float32, torch.int32))
print("can_cast(int32 -> float32):", torch.can_cast(torch.int32, torch.float32))
```

**What you should see.**

```text
int32 tensor + Python int      -> torch.int32 [6, 7]
int32 tensor + Python float    -> torch.float32 [3.5, 4.5]
int32 tensor + float64 0-dim   -> torch.float64 [2.0, 3.0]
float16 tensor + float64 0-dim -> torch.float16 [2.0, 3.0]
float16 tensor + Python float  -> torch.float16 [inf, inf]
uint8 + int8                   -> torch.int16 [2]
bool + bool                    -> torch.bool [True]
int64 tensor / int64 tensor    -> torch.float32 [1.5]
int64 tensor // int64 tensor   -> torch.int64 [1]
promote_types(int8, uint8): torch.int16
promote_types(float16, bfloat16): torch.float32
can_cast(float32 -> int32): False
can_cast(int32 -> float32): True
```

Line by line:

- `int32 + 5`: same category (integer) and the Python int has the lowest priority, so the tensor's `int32` wins.
- `int32 + 2.5`: the Python float raises the category to floating; the result is the *default* float dtype, `float32`.
- `int32 + float64 0-dim`: the 0-dim tensor has a higher category (floating) than the 1-D integer tensor, so *its* dtype decides: `float64`. Contrast this with the Python float in the previous line, which gave the default `float32`.
- `float16 + float64 0-dim`: same category; the 1-D tensor dominates, result `float16`. This rule protects half-precision code: a `float64` scalar tensor (e.g. a learning rate stored as a tensor) does not silently upgrade a huge activation tensor to double.
- `float16 + 1e5`: stays float16, and $10^5 > 65504$ overflows to `inf`. The promotion rules do not check values.
- `uint8 + int8`: neither can represent the other's range, so both promote to `int16`.
- `bool + bool` stays `bool` (it acts as logical OR).
- True division `/` of integers always produces a floating result (default dtype); floor division `//` keeps integers. This matches Python 3.

!!! warning "In-place operations cannot change the dtype"
    `x += y` writes the result into `x`'s existing storage, so the result dtype must be castable to `x.dtype` under the same-kind rule. `int_tensor += 0.5` raises `RuntimeError: result type Float can't be cast to the desired output type Long`. The out-of-place `int_tensor = int_tensor + 0.5` works and gives a float tensor. Conversely, `float_tensor += int_tensor` is fine.

### 2.5.2 Comparison with NumPy

NumPy 2 adopted similar rules for Python scalars ("NEP 50": Python scalars are "weak"), but NumPy's default float is `float64` and NumPy promotes array dtypes without the "dimension priority" rule for 0-d arrays. The practical difference you will notice: `np.array([1, 2]) / 2` is `float64`, while `torch.tensor([1, 2]) / 2` is `float32`.

---

## 2.6 Devices

### 2.6.1 The `torch.device` object

A device is described by a type and an optional index: `torch.device("cpu")`, `torch.device("cuda")` (the *current* CUDA device), `torch.device("cuda", 1)` or `"cuda:1"`, `torch.device("mps")`, and the special `torch.device("meta")`. Anywhere a device is accepted you may pass a string or a `torch.device`. Note that `torch.device("cuda") != torch.device("cuda:0")` as objects (one has no index), although both refer to GPU 0 when it is the current device; compare `x.device.type` when you only care about the kind of device.

### 2.6.2 Moving data

| Call | Meaning |
|---|---|
| `x.to(device)` | returns a tensor on `device` (no copy if already there) |
| `x.to(device, dtype)` / `x.to(other_tensor)` | change device and dtype at once / match another tensor |
| `x.cuda()`, `x.cpu()` | shortcuts |
| `x.to(device, non_blocking=True)` | asynchronous host-to-device copy, effective when the source is in *pinned* (page-locked) memory |
| `x.pin_memory()` | copy into pinned host memory (DataLoader can do this for you, [Chapter 9](09-data-pipelines.md)) |
| `torch.set_default_device(d)` | factory functions create tensors on `d` by default (use with care) |

### 2.6.3 The meta device: shapes without data

A tensor on the `meta` device has shape, dtype and strides but **no storage**. Operations on meta tensors compute output shapes and dtypes without doing any arithmetic. This is used to instantiate enormous models without allocating memory, to check shapes cheaply, and inside `torch.compile`. You can even build an `nn.Module` on `meta` and materialize it later with `module.to_empty(device=...)`.

```python
import torch
import torch.nn as nn

a = torch.empty(10_000, 50_000, device="meta")       # would be 2 GB of float32
b = torch.empty(50_000, 256, device="meta")
c = a @ b
print(c.shape, c.dtype, c.device, "| nbytes it would need:", c.nbytes)
print("has data?", c.is_meta)

with torch.device("meta"):                           # factory functions inside default to meta
    big = nn.Linear(100_000, 100_000)                # 10^10 parameters, zero memory used
print("parameters:", sum(p.numel() for p in big.parameters()), "| device:", big.weight.device)

small = nn.Linear(4, 2, device="meta").to_empty(device="cpu")   # allocate (uninitialized) real storage
small.reset_parameters()                                        # then initialize it
print("materialized on:", small.weight.device, small.weight.shape)
```

**What you should see.** `torch.Size([10000, 256]) torch.float32 meta | nbytes it would need: 10240000`, `has data? True` (the attribute `is_meta` is `True` for meta tensors), `parameters: 10000100000 | device: meta`, and `materialized on: cpu torch.Size([2, 4])`. Ten billion float32 parameters would need 40 GB; on the meta device they cost nothing. `to_empty` allocates real but uninitialized memory, so `reset_parameters()` (or your own initialization) must follow.

### 2.6.4 Device-agnostic code

Write functions that take the device from their inputs, never from a global:

```python
import torch

def gaussian_kernel(x: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Pairwise Gaussian kernel matrix; works on any device and float dtype."""
    sq = (x * x).sum(dim=1, keepdim=True)
    d2 = sq + sq.T - 2 * x @ x.T                      # squared distances (Chapter 3 explains broadcasting)
    eye = torch.eye(len(x), device=x.device, dtype=x.dtype)   # match the input
    return torch.exp(-d2.clamp_min(0) / (2 * sigma ** 2)) + 1e-6 * eye

torch.manual_seed(0)
x = torch.randn(4, 3, dtype=torch.float64)
K = gaussian_kernel(x)
print(K.shape, K.dtype, K.device, "| symmetric:", torch.allclose(K, K.T), "| diag:", [round(v, 6) for v in K.diagonal().tolist()])
```

**What you should see.** `torch.Size([4, 4]) torch.float64 cpu | symmetric: True | diag: [1.000001, 1.000001, 1.000001, 1.000001]` (we round the diagonal to 6 decimals, because floating-point cancellation in `sq + sq.T - 2 * x @ x.T` leaves tiny errors of order $10^{-16}$ on the diagonal; `clamp_min(0)` guards against such errors producing tiny negative squared distances). The key line is `torch.eye(len(x), device=x.device, dtype=x.dtype)`: a bare `torch.eye(len(x))` would be float32 on the CPU and would break (or silently promote) on a GPU or in double precision. `x.new_ones(...)`/`torch.zeros_like(x)` achieve the same.

!!! warning "Hidden device transfers"
    Creating a tensor from a Python list inside a GPU training loop (`torch.tensor([0.5, 0.5]).to("cuda")` every step) costs a host-to-device copy and a synchronization each time. Create constants once, on the right device, outside the loop, or register them as module buffers ([Chapter 7](07-nn-module.md)).

---

## 2.7 Shapes: reshaping, adding and removing dimensions, combining

### 2.7.1 `reshape` and `view`

Both return a tensor with the same elements, in the same row-major ("C") order, arranged in a new shape with the same number of elements. One dimension may be `-1`, meaning "whatever makes the count work".

- `x.view(shape)` **never copies**: it returns a view sharing storage with `x`, and raises an error if the memory layout does not allow it (typically after a `transpose`).
- `x.reshape(shape)` returns a view when possible and a copy otherwise. Convenient, but you cannot tell from the call whether the result shares memory.

Why a view is sometimes impossible, and how to tell in advance, is the topic of strides in [Chapter 3](03-tensors-advanced.md). In this chapter: use `reshape` unless you specifically need the no-copy guarantee.

```python
import torch

x = torch.arange(12)
print(x.reshape(3, 4))
print(x.reshape(2, -1).shape, x.reshape(-1, 6).shape, x.view(2, 2, 3).shape)
y = x.view(3, 4)
y[0, 0] = 100                       # views share storage
print("x[0] after writing through the view:", x[0].item())
try:
    x.view(5, -1)
except RuntimeError as e:
    print("error:", str(e).split("\n")[0])
print(x.reshape(3, 4).flatten().shape, x.reshape(2, 3, 2).flatten(start_dim=1).shape)
```

**What you should see.** The 3×4 matrix with rows `[0..3]`, `[4..7]`, `[8..11]` (written before we modify `x`), then `torch.Size([2, 6]) torch.Size([2, 6]) torch.Size([2, 2, 3])`, `x[0] after writing through the view: 100`, an error `shape '[5, -1]' is invalid for input of size 12`, and `torch.Size([12]) torch.Size([2, 6])`. `flatten(start_dim=1)` merges all dimensions from 1 onwards, the standard "flatten everything except the batch" operation before a fully connected layer (`nn.Flatten` does exactly this).

### 2.7.2 Adding and removing size-1 dimensions

- `x.unsqueeze(d)` inserts a dimension of size 1 at position `d` (negative `d` counts from the end, with `-1` meaning "after the last").
- `x.squeeze()` removes **all** size-1 dimensions; `x.squeeze(d)` removes dimension `d` only if it has size 1 (otherwise it is a no-op). Since PyTorch 2.0, `squeeze` also accepts a tuple of dims.
- Indexing with `None` inserts a dimension: `x[None]` equals `x.unsqueeze(0)`, `x[:, None]` equals `x.unsqueeze(1)`.

```python
import torch

v = torch.arange(3)                      # shape (3,)
print(v.unsqueeze(0).shape, v.unsqueeze(1).shape, v.unsqueeze(-1).shape, v[None, :, None].shape)
t = torch.zeros(1, 3, 1, 2)
print(t.squeeze().shape, t.squeeze(0).shape, t.squeeze(1).shape, t.squeeze((0, 2)).shape)
batch_of_one = torch.zeros(1, 1)
print("squeeze() of (1, 1):", batch_of_one.squeeze().shape, "<- a 0-dim tensor, which may break later code")
```

**What you should see.** `torch.Size([1, 3]) torch.Size([3, 1]) torch.Size([3, 1]) torch.Size([1, 3, 1])`, then `torch.Size([3, 2]) torch.Size([3, 1, 2]) torch.Size([1, 3, 1, 2]) torch.Size([3, 2])`, then `squeeze() of (1, 1): torch.Size([]) <- a 0-dim tensor, which may break later code`. Squeezing a dimension of size 3 (`t.squeeze(1)`) silently does nothing. The last line is a classic production bug: a model that squeezes its output works for batch size 32 but returns a scalar for batch size 1. Always squeeze a *specific* dimension.

### 2.7.3 Reordering dimensions

- `x.transpose(i, j)` (alias `swapaxes`) swaps two dimensions; `x.T` reverses all dimensions (deprecated for tensors other than 2-D; use `x.mT` to transpose the last two dimensions of a batch of matrices, `x.mH` for the conjugate transpose).
- `x.permute(*dims)` applies an arbitrary permutation, e.g. images from (N, H, W, C) to (N, C, H, W) with `permute(0, 3, 1, 2)`.
- `x.movedim(src, dst)` moves one or more dimensions to new positions.

All of these return **views** (no data movement); the result is generally not contiguous, which is why a subsequent `view` may fail ([Chapter 3](03-tensors-advanced.md)).

```python
import torch

img = torch.zeros(8, 32, 32, 3)          # N, H, W, C (as stored by many image libraries)
nchw = img.permute(0, 3, 1, 2)
print(nchw.shape, img.movedim(-1, 1).shape)
m = torch.zeros(5, 2, 3)                 # a batch of five 2x3 matrices
print(m.mT.shape, m.transpose(-2, -1).shape)
print("permute shares memory:", nchw.data_ptr() == img.data_ptr(), "| contiguous:", nchw.is_contiguous())
```

**What you should see.** `torch.Size([8, 3, 32, 32]) torch.Size([8, 3, 32, 32])`, `torch.Size([5, 3, 2]) torch.Size([5, 3, 2])`, and `permute shares memory: True | contiguous: False`.

### 2.7.4 Combining and splitting

| Function | What it does | Shape rule |
|---|---|---|
| `torch.cat(tensors, dim)` | join along an **existing** dimension | all other dims equal; `dim` sizes add |
| `torch.stack(tensors, dim)` | join along a **new** dimension | all shapes equal; new dim of size `len(tensors)` |
| `torch.hstack`, `vstack`, `dstack`, `column_stack` | NumPy-style conveniences | |
| `torch.split(x, size_or_sizes, dim)` | pieces of a given size (last may be smaller) or a list of sizes | views |
| `torch.chunk(x, n, dim)` | `n` roughly equal pieces (may return fewer than `n`) | views |
| `torch.tensor_split(x, n_or_indices, dim)` | exactly `n` pieces (NumPy `array_split` semantics) or split at indices | views |
| `torch.unbind(x, dim)` | tuple of slices, removing `dim` | views |

```python
import torch

a, b = torch.zeros(2, 3), torch.ones(2, 3)
print(torch.cat([a, b], dim=0).shape, torch.cat([a, b], dim=1).shape)
print(torch.stack([a, b], dim=0).shape, torch.stack([a, b], dim=2).shape)
x = torch.arange(10)
print([t.tolist() for t in torch.split(x, 4)])
print([t.tolist() for t in torch.split(x, [2, 3, 5])])
print([t.numel() for t in torch.chunk(x, 4)], [t.numel() for t in torch.chunk(torch.arange(6), 4)])
print([t.numel() for t in torch.tensor_split(torch.arange(6), 4)])
rows = torch.unbind(torch.arange(6).reshape(2, 3), dim=0)
print(len(rows), rows[1].tolist())
```

**What you should see.**

```text
torch.Size([4, 3]) torch.Size([2, 6])
torch.Size([2, 2, 3]) torch.Size([2, 3, 2])
[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
[[0, 1], [2, 3, 4], [5, 6, 7, 8, 9]]
[3, 3, 3, 1] [2, 2, 2]
[2, 2, 1, 1]
2 [3, 4, 5]
```

`chunk(6 elements, 4)` returns only **3** chunks of size $\lceil 6/4\rceil = 2$: a surprise if you then index chunk 3. `tensor_split` always returns exactly 4 pieces. Prefer `stack` for building a batch from equal-shaped examples, and `cat` for joining batches.

!!! warning "Building tensors in a loop"
    Repeatedly calling `x = torch.cat([x, new_row])` inside a loop copies the whole tensor each time: $O(n^2)$ work. Append to a Python list and call `torch.stack`/`torch.cat` once at the end, or pre-allocate with `torch.empty(n, d)` and fill rows.

---

## 2.8 Indexing and slicing

PyTorch indexing follows NumPy closely. We distinguish **basic indexing** (integers, slices, `...`, `None`), which always returns a **view**, from **advanced indexing** (integer tensors/lists, boolean masks), which returns a **copy**. This section covers the everyday cases; the full rules of advanced indexing (how index arrays broadcast, where the new dimensions go) are in [Chapter 3](03-tensors-advanced.md).

### 2.8.1 Integers, slices, negative indices, steps

```python
import torch

A = torch.arange(20).reshape(4, 5)
print(A)
print("A[1]        :", A[1].tolist(), "(row 1; dimension removed)")
print("A[1, 2]     :", A[1, 2].item(), "| A[1][2] is the same:", A[1][2].item())
print("A[-1]       :", A[-1].tolist(), "(last row)")
print("A[:, 1]     :", A[:, 1].tolist(), "(column 1)")
print("A[1:3]      :", A[1:3].tolist(), "(rows 1 and 2)")
print("A[:, ::2]   :", A[:, ::2].tolist())
print("A[1:3, 1:3] :", A[1:3, 1:3].tolist())
print("A[1:2].shape:", tuple(A[1:2].shape), "vs A[1].shape:", tuple(A[1].shape), "(slice keeps the dim)")
print("A[10:20]    :", A[10:20].shape, "(out-of-range slices are empty, not errors)")
try:
    A[:, ::-1]
except ValueError as e:
    print("negative step ->", e)
print("flip instead:", A[0].flip(0).tolist())
```

**What you should see.** The matrix with rows `[0..4]`, `[5..9]`, `[10..14]`, `[15..19]`; `A[1] = [5, 6, 7, 8, 9]`; `A[1, 2] = 7` (same with chained indexing); `A[-1] = [15, ..., 19]`; column 1 `[1, 6, 11, 16]`; rows 1–2; every second column `[[0, 2, 4], [5, 7, 9], [10, 12, 14], [15, 17, 19]]`; the 2×2 block `[[6, 7], [11, 12]]`; shapes `(1, 5)` versus `(5,)`; `torch.Size([0, 5])` for the out-of-range slice; then `negative step -> step must be greater than zero` and `flip instead: [4, 3, 2, 1, 0]`.

Unlike NumPy, **negative slice steps are not supported** (`x[::-1]` raises); use `torch.flip(x, dims)` (a copy) instead. Integer indexing *removes* a dimension, slicing *keeps* it: `A[1]` is 1-D, `A[1:2]` is 2-D. And `A[1][2]` works but performs two indexing operations; `A[1, 2]` is one.

### 2.8.2 Ellipsis and `None`

`...` (Ellipsis) stands for "as many `:` as needed". It makes code independent of the number of leading dimensions: `x[..., 0]` takes the first element of the last dimension whatever the rank. `None` inserts a new axis of size 1 at that position.

```python
import torch

x = torch.zeros(2, 3, 4, 5)
print(x[..., 0].shape, x[0, ...].shape, x[:, ..., 1:3].shape, x[..., None].shape, x[:, None].shape)
```

**What you should see.** `torch.Size([2, 3, 4]) torch.Size([3, 4, 5]) torch.Size([2, 3, 4, 2]) torch.Size([2, 3, 4, 5, 1]) torch.Size([2, 1, 3, 4, 5])`.

### 2.8.3 Boolean masks

A boolean tensor of the same shape as `x` selects the elements where it is `True` and returns them as a **1-D copy** (in row-major order). Masks are usually built from comparisons combined with `&`, `|`, `~` (not `and`, `or`, `not`, which try to convert a whole tensor to a single Python bool).

```python
import torch

x = torch.tensor([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
mask = x > 0
print(mask)
print("x[mask]           :", x[mask].tolist())
print("masked_select     :", torch.masked_select(x, mask).tolist())
print("count, any, all   :", mask.sum().item(), mask.any().item(), mask.all().item())
print("(x > 0) & (x < 4) :", x[(x > 0) & (x < 4)].tolist())
y = x.clone()
y[y < 0] = 0.0                       # assignment through a mask modifies y in place
print("negatives zeroed  :", y.tolist())
print("where             :", torch.where(x > 0, x, torch.zeros_like(x)).tolist())
print("nonzero           :", torch.nonzero(mask).tolist())
print("rows with any neg :", (x < 0).any(dim=1).tolist())
try:
    if x > 0:
        pass
except RuntimeError as e:
    print("if on a tensor ->", str(e).split(".")[0])
```

**What you should see.**

```text
tensor([[ True, False,  True],
        [False,  True, False]])
x[mask]           : [1.0, 3.0, 5.0]
masked_select     : [1.0, 3.0, 5.0]
count, any, all   : 3 True False
(x > 0) & (x < 4) : [1.0, 3.0]
negatives zeroed  : [[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]]
where             : [[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]]
nonzero           : [[0, 0], [0, 2], [1, 1]]
rows with any neg : [True, True]
if on a tensor -> Boolean value of Tensor with more than one value is ambiguous
```

`torch.where(cond, a, b)` is the differentiable, shape-preserving alternative to masked assignment. `torch.nonzero` returns the indices of `True` entries, one row per element (with `as_tuple=True` it returns one index tensor per dimension, the format NumPy's `nonzero` uses). The parentheses in `(x > 0) & (x < 4)` are required because `&` binds more tightly than `>` in Python.

### 2.8.4 Integer-list indexing and `index_select`

Indexing with a list or `int64` tensor of indices picks those entries (a copy) and allows repetition and arbitrary order:

```python
import torch

A = torch.arange(20).reshape(4, 5)
idx = torch.tensor([3, 0, 0])
print(A[idx].tolist())                       # rows 3, 0, 0
print(A[:, [4, 1]].tolist())                 # columns 4 and 1
print(torch.index_select(A, 1, torch.tensor([4, 1])).tolist())
print(A[[0, 1, 2], [1, 2, 3]].tolist(), "<- pairs (0,1), (1,2), (2,3), NOT a 3x3 block")
print(A[[[0], [2]], [1, 3]].tolist(), "<- index arrays broadcast to (2,2): the block of rows 0,2 x cols 1,3")
```

**What you should see.** `[[15, 16, 17, 18, 19], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]`, `[[4, 1], [9, 6], [14, 11], [19, 16]]` twice, then `[1, 7, 13] <- pairs ...` and `[[1, 3], [11, 13]] <- index arrays broadcast ...`. The fourth line surprises many people: two index lists are paired element by element ("zipped"), not combined as a Cartesian product. To get a block, either broadcast the index arrays (fifth line) or index twice (`A[[0, 2]][:, [1, 3]]`). [Chapter 3](03-tensors-advanced.md) gives the complete rules.

### 2.8.5 Views versus copies when you assign

```python
import torch

x = torch.arange(6)
s = x[1:4]          # basic slice: a VIEW
s[0] = -1
print("after writing to slice:", x.tolist())
f = x[[1, 2, 3]]    # advanced index: a COPY
f[0] = -99
print("after writing to copy :", x.tolist())
x[[1, 2, 3]] = torch.tensor([10, 20, 30])   # but assignment THROUGH an index writes into x
print("after indexed assign  :", x.tolist())
```

**What you should see.** `after writing to slice: [0, -1, 2, 3, 4, 5]`, then unchanged `[0, -1, 2, 3, 4, 5]` after writing to the copy, then `after indexed assign  : [0, 10, 20, 30, 4, 5]`. The rule: *reading* with advanced indexing copies; *assigning* with `x[index] = value` (which calls `__setitem__`, i.e. `index_put_`) writes into `x`.

---

## 2.9 NumPy interoperability

| Direction | Call | Shares memory? | Conditions |
|---|---|---|---|
| NumPy → torch | `torch.from_numpy(a)` | yes | `a` must be a supported dtype; result on CPU |
| NumPy → torch | `torch.as_tensor(a)` | yes if dtype/device unchanged | |
| NumPy → torch | `torch.tensor(a)` | no | |
| torch → NumPy | `t.numpy()` | yes | `t` on CPU, `requires_grad=False`, not a conjugate/negative view |
| torch → NumPy | `t.numpy(force=True)` | if possible | detaches, moves to CPU and resolves views as needed |
| torch → NumPy | `t.detach().cpu().numpy()` | maybe | the classic safe chain |
| torch → Python | `t.item()` (one element), `t.tolist()` | no | |

```python
import numpy as np
import torch

t = torch.ones(3)
a = t.numpy()             # shares memory
a[0] = 5
print("torch sees NumPy write:", t.tolist())

w = torch.ones(2, requires_grad=True)
try:
    w.numpy()
except RuntimeError as e:
    print("requires_grad ->", str(e).split(".")[0])
print("safe chain:", w.detach().cpu().numpy(), "| force:", w.numpy(force=True))

rev = np.arange(4)[::-1]                 # NumPy view with a NEGATIVE stride
try:
    torch.from_numpy(rev)
except ValueError as e:
    print("negative stride ->", str(e).split(",")[0])
print("fix with a copy:", torch.from_numpy(rev.copy()).tolist())

print("item / tolist types:", type(torch.tensor(2.5).item()).__name__, type(torch.tensor([1, 2]).tolist()).__name__)
print("np.float64 data -> torch dtype:", torch.from_numpy(np.linspace(0, 1, 3)).dtype)
```

**What you should see.**

```text
torch sees NumPy write: [5.0, 1.0, 1.0]
requires_grad -> Can't call numpy() on Tensor that requires grad
safe chain: [1. 1.] | force: [1. 1.]
negative stride -> At least one stride in the given numpy array is negative
fix with a copy: [3, 2, 1, 0]
item / tolist types: float list
np.float64 data -> torch dtype: torch.float64
```

`.numpy()` refuses tensors that require grad because NumPy cannot track gradients, and an in-place NumPy write would silently invalidate the autograd graph. PyTorch tensors cannot have negative strides, so a reversed NumPy view must be copied first. Also note that `torch.from_numpy` on a read-only (non-writable) array warns that writing through the tensor is undefined behaviour.

!!! tip "Mind the dtype at the boundary"
    Data loaded with NumPy is usually `float64`; models are usually `float32`. Convert once at the boundary: `torch.from_numpy(a).float()` or `torch.as_tensor(a, dtype=torch.float32)`. Integer class labels should become `int64` (`.long()`).

---

## 2.10 Printing tensors

`print(x)` calls `repr`, which shows values, and adds `dtype=` when the dtype is not the default for that kind of data (default float or int64), `device=` when not on the CPU, and `requires_grad=True` or `grad_fn=<...>` when relevant. Large tensors are summarized with `...`. All of this is configurable with `torch.set_printoptions`:

| Option | Default | Effect |
|---|---|---|
| `precision` | 4 | digits after the decimal point |
| `threshold` | 1000 | total elements above which output is summarized |
| `edgeitems` | 3 | items shown at the beginning and end of each dimension when summarized |
| `linewidth` | 80 | characters per line |
| `sci_mode` | `None` (auto) | force (`True`) or forbid (`False`) scientific notation |
| `profile` | | `"default"`, `"short"`, `"full"` presets |

```python
import torch

print(torch.tensor([1.0, 2.0]), torch.tensor([1, 2]), torch.tensor([1, 2], dtype=torch.int32))
print(torch.tensor([1.0], dtype=torch.float64), torch.tensor([1.0], requires_grad=True))
print(torch.tensor([1e-5, 1.0, 1e5]))
torch.set_printoptions(precision=2, sci_mode=False)
print(torch.tensor([1e-5, 1.0, 1e5, 3.14159]))
torch.set_printoptions(threshold=5, edgeitems=2)
print(torch.arange(10))
torch.set_printoptions(profile="default")      # restore all defaults
print(torch.tensor([3.14159]))
```

**What you should see.**

```text
tensor([1., 2.]) tensor([1, 2]) tensor([1, 2], dtype=torch.int32)
tensor([1.], dtype=torch.float64) tensor([1.], requires_grad=True)
tensor([1.0000e-05, 1.0000e+00, 1.0000e+05])
tensor([     0.00,      1.00, 100000.00,      3.14])
tensor([0, 1,  ..., 8, 9])
tensor([3.1416])
```

Scientific notation switches on automatically when the ratio between the largest and smallest magnitudes is large. Print options are global process state: if you change them in a helper, restore them (`profile="default"`) or use them only in interactive sessions.

---

## 2.11 Elementwise operations and reductions: the basics

Arithmetic operators (`+ - * / // % **`), comparison operators (`== != < <= > >=`), and math functions (`torch.exp`, `log`, `sin`, `sqrt`, `abs`, `clamp`, `sigmoid`...) apply **elementwise**. When shapes differ, broadcasting rules apply ([Chapter 3](03-tensors-advanced.md)). `@` is matrix multiplication (`torch.matmul`), *not* elementwise.

**Reductions** collapse one or more dimensions: `sum`, `mean`, `prod`, `std`, `var`, `min`, `max`, `amin`, `amax`, `argmin`, `argmax`, `norm`, `logsumexp`, `all`, `any`, `median`, `mode`, `quantile`, `cumsum` (a scan, not a reduction: same shape). Their common keyword arguments:

- `dim`: an int or tuple of ints to reduce over (default: all dimensions → a 0-dim result);
- `keepdim=True`: keep reduced dimensions with size 1, so the result broadcasts back against the input;
- `dtype=`: accumulate in a wider type (e.g. sum `float16` values in `float32`).

```python
import torch

X = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("sum all:", X.sum().item(), "| over dim 0:", X.sum(dim=0).tolist(), "| over dim 1:", X.sum(dim=1).tolist())
print("keepdim shape:", tuple(X.sum(dim=1, keepdim=True).shape), "vs", tuple(X.sum(dim=1).shape))
print("row-normalized:", [[round(v, 3) for v in r] for r in (X / X.sum(dim=1, keepdim=True)).tolist()])
mx = X.max(dim=1)
print("max over dim 1:", mx.values.tolist(), mx.indices.tolist(), "| type:", type(mx).__name__)
print("amax:", X.amax(dim=1).tolist(), "| argmax (flattened):", X.argmax().item())
print("std (unbiased) vs population:", round(X.std().item(), 4), round(X.std(correction=0).item(), 4))
print("mean of ints ->", end=" ")
try:
    torch.tensor([1, 2]).mean()
except RuntimeError as e:
    print(str(e).split(".")[0])
print("cumsum:", torch.arange(1, 5).cumsum(0).tolist())
h = torch.full((1000,), 0.1, dtype=torch.float16)
print("float16 sum:", h.sum().item(), "| accumulated in float32:", round(h.sum(dtype=torch.float32).item(), 3))
```

**What you should see.**

```text
sum all: 21.0 | over dim 0: [5.0, 7.0, 9.0] | over dim 1: [6.0, 15.0]
keepdim shape: (2, 1) vs (2,)
row-normalized: [[0.167, 0.333, 0.5], [0.267, 0.333, 0.4]]
max over dim 1: [3.0, 6.0] [2, 2] | type: max
amax: [3.0, 6.0] | argmax (flattened): 5
std (unbiased) vs population: 1.8708 1.7078
mean of ints -> mean(): could not infer output dtype
cumsum: [1, 3, 6, 10]
float16 sum: 100.0 | accumulated in float32: 99.976
```

Notes on each line:

- "Reduce over `dim=d`" means dimension `d` disappears: summing a (2, 3) tensor over `dim=0` gives 3 column sums.
- `keepdim=True` is what makes `X / X.sum(dim=1, keepdim=True)` broadcast correctly: (2, 3) / (2, 1). Without it you would divide (2, 3) by (2,), which fails (or, for square matrices, silently divides along the wrong dimension!).
- `max(dim=...)` returns a named tuple `(values, indices)`; `amax` returns values only and, unlike `max`, distributes the gradient evenly among ties.
- `argmax()` with no `dim` returns an index into the *flattened* tensor.
- `std` and `var` use Bessel's correction ($N-1$ in the denominator) by default; `correction=0` gives the population version.
- `mean` refuses integer tensors (convert with `.float()` first).
- The last line has two lessons. First, `0.1` is not representable in float16: the stored value is $0.0999755859375$, so the exact sum of the 1000 stored values is $99.976$, which is what `sum(dtype=torch.float32)` reports. Second, the float16 result prints `100.0` because PyTorch's CPU kernel accumulates half-precision reductions in float32 internally and then rounds the result to float16, whose spacing near 100 is $1/16$; $99.976$ rounds to $100.0$. A naive float16 running sum would be much worse (once the sum reaches 64, adding $0.1$ moves it by a whole spacing or not at all). The general lesson is to accumulate in higher precision ([Chapter 6](06-numerics-linalg.md)).

---

## 2.12 Worked examples

### Worked example 2.1 — From raw records to model-ready tensors

A typical first step of any project: data arrive as a NumPy array (here generated synthetically) with some missing values, mixed scales and integer class labels. We convert them to tensors with the right dtypes, impute missing values, standardize features using *training* statistics only, and split the data.

```python
import numpy as np
import torch

rng = np.random.default_rng(0)
n, d = 1000, 4
raw = rng.normal(loc=[0, 10, -5, 100], scale=[1, 2, 0.5, 30], size=(n, d))   # float64, different scales
raw[rng.random((n, d)) < 0.02] = np.nan                                     # 2% missing values
labels = (raw[:, 0] + 0.1 * np.nan_to_num(raw[:, 1]) > 1).astype(np.int32)  # int32 labels

X = torch.as_tensor(raw, dtype=torch.float32)        # convert dtype at the boundary (copies: dtype changes)
y = torch.from_numpy(labels).long()                  # class labels must be int64
print("X:", X.dtype, tuple(X.shape), "| y:", y.dtype, "| missing:", torch.isnan(X).sum().item())

g = torch.Generator().manual_seed(0)
perm = torch.randperm(n, generator=g)
tr, te = perm[:800], perm[800:]

col_mean = torch.nanmean(X[tr], dim=0)               # per-feature mean ignoring NaN, TRAIN rows only
X = torch.where(torch.isnan(X), col_mean, X)         # broadcast (n, d) vs (d,): impute
mu = X[tr].mean(dim=0, keepdim=True)
sd = X[tr].std(dim=0, keepdim=True)
Xs = (X - mu) / sd                                   # standardize everything with train statistics
print("train mean ~0:", Xs[tr].mean(dim=0).abs().max().item() < 1e-5,
      "| train std ~1:", (Xs[tr].std(dim=0) - 1).abs().max().item() < 1e-5)
print("test mean (not exactly 0):", [round(v, 3) for v in Xs[te].mean(dim=0).tolist()])
print("class balance:", torch.bincount(y).tolist())
```

**What you should see.** `X: torch.float32 (1000, 4) | y: torch.int64 | missing: 66` (the count of NaNs for this seed), `train mean ~0: True | train std ~1: True`, test means close to but not exactly zero (`[-0.052, 0.083, -0.016, 0.114]`), and the class counts from `torch.bincount` (`[517, 483]`). The test statistics are not exactly 0/1 because we used training statistics, which is correct: computing them on the full data would leak information from the test set into preprocessing. `torch.where(cond, col_mean, X)` broadcasts the `(d,)` vector of means against the `(n, d)` matrix ([Chapter 3](03-tensors-advanced.md)).

### Worked example 2.2 — A potential energy surface on a grid

A physicist's warm-up: evaluate a 2-D potential

$$
V(x, y) = \tfrac12(x^2 + y^2) - 2\cos(2\pi x)\cos(2\pi y)
$$

on a grid, locate its global minimum, and count local minima by comparing each grid point with its four neighbours. This exercises factory functions, `meshgrid`, reductions, `argmin` with `unravel_index`, slicing and boolean masks.

```python
import math
import torch

n = 201
xs = torch.linspace(-2, 2, n, dtype=torch.float64)
X, Y = torch.meshgrid(xs, xs, indexing="ij")            # X[i, j] = xs[i], Y[i, j] = xs[j]
V = 0.5 * (X**2 + Y**2) - 2 * torch.cos(2 * math.pi * X) * torch.cos(2 * math.pi * Y)

k = V.argmin()                                         # flat index
i, j = torch.unravel_index(k, V.shape)                 # back to (row, column)
print(f"global minimum V={V[i, j].item():.4f} at x={xs[i].item():.2f}, y={xs[j].item():.2f}")

# interior points lower than their four neighbours
c = V[1:-1, 1:-1]
is_min = (c < V[:-2, 1:-1]) & (c < V[2:, 1:-1]) & (c < V[1:-1, :-2]) & (c < V[1:-1, 2:])
locs = torch.nonzero(is_min) + 1                       # shift back to full-grid indices
print("number of local minima:", len(locs))
energies = V[locs[:, 0], locs[:, 1]]
print("three lowest minima energies:", [round(v, 4) for v in energies.sort().values[:3].tolist()])
print("grid memory (KB):", V.nbytes / 1024)
```

**What you should see.**

```text
global minimum V=-2.0000 at x=-0.00, y=-0.00
number of local minima: 41
three lowest minima energies: [-2.0, -1.75, -1.75]
grid memory (KB): 315.6328125
```

The product $\cos(2\pi x)\cos(2\pi y)$ equals $+1$ where $x$ and $y$ are both integers or both half-integers, so the cosine term creates minima at the $5\times5 = 25$ integer points and the $4\times4 = 16$ half-integer points of $[-2, 2]^2$: 41 local minima. The harmonic term tilts them: the global minimum is $V(0,0) = -2$ and the next ones are $V(\pm\tfrac12,\pm\tfrac12) = \tfrac14 - 2 = -1.75$. The `-0.00` is not a typo: the middle point of `torch.linspace(-2, 2, 201)` is $-4.2\times10^{-17}$, not exactly zero, because of floating-point rounding; formatting with two decimals shows its sign. The slices `V[:-2, 1:-1]`, `V[2:, 1:-1]`, ... are the up/down/left/right neighbours of the interior block `V[1:-1, 1:-1]`: all are *views*, so the comparison costs no copies. `torch.unravel_index` (available in PyTorch 2.x) converts a flat index from `argmin` into coordinates. The 201×201 float64 grid takes $201^2 \times 8 = 323{,}208$ bytes $= 315.6$ KB.

### Worked example 2.3 — An image batch pipeline with basic tensor operations

Images usually arrive as `uint8` arrays in (N, H, W, C) layout with values 0–255, while convolutional layers expect float tensors in (N, C, H, W) layout, normalized per channel. Here we build a synthetic batch and perform the standard conversions, a center crop, a horizontal flip and per-channel statistics.

```python
import torch

torch.manual_seed(0)
N, H, W, C = 4, 36, 36, 3
imgs_u8 = torch.randint(0, 256, (N, H, W, C), dtype=torch.uint8)     # as loaded from disk

x = imgs_u8.permute(0, 3, 1, 2).float().div(255.0)                    # NHWC uint8 -> NCHW float in [0, 1]
print("after permute+convert:", tuple(x.shape), x.dtype, "| range:", x.min().item(), x.max().item())

top, left = (H - 32) // 2, (W - 32) // 2
crop = x[:, :, top:top + 32, left:left + 32]                          # center crop: a view
flipped = crop.flip(dims=[3])                                         # horizontal flip: a copy
print("crop:", tuple(crop.shape), "| flip check:", torch.equal(flipped[..., 0], crop[..., -1]))

mean = crop.mean(dim=(0, 2, 3), keepdim=True)                         # per-channel mean, shape (1, C, 1, 1)
std = crop.std(dim=(0, 2, 3), keepdim=True)
normed = (crop - mean) / std
print("per-channel mean shape:", tuple(mean.shape))
print("normalized channel means ~0:", normed.mean(dim=(0, 2, 3)).abs().max().item() < 1e-5)
print("bytes: uint8 batch", imgs_u8.nbytes, "-> float32 batch", x.nbytes)
```

**What you should see.** `after permute+convert: (4, 3, 36, 36) torch.float32 | range: 0.0 1.0`, `crop: (4, 3, 32, 32) | flip check: True`, `per-channel mean shape: (1, 3, 1, 1)`, `normalized channel means ~0: True`, and `bytes: uint8 batch 15552 -> float32 batch 62208`. Note the order of operations: converting to float *before* dividing is essential, because `uint8 / 255.0` would also work (true division promotes) but `uint8 // 255` would not, and arithmetic like `imgs_u8 * 2` would wrap around modulo 256. Reducing over `dim=(0, 2, 3)` averages over batch, height and width, leaving one statistic per channel; `keepdim=True` keeps the `(1, C, 1, 1)` shape that broadcasts against `(N, C, H, W)`. Converting to float multiplies memory by 4, which is why data pipelines keep images as `uint8` until the last moment ([Chapter 9](09-data-pipelines.md)).

### Worked example 2.4 — Memory budgeting with dtypes and the meta device

Before launching a large job you should know roughly how much memory the parameters and one batch of activations take. The meta device answers shape questions without allocating.

```python
import torch
import torch.nn as nn

def mib(nbytes: int) -> float:
    return nbytes / 2**20

with torch.device("meta"):
    model = nn.Sequential(
        nn.Linear(4096, 16384), nn.GELU(), nn.Linear(16384, 4096),   # a transformer-like MLP block
    )
    x = torch.empty(8, 512, 4096)                                     # (batch, tokens, features)
    h = model[0](x)                                                   # hidden activation, shape only

n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params:,}")
for dt in [torch.float32, torch.bfloat16, torch.float16, torch.float64]:
    size = torch.empty((), dtype=dt).element_size()
    print(f"{str(dt):15s} params {mib(n_params * size):8.1f} MiB | hidden activation {mib(h.numel() * size):7.1f} MiB")
print("hidden shape:", tuple(h.shape), "| device:", h.device)
```

**What you should see.**

```text
parameters: 134,238,208
torch.float32   params    512.1 MiB | hidden activation   256.0 MiB
torch.bfloat16  params    256.0 MiB | hidden activation   128.0 MiB
torch.float16   params    256.0 MiB | hidden activation   128.0 MiB
torch.float64   params   1024.2 MiB | hidden activation   512.0 MiB
hidden shape: (8, 512, 16384) | device: meta
```

The block has $4096\cdot16384\cdot2 + 16384 + 4096 = 134{,}238{,}208$ parameters. In training with Adam you need roughly 4× the parameter memory (weights, gradients, two moment buffers), plus saved activations for backward, which grow with batch size and sequence length. This back-of-the-envelope reasoning is developed in [Chapter 23](23-performance.md).

---

## 2.13 Exercises with full solutions

### Exercise 2.1 ★ — Predict the attributes

Without running code, predict `shape`, `ndim`, `numel()`, `dtype` and `nbytes` of: (a) `torch.zeros(3, 4, dtype=torch.float16)`, (b) `torch.tensor([[1, 2, 3]])`, (c) `torch.tensor(2.5)`, (d) `torch.arange(0, 10, 3)`. Then verify.

<details markdown="1"><summary>Solution</summary>

```python
import torch

cases = {
    "a": torch.zeros(3, 4, dtype=torch.float16),
    "b": torch.tensor([[1, 2, 3]]),
    "c": torch.tensor(2.5),
    "d": torch.arange(0, 10, 3),
}
for k, t in cases.items():
    print(k, tuple(t.shape), t.ndim, t.numel(), t.dtype, t.nbytes, t.tolist())
```

Predictions: (a) `(3, 4)`, 2, 12, `float16`, $12\times2 = 24$ bytes. (b) The outer list has one element (a list of three), so shape `(1, 3)`, 2 dimensions, 3 elements, `int64` (Python ints), 24 bytes. (c) A bare Python float gives a 0-dim tensor: shape `()`, `ndim` 0, one element, `float32`, 4 bytes. (d) `arange(0, 10, 3)` gives 0, 3, 6, 9 (10 excluded): shape `(4,)`, `int64`, 32 bytes. The output confirms: `a (3, 4) 2 12 torch.float16 24 ...`, `b (1, 3) 2 3 torch.int64 24 [[1, 2, 3]]`, `c () 0 1 torch.float32 4 2.5`, `d (4,) 1 4 torch.int64 32 [0, 3, 6, 9]`.

</details>

### Exercise 2.2 ★ — Three ways to the first ten odd numbers

Create the tensor `[1, 3, 5, ..., 19]` (int64) in three different ways and check they are equal.

<details markdown="1"><summary>Solution</summary>

```python
import torch

a = torch.arange(1, 20, 2)                         # start, end (exclusive), step
b = 2 * torch.arange(10) + 1                       # arithmetic on 0..9
c = torch.linspace(1, 19, 10).long()               # float points, then convert
print(a.tolist())
print(torch.equal(a, b), torch.equal(a, c), a.dtype, c.dtype)
```

`arange(1, 20, 2)` stops before 20. The arithmetic version maps $k \mapsto 2k+1$. `linspace(1, 19, 10)` gives exactly 10 float values with both end points; `.long()` truncates them, which is safe here because the floats are exact integers (small integers are exactly representable in float32). Output: `[1, 3, 5, 7, 9, 11, 13, 15, 17, 19]` and `True True torch.int64 torch.int64`. `torch.equal` requires the same shape *and* dtype, which is why we converted `c`.

</details>

### Exercise 2.3 ★ — Round half away from zero

`torch.round` rounds halves to even. Write `round_half_away(x)` that rounds $\pm0.5, \pm1.5, \pm2.5$ away from zero, using only `sign`, `abs`, `floor` (no Python loops), and test it.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def round_half_away(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.floor(x.abs() + 0.5)

x = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.4, -2.6])
print("torch.round     :", torch.round(x).tolist())
print("round_half_away :", round_half_away(x).tolist())
```

For a non-negative number, $\lfloor |x| + 0.5\rfloor$ rounds halves up (away from zero); multiplying by $\mathrm{sign}(x)$ restores the sign, so negative halves go away from zero too. Output: `torch.round     : [-2.0, -2.0, -0.0, 0.0, 2.0, 2.0, 2.0, -3.0]` (half to even) and `round_half_away : [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 2.0, -3.0]`. Edge case: for huge floats where `abs(x) + 0.5` is not representable exactly the formula can be off; for ordinary magnitudes it is exact.

</details>

### Exercise 2.4 ★ — A checkerboard

Build an 8×8 `int64` checkerboard with 1 on squares where row + column is even, in two ways: with arithmetic on `arange` outputs, and with slicing assignments.

<details markdown="1"><summary>Solution</summary>

```python
import torch

r = torch.arange(8)
board1 = ((r[:, None] + r[None, :]) % 2 == 0).long()     # (8,1) + (1,8) -> (8,8)

board2 = torch.zeros(8, 8, dtype=torch.long)
board2[0::2, 0::2] = 1                                   # even rows, even columns
board2[1::2, 1::2] = 1                                   # odd rows, odd columns
print(board1[:3].tolist())
print("equal:", torch.equal(board1, board2), "| ones:", board1.sum().item())
```

`r[:, None]` has shape (8, 1) and `r[None, :]` has shape (1, 8); adding them gives the (8, 8) table of $i + j$ by broadcasting (previewing [Chapter 3](03-tensors-advanced.md)). The comparison yields booleans, converted with `.long()`. The slicing version writes through stepped slices (views), so it modifies `board2` in place. Output: the first three rows `[[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0]]` and `equal: True | ones: 32`.

</details>

### Exercise 2.5 ★★ — Type promotion predictions

Predict the result dtype of each expression, then check with `torch.result_type` or by running it: (a) `uint8` tensor + `int64` 0-dim tensor; (b) `bool` tensor + Python `int`; (c) `int16` tensor * Python `float`; (d) `bfloat16` tensor + `float16` tensor; (e) `float32` tensor + `complex` Python scalar; (f) `int64` 1-D tensor + `float16` 0-dim tensor.

<details markdown="1"><summary>Solution</summary>

```python
import torch

u8 = torch.tensor([1], dtype=torch.uint8)
cases = {
    "a uint8 + int64 0-dim    ": (u8, torch.tensor(1)),
    "b bool + int             ": (torch.tensor([True]), 3),
    "c int16 * float          ": (torch.tensor([1], dtype=torch.int16), 2.5),
    "d bfloat16 + float16     ": (torch.tensor([1.0], dtype=torch.bfloat16), torch.tensor([1.0], dtype=torch.float16)),
    "e float32 + complex      ": (torch.tensor([1.0]), 1j),
    "f int64 + float16 0-dim  ": (torch.tensor([1]), torch.tensor(1.0, dtype=torch.float16)),
}
for k, (a, b) in cases.items():
    print(k, torch.result_type(a, b))
```

(a) Same category (integer); the 1-D tensor dominates the 0-dim one: `uint8`. (b) The Python int raises the category from bool to integer, so the default integer dtype: `int64`. (c) The Python float raises the category to floating: default float, `float32`. (d) Two dimensioned tensors in the same category promote by the lattice: neither 16-bit format contains the other, so `float32`. (e) The Python complex raises the category: the complex dtype matching the default float, `complex64`. (f) The 0-dim tensor has a higher category than the 1-D integer tensor, so its own dtype decides: `float16`. The output lists exactly `torch.uint8`, `torch.int64`, `torch.float32`, `torch.float32`, `torch.complex64`, `torch.float16`.

</details>

### Exercise 2.6 ★★ — Feature standardization with `keepdim`

Given `X` of shape `(N, D)`, write `standardize(X)` that returns $(X - \mu)/\sigma$ per column, along with $\mu$ and $\sigma$ of shape `(1, D)`. Show what goes wrong if you forget `keepdim=True` with a *square* matrix.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def standardize(X):
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, keepdim=True)
    return (X - mu) / sd, mu, sd

torch.manual_seed(0)
X = torch.randn(500, 3) * torch.tensor([1.0, 10.0, 0.1]) + torch.tensor([5.0, -3.0, 0.0])
Z, mu, sd = standardize(X)
print("mu shape", tuple(mu.shape), "| column means ~0:", Z.mean(0).abs().max().item() < 1e-5,
      "| column stds ~1:", (Z.std(0) - 1).abs().max().item() < 1e-5)

S = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
row_sums = S.sum(dim=1)                        # shape (2,): [3, 7]
wrong = S / row_sums                           # (2,2)/(2,) divides COLUMN j by row_sums[j]
right = S / S.sum(dim=1, keepdim=True)         # (2,2)/(2,1) divides ROW i by row_sums[i]
print("wrong:", wrong.tolist())
print("right:", right.tolist())
```

`mean(dim=0, keepdim=True)` has shape `(1, D)` and broadcasts across the `N` rows. The square-matrix trap: `S.sum(dim=1)` has shape `(2,)`, and broadcasting aligns it with the *last* dimension, so element `[i, j]` is divided by `row_sums[j]`, which is wrong but raises no error because the sizes happen to match. With `keepdim=True` the shape `(2, 1)` divides each row by its own sum. Output: `mu shape (1, 3) | column means ~0: True | column stds ~1: True`, then `wrong: [[0.3333333432674408, 0.2857142984867096], [1.0, 0.5714285969734192]]` and `right: [[0.3333333432674408, 0.6666666865348816], [0.4285714328289032, 0.5714285969734192]]`. Rows of `right` sum to 1; rows of `wrong` do not.

</details>

### Exercise 2.7 ★★ — Patchify an image (the first step of a vision transformer)

Split a batch of images of shape `(N, C, H, W)` into non-overlapping $P\times P$ patches, returning shape `(N, (H/P)(W/P), C\,P\,P)`, using only `reshape` and `permute`. Check that patch 0 equals the top-left $P\times P$ block.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def patchify(x: torch.Tensor, P: int) -> torch.Tensor:
    N, C, H, W = x.shape
    assert H % P == 0 and W % P == 0
    x = x.reshape(N, C, H // P, P, W // P, P)          # split H and W into (blocks, within-block)
    x = x.permute(0, 2, 4, 1, 3, 5)                    # (N, H/P, W/P, C, P, P)
    return x.reshape(N, (H // P) * (W // P), C * P * P)

torch.manual_seed(0)
imgs = torch.randn(2, 3, 8, 12)
p = patchify(imgs, 4)
print("patches:", tuple(p.shape))
print("patch 0 == top-left block:", torch.equal(p[0, 0], imgs[0, :, :4, :4].reshape(-1)))
print("patch 1 == next block to the right:", torch.equal(p[0, 1], imgs[0, :, :4, 4:8].reshape(-1)))
```

`reshape(N, C, H//P, P, W//P, P)` is legal because it only *splits* existing dimensions of a contiguous tensor (row-major order is preserved). `permute` brings the two block indices next to the batch index and the within-patch indices (channel, row, column) to the end. The final `reshape` must copy because the permuted tensor is not contiguous; `reshape` does this automatically (`view` would fail). Patches are numbered row by row, so patch 1 is the block to the right of patch 0. Output: `patches: (2, 6, 48)`, then `True`, `True`. ($8/4 \times 12/4 = 6$ patches of $3\cdot4\cdot4 = 48$ numbers.)

</details>

### Exercise 2.8 ★★ — Cleaning data with masks

Given a matrix with some `NaN`s and outliers, (a) replace each `NaN` with its column's mean (ignoring NaNs), (b) clip values more than 3 column-standard-deviations from the column mean, (c) report how many values were changed in each step. Do it without Python loops.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
X = torch.randn(200, 3)
X[torch.rand(200, 3) < 0.05] = float("nan")
X[0, 0], X[1, 1] = 25.0, -40.0                          # outliers

nan_mask = torch.isnan(X)
col_mean = torch.nanmean(X, dim=0)
X1 = torch.where(nan_mask, col_mean, X)                 # (a)
print("NaNs replaced:", nan_mask.sum().item(), "| any NaN left:", torch.isnan(X1).any().item())

mu, sd = X1.mean(0), X1.std(0)
lo, hi = mu - 3 * sd, mu + 3 * sd
X2 = torch.clamp(X1, min=lo, max=hi)                    # (b) tensor bounds broadcast per column
changed = (X2 != X1)
print("values clipped per column:", changed.sum(0).tolist())
print("max |value| after clipping:", round(X2.abs().max().item(), 3))
```

`torch.isnan` builds the mask (note `nan != nan`, so `X == float("nan")` would find nothing). `torch.nanmean` ignores NaNs. `torch.where(mask, col_mean, X)` broadcasts the `(3,)` means across rows. `torch.clamp` accepts tensors for `min`/`max` (PyTorch 2.x), here `(3,)`-shaped bounds that broadcast per column. The outliers inflate the standard deviation, so only the extreme values are clipped. Output on the course machine: `NaNs replaced: 43 | any NaN left: False`, `values clipped per column: [1, 1, 3]`, `max |value| after clipping: 9.12`. The large remaining maximum is the clipped outlier of column 1: the value $-40$ inflated that column's standard deviation so much that its $3\sigma$ bound is about $\pm9$. A robust alternative would use the median and the median absolute deviation (`torch.median`, `torch.quantile`).

</details>

### Exercise 2.9 ★★ — Train/validation/test split by index

Split 1,000 examples into 70/15/15 using a seeded `torch.Generator` and `randperm`, and verify that the three index sets are disjoint and cover everything. Then show that applying the same permutation to `X` and `y` keeps pairs aligned.

<details markdown="1"><summary>Solution</summary>

```python
import torch

n = 1000
X = torch.arange(n, dtype=torch.float32).unsqueeze(1) * 10      # feature = 10 * id
y = torch.arange(n)                                             # label  = id
g = torch.Generator().manual_seed(42)
perm = torch.randperm(n, generator=g)
n_tr, n_va = int(0.7 * n), int(0.15 * n)
i_tr, i_va, i_te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
print("sizes:", len(i_tr), len(i_va), len(i_te))
allidx = torch.cat([i_tr, i_va, i_te])
print("cover all, no duplicates:", torch.equal(allidx.sort().values, torch.arange(n)))
print("pairs aligned:", torch.equal(X[i_va, 0], y[i_va].float() * 10))
```

`randperm` gives a permutation, so slicing it into consecutive pieces gives disjoint sets that cover everything; sorting the concatenation and comparing with `arange(n)` checks both properties at once. Indexing `X` and `y` with the *same* index tensor keeps example-label pairs together. Output: `sizes: 700 150 150`, `True`, `True`. A private generator makes the split reproducible regardless of other random calls.

</details>

### Exercise 2.10 ★★ — Does it share memory?

Write `shares_memory(a, b)` for a NumPy array and a tensor (compare data pointers), and use it to classify `torch.tensor`, `torch.as_tensor`, `torch.from_numpy`, `torch.as_tensor(..., dtype=float64)` on a float32 array, and `t.numpy()` back.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch

def shares_memory(arr: np.ndarray, t: torch.Tensor) -> bool:
    return arr.ctypes.data == t.data_ptr()

a = np.zeros(5, dtype=np.float32)
print("torch.tensor        :", shares_memory(a, torch.tensor(a)))
print("torch.as_tensor     :", shares_memory(a, torch.as_tensor(a)))
print("torch.from_numpy    :", shares_memory(a, torch.from_numpy(a)))
print("as_tensor(float64)  :", shares_memory(a, torch.as_tensor(a, dtype=torch.float64)))
t = torch.ones(3)
print("t.numpy()           :", t.numpy().ctypes.data == t.data_ptr())
print("np.shares_memory    :", np.shares_memory(t.numpy(), t.numpy()))
```

The data pointer of a NumPy array is `arr.ctypes.data`; that of a tensor is `t.data_ptr()` (the address of its first element). Equal pointers on overlapping ranges mean shared memory (a full check would also compare extents; `np.shares_memory` does this for two arrays). Output: `False`, `True`, `True`, `False` (a dtype change forces a copy), `True`, `True`. A practical consequence: after `t = torch.from_numpy(a)`, an in-place change of either object changes the other.

</details>

### Exercise 2.11 ★★ — Accumulating rows efficiently

Build a `(2000, 16)` tensor row by row in two ways: (a) `x = torch.cat([x, row[None]])` inside the loop, (b) appending to a Python list and calling `torch.stack` once. Verify equality and compare times.

<details markdown="1"><summary>Solution</summary>

```python
import time
import torch

torch.manual_seed(0)
rows = [torch.randn(16) for _ in range(2000)]

t0 = time.perf_counter()
x = torch.empty(0, 16)
for r in rows:
    x = torch.cat([x, r[None]])          # copies the whole tensor each time: O(n^2)
t_cat = time.perf_counter() - t0

t0 = time.perf_counter()
y = torch.stack(rows)                    # one allocation, one copy: O(n)
t_stack = time.perf_counter() - t0

print("equal:", torch.equal(x, y), "| shape:", tuple(y.shape))
print("stack faster:", t_stack < t_cat)
```

Each `cat` allocates a new tensor of size $k\times16$ and copies all previous rows, so the total copying is $\sum_k k = O(n^2)$ rows; `stack` copies each row once. Output: `equal: True | shape: (2000, 16)` and `stack faster: True` (typically by one to two orders of magnitude; we print a boolean because absolute times vary). For streaming data of unknown length, a list plus one final `stack` is the idiom; for known length, pre-allocate with `torch.empty(n, 16)` and assign `x[k] = row`.

</details>

### Exercise 2.12 ★★ — Integers exactly representable in floating point

For float16, bfloat16 and float32, find the smallest positive integer that is **not** exactly representable, by converting `torch.arange(1, 2**24 + 2)` (as int64 → float → int64) and comparing. Relate the answers to the number of mantissa bits.

<details markdown="1"><summary>Solution</summary>

```python
import torch

ints = torch.arange(1, 2**24 + 2)                  # int64, about 16.8 million values (134 MB)
for dt, mant in [(torch.float16, 10), (torch.bfloat16, 7), (torch.float32, 23)]:
    back = ints.to(dt).to(torch.int64)
    bad = torch.nonzero(back != ints)
    first = ints[bad[0, 0]].item()
    print(f"{str(dt):15s} first non-representable integer: {first:>9d} = 2^{mant + 1} + 1 ? {first == 2**(mant + 1) + 1}")
```

A binary floating-point format with $m$ explicit mantissa bits has $m+1$ significant bits, so every integer up to $2^{m+1}$ is exact; above it the spacing is 2, so $2^{m+1}+1$ is the first integer that rounds to a neighbour. float16 ($m=10$): $2049$; bfloat16 ($m=7$): $257$; float32 ($m=23$): $16{,}777{,}217$. The script prints exactly these with `True`. This is why bfloat16 cannot even store pixel values 0–255 plus one more integer exactly, why token IDs must be integers, and why accumulating counts in low precision fails. (The tensor here is 134 MB of int64, just large enough to contain $2^{24}+1$; if memory is tight, test ranges around the expected answer instead.)

</details>

### Exercise 2.13 ★★★ — Your own `linspace`

Implement `my_linspace(start, end, steps, dtype)` with `arange` and arithmetic, matching `torch.linspace` within one unit in the last place for float32, including `steps=1`. Explain why `start + k * step` with `step=(end-start)/(steps-1)` can miss the end point slightly, and how to fix it.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def my_linspace(start, end, steps, dtype=torch.float32):
    if steps == 1:
        return torch.tensor([start], dtype=dtype)
    k = torch.arange(steps, dtype=torch.float64)
    step = (end - start) / (steps - 1)
    half = steps // 2
    # first half counts up from start, second half counts down from end: both end points exact
    out = torch.where(k < half, start + k * step, end - (steps - 1 - k) * step)
    return out.to(dtype)

for (a, b, n) in [(0.0, 1.0, 11), (1.0, 1.3, 4), (-3.0, 7.5, 1000), (2.0, 2.0, 5), (0.0, 1.0, 1)]:
    mine, ref = my_linspace(a, b, n), torch.linspace(a, b, n)
    print(f"({a}, {b}, {n}): max diff {((mine - ref).abs().max().item()):.2e} | ends exact: "
          f"{mine[0].item() == ref[0].item() and mine[-1].item() == ref[-1].item()}")
```

Computing `start + k*step` accumulates the rounding error of `step` times `k`, so the last point may differ from `end` by a few ulps. Computing the second half as `end - (steps-1-k)*step` makes both end points exact and keeps errors symmetric; PyTorch's kernel uses the same idea. Computing in float64 and rounding once to float32 keeps the error within half an ulp of the exact value. Output: every case prints `ends exact: True`, and the maximum differences are `0.00e+00`, `1.19e-07`, `4.77e-07`, `0.00e+00`, `0.00e+00`: at most one float32 ulp (the spacing is $1.19\times10^{-7}$ near 1 and $4.77\times10^{-7}$ between 4 and 8). The two implementations round the exact values slightly differently in a few interior points, which is as close as two correct implementations can be expected to agree. Also note the degenerate cases: `steps=1` returns `[start]`, and `start == end` returns a constant tensor.

</details>

### Exercise 2.14 ★★★ — Ising energy on a periodic lattice

For spins $s_{ij}\in\{-1,+1\}$ on an $L\times L$ lattice with periodic boundary conditions, the nearest-neighbour Ising energy is $E = -J\sum_{\langle ij,kl\rangle} s_{ij}s_{kl}$, each bond counted once. Compute $E$ without loops using `torch.roll`, and check it for the ferromagnetic state ($E = -2JL^2$), the checkerboard antiferromagnet ($E = +2JL^2$) and a random state against a loop implementation.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def ising_energy(s: torch.Tensor, J: float = 1.0) -> torch.Tensor:
    # each site's bond to the right and the bond below; roll wraps around (periodic boundaries)
    right = torch.roll(s, shifts=-1, dims=1)
    down = torch.roll(s, shifts=-1, dims=0)
    return -J * (s * right + s * down).sum()

def ising_energy_loops(s, J=1.0):
    L = s.shape[0]
    E = 0.0
    for i in range(L):
        for j in range(L):
            E -= J * s[i, j].item() * (s[i, (j + 1) % L].item() + s[(i + 1) % L, j].item())
    return E

L = 8
ferro = torch.ones(L, L)
r = torch.arange(L)
checker = 1.0 - 2.0 * ((r[:, None] + r[None, :]) % 2).float()     # +1/-1 alternating
torch.manual_seed(0)
rand = torch.randint(0, 2, (L, L)).float() * 2 - 1
print("ferro  :", ising_energy(ferro).item(), "(expect", -2 * L * L, ")")
print("checker:", ising_energy(checker).item(), "(expect", 2 * L * L, ")")
print("random :", ising_energy(rand).item(), "| loops:", ising_energy_loops(rand))
```

On a periodic square lattice each site has four bonds and each bond is shared by two sites, so there are $2L^2$ bonds; counting only the right and down bond of every site counts each exactly once. `torch.roll(s, -1, dims=1)` shifts the lattice left so that position $(i, j)$ holds $s_{i,j+1}$, with wrap-around. The ferromagnet has all $2L^2 = 128$ bonds satisfied, $E = -128$; the checkerboard (for even $L$) has all bonds frustrated, $E = +128$. The random state's vectorized and loop energies agree (on the course machine both are `8.0`). The vectorized form is the building block of Monte Carlo simulations; [Chapter 29](29-quantum-differentiable-physics.md) uses similar code for neural quantum states.

</details>

### Exercise 2.15 ★★★ — Precision study: relative error of low-precision storage

For $10^5$ log-uniformly distributed positive numbers between $10^{-6}$ and $10^{6}$, compute the relative error of storing them in float16 and bfloat16 (compared with float64). Report the median and maximum relative error over the range where float16 is *normal*, and count how many values overflow or underflow in float16.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
x = 10 ** (torch.rand(100_000, dtype=torch.float64) * 12 - 6)        # log-uniform on [1e-6, 1e6)
for dt in [torch.float16, torch.bfloat16]:
    fi = torch.finfo(dt)
    y = x.to(dt).to(torch.float64)
    normal = (x >= fi.tiny) & (x <= fi.max)
    rel = ((y - x).abs() / x)[normal]
    print(f"{str(dt):15s} median rel err {rel.median().item():.2e} | max {rel.max().item():.2e} "
          f"| eps/2 {fi.eps / 2:.2e} | overflow {torch.isinf(y).sum().item()} | to zero {(y == 0).sum().item()}")
```

Round-to-nearest guarantees a relative error of at most $\varepsilon/2$ (the *unit roundoff*) for numbers in the normal range: $4.9\times10^{-4}$ for float16 and $3.9\times10^{-3}$ for bfloat16. The maximum observed error matches the bound and the median is about a third of it. float16 overflows above 65504 (about $1/12$ of the log range from $10^{4.8}$ to $10^6$, so roughly 10% of values become `inf`), while bfloat16 never overflows here. Very small values in float16 first become subnormal (larger relative error, excluded by our mask) and then flush to zero below about $6\times10^{-8}$. Output on the course machine: `torch.float16   median rel err 1.70e-04 | max 4.87e-04 | eps/2 4.88e-04 | overflow 9919 | to zero 0` and `torch.bfloat16  median rel err 1.36e-03 | max 3.89e-03 | eps/2 3.91e-03 | overflow 0 | to zero 0`. This is the quantitative reason why float16 training needs loss scaling and bfloat16 does not ([Chapter 23](23-performance.md)).

</details>

---

## 2.14 Projects

!!! example "Project 2.1 — A tensor-literacy notebook"
    Build a notebook (or script) that, for a list of 40 common tensor expressions (creation, casting, promotion, reshaping, indexing), *first* asks you to type a prediction of the output shape, dtype and values, *then* runs the expression and scores your prediction. Store the expressions as strings, use `eval` in a restricted namespace containing only `torch`, and report a final score. Add the expressions that you got wrong to a personal "trap list". Extending this list over the course is one of the most effective ways to become fluent.

!!! example "Project 2.2 — Lattice data structures for condensed-matter simulations"
    Represent a 2-D or 3-D crystal lattice (square, triangular, honeycomb or cubic) as tensors: site coordinates `(N, d)` built with `meshgrid` and basis vectors, a neighbour table `(N, z)` of int64 indices with periodic boundary conditions, and a spin or occupation configuration tensor. Implement nearest-neighbour energy functions with indexing on the neighbour table, and verify them against `torch.roll`-based versions for the square lattice. Measure memory (`nbytes`) and time as functions of $N$, and discuss dtype choices (int64 vs int32 neighbour tables, float32 vs float64 energies) for lattices with $10^6$–$10^8$ sites.

!!! example "Project 2.3 — A safe data-conversion layer"
    Write a small module `to_tensor(obj, *, dtype=None, device=None, copy=None)` that accepts Python scalars, nested lists, NumPy arrays (including non-contiguous, negative-stride and read-only arrays), and tensors, and returns a tensor with explicit, documented copy semantics. Include unit tests covering dtype inference (bool/int/float/complex), NumPy float64 → float32 policies, rejection of ragged input with a clear message, and memory sharing (check data pointers). Compare your design choices with `torch.asarray` and the Python array API standard.

---

## 2.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Low-precision number formats for training and inference (8-bit and 4-bit floats, block-scaled formats) without accuracy loss | Per-block scaling factors, stochastic rounding, mixed-format accumulation, hardware-software co-design (e.g. microscaling formats) | NeurIPS, ICML, MLSys, IEEE ARITH |
| Ragged and variable-length data without padding waste | Nested/jagged tensors, segment-based kernels, compiler support for dynamic shapes | MLSys, PLDI, NeurIPS |
| A portable array standard across libraries (NumPy, PyTorch, JAX, CuPy) | Python array API standard, DLPack zero-copy exchange, conformance test suites | SciPy conference, JOSS, MLOSS track of JMLR |
| Named or typed tensor dimensions to prevent shape bugs | Named tensors, static shape checking with type systems, einops-style notation | ICLR, PLDI, OOPSLA |
| Reproducible random-number generation across devices and parallelism | Counter-based RNGs (Philox), splittable generators, deterministic parallel sampling | SC, ACM TOMS, NeurIPS |

---

## 2.16 Summary

- A tensor = shape + dtype + device + layout (+ `requires_grad`), backed by a storage; `nbytes = numel × element_size`. `torch.Size` is a tuple.
- `torch.tensor` always copies and infers dtype (int → int64, float → default float32, NumPy float64 stays float64); `as_tensor`/`from_numpy` share memory when possible; `.numpy()` shares and requires a CPU tensor without grad.
- Factories: `zeros/ones/full/empty/eye`, `arange` (half-open; use integers) vs `linspace` (fixed count, both ends), `*_like` and `new_*` for device/dtype-matched creation, random functions with optional private generators, `meshgrid(indexing="ij")`.
- Dtypes: know range and precision (float16 max 65504; bfloat16 wide range, low precision; float32 $\varepsilon\approx1.2\times10^{-7}$); casts truncate toward zero; integer overflow wraps silently; int64 for indices and labels; bool for masks.
- Promotion: category bool < int < float < complex; dimensioned tensors > 0-dim tensors > Python scalars; a higher-category Python scalar gives the default dtype of its category, a higher-category 0-dim tensor gives its own dtype; `/` on integers gives floats; in-place ops cannot change dtype.
- Devices: `cpu`, `cuda[:i]`, `mps`, `meta`; same-device rule; the meta device computes shapes without memory; take device/dtype from inputs in reusable functions.
- Shapes: `reshape` (view or copy) vs `view` (view or error); `squeeze(dim)` not bare `squeeze()`; `permute`/`transpose`/`mT` are views; `cat` joins existing dims, `stack` makes a new one; avoid `cat` in loops.
- Indexing: basic (int, slice, `...`, `None`) gives views; advanced (masks, index tensors) gives copies on read but writes in place on assignment; no negative steps (use `flip`); paired index lists zip rather than form blocks.
- Reductions take `dim`, `keepdim` and `dtype`; `keepdim=True` is what makes normalizations broadcast correctly.

**Quiz:** [100 questions on this chapter](../quizzes/02-tensors-basics-quiz.md)

**Further reading:**

- PyTorch documentation: "Tensors" (`torch.Tensor`), "Tensor Attributes" (dtype, device, layout, type promotion), "Tensor Creation Ops", "Indexing, Slicing, Joining, Mutating Ops", "torch.finfo/iinfo", the note "Broadcasting semantics", and "Meta device" (pytorch.org/docs).
- C. R. Harris et al., "Array programming with NumPy", Nature 585, 357–362 (2020).
- D. Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", ACM Computing Surveys 23(1), 1991.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002 (rounding error analysis).
- D. Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training", 2019.
- P. Micikevicius et al., "Mixed Precision Training", ICLR 2018; and "FP8 Formats for Deep Learning", 2022.
- Python array API standard and DLPack specifications (Consortium for Python Data API Standards).
