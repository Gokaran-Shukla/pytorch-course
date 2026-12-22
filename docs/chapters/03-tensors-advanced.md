# Chapter 3 — Tensors II: broadcasting, memory layout, views, in-place operations, gather/scatter and einsum

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Apply the broadcasting rules to predict result shapes, use broadcasting deliberately (pairwise distances, outer operations), and recognise silent broadcasting bugs.
    2. Explain the strided memory model: storage, sizes, strides and storage offset, and compute the memory address of any element.
    3. Decide whether an operation returns a view or a copy, and when `view` is possible, using strides and contiguity.
    4. Reason about in-place operations: aliasing, version counters, and the autograd errors they cause.
    5. Use advanced indexing fluently, including the rules for where indexed dimensions go and how duplicates behave on assignment.
    6. Express reductions and lookups with `gather`, `scatter`, `scatter_add`, `scatter_reduce`, `index_add` and `index_put`, the building blocks of graph neural networks and sparse computations.
    7. Write tensor contractions with `einsum` and relate them to `matmul`, `bmm` and `tensordot`.
    8. Use memory formats (`channels_last`) and stride tricks (`unfold`, `as_strided`, dtype views) safely.

**Prerequisites:** [Chapter 2](02-tensors-basics.md).

---

## 3.1 Broadcasting

### 3.1.1 The rules

Broadcasting lets elementwise operations combine tensors of different shapes without copying data. Two shapes are *broadcastable* if, after aligning them **from the right** (trailing dimensions first), every pair of corresponding dimensions is either equal, or one of them is 1, or one of them is missing. The result shape takes, for each dimension, the larger of the two sizes. Formally, pad the shorter shape with 1s on the left until both have rank $n$; then for each $k$:

$$
d^{\text{out}}_k = \begin{cases} d^a_k & \text{if } d^a_k = d^b_k,\\ d^b_k & \text{if } d^a_k = 1,\\ d^a_k & \text{if } d^b_k = 1,\\ \text{error} & \text{otherwise.}\end{cases}
$$

A dimension of size 1 is *stretched* by reusing the same element (stride 0, see 3.2); no memory is copied.

| Shape of `a` | Shape of `b` | Result | Comment |
|---|---|---|---|
| `(5, 3)` | `(3,)` | `(5, 3)` | add a bias row to every row |
| `(5, 3)` | `(5, 1)` | `(5, 3)` | per-row scale |
| `(5, 1)` | `(1, 3)` | `(5, 3)` | outer sum |
| `(4, 1, 6)` | `(5, 1)` | `(4, 5, 6)` | `b` padded to `(1, 5, 1)` |
| `(5, 3)` | `(5,)` | error | trailing dims 3 vs 5 |
| `(2, 3)` | `()` | `(2, 3)` | scalars broadcast to anything |
| `(0, 3)` | `(1, 3)` | `(0, 3)` | size-0 dims are legal too |

```python
import torch

print(torch.broadcast_shapes((5, 3), (3,)), torch.broadcast_shapes((4, 1, 6), (5, 1)))
a = torch.arange(3).reshape(3, 1)        # column (3, 1)
b = torch.arange(4)                      # row    (4,) -> (1, 4)
print(a + 10 * b)                         # outer sum: (3, 4)
try:
    torch.ones(5, 3) + torch.ones(5)
except RuntimeError as e:
    print("error:", str(e).split("\n")[0])
x, y = torch.broadcast_tensors(a, b)
print(x.shape, y.shape, "| y stride:", y.stride())
```

**What you should see.**

```text
torch.Size([5, 3]) torch.Size([4, 5, 6])
tensor([[ 0, 10, 20, 30],
        [ 1, 11, 21, 31],
        [ 2, 12, 22, 32]])
error: The size of tensor a (3) must match the size of tensor b (5) at non-singleton dimension 1
torch.Size([3, 4]) torch.Size([3, 4]) | y stride: (0, 1)
```

`torch.broadcast_tensors` returns *expanded views*: `y` has shape `(3, 4)` but stride `(0, 1)` along the first dimension, meaning all three rows are the same memory. That stride of 0 is how broadcasting avoids copies.

### 3.1.2 `expand` versus `repeat`

- `x.expand(*sizes)` returns a view with size-1 dimensions stretched (stride 0) and optionally new leading dimensions; `-1` keeps a size. No memory is allocated.
- `x.repeat(*reps)` tiles the data, **copying** it. `x.repeat_interleave(k, dim)` repeats each element `k` times.

```python
import torch

v = torch.tensor([[1], [2], [3]])          # (3, 1)
e = v.expand(3, 4)
r = v.repeat(1, 4)
print(torch.equal(e, r), "| expand stride:", e.stride(), "| repeat stride:", r.stride())
print("expand shares memory:", e.data_ptr() == v.data_ptr(), "| repeat copies:", r.data_ptr() != v.data_ptr())
print(torch.tensor([1, 2]).repeat(3).tolist(), torch.tensor([1, 2]).repeat_interleave(3).tolist())
print(v.expand(2, -1, 4).shape)            # new leading dim; -1 keeps the size 3
```

**What you should see.** `True | expand stride: (1, 0) | repeat stride: (4, 1)`, `expand shares memory: True | repeat copies: True`, `[1, 2, 1, 2, 1, 2] [1, 1, 1, 2, 2, 2]`, and `torch.Size([2, 3, 4])`. Prefer `expand` (or plain broadcasting) when the result is only read; use `repeat` when you need independent copies to write into.

### 3.1.3 Broadcasting as a modelling tool: pairwise quantities

Many scientific computations need all pairs: distances between particles, kernel matrices, interaction energies. With $X\in\mathbb{R}^{N\times d}$ and $Y\in\mathbb{R}^{M\times d}$, inserting axes gives the $N\times M\times d$ difference tensor:

$$
D_{ij} = \lVert \mathbf{x}_i - \mathbf{y}_j \rVert_2 = \sqrt{\textstyle\sum_k (X_{ik} - Y_{jk})^2},\qquad
\text{code: } \texttt{(X[:, None, :] - Y[None, :, :]).norm(dim=-1)}.
$$

The memory cost is $N M d$ temporaries. The algebraic identity $\lVert\mathbf{x}-\mathbf{y}\rVert^2 = \lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2 - 2\mathbf{x}\cdot\mathbf{y}$ needs only $N M$ memory and one matrix product, but can lose precision through cancellation for nearby points. `torch.cdist` implements both strategies.

```python
import torch

torch.manual_seed(0)
X = torch.randn(500, 3, dtype=torch.float64)
Y = torch.randn(400, 3, dtype=torch.float64)

D1 = (X[:, None, :] - Y[None, :, :]).norm(dim=-1)                 # (500, 400, 3) temporary
sq = (X**2).sum(1)[:, None] + (Y**2).sum(1)[None, :] - 2 * X @ Y.T
D2 = sq.clamp_min(0).sqrt()                                       # (500, 400) only
D3 = torch.cdist(X, Y)
print(D1.shape, "| max |D1-D2|:", f"{(D1 - D2).abs().max().item():.1e}", "| max |D1-D3|:", f"{(D1 - D3).abs().max().item():.1e}")

# cancellation: two nearly identical points far from the origin, in float32
p = torch.tensor([[1000.0, 1000.0, 1000.0]])
q = p + torch.tensor([[1e-3, 0.0, 0.0]])
direct = (p - q).norm().item()
identity = ((p**2).sum() + (q**2).sum() - 2 * (p * q).sum()).clamp_min(0).sqrt().item()
print(f"direct {direct:.6f} vs expanded identity {identity:.6f} (true 0.001)")
```

**What you should see.** `torch.Size([500, 400]) | max |D1-D2|: 7.5e-15 | max |D1-D3|: 4.8e-15` (differences at the $10^{-15}$ level in double precision; the last digits can vary between builds), then `direct 0.000977 vs expanded identity 0.000000 (true 0.001)`. The direct difference has a small error because $1000.001$ itself is not exactly representable in float32 (the spacing near 1000 is $6\times10^{-5}$), but the expanded identity loses *everything*: it subtracts numbers of size $3\times10^6$ whose difference is $10^{-6}$, far below float32 resolution at that magnitude ($0.25$). For molecular or crystal geometries, compute differences first (and use float64 when distances are small relative to coordinates).

!!! warning "Silent broadcasting bugs"
    The most common one: `y_pred` has shape `(N, 1)` (output of `nn.Linear(d, 1)`) and `y` has shape `(N,)`. Then `y_pred - y` has shape `(N, N)` and `((y_pred - y)**2).mean()` is a meaningless number that still trains, badly. `nn.MSELoss` warns about this ("Using a target size that is different to the input size"), but manual losses do not. Assert shapes (`assert y_pred.shape == y.shape`) in every loss you write.

```python
import torch

torch.manual_seed(0)
y = torch.randn(4)
y_pred = y.unsqueeze(1) + 0.01          # (4, 1): nearly perfect predictions
bad = ((y_pred - y) ** 2).mean()         # (4, 1) - (4,) -> (4, 4)
good = ((y_pred.squeeze(1) - y) ** 2).mean()
print("broadcast shape:", tuple((y_pred - y).shape), "| bad loss:", round(bad.item(), 4), "| good loss:", round(good.item(), 6))
```

**What you should see.** `broadcast shape: (4, 4) | bad loss: 3.7492 | good loss: 0.0001`. The "bad" loss compares every prediction with every target, so even perfect predictions give a large value.

### 3.1.4 Broadcasting and in-place operations

An in-place operation writes into its first operand, so that operand's shape cannot change: `a += b` is allowed only if `b` broadcasts to `a`'s shape. `torch.ones(3) += torch.ones(2, 3)` fails because the result would be `(2, 3)`.

---

## 3.2 Storage, strides and the memory model

### 3.2.1 The strided representation

A dense tensor is a *view* onto a one-dimensional block of memory, the **storage**. Three pieces of metadata map a multi-index to a position in the storage:

- `size()` = $(d_0, \dots, d_{n-1})$,
- `stride()` = $(s_0, \dots, s_{n-1})$: how many *elements* (not bytes) to skip to move by one along each dimension,
- `storage_offset()` = $o$: where element $(0, \dots, 0)$ lives.

The element $x[i_0, \dots, i_{n-1}]$ is stored at

$$
\text{position} = o + \sum_{k=0}^{n-1} i_k\, s_k \quad(\text{in elements}),\qquad \text{address} = \texttt{data\_ptr} + \text{position}\times\texttt{element\_size} .
$$

For a freshly created ("contiguous", row-major) tensor the strides are the suffix products of the sizes: $s_{n-1} = 1$, $s_k = s_{k+1} d_{k+1}$. For shape `(2, 3, 4)` that is `(12, 4, 1)`.

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)
print("size:", tuple(x.size()), "| stride:", x.stride(), "| offset:", x.storage_offset())
i = (1, 2, 3)
pos = x.storage_offset() + sum(ik * sk for ik, sk in zip(i, x.stride()))
print("x[1,2,3] =", x[i].item(), "| storage position:", pos, "| flat storage value:", x.flatten()[pos].item())

s = x[:, 1:, ::2]                      # a strided view
print("view size:", tuple(s.size()), "| stride:", s.stride(), "| offset:", s.storage_offset())
st = x.untyped_storage()
print("storage bytes:", st.nbytes(), "| shared by the view:", s.untyped_storage().data_ptr() == st.data_ptr())
```

**What you should see.**

```text
size: (2, 3, 4) | stride: (12, 4, 1) | offset: 0
x[1,2,3] = 23 | storage position: 23 | flat storage value: 23
view size: (2, 2, 2) | stride: (12, 4, 2) | offset: 4
storage bytes: 192 | shared by the view: True
```

The slice `x[:, 1:, ::2]` did not copy anything: it starts 4 elements into the storage (skipping row 0 of the first matrix), keeps stride 12 along dimension 0 and stride 4 along dimension 1, and doubles the last stride to 2 to skip every other element. Its storage is the original 192-byte block (24 int64 elements).

### 3.2.2 How common operations change the metadata

| Operation | sizes | strides | offset |
|---|---|---|---|
| `x[i]` (integer index on dim 0) | drop $d_0$ | drop $s_0$ | $o + i s_0$ |
| `x[a:b:c]` on dim $k$ | $\lceil (b-a)/c\rceil$ | $c\,s_k$ | $o + a s_k$ |
| `x.transpose(j, k)` | swap $d_j, d_k$ | swap $s_j, s_k$ | same |
| `x.permute(p)` | $d_{p_k}$ | $s_{p_k}$ | same |
| `x.unsqueeze(k)` | insert 1 | insert any value (e.g. $s_k d_k$) | same |
| `x.expand(...)` on a size-1 dim | new size | **0** | same |
| `x.view(...)` | new sizes | recomputed (possible only if compatible) | same |
| `x.diagonal()` of a square matrix | $\min(d_0,d_1)$ | $s_0 + s_1$ | same |
| `x.narrow(dim, start, len)` | `len` | same | $o + \text{start}\cdot s_{\text{dim}}$ |

```python
import torch

M = torch.arange(16).reshape(4, 4)
print("M.T stride:", M.T.stride(), "| diagonal stride:", M.diagonal().stride(), M.diagonal().tolist())
print("row 2 offset:", M[2].storage_offset(), "| column 1 stride:", M[:, 1].stride(), "offset:", M[:, 1].storage_offset())
print("expanded stride:", torch.zeros(4, 1).expand(4, 5).stride())
print("narrow:", M.narrow(1, 1, 2).tolist(), "| offset", M.narrow(1, 1, 2).storage_offset())
```

**What you should see.** `M.T stride: (1, 4) | diagonal stride: (5,) [0, 5, 10, 15]`, `row 2 offset: 8 | column 1 stride: (4,) offset: 1`, `expanded stride: (1, 0)`, and `narrow: [[1, 2], [5, 6], [9, 10], [13, 14]] | offset 1`. The diagonal of a 4×4 row-major matrix is every fifth element: stride $4 + 1 = 5$.

### 3.2.3 Storage, `data_ptr` and lifetime

- `x.untyped_storage()` returns the raw byte storage (PyTorch 2.x; the older typed `x.storage()` is deprecated). Two tensors are views of each other if they share the same storage.
- `x.data_ptr()` is the address of the tensor's *first element*, i.e. storage address plus offset times element size; two views of one storage can have different `data_ptr` values.
- A storage lives as long as any tensor references it. **A small view keeps a huge storage alive**: `small = big[0, :10]` keeps all of `big` in memory. Call `.clone()` on a slice you want to keep while discarding the original (a frequent cause of "memory leaks" when caching slices of batches).

```python
import torch

big = torch.zeros(1000, 1000)           # 4 MB
small_view = big[0, :10]
small_copy = big[0, :10].clone()
print("view keeps", small_view.untyped_storage().nbytes(), "bytes alive")
print("clone keeps", small_copy.untyped_storage().nbytes(), "bytes alive")
print("view data_ptr - storage ptr:", small_view.data_ptr() - small_view.untyped_storage().data_ptr())
row5 = big[5]
print("row 5 data_ptr - storage ptr:", row5.data_ptr() - row5.untyped_storage().data_ptr(), "= 5*1000*4")
```

**What you should see.** `view keeps 4000000 bytes alive`, `clone keeps 40 bytes alive`, `view data_ptr - storage ptr: 0`, and `row 5 data_ptr - storage ptr: 20000 = 5*1000*4`.

---

## 3.3 Views versus copies

A **view** shares storage with its base tensor: writing to one changes the other, and no data are copied. A **copy** has its own storage. Knowing which you get is essential for correctness (aliasing bugs), memory (views are free) and autograd (in-place ops on views, 3.5).

### 3.3.1 The catalogue

| Always a view | Always a copy | Depends |
|---|---|---|
| basic indexing: `x[i]`, `x[a:b:c]`, `x[..., None]` | advanced indexing reads: `x[idx_tensor]`, `x[mask]` | `reshape` (view if possible) |
| `view`, `view_as`, `unflatten` | `clone`, `torch.tensor(t)` | `flatten` (view if possible) |
| `transpose`, `permute`, `T`, `mT`, `movedim` | `masked_select`, `index_select`, `gather`, `take` | `contiguous()` (returns `self` if already contiguous) |
| `unsqueeze`, `squeeze`, `expand`, `expand_as` | `flip`, `roll`, `repeat`, `tile` | `to(...)` (returns `self` if nothing changes) |
| `narrow`, `select`, `diagonal`, `unfold`, `as_strided` | `cat`, `stack` | `reshape_as` |
| `split`, `chunk`, `unbind`, `tensor_split` | arithmetic results (`x + 0`, `x * 1`) | `.numpy()` / `from_numpy` share with NumPy |
| `detach`, `view_as_real`, `view_as_complex`, `x.view(dtype)` (same itemsize) | `torch.where`, `nonzero` | |

PyTorch marks views internally: `x._base` is the tensor a view was created from (or `None`), and `x._is_view()` tells you whether it is a view. These are underscore (semi-private) attributes, fine for exploration and tests.

```python
import torch

x = torch.arange(12).reshape(3, 4)
ops = {
    "x[1]": x[1], "x[:, 1:3]": x[:, 1:3], "x.T": x.T, "x.view(4, 3)": x.view(4, 3),
    "x.reshape(2, 6)": x.reshape(2, 6), "x.T.reshape(12)": x.T.reshape(12),
    "x[[0, 2]]": x[[0, 2]], "x[x > 5]": x[x > 5], "x.flip(0)": x.flip(0),
    "x.contiguous()": x.contiguous(), "x.T.contiguous()": x.T.contiguous(), "x.detach()": x.detach(),
}
for name, t in ops.items():
    shares = t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    print(f"{name:18s} shares storage: {str(shares):5s} | is self: {t is x}")
```

**What you should see.**

```text
x[1]               shares storage: True  | is self: False
x[:, 1:3]          shares storage: True  | is self: False
x.T                shares storage: True  | is self: False
x.view(4, 3)       shares storage: True  | is self: False
x.reshape(2, 6)    shares storage: True  | is self: False
x.T.reshape(12)    shares storage: False | is self: False
x[[0, 2]]          shares storage: False | is self: False
x[x > 5]           shares storage: False | is self: False
x.flip(0)          shares storage: False | is self: False
x.contiguous()     shares storage: True  | is self: True
x.T.contiguous()   shares storage: False | is self: False
x.detach()         shares storage: True  | is self: False
```

Note `x.contiguous()` on an already contiguous tensor returns `x` itself (no work), and `x.detach()` shares memory: detaching cuts the *autograd* connection, not the data connection. Modifying a detached tensor in place modifies the original (and can corrupt gradients, 3.5).

### 3.3.2 When can `view` succeed?

`view` reinterprets the same storage with new sizes and strides. It succeeds when the requested shape can be obtained by *splitting* and *merging* dimensions such that every group of merged dimensions is contiguous among itself: for merged dims $k, k+1, \dots, m$ we need $s_j = s_{j+1} d_{j+1}$ for $j = k..m-1$. In words: you can merge dimensions only if, in memory, stepping off the end of the inner one lands exactly on the next element of the outer one.

- `x.T.view(-1)` fails: in `x.T` (strides `(1, 4)` for a 4×3 view of a 3×4 tensor), going along the inner dimension jumps by 4, and the outer dimension steps by 1: they cannot be merged.
- `x.T.view(4, 3, 1)` succeeds: adding a size-1 dimension never needs merging.
- `x[:, ::2].view(-1)` *succeeds*, perhaps surprisingly: the view has sizes `(3, 2)` and strides `(4, 2)`, and the merge condition $s_0 = s_1 d_1$ reads $4 = 2\times2$. The selected elements 0, 2, 4, 6, 8, 10 are evenly spaced in memory, so a 1-D view with stride 2 describes them.
- `x[::2].view(-1)` fails: rows 0 and 2 have strides `(8, 1)` and sizes `(2, 4)`, and $8 \neq 1\times4$ (there is a gap of one whole row).

Rather than trust our reasoning, we check every claim in code:

```python
import torch

x = torch.arange(12).reshape(3, 4)
def try_view(t, *shape):
    try:
        t.view(*shape)
        return "ok"
    except RuntimeError:
        return "fails"
print("x.T.view(-1):", try_view(x.T, -1))
print("x.T.view(4, 3, 1):", try_view(x.T, 4, 3, 1))
print("x[:, ::2].view(-1):", try_view(x[:, ::2], -1))
print("x[::2].view(-1):", try_view(x[::2], -1), "| x[::2] stride:", x[::2].stride())
print("x[::2].view(2, 2, 2):", try_view(x[::2], 2, 2, 2), "(split the last dim only)")
print("x[1:].view(-1):", try_view(x[1:], -1), "| contiguous:", x[1:].is_contiguous())
```

**What you should see.**

```text
x.T.view(-1): fails
x.T.view(4, 3, 1): ok
x[:, ::2].view(-1): ok
x[::2].view(-1): fails | x[::2] stride: (8, 1)
x[::2].view(2, 2, 2): ok (split the last dim only)
x[1:].view(-1): ok | contiguous: True
```

Splitting a dimension (`x[::2].view(2, 2, 2)`) is always possible; only merging imposes the stride condition. `x[1:]` (rows 1 and 2) *is* contiguous with a non-zero offset, so it can be viewed freely. When in doubt, use `reshape`, or check `is_contiguous()`.

---

## 3.4 Contiguity

A tensor is **contiguous** (in the default, row-major sense) when its strides are exactly the suffix products of its sizes, i.e. its elements occupy one gap-free block of storage in row-major order (size-1 dimensions may have any stride). `x.is_contiguous()` checks this; `x.contiguous()` returns `x` if it already is, otherwise a contiguous copy.

**Why it matters.**

1. **`view` and some kernels need it.** Many operations (and most custom CUDA/C++ kernels, [Chapter 25](25-custom-ops-extensions.md)) assume contiguous input; PyTorch's built-in kernels handle arbitrary strides but may internally copy.
2. **Performance.** Hardware reads memory in cache lines (64 bytes on most CPUs). Traversing a row-major array along the last dimension uses every byte of each line; traversing along the first dimension of a large matrix touches a new line for every element. Reductions and elementwise ops over non-contiguous views can therefore be slower.
3. **Interoperability.** NumPy, C libraries and export formats often need contiguous buffers.

```python
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
A = torch.randn(2000, 2000)
At = A.T                                  # non-contiguous view
Atc = A.T.contiguous()                    # contiguous copy, same values
print("At contiguous:", At.is_contiguous(), "| Atc contiguous:", Atc.is_contiguous(), "| equal:", torch.equal(At, Atc))

def bench(f, reps=5):
    f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)

t_view = bench(lambda: At.cumsum(dim=1))  # walks memory with stride 2000 along the scanned dimension
t_cont = bench(lambda: Atc.cumsum(dim=1))  # walks memory with stride 1
print("results equal:", torch.allclose(At.cumsum(1), Atc.cumsum(1)))
print("strided scan slower than contiguous scan:", t_view > t_cont)
```

**What you should see.** `At contiguous: False | Atc contiguous: True | equal: True`, `results equal: True`, and usually `strided scan slower than contiguous scan: True`. The size of the effect depends on the CPU, the operation and on how cleverly the kernel reorders loops; for some operations PyTorch's iterator (TensorIterator) already picks the fastest loop order and the difference vanishes. The robust lesson: if a non-contiguous tensor is consumed many times, make it contiguous once.

!!! tip "`contiguous()` is a no-op when possible"
    Calling `.contiguous()` defensively costs nothing on contiguous tensors (it returns `self`). It is a reasonable habit before `view`, before passing tensors to custom kernels, and before `torch.from_numpy`-style interop in the other direction.

---

## 3.5 In-place operations, aliasing and version counters

### 3.5.1 What "in-place" means

An in-place operation writes its result into the memory of an existing tensor: methods ending in `_` (`add_`, `mul_`, `clamp_`, `zero_`, `copy_`, `fill_`, `index_put_`, `scatter_`...), augmented assignment (`+=`, `*=`), indexed assignment (`x[...] = ...`), and functions with `out=`. Benefits: no allocation, lower peak memory. Costs: aliasing surprises and conflicts with autograd.

Because views share storage, an in-place write through any view is visible through every other view of the same storage:

```python
import torch

x = torch.zeros(2, 3)
row = x[0]
col = x[:, 1]
row.add_(1)                              # writes into x's storage
print(x.tolist(), "| col sees it:", col.tolist())
y = x.T
y[2, 1] = 7                              # y[2, 1] is x[1, 2]
print(x.tolist())
```

**What you should see.** `[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]] | col sees it: [1.0, 0.0]`, then `[[1.0, 1.0, 1.0], [0.0, 0.0, 7.0]]`.

### 3.5.2 Overlapping memory and `expand`

An expanded tensor has several indices pointing to the same memory. Writing into it in place is ambiguous, so PyTorch refuses:

```python
import torch

e = torch.zeros(3, 1).expand(3, 4)
try:
    e.add_(1)
except RuntimeError as err:
    print("error:", str(err).split(".")[0])
ok = e.clone()          # independent memory
ok.add_(1)
print(ok.sum().item())
```

**What you should see.** `error: unsupported operation: more than one element of the written-to tensor refers to a single memory location` and `12.0`. The fix is to materialize with `clone()` (or `contiguous()`).

Similarly, writing a tensor into an overlapping view of itself (e.g. `x[1:] = x[:-1]`) has undefined order-dependent results in some libraries; PyTorch detects many partial-overlap cases and raises "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location". Clone the source first: `x[1:] = x[:-1].clone()`.

### 3.5.3 Version counters and autograd

Autograd often *saves* tensors from the forward pass to compute gradients later (e.g. $\partial(\sigma(z))/\partial z = \sigma(z)(1-\sigma(z))$ needs the output $\sigma(z)$). If you modify a saved tensor in place before `backward`, the gradient would be computed from wrong values. To detect this, every tensor (more precisely every storage-sharing family of views) has a **version counter** `x._version`, incremented by each in-place operation. When autograd saves a tensor it records the version; at backward time it compares, and raises if they differ.

```python
import torch

a = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
s = torch.sigmoid(a)                    # SigmoidBackward saves its OUTPUT s
print("version before:", s._version)
s.mul_(2)                               # in-place change of a saved tensor
print("version after :", s._version)
try:
    s.sum().backward()
except RuntimeError as e:
    print("error:", str(e).split(";")[0][:110])

# Fix: out-of-place
a.grad = None
s = torch.sigmoid(a)
t = s * 2
t.sum().backward()
print("correct grad:", [round(v, 4) for v in a.grad.tolist()])
```

**What you should see.** `version before: 0`, `version after : 1`, an error beginning `error: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [3]], which is output 0 of Sigmoid, is at version 1; expected version 0 instead...`, and `correct grad: [0.47, 0.3932, 0.21]`, i.e. $2\sigma(a)(1-\sigma(a))$. Not every in-place op breaks autograd: `y = a * 3; y.add_(1)` is fine, because `MulBackward` with a constant does not need `y`. The error appears only when a tensor that some backward function *saved* is modified afterwards.

Other in-place rules you will meet:

- **Leaf tensors requiring grad** cannot be modified in place outside `torch.no_grad()` ("a leaf Variable that requires grad is being used in an in-place operation"), [Chapter 1](01-getting-started.md).
- **Views of leaves** also count: modifying `w[0]` in place when `w` is a leaf requiring grad raises the same error.
- In-place on a *view* of a non-leaf tensor is supported: autograd rewrites the graph of the base ("view + in-place" handling, with `CopySlices` nodes). It works but is subtle; [Chapter 4](04-autograd-basics.md) and [Chapter 5](05-autograd-advanced.md) return to it.
- `x.data` (legacy) and `x.detach()` share storage but bypass or decouple from version tracking differently: changes through `.data` are **not** tracked and can silently produce wrong gradients; changes through `.detach()` *are* tracked (the version counter is shared), so autograd will still raise. Never use `.data` in new code.

```python
import torch

w = torch.ones(3, requires_grad=True)
y = (w * w).sum()                        # MulBackward saves w (twice)
d = w.detach()
d.zero_()                                # shares storage AND the version counter
try:
    y.backward()
except RuntimeError as e:
    print("detach is tracked:", "modified by an inplace operation" in str(e))

w2 = torch.ones(3, requires_grad=True)
y2 = (w2 * w2).sum()
w2.data.zero_()                          # NOT tracked: silently wrong
y2.backward()
print("grad after .data change:", w2.grad.tolist(), "(should be [2, 2, 2] for the original w2)")
```

**What you should see.** `detach is tracked: True` and `grad after .data change: [0.0, 0.0, 0.0] (should be [2, 2, 2] for the original w2)`. The `.data` route silently produced a wrong gradient: the backward used the zeroed values. This is why `.data` is discouraged.

### 3.5.4 When is in-place worth it?

In-place operations save memory, which matters for huge activations (e.g. `nn.ReLU(inplace=True)` in CNNs). But modern allocators reuse memory efficiently, `torch.compile` performs its own in-place optimizations, and in-place code is harder to reason about. Default to out-of-place code; use in-place for parameter updates inside `no_grad` (optimizers do), for initialization (`nn.init` functions are in-place), and for buffers you own.

---

## 3.6 Advanced indexing in depth

[Chapter 2](02-tensors-basics.md) introduced integer-list and mask indexing. Here are the complete rules, which PyTorch shares with NumPy.

### 3.6.1 Index tensors broadcast against each other

When several dimensions are indexed with integer tensors, the index tensors are first **broadcast to a common shape** $S$; the result takes shape $S$ (for those dimensions), and element $\text{out}[\mathbf{s}] = x[\,i_0[\mathbf{s}], i_1[\mathbf{s}], \dots]$. That is why two 1-D index lists of the same length are "zipped", and why a column of row indices combined with a row of column indices gives a block (an outer product of indices).

```python
import torch

A = torch.arange(20).reshape(4, 5)
rows = torch.tensor([[0], [2]])            # (2, 1)
cols = torch.tensor([1, 3, 4])             # (3,)  -> broadcast to (2, 3)
print(A[rows, cols])                        # block rows {0,2} x cols {1,3,4}
r, c = torch.meshgrid(torch.tensor([0, 2]), torch.tensor([1, 3, 4]), indexing="ij")
print(torch.equal(A[r, c], A[rows, cols]))
print(A[torch.tensor([3, 3, 0]), torch.tensor([0, 4, 4])].tolist())   # zipped pairs
```

**What you should see.** `tensor([[ 1,  3,  4], [11, 13, 14]])` (printed over two lines), `True`, and `[15, 19, 4]`.

### 3.6.2 Where do the indexed dimensions go?

When advanced indices are mixed with slices, the broadcast index shape $S$ replaces the indexed dimensions. Its position follows one rule:

- if all advanced indices are **adjacent**, the new dimensions $S$ appear **in place** of the indexed dimensions;
- if they are **separated** by a slice, the new dimensions $S$ go **first**.

```python
import torch

x = torch.zeros(2, 3, 4, 5)
i = torch.tensor([0, 1, 2, 1, 0, 2])           # shape (6,)
print(x[:, i].shape)            # one advanced index at dim 1        -> (2, 6, 4, 5)
print(x[:, i, i].shape)         # adjacent advanced indices, dims 1,2 -> (2, 6, 5)
print(x[i[:2], :, i[:2]].shape) # separated by a slice               -> (2, 3, 5): S=(2,) goes FIRST
print(x[0, :, i].shape)         # integer + slice + advanced index: PyTorch and NumPy DISAGREE here
```

**What you should see.**

```text
torch.Size([2, 6, 4, 5])
torch.Size([2, 6, 5])
torch.Size([2, 3, 5])
torch.Size([3, 6, 5])
```

The third line shows the "separated" rule: the two advanced indices `i[:2]` (dims 0 and 2) are separated by a slice, so their broadcast shape `(2,)` moves to the front, followed by the sliced dimension (3) and the untouched last dimension (5).

The last line is a famous trap *and* a place where PyTorch and NumPy disagree. NumPy treats the integer `0` as an advanced index that is broadcast together with `i`; since the two are separated by `:`, the broadcast dimension goes first and NumPy returns shape `(6, 3, 5)`. PyTorch applies plain integer indices as basic indexing (a `select`) first, so only `i` remains as an advanced index and its dimension stays in place: `(3, 6, 5)`. When porting indexing code between the libraries, or whenever you mix integers, slices and index tensors, index in explicit steps (`x[0][:, i]`) so that the result shape is unambiguous in both.

### 3.6.3 Boolean masks in advanced indexing

A boolean mask over $k$ dimensions is equivalent to the integer index tensors returned by `mask.nonzero(as_tuple=True)` over those dimensions. So `x[mask]` with `mask` of shape `x.shape[:k]` gives shape `(number_of_True, *x.shape[k:])`.

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)
m = torch.tensor([[True, False, True], [False, False, True]])     # over the first 2 dims
print(x[m].shape, x[m][:, 0].tolist())
print(torch.equal(x[m], x[m.nonzero(as_tuple=True)]))
```

**What you should see.** `torch.Size([3, 4]) [0, 8, 20]` and `True`: the three selected `(i, j)` positions each contribute a row of 4 elements.

### 3.6.4 Assignment with advanced indices: duplicates and `accumulate`

Indexed assignment `x[idx] = v` calls `x.index_put_((idx,), v)`. If `idx` contains **duplicates**, several values are written to the same location and *which one wins is unspecified* (on CPU usually the last, on GPU arbitrary). Even worse, `x[idx] += v` does **not** accumulate over duplicates, because it is executed as `x[idx] = x[idx] + v`: every duplicate reads the same old value. To accumulate, use `index_put_(..., accumulate=True)` or `index_add_`.

```python
import torch

idx = torch.tensor([0, 1, 1, 1, 3])
v = torch.ones(5)

a = torch.zeros(4)
a[idx] += v                                       # read-modify-write: duplicates collide
print("x[idx] += v          :", a.tolist())

b = torch.zeros(4)
b.index_put_((idx,), v, accumulate=True)          # true accumulation
print("index_put_ accumulate:", b.tolist())

c = torch.zeros(4).index_add_(0, idx, v)          # same thing, different API
print("index_add_           :", c.tolist())
print("bincount             :", torch.bincount(idx, minlength=4).tolist())
```

**What you should see.**

```text
x[idx] += v          : [1.0, 1.0, 0.0, 1.0]
index_put_ accumulate: [1.0, 3.0, 0.0, 1.0]
index_add_           : [1.0, 3.0, 0.0, 1.0]
bincount             : [1, 3, 0, 1]
```

Index 1 appears three times, but `a[idx] += v` adds only once. This bug is common in hand-written histograms, scatter-based message passing and sparse updates. `accumulate=True` (and `index_add_`) are well defined; on GPUs they use atomic additions, whose order (and therefore the rounding of float results) is nondeterministic unless deterministic algorithms are enabled ([Chapter 6](06-numerics-linalg.md)).

### 3.6.5 Index helper functions

| Function | Semantics |
|---|---|
| `torch.take(x, idx)` | index the *flattened* `x`; result has `idx`'s shape |
| `torch.take_along_dim(x, idx, dim)` | like NumPy's `take_along_axis`; `idx` broadcast against `x`, e.g. after `argsort` |
| `x.index_select(dim, idx)` | select slices along one dimension with a 1-D index |
| `x.masked_fill(mask, v)` / `masked_fill_` | replace where mask is `True` (mask broadcasts) |
| `x.masked_scatter_(mask, src)` | fill `True` positions with consecutive elements of `src` |
| `torch.unravel_index(flat, shape)` | flat indices → coordinates |
| `torch.searchsorted(sorted, values)` | insertion positions (binning, inverse CDF sampling) |
| `torch.bucketize(values, boundaries)` | bucket indices for given boundaries |

```python
import torch

x = torch.tensor([[30, 10, 20], [5, 15, 25]])
order = x.argsort(dim=1)
print(torch.take_along_dim(x, order, dim=1).tolist(), "== sort:", torch.equal(torch.take_along_dim(x, order, 1), x.sort(1).values))
print(torch.take(x, torch.tensor([[0, 5], [3, 3]])).tolist())
print(x.masked_fill(x > 18, -1).tolist())
cdf = torch.tensor([0.1, 0.5, 0.9, 1.0])            # inverse-CDF sampling of 4 categories
u = torch.tensor([0.05, 0.3, 0.95, 0.5])
print(torch.searchsorted(cdf, u).tolist())
```

**What you should see.** `[[10, 20, 30], [5, 15, 25]] == sort: True`, `[[30, 25], [5, 5]]`, `[[-1, 10, -1], [5, 15, -1]]` and `[0, 1, 3, 1]`. For the last line, `searchsorted` returns for each `u` the first index where `cdf >= u` (left side): $0.05\to0$, $0.3\to1$, $0.95\to3$, and $0.5\to1$ because $0.5$ equals `cdf[1]` exactly (with `right=True` it would be 2).

---

## 3.7 Gather and scatter

`gather` and the `scatter` family are the general "lookup along a dimension" and "write along a dimension" operations. They are the workhorses of graph neural networks ([Chapter 17](17-graph-neural-networks.md)), of selecting log-probabilities of chosen actions or tokens ([Chapter 16](16-language-models.md), [Chapter 22](22-reinforcement-learning.md)), and of building sparse structures.

### 3.7.1 `gather`

For `out = torch.gather(x, dim, index)`, `index` has the same number of dimensions as `x`, and `out` has the shape of `index`. For `dim = 1` in 2-D:

$$
\text{out}[i][j] = x[i][\,\text{index}[i][j]\,].
$$

In general, the coordinate along `dim` is replaced by the value of `index` at the same position; all other coordinates are kept. (The sizes of `index` must not exceed those of `x` in the other dimensions.)

```python
import torch

logp = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.1],
                                       [0.5, 2.5, 0.3]]), dim=1)
targets = torch.tensor([0, 1])
picked = logp.gather(1, targets.unsqueeze(1)).squeeze(1)          # log p of the target class
print("gather:", [round(v, 4) for v in picked.tolist()])
print("same as advanced indexing:", torch.allclose(picked, logp[torch.arange(2), targets]))
print("cross-entropy by hand:", round(-picked.mean().item(), 4),
      "| F.cross_entropy:", round(torch.nn.functional.cross_entropy(torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]]), targets).item(), 4))

x = torch.arange(12).reshape(3, 4)
idx = torch.tensor([[3, 0], [1, 1], [2, 0]])
print("gather dim=1:", x.gather(1, idx).tolist())
idx0 = torch.tensor([[2, 0, 1, 2]])
print("gather dim=0:", x.gather(0, idx0).tolist())
```

**What you should see.** `gather: [-0.417, -0.22]`, `same as advanced indexing: True`, `cross-entropy by hand: 0.3185 | F.cross_entropy: 0.3185`, `gather dim=1: [[3, 0], [5, 5], [10, 8]]`, and `gather dim=0: [[8, 1, 6, 11]]`. For `dim=0` the row is chosen per column: column 0 takes row 2 (value 8), column 1 row 0 (1), column 2 row 1 (6), column 3 row 2 (11).

### 3.7.2 `scatter_`, `scatter_add_` and `scatter_reduce`

`scatter` is the inverse direction. For `x.scatter_(dim, index, src)` with `dim = 1` in 2-D:

$$
x[i][\,\text{index}[i][j]\,] = \text{src}[i][j],
$$

and `scatter_add_` performs `+=` instead of `=`, **accumulating correctly over duplicate indices**. `scatter_reduce(dim, index, src, reduce, include_self=True)` generalizes this with `reduce` in `"sum"`, `"prod"`, `"mean"`, `"amax"`, `"amin"`. The 1-D special case `index_add_` / `index_reduce_` takes a 1-D index along a dimension.

The most important use is **segment reduction**: given values and a segment id per value (e.g. which graph node an edge message goes to, which molecule an atom belongs to), compute per-segment sums, means or maxima.

```python
import torch

values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
segment = torch.tensor([0, 0, 1, 2, 2, 2])            # which group each value belongs to
n_seg = 3

seg_sum = torch.zeros(n_seg).scatter_add_(0, segment, values)
seg_cnt = torch.zeros(n_seg).scatter_add_(0, segment, torch.ones_like(values))
seg_mean = torch.zeros(n_seg).scatter_reduce_(0, segment, values, reduce="mean", include_self=False)
seg_max = torch.full((n_seg,), float("-inf")).scatter_reduce_(0, segment, values, reduce="amax")
print("sum :", seg_sum.tolist())
print("mean:", seg_mean.tolist(), "| check:", (seg_sum / seg_cnt).tolist())
print("max :", seg_max.tolist())

# one-hot encoding is a scatter of ones
labels = torch.tensor([2, 0, 1])
onehot = torch.zeros(3, 4).scatter_(1, labels.unsqueeze(1), 1.0)
print("one-hot:", onehot.tolist(), "| F.one_hot equal:", torch.equal(onehot.long(), torch.nn.functional.one_hot(labels, 4)))
```

**What you should see.**

```text
sum : [3.0, 3.0, 15.0]
mean: [1.5, 3.0, 5.0] | check: [1.5, 3.0, 5.0]
max : [2.0, 3.0, 6.0]
one-hot: [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]] | F.one_hot equal: True
```

`include_self=False` makes the reduction ignore the initial content of the output (important for `mean`, which would otherwise count the initial zero as an extra element). For `amax`, starting from $-\infty$ with `include_self=True` is equivalent. `F.one_hot` returns `int64`.

### 3.7.3 Batched segment sums: the message-passing pattern

In a graph with edges $(s_e \to t_e)$, a message-passing layer computes a message $\mathbf{m}_e$ per edge and aggregates at each target node: $\mathbf{h}'_v = \sum_{e:\,t_e=v}\mathbf{m}_e$. With node features of width $F$, the index must be expanded to the feature dimension for `scatter_add_` (which requires `index` with the same number of dimensions as `src`), or you can use `index_add_` with a 1-D index along dimension 0.

```python
import torch

torch.manual_seed(0)
N, F = 4, 3
h = torch.randn(N, F)
src = torch.tensor([0, 1, 2, 3, 3])          # edge sources
dst = torch.tensor([1, 2, 3, 0, 1])          # edge targets
msg = h[src]                                 # (E, F): gather source features

agg1 = torch.zeros(N, F).index_add_(0, dst, msg)
agg2 = torch.zeros(N, F).scatter_add_(0, dst.unsqueeze(1).expand(-1, F), msg)
dense = torch.zeros(N, N).index_put_((dst, src), torch.ones(len(src)), accumulate=True)   # adjacency A[t, s]
agg3 = dense @ h
print("index_add == scatter_add:", torch.allclose(agg1, agg2), "| == adjacency matmul:", torch.allclose(agg1, agg3))
print("in-degree:", torch.bincount(dst, minlength=N).tolist())
```

**What you should see.** `index_add == scatter_add: True | == adjacency matmul: True` and `in-degree: [1, 2, 1, 1]`. The gather-then-scatter version costs $O(EF)$ time and memory, the dense version $O(N^2 F)$; for sparse graphs ($E \ll N^2$) gather/scatter wins by orders of magnitude, which is why GNN libraries are built on it.

---

## 3.8 `einsum`: Einstein summation

### 3.8.1 The notation

`torch.einsum(equation, *operands)` evaluates a sum of products described by index letters. In `"ij,jk->ik"`, each operand gets one letter per dimension; letters that appear in the output (after `->`) are kept, letters that do not appear in the output are **summed over**; the same letter in different operands means those dimensions are aligned (must have equal sizes or size 1, which broadcasts).

$$
\texttt{"ij,jk->ik"}:\quad C_{ik} = \sum_j A_{ij}B_{jk}.
$$

Without `->` (implicit mode), the output contains the letters that appear exactly once, in alphabetical order; prefer explicit mode for readability. An ellipsis `...` stands for any number of broadcast batch dimensions.

| Equation | Meaning | Equivalent |
|---|---|---|
| `"ii->"` | trace | `A.trace()` |
| `"ii->i"` | diagonal | `A.diagonal()` |
| `"ij->ji"` | transpose | `A.T` |
| `"ij->"` | sum of all | `A.sum()` |
| `"ij,ij->"` | Frobenius inner product | `(A*B).sum()` |
| `"i,j->ij"` | outer product | `torch.outer(a, b)` |
| `"ij,j->i"` | matrix–vector | `A @ v` |
| `"bij,bjk->bik"` | batched matmul | `torch.bmm(A, B)` |
| `"...ij,...jk->...ik"` | broadcast batched matmul | `A @ B` |
| `"i,ij,j->"` | bilinear form $\mathbf{x}^\top A\mathbf{y}$ | `x @ A @ y` |
| `"bhqd,bhkd->bhqk"` | attention scores | `Q @ K.transpose(-2, -1)` |

```python
import torch

torch.manual_seed(0)
A, B = torch.randn(3, 4), torch.randn(4, 5)
x, y = torch.randn(3), torch.randn(4)
M = torch.randn(4, 4)
checks = {
    "matmul": (torch.einsum("ij,jk->ik", A, B), A @ B),
    "trace": (torch.einsum("ii->", M), M.trace()),
    "diag": (torch.einsum("ii->i", M), M.diagonal()),
    "outer": (torch.einsum("i,j->ij", x, y), torch.outer(x, y)),
    "bilinear": (torch.einsum("i,ij,j->", x, A, y), x @ A @ y),
    "row sums": (torch.einsum("ij->i", A), A.sum(1)),
}
for k, (e, ref) in checks.items():
    print(f"{k:9s} {tuple(e.shape)!s:7s} match: {torch.allclose(e, ref, atol=1e-6)}")
Q, K = torch.randn(2, 8, 10, 16), torch.randn(2, 8, 12, 16)     # (batch, heads, tokens, dim)
S = torch.einsum("bhqd,bhkd->bhqk", Q, K)
print("attention scores:", tuple(S.shape), torch.allclose(S, Q @ K.transpose(-2, -1), atol=1e-5))
print("ellipsis batch matmul:", torch.einsum("...ij,...jk->...ik", torch.randn(7, 2, 3), torch.randn(3, 4)).shape)
print("implicit mode 'ij,jk':", torch.einsum("ij,jk", A, B).shape)
```

**What you should see.** Every line prints `match: True` with shapes `(3, 5)`, `()`, `(4,)`, `(3, 4)`, `()`, `(3,)`; then `attention scores: (2, 8, 10, 12) True`, `ellipsis batch matmul: torch.Size([7, 2, 4])` (the second operand's missing batch dimension broadcasts), and `implicit mode 'ij,jk': torch.Size([3, 5])` (the output letters `i`, `k` appear once, sorted alphabetically).

### 3.8.2 Contraction order and performance

For three or more operands, the order of pairwise contractions can change the cost by orders of magnitude. For $A\in\mathbb{R}^{n\times n}$, $B\in\mathbb{R}^{n\times n}$, $\mathbf{v}\in\mathbb{R}^n$, computing $(AB)\mathbf{v}$ costs $O(n^3)$ while $A(B\mathbf{v})$ costs $O(n^2)$. `torch.einsum` optimizes the contraction path when the `opt_einsum` package is installed (`torch.backends.opt_einsum.is_available()`); otherwise it contracts left to right. When performance matters, contract explicitly in the best order, or check the path.

```python
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
n = 400
A, B, v = torch.randn(n, n), torch.randn(n, n), torch.randn(n)

t0 = time.perf_counter(); r1 = (A @ B) @ v; t1 = time.perf_counter()
r2 = A @ (B @ v); t2 = time.perf_counter()
r3 = torch.einsum("ij,jk,k->i", A, B, v)
print("all agree:", torch.allclose(r1, r2, rtol=1e-3, atol=1e-2), torch.allclose(r2, r3, rtol=1e-3, atol=1e-2))
print("matrix-vector first is faster:", (t2 - t1) < (t1 - t0))
print("opt_einsum available:", torch.backends.opt_einsum.is_available())
```

**What you should see.** `all agree: True True`, `matrix-vector first is faster: True`, and `opt_einsum available: False` on the course machine (it is `True` if the `opt_einsum` package is installed; with `False`, `einsum` contracted left to right). The tolerances are loose because the two orders round differently in float32 and the entries are sums of $n^2$ products.

### 3.8.3 Relatives: `matmul`, `bmm`, `tensordot`, `kron`

- `torch.matmul` / `@`: 1-D·1-D is a dot product; 2-D·2-D matrix product; batched with broadcasting over leading dims; a 1-D operand is treated as a matrix with a temporary dimension that is removed afterwards.
- `torch.bmm`: strict 3-D batched matmul (no broadcasting); `torch.baddbmm`, `torch.addmm` fuse a scaled addition.
- `torch.tensordot(a, b, dims)`: contract specified dimension pairs (`dims=([1, 2], [0, 1])`), like NumPy.
- `torch.kron`: Kronecker product, useful for many-body operators ($\sigma^z\otimes\sigma^z$).

```python
import torch

sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
I2 = torch.eye(2)
# Two-site transverse-field Ising Hamiltonian H = -J sz⊗sz - h (sx⊗I + I⊗sx)
J, h = 1.0, 0.5
H = -J * torch.kron(sz, sz) - h * (torch.kron(sx, I2) + torch.kron(I2, sx))
print(H)
E = torch.linalg.eigvalsh(H)
print("energies:", [round(e, 4) for e in E.tolist()], "| exact ground:", round(-(J**2 + 4 * h**2) ** 0.5, 4))
a, b = torch.randn(2, 3, 4), torch.randn(3, 4, 5)
print("tensordot:", torch.tensordot(a, b, dims=([1, 2], [0, 1])).shape,
      torch.allclose(torch.tensordot(a, b, dims=([1, 2], [0, 1])), torch.einsum("ijk,jkl->il", a, b), atol=1e-5))
```

**What you should see.** The 4×4 Hamiltonian matrix in the basis $|{\uparrow\uparrow}\rangle, |{\uparrow\downarrow}\rangle, |{\downarrow\uparrow}\rangle, |{\downarrow\downarrow}\rangle$, with diagonal $(-1, 1, 1, -1)$ and $-0.5$ couplings between states differing by one spin flip (some zeros print as `-0.0000` because they are $-h\times0$), `energies: [-1.4142, -1.0, 1.0, 1.4142] | exact ground: -1.4142`, and `tensordot: torch.Size([2, 5]) True`. For two sites the ground-state energy is $-\sqrt{J^2 + 4h^2} = -\sqrt{2}$ with $J=1$, $h=0.5$. Kronecker products of Pauli matrices are how small many-body Hamiltonians are assembled; [Chapter 29](29-quantum-differentiable-physics.md) scales this up.

!!! warning "`einsum` pitfalls"
    - Letters are case-sensitive and a letter must have the same size everywhere it appears (or be 1 for broadcasting).
    - Repeating a letter *within* one operand (`"ii"`) takes a diagonal; repeating it in the output is not allowed.
    - Very long equations with many operands can be slow without `opt_einsum`; for two operands `einsum` usually dispatches to `bmm`.

---

## 3.9 Memory formats: `channels_last`

A 4-D image batch with logical shape (N, C, H, W) can be laid out in memory in two common orders:

- **contiguous format** (NCHW): strides $(CHW, HW, W, 1)$; all values of one channel are adjacent;
- **channels-last** (NHWC): strides $(HWC, 1, WC, C)$; all channels of one pixel are adjacent.

The *logical* shape, indexing and results are identical; only the strides differ. Convolution kernels on modern GPUs (tensor cores) and many CPU kernels (oneDNN) are faster in channels-last, often by 10–30% for CNNs in mixed precision. You convert with `x.to(memory_format=torch.channels_last)` and `model.to(memory_format=torch.channels_last)`; most operators preserve the format of their input.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(2, 3, 4, 5)
xcl = x.to(memory_format=torch.channels_last)
print("NCHW stride:", x.stride(), "| channels_last stride:", xcl.stride())
print("same values:", torch.equal(x, xcl), "| shape:", tuple(xcl.shape))
print("is_contiguous():", xcl.is_contiguous(), "| is_contiguous(channels_last):", xcl.is_contiguous(memory_format=torch.channels_last))

conv = nn.Conv2d(3, 8, 3, padding=1)
y1 = conv(x)
conv_cl = nn.Conv2d(3, 8, 3, padding=1).to(memory_format=torch.channels_last)
conv_cl.load_state_dict(conv.state_dict())
y2 = conv_cl(xcl)
print("conv output keeps channels_last:", y2.is_contiguous(memory_format=torch.channels_last),
      "| results match:", torch.allclose(y1, y2, atol=1e-6))
print("pixel (0,:,0,0) is adjacent in memory:", [xcl.storage_offset() + c * xcl.stride(1) for c in range(3)])
```

**What you should see.** `NCHW stride: (60, 20, 5, 1) | channels_last stride: (60, 1, 15, 3)`, `same values: True | shape: (2, 3, 4, 5)`, `is_contiguous(): False | is_contiguous(channels_last): True`, `conv output keeps channels_last: True | results match: True`, and `pixel (0,:,0,0) is adjacent in memory: [0, 1, 2]`. A channels-last tensor is "not contiguous" in the default sense, so `view` on it can fail, and `.contiguous()` would convert it back to NCHW. `torch.channels_last_3d` is the 5-D analogue (NDHWC) for 3-D convolutions. Benchmarking memory formats on GPUs is part of [Chapter 23](23-performance.md).

---

## 3.10 Stride tricks: `unfold`, `as_strided`, dtype and complex views

### 3.10.1 `unfold`: sliding windows as a view

`x.unfold(dim, size, step)` returns a view containing all windows of length `size` taken every `step` elements along `dim`, as a new last dimension. No data are copied: the new dimension has the original stride, and the window dimension has stride `step` times the original. This gives moving averages, local patches and convolutions as plain tensor algebra.

```python
import torch

t = torch.arange(8.0)
w = t.unfold(0, 3, 1)                      # windows of length 3, step 1
print(w.tolist())
print("shape:", tuple(w.shape), "| stride:", w.stride(), "| shares memory:", w.data_ptr() == t.data_ptr())
print("moving average:", w.mean(dim=1).tolist())
print("non-overlapping (step=3):", t.unfold(0, 3, 3).tolist())

img = torch.arange(16.0).reshape(1, 1, 4, 4)
patches = img.unfold(2, 2, 2).unfold(3, 2, 2)          # (1, 1, 2, 2, 2, 2): 2x2 grid of 2x2 patches
print("patch grid shape:", tuple(patches.shape), "| top-right patch:", patches[0, 0, 0, 1].tolist())
```

**What you should see.** `[[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], ..., [5.0, 6.0, 7.0]]` (six windows), `shape: (6, 3) | stride: (1, 1) | shares memory: True`, `moving average: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]`, `non-overlapping (step=3): [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]` (the incomplete last window is dropped), `patch grid shape: (1, 1, 2, 2, 2, 2) | top-right patch: [[2.0, 3.0], [6.0, 7.0]]`. Overlapping windows share memory (stride `(1, 1)`!), so writing into them in place would be ambiguous. For batched image patches there is also `torch.nn.functional.unfold` ("im2col"), which copies into a `(N, C·k·k, L)` matrix and is used to express convolution as a matrix product (Worked example 3.2).

### 3.10.2 `as_strided`: the raw tool

`torch.as_strided(x, size, stride, storage_offset)` creates a view with arbitrary metadata on `x`'s storage. Everything above (`expand`, `unfold`, `diagonal`, `transpose`) is a special case. It is powerful and dangerous: PyTorch does **not** check that the view stays within the storage in a meaningful way (it checks bounds, but not overlap), and writing into overlapping views is undefined. Use it only when no safer function exists, and never write through overlapping `as_strided` views.

```python
import torch

x = torch.arange(10)
hankel = torch.as_strided(x, size=(4, 4), stride=(1, 1))       # H[i, j] = x[i + j]
print(hankel.tolist())
toeplitz_like = torch.as_strided(x, size=(3, 4), stride=(2, 1), storage_offset=1)
print(toeplitz_like.tolist())
try:
    torch.as_strided(x, size=(5, 5), stride=(2, 1))           # would read past the end
except RuntimeError as e:
    print("bounds checked:", str(e)[:60])
```

**What you should see.** `[[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]`, then `[[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7, 8]]`, then an error message beginning `bounds checked: setStorage: sizes [5, 5], strides [2, 1], storage offset` because the last element would be at position $4\cdot2 + 4\cdot1 = 12 > 9$.

### 3.10.3 Reinterpreting bits and complex numbers

- `x.view(dtype)` reinterprets the raw bytes with another dtype (no conversion!). With equal element sizes the shape is unchanged; with different sizes the last dimension is rescaled. This is useful for inspecting floating-point bit patterns or for low-level serialization.
- `torch.view_as_real(z)` turns a complex tensor of shape `S` into a real tensor of shape `(*S, 2)` sharing memory; `torch.view_as_complex(r)` does the reverse (the last dimension must have size 2 and stride 1).

```python
import torch

f = torch.tensor([1.0, -2.0, 0.15625])
bits = f.view(torch.int32)
print([format(b & 0xFFFFFFFF, "032b") for b in bits.tolist()[:1]], "<- 1.0 = sign 0, exponent 127, mantissa 0")
print("exponent field of 0.15625:", (bits[2].item() >> 23) & 0xFF, "-> 2^(124-127) * 1.25 = 0.15625")
print("view as bytes:", f.view(torch.uint8).shape, "| as int16:", f.view(torch.int16).shape)

z = torch.tensor([1 + 2j, 3 - 1j])
r = torch.view_as_real(z)
r[0, 1] = 10.0                                   # write the imaginary part through the real view
print("real view:", r.tolist(), "| z now:", z.tolist())
print("back:", torch.view_as_complex(r).tolist())
```

**What you should see.** `['00111111100000000000000000000000'] <- 1.0 = sign 0, exponent 127, mantissa 0`, `exponent field of 0.15625: 124 -> 2^(124-127) * 1.25 = 0.15625`, `view as bytes: torch.Size([12]) | as int16: torch.Size([6])`, `real view: [[1.0, 10.0], [3.0, -1.0]] | z now: [(1+10j), (3-1j)]` and `back: [(1+10j), (3-1j)]`. A float32 number has 1 sign bit, 8 exponent bits (bias 127) and 23 mantissa bits; $0.15625 = 1.25\times2^{-3}$, so the exponent field is $127 - 3 = 124$. Viewing 3 float32 numbers as bytes gives 12 `uint8` values; as `int16`, 6 values. Because `view_as_real` shares memory, writing into `r` changed `z`.

---

## 3.11 Worked examples

### Worked example 3.1 — Neighbour lists and Lennard-Jones energy in a periodic box

Molecular simulation needs, for every pair of particles closer than a cutoff $r_c$, the distance under periodic boundary conditions (the *minimum image convention*): in a cubic box of side $L$, each component of $\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i$ is wrapped into $[-L/2, L/2)$ by $\Delta \leftarrow \Delta - L\,\mathrm{round}(\Delta/L)$. The Lennard-Jones pair energy is

$$
u(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right],\qquad E = \sum_{i<j,\ r_{ij} < r_c} u(r_{ij}).
$$

We compute all pairs with broadcasting, build a neighbour list with a mask and `nonzero`, evaluate the energy on the pair list with gathers, and obtain forces $\mathbf{F}_i = -\partial E/\partial\mathbf{r}_i$ both by autograd and by scattering pair forces with `index_add_`.

```python
import torch

torch.manual_seed(0)
N, L, rc = 64, 5.0, 2.5
side = torch.arange(4, dtype=torch.float64) * (L / 4)               # a 4x4x4 lattice, slightly jittered
pos = torch.stack(torch.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3)
pos = pos + 0.05 * torch.randn_like(pos)
pos.requires_grad_(True)

d = pos[None, :, :] - pos[:, None, :]                               # (N, N, 3): r_j - r_i
d = d - L * torch.round(d / L)                                      # minimum image
r = d.norm(dim=-1)                                                  # (N, N)
mask = (r < rc) & torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)   # i < j only
i, j = mask.nonzero(as_tuple=True)                                  # neighbour list (pairs)
rij = r[i, j]
sr6 = (1.0 / rij) ** 6
E = (4 * (sr6**2 - sr6)).sum()
E.backward()
F_autograd = -pos.grad

# analytic pair forces, scattered to atoms: F_i += -du/dr * (r_i - r_j)/r
du_dr = 4 * (-12 * sr6**2 + 6 * sr6) / rij
f_pair = (du_dr / rij).unsqueeze(1) * d[i, j]                        # force on i from j (d = r_j - r_i)
F = torch.zeros(N, 3, dtype=torch.float64)
F.index_add_(0, i, f_pair.detach())
F.index_add_(0, j, -f_pair.detach())                                # Newton's third law
print(f"pairs within cutoff: {len(i)} | energy per particle: {E.item() / N:.4f}")
print("autograd forces == scattered forces:", torch.allclose(F_autograd, F, atol=1e-10))
print("total force ~ 0 (momentum conservation):", F.sum(0).abs().max().item() < 1e-10)
```

**What you should see.** `pairs within cutoff: 924 | energy per particle: -3.2338` (924 of the $64\cdot63/2 = 2016$ possible pairs are within the cutoff; minimum-image distances in this box range up to $\sqrt3\,L/2\approx4.3$), `autograd forces == scattered forces: True`, and `total force ~ 0 (momentum conservation): True`. The structure (broadcasted displacement tensor → mask → `nonzero` pair list → gathers → `index_add_` scatter) is exactly the structure of machine-learned interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)) and of message-passing networks. For large $N$ the $O(N^2)$ distance matrix is replaced by cell lists, but the pair-list computations stay the same.

### Worked example 3.2 — Convolution as a matrix product (im2col)

A 2-D convolution with $C_{\text{out}}$ filters of size $C_{\text{in}}\times k\times k$ computes, for every output position, a dot product between a flattened filter and the flattened input patch under it. Collecting all patches as columns of a matrix ("im2col") turns the whole convolution into a single matrix multiplication:

$$
Y_{n,o,p} = \sum_{c,u,v} W_{o,c,u,v}\, X_{n,c,\,h_p+u,\,w_p+v} + b_o
\;\;\Longrightarrow\;\;
Y_n = W_{\text{flat}}\, \text{cols}(X_n) + b,
$$

with $W_{\text{flat}}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}k^2}$ and $\text{cols}(X_n)\in\mathbb{R}^{C_{\text{in}}k^2\times L}$, $L$ = number of output positions.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
N, Cin, H, W, Cout, k = 2, 3, 8, 8, 4, 3
x = torch.randn(N, Cin, H, W)
w = torch.randn(Cout, Cin, k, k)
b = torch.randn(Cout)

cols = F.unfold(x, kernel_size=k, padding=1)                 # (N, Cin*k*k, L) with L = H*W for padding 1
print("cols:", tuple(cols.shape))
y = torch.einsum("of,nfl->nol", w.reshape(Cout, -1), cols) + b[None, :, None]
y = y.reshape(N, Cout, H, W)                                  # L positions back to (H, W)
ref = F.conv2d(x, w, b, padding=1)
print("matches F.conv2d:", torch.allclose(y, ref, atol=1e-5))

# the same with a strided view instead of F.unfold (no padding, stride 1)
xs = x.unfold(2, k, 1).unfold(3, k, 1)                        # (N, Cin, H-k+1, W-k+1, k, k) view
y2 = torch.einsum("ncijuv,ocuv->noij", xs, w) + b[None, :, None, None]
print("view-based conv matches:", torch.allclose(y2, F.conv2d(x, w, b), atol=1e-5), "| out shape:", tuple(y2.shape))
```

**What you should see.** `cols: (2, 27, 64)`, `matches F.conv2d: True`, `view-based conv matches: True | out shape: (2, 4, 6, 6)`. The `F.unfold` version materializes all patches ($k^2 = 9$ times the input size), which is how many early GPU convolution implementations worked. The `Tensor.unfold` version creates the patch tensor as a *view* (no copy) and lets `einsum` contract it. Real libraries choose among im2col, direct, FFT and Winograd algorithms by problem size ([Chapter 13](13-cnns.md)).

### Worked example 3.3 — Softmax over each node's neighbours (graph attention)

In graph attention networks each edge $e = (s \to t)$ has a score $a_e$, and the attention weights are normalized over the incoming edges of each target node: $\alpha_e = \exp(a_e)/\sum_{e':\,t_{e'} = t_e}\exp(a_{e'})$. This "segment softmax" is computed stably with three scatter operations: per-segment max (subtracted for stability, as in log-sum-exp), per-segment sum of exponentials, and a gather back to the edges.

```python
import torch

torch.manual_seed(0)
N = 5
dst = torch.tensor([0, 0, 1, 1, 1, 3, 3, 4])                 # target node of each edge
scores = torch.randn(len(dst)) * 10                           # large scores: naive exp would be risky

seg_max = torch.full((N,), float("-inf")).scatter_reduce(0, dst, scores, reduce="amax", include_self=True)
ex = torch.exp(scores - seg_max[dst])                         # gather the max back to edges
denom = torch.zeros(N).index_add_(0, dst, ex)
alpha = ex / denom[dst]

# reference: loop over nodes
ref = torch.empty_like(scores)
for v in range(N):
    m = dst == v
    if m.any():
        ref[m] = torch.softmax(scores[m], dim=0)
print("matches loop:", torch.allclose(alpha, ref))
print("weights sum to 1 per node:", [round(s, 6) for s in torch.zeros(N).index_add_(0, dst, alpha).tolist()])
```

**What you should see.** `matches loop: True` and `weights sum to 1 per node: [1.0, 1.0, 0.0, 1.0, 1.0]`. Node 2 has no incoming edges, so its sum is 0 (and its max stays $-\infty$, which is never gathered, so no `nan` appears). This is exactly the computation inside graph attention layers ([Chapter 17](17-graph-neural-networks.md)).

### Worked example 3.4 — Contracting a matrix product state with `einsum`

In quantum many-body physics a state of $n$ spins, a vector of $2^n$ amplitudes, can be compressed as a *matrix product state* (MPS): $\psi_{s_1 s_2\cdots s_n} = A^{[1]}_{s_1}A^{[2]}_{s_2}\cdots A^{[n]}_{s_n}$, a product of $\chi\times\chi$ matrices selected by each physical index $s_k\in\{0, 1\}$ (with $1\times\chi$ and $\chi\times1$ at the ends). The norm $\langle\psi|\psi\rangle$ can be computed without ever forming the $2^n$ vector by contracting site by site with `einsum`, at cost $O(n\chi^3)$ instead of $O(2^n)$.

```python
import torch

torch.manual_seed(0)
n, chi = 10, 4
tensors = [torch.randn(1 if k == 0 else chi, 2, 1 if k == n - 1 else chi, dtype=torch.float64) for k in range(n)]

# (1) efficient: transfer-matrix contraction, environment E has shape (chi, chi)
E = torch.ones(1, 1, dtype=torch.float64)
for A in tensors:
    E = torch.einsum("ab,asc,bsd->cd", E, A, A)          # contract left environment with A and its copy
norm_mps = E.squeeze()

# (2) brute force: build the full 2^n vector
psi = tensors[0]                                          # (1, 2, chi)
for A in tensors[1:]:
    psi = torch.einsum("lsa,atr->lstr", psi, A).reshape(1, -1, A.shape[2])
psi = psi.reshape(-1)
print("dense vector length:", psi.numel())
print("norm via MPS contraction:", f"{norm_mps.item():.6e}")
print("norm via dense vector   :", f"{(psi @ psi).item():.6e}")
print("relative difference:", f"{abs(norm_mps.item() - (psi @ psi).item()) / (psi @ psi).item():.1e}")
```

**What you should see.** `dense vector length: 1024`, two equal norms printed in scientific notation, and a relative difference around $10^{-16}$. The `einsum` string `"ab,asc,bsd->cd"` reads: take the environment $E_{ab}$, attach the ket tensor $A_{asc}$ on index $a$ and the bra tensor $A_{bsd}$ on index $b$, sum over the shared physical index $s$ and the old bond indices $a, b$, leaving the new bond indices $c, d$. Tensor-network methods (DMRG, PEPS) are built from exactly such contractions, and writing them with `einsum` keeps the code close to the diagrams.

---

## 3.12 Exercises with full solutions

### Exercise 3.1 ★ — Broadcast shapes

Predict the result shape (or an error) of broadcasting: (a) `(8, 1, 6, 1)` with `(7, 1, 5)`; (b) `(5, 4)` with `(1,)`; (c) `(5, 4)` with `(4, 1)`; (d) `(15, 3, 5)` with `(15, 1, 5)`; (e) `(3,)` with `(4,)`; (f) `(2, 1)` with `(8, 4, 3)`. Verify with `torch.broadcast_shapes`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

cases = [((8, 1, 6, 1), (7, 1, 5)), ((5, 4), (1,)), ((5, 4), (4, 1)),
         ((15, 3, 5), (15, 1, 5)), ((3,), (4,)), ((2, 1), (8, 4, 3))]
for a, b in cases:
    try:
        print(a, b, "->", tuple(torch.broadcast_shapes(a, b)))
    except RuntimeError:
        print(a, b, "-> error")
```

Align from the right. (a) `(8,1,6,1)` vs `(1,7,1,5)`: sizes per dim are (8,1)→8, (1,7)→7, (6,1)→6, (1,5)→5: `(8, 7, 6, 5)`. (b) `(1,)` stretches to 4: `(5, 4)`. (c) `(5,4)` vs `(4,1)`: last dims 4 and 1 → 4; first dims 5 and 4 → error. (d) `(15, 3, 5)`. (e) 3 vs 4 → error. (f) `(2,1)` vs `(8,4,3)`: last 1 vs 3 → 3; next 2 vs 4 → error. Output: `(8, 7, 6, 5)`, `(5, 4)`, `error`, `(15, 3, 5)`, `error`, `error`.

</details>

### Exercise 3.2 ★ — Strides by hand

Compute by hand the strides of a contiguous tensor of shape `(2, 3, 4, 5)`, then of its `permute(3, 1, 0, 2)`, its `[:, ::2, 1, :]` slice (and that slice's storage offset), and its `transpose(0, 1)`. Verify.

<details markdown="1"><summary>Solution</summary>

```python
import torch

x = torch.zeros(2, 3, 4, 5)
print("contiguous :", x.stride())
print("permute    :", x.permute(3, 1, 0, 2).stride())
s = x[:, ::2, 1, :]
print("slice      :", tuple(s.shape), s.stride(), "offset", s.storage_offset())
print("transpose  :", x.transpose(0, 1).stride())
```

Contiguous strides are suffix products: $(3\cdot4\cdot5, 4\cdot5, 5, 1) = (60, 20, 5, 1)$. Permuting reorders the strides with the same permutation: `(1, 20, 60, 5)`. The slice keeps dim 0 (stride 60), takes every second element of dim 1 (stride $2\cdot20 = 40$, size 2), fixes index 1 of dim 2 (removes it, offset $+1\cdot5$), keeps dim 3 (stride 1): shape `(2, 2, 5)`, strides `(60, 40, 1)`, offset 5. Transposing dims 0 and 1 swaps their strides: `(20, 60, 5, 1)`. The output prints exactly these values.

</details>

### Exercise 3.3 ★ — View or copy?

For `x = torch.arange(24).reshape(4, 6)`, classify each as view or copy and verify by writing through the result: `x[:, 2]`, `x[x % 2 == 0]`, `x.reshape(6, 4)`, `x.t().reshape(24)`, `x[1:3].flatten()`, `x[:, 1:3].flatten()`, `x.unflatten(1, (2, 3))`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def is_view_general(make):
    x = torch.arange(24).reshape(4, 6)
    y = make(x)
    return y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()

ops = {
    "x[:, 2]": lambda x: x[:, 2],
    "x[x % 2 == 0]": lambda x: x[x % 2 == 0],
    "x.reshape(6, 4)": lambda x: x.reshape(6, 4),
    "x.t().reshape(24)": lambda x: x.t().reshape(24),
    "x[1:3].flatten()": lambda x: x[1:3].flatten(),
    "x[:, 1:3].flatten()": lambda x: x[:, 1:3].flatten(),
    "x.unflatten(1, (2, 3))": lambda x: x.unflatten(1, (2, 3)),
}
for name, f in ops.items():
    print(f"{name:24s} view: {is_view_general(f)}")
```

We compare the storage pointers of the result and the original (equal pointers mean shared storage). Column selection `x[:, 2]` is basic indexing: view. A boolean mask copies. `reshape(6, 4)` of a contiguous tensor is a view. `x.t().reshape(24)` cannot be a view (merging transposed dims): copy. `x[1:3]` is contiguous (two whole rows), so `flatten` returns a view; `x[:, 1:3]` has strides `(6, 1)` with sizes `(4, 2)`, and merging requires $6 = 1\cdot2$: impossible, so `flatten` copies. `unflatten` only splits a dimension: view. Output: `True, False, True, False, True, False, True`. An alternative test is to write through the result and check whether `x` changed; the pointer test is cleaner because it does not depend on which element you write.

</details>

### Exercise 3.4 ★ — A numerically stable softmax with broadcasting

Implement `softmax(x, dim)` for any tensor using `amax(..., keepdim=True)` and broadcasting, check it against `torch.softmax` on a `(4, 5, 6)` tensor along each dimension, and show that the naive version overflows for logits around 1000.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def softmax(x, dim):
    z = x - x.amax(dim=dim, keepdim=True)          # shift so the max is 0: exp cannot overflow
    e = z.exp()
    return e / e.sum(dim=dim, keepdim=True)

torch.manual_seed(0)
x = torch.randn(4, 5, 6)
print("matches torch.softmax on every dim:", all(torch.allclose(softmax(x, d), torch.softmax(x, d), atol=1e-6) for d in range(3)))
big = torch.tensor([1000.0, 1001.0, 1002.0])
naive = big.exp() / big.exp().sum()
print("naive:", naive.tolist(), "| stable:", [round(v, 4) for v in softmax(big, 0).tolist()])
```

Softmax is invariant to adding a constant to all logits along `dim`, so subtracting the maximum changes nothing mathematically but keeps every exponent $\le 0$. `keepdim=True` keeps the reduced dimension with size 1 so that the subtraction and division broadcast along `dim` for any `dim`. Output: `True`, then `naive: [nan, nan, nan]` ($e^{1000}$ overflows to `inf`, and `inf/inf = nan`) versus `stable: [0.09, 0.2447, 0.6652]`. Numerical stability is treated in depth in [Chapter 6](06-numerics-linalg.md).

</details>

### Exercise 3.5 ★★ — Your own `is_contiguous`

Write `contiguous_by_rule(sizes, strides)` implementing the definition (strides equal to suffix products, ignoring size-1 dimensions; empty tensors are contiguous) and test it against `Tensor.is_contiguous()` on 300 random views made by permuting, slicing and unsqueezing.

<details markdown="1"><summary>Solution</summary>

```python
import random
import torch

def contiguous_by_rule(sizes, strides):
    if 0 in sizes:
        return True
    expected = 1
    for d, s in zip(reversed(sizes), reversed(strides)):
        if d == 1:
            continue                       # stride of a size-1 dim is irrelevant
        if s != expected:
            return False
        expected *= d
    return True

random.seed(0)
base = torch.zeros(4, 3, 5, 2)
agree = 0
for _ in range(300):
    t = base.permute(*random.sample(range(4), 4))
    dim = random.randrange(t.ndim)
    start = random.randrange(t.shape[dim])
    t = t.narrow(dim, start, random.randint(1, t.shape[dim] - start))
    if random.random() < 0.3:
        t = t.unsqueeze(random.randrange(t.ndim + 1))
    agree += contiguous_by_rule(tuple(t.shape), t.stride()) == t.is_contiguous()
print("agreement:", agree, "/ 300")
```

Walking from the last dimension, a contiguous tensor must have stride 1, then the product of the sizes seen so far. Size-1 dimensions can have any stride because they are never stepped along (PyTorch's definition ignores them too). We generate views by a random permutation, a random `narrow` (a slice along one dimension) and an occasional `unsqueeze`. Output: `agreement: 300 / 300`.

</details>

### Exercise 3.6 ★★ — Fix the histogram

`counts[idx] += 1` undercounts when `idx` has duplicates. Compute a correct histogram of `idx = torch.randint(0, 10, (1000,))` in three ways (`index_put_` with `accumulate=True`, `scatter_add_`, `torch.bincount`) and show that the buggy version gives at most one count per bin.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
idx = torch.randint(0, 10, (1000,))

buggy = torch.zeros(10, dtype=torch.long)
buggy[idx] += 1
a = torch.zeros(10, dtype=torch.long).index_put_((idx,), torch.ones_like(idx), accumulate=True)
b = torch.zeros(10, dtype=torch.long).scatter_add_(0, idx, torch.ones_like(idx))
c = torch.bincount(idx, minlength=10)
print("buggy  :", buggy.tolist())
print("correct:", c.tolist(), "| total", c.sum().item())
print("three methods agree:", torch.equal(a, b) and torch.equal(b, c))
```

`buggy[idx] += 1` is `buggy[idx] = buggy[idx] + 1`: every duplicate reads 0 and writes 1, so each bin that occurs gets exactly 1. The accumulate/scatter-add/bincount versions add every occurrence. Output: `buggy  : [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]`, the correct counts summing to 1000 (on the course machine `[109, 92, 95, 106, 104, 121, 101, 98, 87, 87]`), and `three methods agree: True`.

</details>

### Exercise 3.7 ★★ — Top-k selection with `gather`

For a `(4, 10)` score matrix, get the top-3 indices per row with `argsort`, then the values with `gather`, and compare with `torch.topk`. Then use the indices to gather the corresponding rows of an embedding table of shape `(10, 8)` for each of the 4 queries, giving a `(4, 3, 8)` tensor.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
scores = torch.randn(4, 10)
idx = scores.argsort(dim=1, descending=True)[:, :3]          # (4, 3)
vals = scores.gather(1, idx)
tv, ti = torch.topk(scores, 3, dim=1)
print("values match topk:", torch.equal(vals, tv), "| indices match:", torch.equal(idx, ti))

table = torch.randn(10, 8)
picked = table[idx]                                          # advanced indexing: (4, 3, 8)
picked2 = table.unsqueeze(0).expand(4, -1, -1).gather(1, idx.unsqueeze(-1).expand(-1, -1, 8))
print("shape:", tuple(picked.shape), "| gather version equal:", torch.equal(picked, picked2))
```

`argsort(descending=True)` orders each row; slicing the first three columns gives top-3 indices, and `gather(1, idx)` reads `scores[i, idx[i, j]]`. `topk` returns the same (ties aside). For the embedding lookup, plain advanced indexing `table[idx]` already produces `(4, 3, 8)`; the `gather` formulation needs the index expanded to the feature dimension and the table expanded to the batch (as views, so no copies). Output: `values match topk: True | indices match: True` and `shape: (4, 3, 8) | gather version equal: True`.

</details>

### Exercise 3.8 ★★ — Per-molecule energies from atomic contributions

A batch of 4 molecules with 3, 5, 2 and 4 atoms is stored "flat": `atom_energy` of shape `(14,)` and `mol_id` saying which molecule each atom belongs to. Compute per-molecule total energy, mean atomic energy, and the most negative atomic energy per molecule with scatter operations, and build `mol_id` from the atom counts with `repeat_interleave`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
n_atoms = torch.tensor([3, 5, 2, 4])
mol_id = torch.repeat_interleave(torch.arange(4), n_atoms)             # [0,0,0,1,1,1,1,1,2,2,3,3,3,3]
atom_energy = torch.randn(int(n_atoms.sum())) - 3.0

total = torch.zeros(4).index_add_(0, mol_id, atom_energy)
mean = torch.zeros(4).scatter_reduce_(0, mol_id, atom_energy, reduce="mean", include_self=False)
lowest = torch.zeros(4).scatter_reduce_(0, mol_id, atom_energy, reduce="amin", include_self=False)
print("mol_id:", mol_id.tolist())
print("totals match split-sum:", torch.allclose(total, torch.stack([s.sum() for s in atom_energy.split(n_atoms.tolist())])))
print("mean == total / n_atoms:", torch.allclose(mean, total / n_atoms))
print("lowest matches:", torch.allclose(lowest, torch.stack([s.min() for s in atom_energy.split(n_atoms.tolist())])))
```

`repeat_interleave(arange(4), n_atoms)` repeats molecule index $m$ exactly `n_atoms[m]` times, the standard way to build segment ids for ragged batches (graphs, molecules, sentences). `index_add_` sums per segment; `scatter_reduce_` with `include_self=False` computes means and minima without being contaminated by the initial zeros. The reference uses `split` (views of consecutive segments). All three checks print `True`. This is the readout step of molecular neural networks ([Chapter 28](28-ml-interatomic-potentials.md)).

</details>

### Exercise 3.9 ★★ — Translate to `einsum`

Write `einsum` equations for: (a) batched outer products of `(B, n)` and `(B, m)`; (b) the trace of each matrix in a batch `(B, n, n)`; (c) $\sum_{ij} A_{ij}B_{ji}$; (d) applying a different `(d, d)` matrix to each of `B` vectors; (e) the quadratic forms $\mathbf{x}_b^\top M\mathbf{x}_b$ for a batch of vectors and one matrix; (f) a 3-tensor contraction $T_{ijk}u_iv_jw_k$. Verify each against non-`einsum` code.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
B, n, m, d = 5, 3, 4, 3
x, y = torch.randn(B, n), torch.randn(B, m)
S = torch.randn(B, n, n)
A, Bm = torch.randn(n, m), torch.randn(m, n)
Ms, v = torch.randn(B, d, d), torch.randn(B, d)
M = torch.randn(d, d)
T, u1, u2, u3 = torch.randn(3, 4, 5), torch.randn(3), torch.randn(4), torch.randn(5)

checks = {
    "a outer   ": (torch.einsum("bi,bj->bij", x, y), x[:, :, None] * y[:, None, :]),
    "b traces  ": (torch.einsum("bii->b", S), S.diagonal(dim1=1, dim2=2).sum(-1)),
    "c tr(AB)  ": (torch.einsum("ij,ji->", A, Bm), torch.trace(A @ Bm)),
    "d batched ": (torch.einsum("bij,bj->bi", Ms, v), (Ms @ v.unsqueeze(-1)).squeeze(-1)),
    "e quadform": (torch.einsum("bi,ij,bj->b", v, M, v), ((v @ M) * v).sum(1)),
    "f trilin  ": (torch.einsum("ijk,i,j,k->", T, u1, u2, u3), (T * u1[:, None, None] * u2[None, :, None] * u3).sum()),
}
for k, (e, ref) in checks.items():
    print(k, tuple(e.shape), torch.allclose(e, ref, atol=1e-5))
```

(a) `b` is kept, `i` and `j` are both kept: an outer product per batch. (b) Repeating `i` within one operand takes the diagonal; dropping it from the output sums it: a trace per batch. (c) Pairing `ij` with `ji` and summing both is $\mathrm{tr}(AB)$. (d) `j` is contracted per batch element. (e) Both `i` and `j` are contracted, `b` kept. (f) All indices contracted gives a scalar. Every line prints `True`, with shapes `(5, 3, 4)`, `(5,)`, `()`, `(5, 3)`, `(5,)`, `()`.

</details>

### Exercise 3.10 ★★ — Diagnose an in-place autograd error

The code below raises "one of the variables needed for gradient computation has been modified by an inplace operation". Explain which tensor was saved and by which backward function, then give two fixes.

```python
# no-check
x = torch.randn(5, requires_grad=True)
y = torch.exp(x)
y += 1
y.sum().backward()
```

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
x = torch.randn(5, requires_grad=True)
y = torch.exp(x)
print("saved-tensor version before:", y._version)
y += 1
try:
    y.sum().backward()
except RuntimeError as e:
    print("error names the culprit:", "output 0 of Exp" in str(e))

# Fix 1: out-of-place
x.grad = None
y = torch.exp(x)
z = y + 1
z.sum().backward()
g1 = x.grad.clone()

# Fix 2: apply the in-place op to something that is not saved
x.grad = None
y = torch.exp(x).clone()     # the clone is not saved by ExpBackward0 (which saved the original output)
y += 1
y.sum().backward()
print("fixes agree and equal exp(x):", torch.allclose(g1, x.grad), torch.allclose(g1, torch.exp(x).detach()))
```

The derivative of $e^x$ is $e^x$, so `ExpBackward0` saves its *output* `y` rather than recomputing it. `y += 1` modifies that saved tensor, bumping its version counter from 0 to 1, and backward detects the mismatch. Fix 1: compute `z = y + 1` out of place, so `y` stays intact. Fix 2: clone before modifying, so the in-place change happens on a different storage. Both give the gradient $e^x$. The error message reads "...[torch.FloatTensor [5]], which is output 0 of Exp, is at version 1; expected version 0 instead...", naming both the tensor and the version mismatch. Output: `saved-tensor version before: 0`, `error names the culprit: True`, and `fixes agree and equal exp(x): True True`. Functions that save their output include `exp`, `sigmoid`, `tanh`, `softmax`; functions that save inputs include `mul`, `pow`, `log`. You do not need to memorize this: the error message names the culprit.

</details>

### Exercise 3.11 ★★ — Advanced-indexing shapes

For `x = torch.zeros(5, 6, 7, 8)`, `i = torch.tensor([0, 1, 2])`, `j = torch.tensor([[0], [1]])` (shape `(2, 1)`), predict the shapes of `x[i]`, `x[:, i]`, `x[i, i]`, `x[:, i, :, i]`, `x[j, i]`, `x[..., j]`, `x[:, j, i]`, `x[:, j, 0, i]`, and verify. Which ones would NumPy give differently?

<details markdown="1"><summary>Solution</summary>

```python
import torch

x = torch.zeros(5, 6, 7, 8)
i = torch.tensor([0, 1, 2])
j = torch.tensor([[0], [1]])
exprs = {
    "x[i]": lambda: x[i], "x[:, i]": lambda: x[:, i], "x[i, i]": lambda: x[i, i],
    "x[:, i, :, i]": lambda: x[:, i, :, i], "x[j, i]": lambda: x[j, i],
    "x[..., j]": lambda: x[..., j], "x[:, j, i]": lambda: x[:, j, i],
    "x[:, j, 0, i]": lambda: x[:, j, 0, i],
}
for k, f in exprs.items():
    print(f"{k:15s} {tuple(f().shape)}")
```

Rules: index tensors broadcast to a common shape $S$, which replaces the indexed dims in place if they are adjacent, or moves to the front if they are separated; PyTorch treats a plain integer as basic indexing (applied first). `x[i]`: $S=(3,)$ replaces dim 0 → `(3, 6, 7, 8)`. `x[:, i]` → `(5, 3, 7, 8)`. `x[i, i]`: adjacent, $S=(3,)$ → `(3, 7, 8)`. `x[:, i, :, i]`: separated → $S$ first: `(3, 5, 7)`. `x[j, i]`: $S$ = broadcast of `(2,1)` and `(3,)` = `(2, 3)`, adjacent → `(2, 3, 7, 8)`. `x[..., j]`: last dim replaced by `(2, 1)` → `(5, 6, 7, 2, 1)`. `x[:, j, i]`: adjacent → `(5, 2, 3, 8)`. `x[:, j, 0, i]`: in PyTorch the integer `0` is basic, so after selecting dim 2 the tensors `j` and `i` index what are now *adjacent* dims → `(5, 2, 3)`; NumPy would treat `0` as advanced, see `j, 0, i` as one adjacent group and also give `(5, 2, 3)`. Only patterns like `x[0, :, i]` (integer and tensor separated by a slice) differ between the libraries, as shown in Section 3.6.2. The output lists `(3, 6, 7, 8)`, `(5, 3, 7, 8)`, `(3, 7, 8)`, `(3, 5, 7)`, `(2, 3, 7, 8)`, `(5, 6, 7, 2, 1)`, `(5, 2, 3, 8)`, `(5, 2, 3)`.

</details>

### Exercise 3.12 ★★★ — Strided convolution from a view

Implement `conv2d_view(x, w, b, stride)` for `padding=0` using only `Tensor.unfold` (a view) and `einsum`, supporting `stride > 1`, and verify against `F.conv2d` for strides 1, 2 and 3. Then measure how much memory the patch view uses compared with `F.unfold`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

def conv2d_view(x, w, b, stride=1):
    k = w.shape[-1]
    patches = x.unfold(2, k, stride).unfold(3, k, stride)      # (N, C, Ho, Wo, k, k) view
    return torch.einsum("ncijuv,ocuv->noij", patches, w) + b[None, :, None, None]

torch.manual_seed(0)
x = torch.randn(2, 3, 11, 13)
w = torch.randn(5, 3, 3, 3)
b = torch.randn(5)
for s in [1, 2, 3]:
    y = conv2d_view(x, w, b, s)
    print(f"stride {s}: shape {tuple(y.shape)} matches: {torch.allclose(y, F.conv2d(x, w, b, stride=s), atol=1e-5)}")

patches = x.unfold(2, 3, 1).unfold(3, 3, 1)
cols = F.unfold(x, 3)
print("patch view shares input storage:", patches.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
print("logical elements in view:", patches.numel(), "| bytes actually stored:", x.untyped_storage().nbytes(),
      "| F.unfold bytes:", cols.nbytes)
```

`x.unfold(2, k, s)` creates windows of height `k` every `s` rows (new last dim), then `.unfold(3, k, s)` does the same along the width, producing `(N, C, H_out, W_out, k, k)` with $H_{\text{out}} = \lfloor (H - k)/s\rfloor + 1$. The `einsum` contracts channels `c` and kernel offsets `u, v` with the filters. For stride 1, the view has $2\cdot3\cdot9\cdot11\cdot9 = 5346$ logical elements but stores nothing beyond the input's 3432 bytes ($2\cdot3\cdot11\cdot13 = 858$ floats), while `F.unfold` materializes all 5346 values (21384 bytes). Output: three `matches: True` lines with shapes `(2, 5, 9, 11)`, `(2, 5, 5, 6)`, `(2, 5, 3, 4)`, then `True` and `logical elements in view: 5346 | bytes actually stored: 3432 | F.unfold bytes: 21384`. (`einsum` may still copy internally when it reshapes operands for a matrix multiplication.)

</details>

### Exercise 3.13 ★★★ — Memory-light pairwise distances under periodic boundaries

For $N = 3000$ particles in a periodic cube of side $L = 10$, count pairs with minimum-image distance below $r_c = 1.0$ without allocating the full $N\times N\times 3$ displacement tensor: process the rows in chunks of 256. Compare the count with the expected value for uniformly random particles, $\tfrac12 N(N-1)\cdot\tfrac{4}{3}\pi r_c^3/L^3$.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
N, L, rc, chunk = 3000, 10.0, 1.0, 256
pos = torch.rand(N, 3) * L
count = 0
peak_elems = 0
for start in range(0, N, chunk):
    p = pos[start:start + chunk]                                  # (c, 3)
    d = pos[None, :, :] - p[:, None, :]                           # (c, N, 3)
    d -= L * torch.round(d / L)                                   # minimum image, in place on the temporary
    r2 = (d * d).sum(-1)                                          # (c, N)
    rows = torch.arange(start, start + len(p))[:, None]
    cols = torch.arange(N)[None, :]
    count += ((r2 < rc**2) & (cols > rows)).sum().item()          # each pair once (j > i)
    peak_elems = max(peak_elems, d.numel())
expected = 0.5 * N * (N - 1) * (4 / 3) * math.pi * rc**3 / L**3
print(f"pairs: {count} | expected ~ {expected:.0f} | ratio {count / expected:.3f}")
print(f"largest temporary: {peak_elems * 4 / 2**20:.1f} MiB instead of {N * N * 3 * 4 / 2**20:.1f} MiB")
```

Each chunk computes displacements between 256 particles and all $N$ particles: a `(256, 3000, 3)` temporary of 8.8 MiB instead of the 103 MiB full tensor. The condition `cols > rows` (built by broadcasting a column of row indices against a row of column indices) counts each unordered pair once and excludes self-pairs. For uniform random positions the probability that a given pair is within $r_c$ is the sphere volume divided by the box volume, so the expectation is $\tfrac12\cdot3000\cdot2999\cdot4.19\times10^{-3}\approx 18843$. Output on the course machine: `pairs: 18896 | expected ~ 18843 | ratio 1.003` and `largest temporary: 8.8 MiB instead of 103.0 MiB`. Chunking trades a Python loop over $N/c$ chunks for a $N/c$-fold memory reduction; cell lists reduce the work itself from $O(N^2)$ to $O(N)$.

</details>

### Exercise 3.14 ★★★ — Sparse matrix–vector product with gather and scatter

A sparse matrix in COO format is a list of `(row, col, value)` triples. Implement `spmv(rows, cols, vals, x, n_rows)` computing $y = Ax$ with one gather and one `index_add_`, verify against the dense product and against `torch.sparse_coo_tensor`, including duplicate entries (which must be summed).

<details markdown="1"><summary>Solution</summary>

```python
import torch

def spmv(rows, cols, vals, x, n_rows):
    contrib = vals * x[cols]                         # gather: x_j for every nonzero A_ij
    return torch.zeros(n_rows, dtype=x.dtype).index_add_(0, rows, contrib)   # scatter-add into y_i

torch.manual_seed(0)
n, nnz = 50, 200
rows = torch.randint(0, n, (nnz,))
cols = torch.randint(0, n, (nnz,))
rows = torch.cat([rows, rows[:5]]); cols = torch.cat([cols, cols[:5]])   # add 5 duplicate positions
vals = torch.randn(len(rows), dtype=torch.float64)
x = torch.randn(n, dtype=torch.float64)

dense = torch.zeros(n, n, dtype=torch.float64).index_put_((rows, cols), vals, accumulate=True)
y = spmv(rows, cols, vals, x, n)
S = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()   # coalesce sums duplicates
print("matches dense:", torch.allclose(y, dense @ x), "| matches torch.sparse:", torch.allclose(y, S @ x))
print("stored entries:", len(vals), "| after coalesce:", S._nnz())
```

$y_i = \sum_j A_{ij}x_j$: for each stored entry $(i, j, a)$ we gather $x_j$, multiply by $a$, and add the product into $y_i$. Duplicates are added twice, which matches the COO convention that repeated coordinates are summed (`coalesce()` merges them; `index_put_` with `accumulate=True` builds the matching dense matrix). The cost is $O(\text{nnz})$ instead of $O(n^2)$. Output: `matches dense: True | matches torch.sparse: True` and `stored entries: 205 | after coalesce: 192` (the 5 deliberate duplicates were merged, and 8 further random coordinates happened to collide among the 2500 possible positions). Sparse tensor formats are covered in [Chapter 6](06-numerics-linalg.md).

</details>

### Exercise 3.15 ★★★ — Detecting in-place operations and aliasing automatically

Write `classify(fn, x)` that runs `fn` on a fresh copy of `x` and reports (a) whether `x` was modified (compare values), (b) whether its version counter changed, and (c) whether the output shares storage with the input. Apply it to `lambda t: t.add_(1)`, `lambda t: t + 1`, `lambda t: t.view(-1)`, `lambda t: t[0].fill_(7)`, `lambda t: t.clamp(0)`, `lambda t: t.T.contiguous()`, `lambda t: t.detach().mul_(2)`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def classify(fn, x):
    t = x.clone()
    before_vals, before_ver = t.clone(), t._version
    out = fn(t)
    modified = not torch.equal(t, before_vals)
    version_bumped = t._version != before_ver
    shares = out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
    return modified, version_bumped, shares

x = torch.arange(6.0).reshape(2, 3)
fns = {
    "t.add_(1)": lambda t: t.add_(1),
    "t + 1": lambda t: t + 1,
    "t.view(-1)": lambda t: t.view(-1),
    "t[0].fill_(7)": lambda t: t[0].fill_(7),
    "t.clamp(0)": lambda t: t.clamp(0),
    "t.T.contiguous()": lambda t: t.T.contiguous(),
    "t.detach().mul_(2)": lambda t: t.detach().mul_(2),
}
print(f"{'operation':20s} modified version_bumped shares_storage")
for name, f in fns.items():
    m, v, s = classify(f, x)
    print(f"{name:20s} {str(m):8s} {str(v):14s} {s}")
```

The version counter is shared by all views of a storage (and by detached aliases), so it detects in-place writes made through any alias, including `t[0].fill_(7)` and `t.detach().mul_(2)`. Output:

```text
operation            modified version_bumped shares_storage
t.add_(1)            True     True           True
t + 1                False    False          False
t.view(-1)           False    False          True
t[0].fill_(7)        True     True           True
t.clamp(0)           False    False          False
t.T.contiguous()     False    False          False
t.detach().mul_(2)   True     True           True
```

This kind of introspection is how autograd protects saved tensors (Section 3.5.3), and it is a useful tool for unit-testing your own functions for accidental in-place modification of inputs ([Chapter 31](31-research-engineering.md)).

</details>

---

## 3.13 Projects

!!! example "Project 3.1 — A strided-tensor simulator"
    Implement a tiny pure-Python `StridedArray` class that stores a flat Python list plus `sizes`, `strides` and `offset`, and supports `__getitem__` with integers and slices (returning views), `transpose`, `permute`, `expand`, `view` (raising exactly when PyTorch would) and `contiguous`. Test every operation against PyTorch on random shapes (compare values, sizes and strides). Write a short report explaining the merge condition for `view` and the stride-0 trick behind broadcasting. This project turns the mental model of Sections 3.2–3.4 into something you can debug with.

!!! example "Project 3.2 — Molecular dynamics with a neighbour list"
    Extend Worked example 3.1 into a small molecular-dynamics code: cell lists (bin particles into cubic cells with integer division and `scatter`/`argsort`, then search only neighbouring cells), Lennard-Jones forces from scattered pair forces, and velocity-Verlet integration. Verify energy conservation over 10,000 steps for a few hundred particles, profile the cost of the neighbour search versus the force computation, and compare the radial distribution function $g(r)$ (a histogram via `bincount` of pair distances) with literature curves for a Lennard-Jones liquid. Stretch: compute pressure from the virial using `einsum` over pair displacements and forces.

!!! example "Project 3.3 — A mini tensor-network library"
    Using only `einsum`, `reshape`, `permute` and `torch.linalg.svd`, implement matrix product states for spin chains: random initialization, normalization by left-canonicalization (QR or SVD sweeps), expectation values of local operators, and compression by truncating singular values. Validate expectation values against exact diagonalization (built with `torch.kron`) for $n \le 12$, and measure how the error decreases with bond dimension $\chi$ for the ground state of the transverse-field Ising chain found by imaginary-time evolution. Compare the scaling of your contraction costs with the theoretical $O(n\chi^3 d)$.

---

## 3.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Automatically choosing memory layouts and contraction orders for large tensor programs | Layout-aware compilers, autotuning, optimal contraction-path search (e.g. for einsum and tensor networks), hypergraph partitioning | MLSys, CGO, PPoPP, SC |
| Efficient irregular computation (gather/scatter, segment reductions) on GPUs | Sorting-based segment reductions, fused gather-compute-scatter kernels, sparse tensor compilers | MLSys, SC, PPoPP, ICLR (graph learning) |
| Static detection of shape and aliasing bugs in array programs | Shape type systems, symbolic shapes, dependent types, linters for broadcasting and in-place misuse | PLDI, OOPSLA, ICSE, NeurIPS workshops |
| Functionalization: removing mutation and aliasing from programs for compilers while preserving eager semantics | Functionalization passes, view replay, alias analysis in graph capture | ASPLOS, PLDI, MLSys |
| Tensor-network contractions for quantum simulation at scale | Distributed contraction, slicing, GPU kernels, differentiable tensor networks | Phys. Rev. X, PRB, SC, Quantum |

---

## 3.15 Summary

- **Broadcasting**: align shapes from the right; dims must be equal, 1, or missing; size-1 dims are stretched with stride 0 (no copy). Use it deliberately for pairwise quantities; guard against `(N, 1)` vs `(N,)` bugs with shape assertions. `expand` is a view, `repeat` copies.
- **Strided memory model**: element address $= o + \sum_k i_k s_k$; contiguous strides are suffix products; slicing, transposing, permuting, expanding and taking diagonals only change sizes/strides/offset.
- **Views vs copies**: basic indexing and shape ops are views; advanced indexing reads, `flip`, `repeat`, `cat` copy; `reshape`/`flatten`/`contiguous` copy only when necessary. A small view keeps its whole storage alive; `clone()` slices you want to keep.
- **`view` works** when merged dimensions are contiguous with respect to each other ($s_j = s_{j+1}d_{j+1}$); splitting is always fine; otherwise use `reshape`.
- **Contiguity** affects `view`, custom kernels, interoperability and cache efficiency; `contiguous()` is free when already contiguous.
- **In-place ops** write through all aliases; expanded/overlapping targets are rejected; version counters let autograd detect modification of saved tensors; `.detach()` aliases are tracked, `.data` is not (avoid it).
- **Advanced indexing**: index tensors broadcast together; adjacent advanced indices stay in place, separated ones move to the front; PyTorch applies plain integers as basic indexing (differing from NumPy in mixed cases); duplicate indices in assignment do not accumulate unless you use `accumulate=True`/`index_add_`.
- **gather/scatter**: `gather` reads along a dimension, `scatter_`/`scatter_add_`/`scatter_reduce` write and reduce; segment sums/means/maxima and message passing are scatter operations; `repeat_interleave` builds segment ids.
- **einsum** expresses contractions readably; contraction order matters for cost; `kron`, `tensordot`, `bmm` and `@` are specialized relatives.
- **Memory formats**: `channels_last` changes strides, not values, and speeds up convolutions; **stride tricks** (`unfold`, `as_strided`, `view(dtype)`, `view_as_real`) give zero-copy windows and reinterpretations, to be used read-only when views overlap.

**Quiz:** [100 questions on this chapter](../quizzes/03-tensors-advanced-quiz.md)

**Further reading:**

- PyTorch documentation: notes "Broadcasting semantics" and "Tensor Views"; `torch.Tensor.stride`, `torch.Tensor.is_contiguous`, `torch.gather`, `torch.Tensor.scatter_`, `torch.Tensor.scatter_reduce_`, `torch.Tensor.index_put_`, `torch.einsum`, the tutorial "(beta) Channels Last Memory Format in PyTorch", and "Autograd mechanics: In-place operations with autograd" (pytorch.org/docs).
- S. van der Walt, S. C. Colbert, G. Varoquaux, "The NumPy Array: A Structure for Efficient Numerical Computation", Computing in Science & Engineering 13(2), 2011 (the strided model).
- D. G. a. Smith, J. Gray, "opt_einsum — A Python package for optimizing contraction order for einsum-like expressions", JOSS 2018.
- M. Fey, J. E. Lenssen, "Fast Graph Representation Learning with PyTorch Geometric", ICLR Workshop 2019 (scatter-based message passing).
- R. Orús, "A practical introduction to tensor networks: Matrix product states and projected entangled pair states", Annals of Physics 349, 2014.
- E. Z. Yang, "PyTorch internals" (2019), on tensors, storages, strides and the dispatcher.
- D. Frenkel, B. Smit, *Understanding Molecular Simulation*, 2nd ed., Academic Press, 2002 (neighbour lists and periodic boundary conditions).
