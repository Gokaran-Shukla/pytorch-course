# Chapter 6 — Numerics in PyTorch: precision, stability, linear algebra, FFT, randomness and sparsity

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain the IEEE-754 formats PyTorch uses (float64, float32, float16, bfloat16, TF32), their machine epsilon, range and failure modes, and choose a precision for a scientific or a deep-learning workload.
    2. Recognize and repair numerically unstable code: overflow in `exp`, cancellation, `log(1+x)`, softmax/log-softmax, log-sum-exp, BCE with logits, variance, and long reductions.
    3. Solve linear-algebra problems with `torch.linalg` correctly: `solve` instead of `inv`, Cholesky/QR/SVD/`eigh`, least squares, condition numbers, batching, and the pitfalls of differentiating decompositions.
    4. Work with complex tensors: dtypes, conjugate views, `view_as_real`, and PyTorch's convention for gradients of real losses of complex variables.
    5. Use `torch.fft` for spectral methods: normalization modes, `rfft`, frequency grids, convolution and spectral derivatives, with autograd.
    6. Control randomness: global and local generators, RNG state, `fork_rng`, sampling with `torch.distributions` (`sample` vs `rsample`), and full reproducibility settings.
    7. Represent and compute with sparse tensors (COO, CSR), including sparse–dense products with autograd, for graphs and lattice Hamiltonians.

**Prerequisites:** [Chapter 2](02-tensors-basics.md) (dtypes, devices), [Chapter 3](03-tensors-advanced.md) (broadcasting, strides), [Chapter 4](04-autograd-basics.md) and [Chapter 5](05-autograd-advanced.md) (gradients). Basic linear algebra (eigenvalues, SVD) and Fourier series.

---

## 6.1 Floating-point numbers and the formats PyTorch uses

### The IEEE-754 model

A binary floating-point number is $x=(-1)^s\times(1.f)_2\times2^{e-\text{bias}}$: a sign bit, an exponent field of $E$ bits (setting the **range**) and a fraction field of $p$ bits (setting the **precision**). Every real number is rounded to the nearest representable one, with relative error at most the **unit roundoff** $u=\varepsilon/2$, where machine epsilon $\varepsilon=2^{-p}$ is the gap between 1 and the next larger number. The basic model of rounding is
$$
\operatorname{fl}(a\circ b)=(a\circ b)(1+\delta),\qquad |\delta|\le u ,
$$
for each elementary operation $\circ$. Everything in numerical analysis — error growth in sums, conditioning, stability — follows from this one line.

PyTorch exposes the parameters of each format through `torch.finfo`:

```python
import torch

for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
    f = torch.finfo(dt)
    print(f"{str(dt):15} bits={f.bits:2d}  eps={f.eps:.3e}  max={f.max:.3e}  tiny={f.tiny:.3e}")
```

**What you should see.**

```text
torch.float64   bits=64  eps=2.220e-16  max=1.798e+308  tiny=2.225e-308
torch.float32   bits=32  eps=1.192e-07  max=3.403e+38  tiny=1.175e-38
torch.float16   bits=16  eps=9.766e-04  max=6.550e+04  tiny=6.104e-05
torch.bfloat16  bits=16  eps=7.812e-03  max=3.390e+38  tiny=1.175e-38
```

| Format | Exponent / fraction bits | $\varepsilon$ | ≈ decimal digits | Max | Typical use |
|---|---|---|---|---|---|
| float64 (`double`) | 11 / 52 | $2.2\times10^{-16}$ | 15–16 | $1.8\times10^{308}$ | scientific computing, `gradcheck`, ill-conditioned linear algebra, MD and DFT-like codes |
| float32 (`float`, default) | 8 / 23 | $1.2\times10^{-7}$ | 7 | $3.4\times10^{38}$ | default for deep learning |
| TF32 (GPU matmul mode) | 8 / 10 | $9.8\times10^{-4}$ | 3 | as float32 | tensor-core matmuls on recent NVIDIA GPUs, inputs rounded internally |
| bfloat16 | 8 / 7 | $7.8\times10^{-3}$ | 2–3 | $3.4\times10^{38}$ | training and inference with float32's range |
| float16 (`half`) | 5 / 10 | $9.8\times10^{-4}$ | 3 | $65504$ | inference, mixed precision with loss scaling |

Two observations explain most mixed-precision behavior ([Chapter 23](23-performance.md)). **bfloat16** keeps float32's 8 exponent bits (same range, no overflow worries) but only 7 fraction bits (very coarse). **float16** has 3 more fraction bits than bfloat16 but a tiny range: values above 65504 overflow to `inf` and gradients below about $6\times10^{-8}$ (the smallest subnormal) flush to zero — which is why float16 training needs **loss scaling** (`GradScaler`), whereas bfloat16 usually does not.

### What goes wrong: a gallery

```python
import torch

f32, f16, bf16 = torch.float32, torch.float16, torch.bfloat16
print("0.1 + 0.2 (float64):", (torch.tensor(0.1, dtype=torch.float64) + 0.2).item())
big = torch.tensor(1e8, dtype=f32)
print("1e8 + 1 == 1e8 in float32:", (big + 1 == big).item())
print("float16 overflow  65504 * 2 =", (torch.tensor(65504.0, dtype=f16) * 2).item())
print("float16 underflow 1e-8      =", torch.tensor(1e-8, dtype=f16).item(),
      "  bfloat16:", torch.tensor(1e-8, dtype=bf16).item())
print("bfloat16: 256 + 1 =", (torch.tensor(256.0, dtype=bf16) + 1).item(),
      "  float16: 2048 + 1 =", (torch.tensor(2048.0, dtype=f16) + 1).item())

x = torch.tensor([1e8, 1.0, -1e8])
print("non-associativity:", ((x[0] + x[1]) + x[2]).item(), "vs", ((x[0] + x[2]) + x[1]).item())

count = torch.zeros((), dtype=f16)
for _ in range(3000):
    count = count + 1                      # a running counter in float16
print("float16 counter after 3000 increments:", count.item())
```

**What you should see.**

```text
0.1 + 0.2 (float64): 0.30000000000000004
1e8 + 1 == 1e8 in float32: True
float16 overflow  65504 * 2 = inf
float16 underflow 1e-8      = 0.0   bfloat16: 1.0011717677116394e-08
bfloat16: 256 + 1 = 256.0   float16: 2048 + 1 = 2048.0
non-associativity: 0.0 vs 1.0
float16 counter after 3000 increments: 2048.0
```

Each line is a different failure mode:

* **Representation error**: 0.1 has no finite binary expansion.
* **Absorption**: near $10^8$ the float32 spacing is 8, so adding 1 changes nothing. bfloat16 has spacing 2 already at 256, float16 at 2048.
* **Overflow and underflow**: float16's narrow exponent range; bfloat16 represents $10^{-8}$ (approximately) because it has float32's exponent range.
* **Non-associativity**: $(a+b)+c\ne a+(b+c)$. Parallel reductions sum in a different order from sequential ones, so GPU results differ from CPU results in the last bits, and results may change with the number of threads — a source of non-determinism (Section 6.6).
* **Stagnation**: once the counter reaches 2048, adding 1 is absorbed. Never accumulate long sums or step counters in low precision.

### Reductions are smarter than naive loops — but not magic

PyTorch's reductions (`sum`, `mean`) on CPU use **pairwise / blocked summation** and accumulate low-precision inputs in a wider type, so the error grows like $O(\log n\,u)$ instead of $O(n\,u)$. The *result* is still rounded to the output dtype, and if the true result overflows the output type, you get `inf`:

```python
import numpy as np
import torch

ones16 = torch.ones(10**6, dtype=torch.float16)
print("float16 sum of 1e6 ones:", ones16.sum().item())
print("same, accumulated in float32:", ones16.sum(dtype=torch.float32).item())
print("bfloat16 sum of 1e6 ones:", torch.ones(10**6, dtype=torch.bfloat16).sum().item())

torch.manual_seed(0)
x = torch.rand(10**6, dtype=torch.float64)
exact = x.sum().item()                                   # float64 reference
x32 = x.float()
sequential = np.cumsum(x32.numpy())[-1]                  # left-to-right float32 accumulation
print("float32 torch.sum   rel. error:", f"{abs(x32.sum().item() - exact) / exact:.1e}")
print("float32 sequential  rel. error:", f"{abs(float(sequential) - exact) / exact:.1e}")
```

**What you should see.** The float16 sum is `inf` (the answer $10^6$ exceeds 65504), the float32-accumulated sum is exactly `1000000.0`, and the bfloat16 sum is `999424.0` (accumulated in float32 internally, then rounded to the nearest bfloat16). For the float32 sum of a million random numbers in $[0,1)$, `torch.sum` has a relative error of `2.5e-08` (blocked/pairwise summation), whereas a strictly sequential left-to-right float32 accumulation (NumPy's `cumsum`) has `1.1e-05` — 450 times worse. The worst-case error bound grows like $n\,u$ for sequential summation but like $\log_2 n\;u$ for pairwise summation. Sequential accumulation happens whenever you write the loop yourself.

!!! tip "Rules of thumb for precision"
    * Physics and chemistry: float64 by default (`torch.set_default_dtype(torch.float64)` at the top of a script), float32 only after checking that results do not change.
    * Deep learning: float32 parameters and optimizer state; bfloat16 (or float16 with loss scaling) for activations and matmuls via autocast ([Chapter 23](23-performance.md)).
    * Accumulate sums, statistics and losses in float32 or float64 (`x.sum(dtype=torch.float32)`).
    * On NVIDIA GPUs, float32 matmuls may run in TF32 depending on `torch.set_float32_matmul_precision("highest" | "high" | "medium")`; the CPU default is `"highest"`. TF32 has only 10 fraction bits — fine for training, not for scientific linear algebra.

---

## 6.2 Numerical stability: writing expressions that do not blow up

An algorithm is **numerically stable** if it computes the exact answer to a slightly perturbed problem. The most frequent instabilities in ML code have standard cures, and PyTorch provides fused, stable implementations of almost all of them. The table is worth memorising:

| Unstable expression | Problem | Stable alternative |
|---|---|---|
| `torch.log(torch.exp(z).sum())` | `exp` overflows for $z\gtrsim 88$ (float32) | `torch.logsumexp(z, dim)` |
| `torch.exp(z) / torch.exp(z).sum()` | overflow, then `inf/inf = nan` | `torch.softmax(z, dim)` |
| `torch.log(torch.softmax(z, dim))` | `log(0) = -inf` for very negative logits | `torch.log_softmax(z, dim)` / `F.cross_entropy(logits, y)` |
| `torch.log(1 + x)` for small $x$ | $1+x$ rounds to 1 | `torch.log1p(x)` |
| `torch.exp(x) - 1` for small $x$ | cancellation | `torch.expm1(x)` |
| `torch.log(1 + torch.exp(z))` | overflow for large $z$ | `F.softplus(z)` |
| `-(y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z)))` | `log(0)` when sigmoid saturates | `F.binary_cross_entropy_with_logits(z, y)` |
| `x * torch.log(x)` at $x=0$ | `0 * -inf = nan` | `torch.special.xlogy(x, x)` (value 0 at 0) |
| `(x**2).mean() - x.mean()**2` | catastrophic cancellation | `torch.var(x)` (two-pass), or Welford |
| `torch.sqrt((x**2).sum())` with huge/tiny `x` | overflow/underflow of squares (note: `torch.linalg.vector_norm` does **not** rescale internally either) | scale first: `m = x.abs().max(); m * torch.linalg.vector_norm(x / m)`, or compute in float64 |

### The log-sum-exp trick

$$
\operatorname{LSE}(\mathbf z)=\log\sum_ie^{z_i}=m+\log\sum_ie^{z_i-m},\qquad m=\max_iz_i .
$$
After subtracting the maximum, the largest exponent is $e^0=1$ (no overflow) and the sum is at least 1 (no `log(0)`). Softmax uses the same shift, since $\operatorname{softmax}(\mathbf z)=\operatorname{softmax}(\mathbf z-m)$.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([1000.0, 1001.0, 1002.0])
print("naive LSE     :", torch.log(torch.exp(z).sum()).item())
print("logsumexp     :", torch.logsumexp(z, dim=0).item())
print("naive softmax :", (torch.exp(z) / torch.exp(z).sum()).tolist())
print("softmax       :", [round(v, 4) for v in torch.softmax(z, 0).tolist()])

logits = torch.tensor([[0.0, -200.0, 50.0]])
print("log(softmax)  :", torch.log(torch.softmax(logits, 1)).tolist())
print("log_softmax   :", torch.log_softmax(logits, 1).tolist())
print("cross_entropy for class 1:", F.cross_entropy(logits, torch.tensor([1])).item())
```

**What you should see.**

```text
naive LSE     : inf
logsumexp     : 1002.4075927734375
naive softmax : [nan, nan, nan]
softmax       : [0.09, 0.2447, 0.6652]
log(softmax)  : [[-50.0, -inf, 0.0]]
log_softmax   : [[-50.0, -250.0, 0.0]]
cross_entropy for class 1: 250.0
```

`softmax` underflows to exactly 0 for the logit $-200$ (since $e^{-250}$ is far below float32's smallest number), so `log(softmax)` gives `-inf` — and a loss of `inf` with NaN gradients — whereas `log_softmax` computes $z_i-\operatorname{LSE}(\mathbf z)$ directly and returns the correct $-250$. This is why `F.cross_entropy` takes **logits**, never probabilities.

### Small arguments: `log1p`, `expm1`

```python
import torch

x = torch.tensor([1e-10, 1e-5, 1e-2], dtype=torch.float32)
print("log(1+x):", torch.log(1 + x).tolist())
print("log1p(x):", torch.log1p(x).tolist())
print("exp(x)-1:", (torch.exp(x) - 1).tolist())
print("expm1(x):", torch.expm1(x).tolist())
```

**What you should see.** For $x=10^{-10}$, `log(1+x)` and `exp(x)-1` return `0.0` (because $1+10^{-10}$ rounds to 1 in float32), while `log1p` and `expm1` return `1.000000013351432e-10` (the float32 value nearest $10^{-10}$). At $10^{-5}$ the naive versions return `1.0013530300057027e-05` and `1.0013580322265625e-05` — only two or three correct digits, against the correct `9.999949725170154e-06` and `1.0000049769587349e-05` from `log1p`/`expm1`. At $10^{-2}$ the difference has moved to the sixth digit (`0.009950321...` vs `0.009950330...`). These functions matter in survival models, Poisson likelihoods, and anything involving probabilities close to 0 or 1.

### Binary cross-entropy from logits

For a logit $z$ and label $y\in\{0,1\}$, the BCE loss is $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$. Using $\log\sigma(z)=-\operatorname{softplus}(-z)$ and $\log(1-\sigma(z))=-\operatorname{softplus}(z)$, it simplifies to
$$
\ell(z,y)=\operatorname{softplus}(z)-yz=\max(z,0)-yz+\log\left(1+e^{-|z|}\right),
$$
which never evaluates `log(0)` or overflows. That is what `F.binary_cross_entropy_with_logits` computes.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([-120.0, -5.0, 0.0, 5.0, 120.0], requires_grad=True)
y = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])

p = torch.sigmoid(z)
naive = -(y * torch.log(p) + (1 - y) * torch.log(1 - p))
stable = F.binary_cross_entropy_with_logits(z, y, reduction="none")
print("naive :", naive.tolist())
print("stable:", [round(v, 4) for v in stable.tolist()])
(g,) = torch.autograd.grad(stable.sum(), z)
print("grad (sigmoid(z) - y):", [round(v, 4) for v in g.tolist()])
```

**What you should see.**

```text
naive : [inf, 5.006715297698975, 0.6931471824645996, 5.00671911239624, inf]
stable: [120.0, 5.0067, 0.6931, 5.0067, 120.0]
grad (sigmoid(z) - y): [-1.0, -0.9933, 0.5, 0.9933, 1.0]
```

The naive formula returns `inf` for confident wrong predictions and loses digits elsewhere (`5.006719...` for $z=5$, $y=0$, computed from $\log(1-\sigma(5))$, versus the correct `5.006715...`) (where the loss and its gradient matter most); the stable version returns the right value 120 and a gradient of $\sigma(z)-y$, bounded by 1 in magnitude.

### Catastrophic cancellation: the variance example

Subtracting two nearly equal numbers loses the digits they share. The "textbook" one-pass variance $\overline{x^2}-\bar x^2$ subtracts two numbers of size $\bar x^2$ to obtain something of size $\sigma^2$; when $\bar x\gg\sigma$ the result is garbage, even negative.

```python
import torch

torch.manual_seed(0)
x = 1e4 + torch.randn(100000, dtype=torch.float32)      # mean 1e4, true variance 1
one_pass = (x ** 2).mean() - x.mean() ** 2
print("one-pass E[x^2]-E[x]^2 :", one_pass.item())
print("torch.var (unbiased=False):", torch.var(x, unbiased=False).item())
print("shifted one-pass       :", ((x - x[0]) ** 2).mean().item() - ((x - x[0]).mean() ** 2).item())
print("float64 reference      :", torch.var(x.double(), unbiased=False).item())
```

**What you should see.** `one-pass E[x^2]-E[x]^2 : 0.0` — every significant digit cancelled ($\overline{x^2}\approx10^8$, and float32 resolves only about 8 units at that size) — while `torch.var` returns `1.0024774074554443`, matching the float64 reference `1.002477119562494` to six digits. The shifted one-pass formula gives `1.0024769306182861`. Shifting the data by any sample value before using the one-pass formula also fixes it, because the shifted mean is small. `torch.var` uses a stable algorithm (two passes on CPU, Welford-type updates in parallel reductions); batch norm uses it too.

!!! warning "NaN and Inf spread silently"
    A single `inf` or `nan` in the forward pass propagates to the loss and all gradients, and one optimizer step then corrupts every parameter. Check suspicious tensors with `torch.isfinite(t).all()`, use `torch.nan_to_num` only when you understand why the values arise, and use anomaly detection to locate the operation that produced the first NaN ([Chapter 12](12-debugging-profiling.md)).

---

## 6.3 Linear algebra with `torch.linalg`

`torch.linalg` follows the NumPy/SciPy `linalg` API, works on CPU and GPU, **batches** over any leading dimensions (a tensor of shape `(B, n, n)` is $B$ matrices), and is differentiable. Its core:

| Task | Function | Notes |
|---|---|---|
| Solve $AX=B$ | `linalg.solve(A, B)` | LU with pivoting; never form $A^{-1}$ |
| SPD solve | `linalg.cholesky(A)` + `torch.cholesky_solve(B, L)` | twice as fast as LU, checks positive-definiteness |
| Least squares | `linalg.lstsq(A, B)` | QR/SVD based; rank-deficient OK with `driver="gelsd"` |
| Factorizations | `linalg.qr`, `linalg.cholesky`, `linalg.lu_factor`, `linalg.svd`, `linalg.eigh`, `linalg.eig` | `eigh` for symmetric/Hermitian (real eigenvalues, sorted ascending) |
| Values only | `linalg.eigvalsh`, `linalg.svdvals`, `linalg.eigvals` | cheaper, and better-behaved gradients |
| Norms | `linalg.vector_norm`, `linalg.matrix_norm`, `linalg.norm` | `ord` selects the norm |
| Scalars | `linalg.det`, `linalg.slogdet`, `linalg.cond`, `linalg.matrix_rank` | use `slogdet` for large matrices |
| Other | `linalg.pinv`, `linalg.matrix_exp`, `linalg.matrix_power`, `linalg.cross`, `linalg.vecdot`, `linalg.multi_dot` | |

### Conditioning and why you should not invert matrices

The **condition number** $\kappa(A)=\|A\|\|A^{-1}\|=\sigma_{\max}/\sigma_{\min}$ measures how much relative errors in the data are amplified in the solution: even a perfectly stable algorithm gives a relative error of about $\kappa(A)\,u$. The Hilbert matrix $H_{ij}=1/(i+j+1)$ is the classic ill-conditioned example. We compare `solve` with `inv(A) @ b`:

```python
import torch

def hilbert(n, dtype):
    i = torch.arange(n, dtype=dtype)
    return 1.0 / (i[:, None] + i[None, :] + 1)

for n in (6, 10, 12):
    A = hilbert(n, torch.float64)
    x_true = torch.ones(n, dtype=torch.float64)
    b = A @ x_true
    x_solve = torch.linalg.solve(A, b)
    x_inv = torch.linalg.inv(A) @ b
    print(f"n={n:2d} cond={torch.linalg.cond(A).item():.1e}  "
          f"err solve={(x_solve - x_true).norm().item():.1e}  err inv={(x_inv - x_true).norm().item():.1e}  "
          f"residual solve={(A @ x_solve - b).norm().item():.1e}  inv={(A @ x_inv - b).norm().item():.1e}")
```

**What you should see.**

```text
n= 6 cond=1.5e+07  err solve=5.5e-10  err inv=7.3e-10  residual solve=2.5e-16  inv=1.3e-10
n=10 cond=1.6e+13  err solve=4.1e-04  err inv=3.9e-03  residual solve=1.6e-16  inv=5.0e-05
n=12 cond=1.6e+16  err solve=3.8e-01  err inv=2.1e+01  residual solve=5.1e-16  inv=1.1e-01
```

The solution error grows roughly like $\kappa u$ for both methods (at $n=12$, $\kappa u\approx3$: the answer has essentially no correct digits, and no algorithm can do better in float64), but the **residual** $\|A\hat{\mathbf x}-\mathbf b\|$ of `solve` stays at machine precision while that of `inv` is up to $10^{15}$ times larger, and its error is also worse. `solve` is backward stable: it returns the exact solution of a nearby problem. Explicit inversion is slower (about 3× the flops), less accurate, and doubles the memory.

!!! tip "Never `inv(A) @ b`"
    Use `torch.linalg.solve(A, b)` for one system, `torch.linalg.lu_factor` + `torch.linalg.lu_solve` to reuse a factorization for many right-hand sides, and `cholesky` + `cholesky_solve` for symmetric positive-definite matrices (covariances, Gram matrices, kernel matrices, normal equations, mass matrices).

### Cholesky, jitter and Gaussian log-likelihoods

For a symmetric positive-definite $\Sigma=LL^\top$, everything a Gaussian process or a multivariate normal needs comes from the Cholesky factor $L$: $\log\det\Sigma=2\sum_i\log L_{ii}$, $\Sigma^{-1}\mathbf y$ by two triangular solves, and samples $\boldsymbol\mu+L\mathbf z$. Kernel matrices are often **numerically** singular; adding a small "jitter" $\epsilon I$ to the diagonal restores positive-definiteness. `cholesky_ex` reports failure through an `info` tensor instead of raising, which is convenient inside loops.

```python
import math
import torch

torch.manual_seed(0)
x = torch.linspace(0, 1, 50, dtype=torch.float64)
K = torch.exp(-(x[:, None] - x[None, :]) ** 2 / (2 * 0.3 ** 2))      # RBF kernel, nearly singular
print("min eigenvalue of K:", f"{torch.linalg.eigvalsh(K).min().item():.1e}")
print("cholesky_ex info without jitter:", torch.linalg.cholesky_ex(K).info.item())

Kj = K + 1e-8 * torch.eye(50, dtype=torch.float64)
L, info = torch.linalg.cholesky_ex(Kj)
print("cholesky_ex info with jitter 1e-8:", info.item())

y = torch.sin(6 * x)
alpha = torch.cholesky_solve(y[:, None], L)                     # K^-1 y via two triangular solves
logdet = 2 * torch.log(torch.diagonal(L)).sum()
nll = 0.5 * (y @ alpha.squeeze()) + 0.5 * logdet + 25 * math.log(2 * math.pi)
ref = -torch.distributions.MultivariateNormal(torch.zeros(50, dtype=torch.float64), scale_tril=L).log_prob(y)
print("GP negative log-likelihood:", round(nll.item(), 6), " matches distributions:", torch.allclose(nll, ref))
```

**What you should see.** `min eigenvalue of K: -1.0e-15` — mathematically $K$ is positive-definite, but round-off has pushed its smallest eigenvalue below zero — then `cholesky_ex info without jitter: 11` (the factorization failed at pivot 11), `info with jitter 1e-8: 0`, and `GP negative log-likelihood: -334.195032  matches distributions: True`. The log-determinant from the Cholesky diagonal never overflows, unlike `det`.

### Least squares: normal equations versus QR

To fit $\min_{\mathbf c}\|V\mathbf c-\mathbf y\|$, the normal equations $V^\top V\mathbf c=V^\top\mathbf y$ square the condition number: $\kappa(V^\top V)=\kappa(V)^2$. QR- or SVD-based `lstsq` works with $V$ directly. A polynomial fit with a Vandermonde matrix shows the difference:

```python
import torch

torch.manual_seed(0)
t = torch.linspace(0, 1, 200, dtype=torch.float64)
deg = 12
V = torch.stack([t ** k for k in range(deg + 1)], dim=1)       # Vandermonde, 200 x 13
c_true = torch.randn(deg + 1, dtype=torch.float64)
y = V @ c_true

c_normal = torch.linalg.solve(V.T @ V, V.T @ y)
c_lstsq = torch.linalg.lstsq(V, y[:, None]).solution.squeeze()
Q, R = torch.linalg.qr(V)
c_qr = torch.linalg.solve_triangular(R, (Q.T @ y)[:, None], upper=True).squeeze()

print(f"cond(V) = {torch.linalg.cond(V).item():.1e},  cond(V^T V) = {torch.linalg.cond(V.T @ V).item():.1e}")
for name, c in [("normal eq.", c_normal), ("lstsq", c_lstsq), ("QR", c_qr)]:
    print(f"{name:10} coeff error {(c - c_true).norm().item():.1e}  fit residual {(V @ c - y).norm().item():.1e}")
```

**What you should see.**

```text
cond(V) = 7.1e+08,  cond(V^T V) = 2.7e+17
normal eq. coeff error 1.5e+01  fit residual 4.1e-07
lstsq      coeff error 3.9e-08  fit residual 5.2e-15
QR         coeff error 1.3e-08  fit residual 5.6e-15
```

Squaring the condition number pushes $\kappa(V^\top V)$ beyond $1/u\approx4.5\times10^{15}$: the normal equations return coefficients with an error of 15 (no correct digits) and a residual $10^8$ times larger, while `lstsq` and QR recover the coefficients to about 8 digits ($\approx\kappa(V)u$) and fit to machine precision. (Better still for polynomials: use an orthogonal basis such as Chebyshev polynomials, which makes $V$ well conditioned.)

### Eigen-decompositions and SVD

* `torch.linalg.eigh(A)` for symmetric (real) or Hermitian (complex) matrices returns real eigenvalues in **ascending** order and orthonormal eigenvectors as **columns**: `A @ V == V @ diag(w)`. It reads only the lower triangle by default (`UPLO="L"`), so a non-symmetric input is silently treated as symmetric.
* `torch.linalg.eig(A)` for general matrices returns **complex** eigenvalues and eigenvectors, even for real input.
* `torch.linalg.svd(A, full_matrices=False)` returns $U$, $S$ (descending), $V^{\mathsf H}$ (`Vh`, not $V$!) with $A=U\operatorname{diag}(S)V^{\mathsf H}$.

```python
import torch

torch.manual_seed(0)
B = torch.randn(4, 4, dtype=torch.float64)
S = B + B.T                                            # symmetric
w, V = torch.linalg.eigh(S)
print("ascending:", bool((w[1:] >= w[:-1]).all()), " A V = V diag(w):", torch.allclose(S @ V, V * w))
print("orthonormal:", torch.allclose(V.T @ V, torch.eye(4, dtype=torch.float64)))

ev = torch.linalg.eig(B).eigenvalues
print("eig dtype on real input:", ev.dtype)

U, Sv, Vh = torch.linalg.svd(B, full_matrices=False)
print("A = U diag(S) Vh:", torch.allclose(U @ torch.diag(Sv) @ Vh, B), " descending:", bool((Sv[:-1] >= Sv[1:]).all()))
print("cond = s_max/s_min:", torch.allclose(Sv[0] / Sv[-1], torch.linalg.cond(B)))

batch = torch.randn(10, 3, 3, dtype=torch.float64)
batch = batch @ batch.transpose(-1, -2)                # 10 SPD matrices
print("batched eigvalsh shape:", tuple(torch.linalg.eigvalsh(batch).shape))
```

**What you should see.** `ascending: True  A V = V diag(w): True`, `orthonormal: True`, `eig dtype on real input: torch.complex128`, `A = U diag(S) Vh: True  descending: True`, `cond = s_max/s_min: True`, and `batched eigvalsh shape: (10, 3)`. Note the broadcasting trick `V * w`: multiplying column $j$ by $w_j$ equals `V @ diag(w)`.

### Differentiating decompositions: degenerate eigenvalues

The gradient of an eigenvector involves $1/(\lambda_i-\lambda_j)$ for all pairs: when two eigenvalues coincide, eigenvectors are not unique (any rotation within the degenerate subspace is valid) and the gradient is undefined. PyTorch returns NaN or Inf in that case. Eigen**values** alone have well-defined gradients ($\partial\lambda_i/\partial A=\mathbf v_i\mathbf v_i^\top$ for symmetric $A$, for simple eigenvalues; and the sum over a degenerate group is still smooth), so prefer `eigvalsh`/`svdvals` when you need only values, and make sure losses depending on eigenvectors are invariant to the gauge freedom.

```python
import torch

A = torch.diag(torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64)).requires_grad_()
w, V = torch.linalg.eigh(A)
(g_vec,) = torch.autograd.grad(V[:, 0].sum(), A)
print("gradient through a degenerate eigenvector:\n", g_vec)

(g_val,) = torch.autograd.grad(torch.linalg.eigvalsh(A).sum(), A)
print("gradient of the eigenvalue sum (= trace):\n", g_val)
```

**What you should see.** A $3\times3$ matrix of `nan` for the eigenvector gradient, and the identity matrix for the gradient of $\sum_i\lambda_i=\operatorname{tr}A$. This matters in physics (degenerate bands at high-symmetry points, [Chapter 29](29-quantum-differentiable-physics.md)) and in ML (spectral normalization, PCA layers): use eigenvalue-only quantities, projectors onto whole degenerate subspaces, or a small symmetry-breaking perturbation.

---

## 6.4 Complex tensors

PyTorch supports `torch.complex64` (two float32s) and `torch.complex128` (two float64s) throughout: arithmetic, `matmul`, `linalg`, `fft`, autograd. Complex numbers are essential in quantum mechanics (wavefunctions, Hamiltonians, Green's functions), signal processing and spectral methods.

```python
import torch

z = torch.tensor([1 + 2j, 3 - 1j])                       # Python complex literals -> complex64
print(z.dtype, z.real, z.imag, z.abs(), z.angle())
w = torch.complex(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
print("complex():", w, " polar(2, pi/2):", torch.polar(torch.tensor(2.0), torch.tensor(torch.pi / 2)))

zc = z.conj()
print("conj is lazy:", zc.is_conj(), " shares memory:", zc.data_ptr() == z.data_ptr(),
      " materialized:", zc.resolve_conj().is_conj())

r = torch.view_as_real(z)                                # (..., 2) real view
print("view_as_real:\n", r)
r[0, 1] = 5.0                                            # writes through to z
print("z after editing the view:", z)
```

**What you should see.** `torch.complex64 tensor([1., 3.]) tensor([ 2., -1.]) tensor([2.2361, 3.1623]) tensor([ 1.1071, -0.3218])`, then `complex(): tensor([1.+0.j, 0.+1.j])` and `polar(2, pi/2): tensor(-8.7423e-08+2.j)` (the real part is $2\cos(\pi/2)$ evaluated in float32, where $\pi/2$ itself is rounded), then `conj is lazy: True  shares memory: True  materialized: False`, the `(2, 2)` real view, and `z` with its first imaginary part changed to 5.

* `.real` and `.imag` are **views**, as is `view_as_real` (the last dimension holds real and imaginary parts); `view_as_complex` goes back (it needs a last dimension of size 2 with stride 1).
* `conj()` is **lazy**: it sets a "conjugate bit" and costs nothing; operations that need the actual values resolve it. `conj_physical()` forces a copy.
* Many functions are not defined for complex inputs (ordering: `max`, `sort`, comparison) — complex numbers are not ordered.

### Autograd with complex numbers

A real loss $L(z)$ of a complex variable $z=x+iy$ is not holomorphic, so "the derivative" $dL/dz$ does not exist in the complex-analytic sense. PyTorch uses **Wirtinger calculus** and returns, for real-valued $L$,
$$
\texttt{z.grad}=\frac{\partial L}{\partial x}+i\frac{\partial L}{\partial y}=2\frac{\partial L}{\partial z^\*},
$$
which is exactly the direction of steepest ascent in the complex plane. So `z -= lr * z.grad` is gradient descent, just as for real parameters. Every complex parameter behaves like a pair of real parameters.

```python
import torch

for name, fn in [("|z|^2", lambda z: z.abs() ** 2), ("Re z", lambda z: z.real), ("Im z", lambda z: z.imag)]:
    z = torch.tensor(1 + 2j, requires_grad=True)
    fn(z).backward()
    print(f"{name:6} -> z.grad = {z.grad}")

# gradient descent on |z - c|^2 converges to c
c = torch.tensor(3 - 4j)
z = torch.tensor(0j, requires_grad=True)
for _ in range(100):
    loss = (z - c).abs() ** 2
    (g,) = torch.autograd.grad(loss, z)
    with torch.no_grad():
        z -= 0.1 * g
print("minimizer:", z.detach())
```

**What you should see.** `|z|^2  -> z.grad = (2+4j)` ($\partial_x(x^2+y^2)+i\partial_y(x^2+y^2)=2x+2iy$), `Re z   -> z.grad = (1+0j)`, `Im z   -> z.grad = 1j`, and `minimizer: tensor(3.0000-4.0000j)`. (Formatting a 0-d tensor in an f-string prints the Python number.)

!!! warning "Non-real losses"
    `backward()` on a complex-valued scalar is not meaningful for optimization; PyTorch requires real-valued losses for implicit seeding (`grad can be implicitly created only for real scalar outputs`). Take `.real`, `.abs()`, or a norm before calling `backward`. Use `gradcheck` with complex inputs to test custom complex functions; it checks the Wirtinger derivatives.

---

## 6.5 The FFT: `torch.fft`

The discrete Fourier transform of $x_0,\dots,x_{N-1}$ is $X_k=\sum_{n}x_ne^{-2\pi ikn/N}$, computed by the FFT in $O(N\log N)$. `torch.fft` mirrors `numpy.fft`, runs on CPU and GPU, batches over leading dimensions, and is differentiable.

| Function | Use |
|---|---|
| `fft`, `ifft` | complex 1D transform and inverse (on the last dim by default, `dim=` to choose) |
| `rfft`, `irfft` | real input: returns only the $N/2+1$ non-negative frequencies (Hermitian symmetry); pass `n=` to `irfft` to recover odd lengths |
| `fft2`, `fftn`, `rfftn`, `irfftn` | multi-dimensional transforms (`dim=`, `s=`) |
| `fftfreq(n, d)`, `rfftfreq(n, d)` | frequencies of each output bin, in cycles per unit of `d` |
| `fftshift`, `ifftshift` | move the zero frequency to the center (for plotting) |

**Normalization.** `norm="backward"` (default): no scaling forward, $1/N$ on the inverse. `norm="ortho"`: $1/\sqrt N$ both ways, making the transform unitary (Parseval: $\|\mathbf x\|=\|X\|$). `norm="forward"`: $1/N$ forward, none on the inverse. Always pair the same mode in both directions.

```python
import torch

torch.manual_seed(0)
N = 8
x = torch.randn(N, dtype=torch.float64)
X = torch.fft.fft(x)
print("roundtrip:", torch.allclose(torch.fft.ifft(X).real, x))
print("rfft keeps", torch.fft.rfft(x).shape[0], "of", N, "bins; matches fft:", torch.allclose(torch.fft.rfft(x), X[: N // 2 + 1]))
print("fftfreq :", torch.fft.fftfreq(N).tolist())
print("rfftfreq:", torch.fft.rfftfreq(N).tolist())
Xo = torch.fft.fft(x, norm="ortho")
print("Parseval with ortho:", torch.allclose(Xo.abs().pow(2).sum(), x.pow(2).sum()))
print("X_0 equals the sum:", torch.allclose(X[0].real, x.sum()))
```

**What you should see.** `roundtrip: True`, `rfft keeps 5 of 8 bins; matches fft: True`, the frequency lists `[0.0, 0.125, 0.25, 0.375, -0.5, -0.375, -0.25, -0.125]` and `[0.0, 0.125, 0.25, 0.375, 0.5]`, `Parseval with ortho: True` and `X_0 equals the sum: True`. Note the ordering of `fftfreq`: non-negative frequencies first, then the negative ones; the Nyquist bin $-0.5$ appears once.

### Spectral derivatives and the convolution theorem

For a periodic function sampled on $N$ points of a period $L$, differentiation is multiplication by $ik$ in Fourier space, with wavenumbers $k=2\pi\,$`fftfreq(N, d=L/N)`. Spectral derivatives converge exponentially fast for smooth periodic functions — the basis of spectral PDE solvers and of the Fourier Neural Operator ([Chapter 27](27-physics-informed-operators.md)).

```python
import math
import torch

L, N = 2 * math.pi, 64
xg = torch.arange(N, dtype=torch.float64) * L / N
u = torch.exp(torch.sin(xg))                                 # smooth and periodic
du_exact = torch.cos(xg) * u

k = 2 * math.pi * torch.fft.rfftfreq(N, d=L / N, dtype=torch.float64)   # angular wavenumbers
du_spec = torch.fft.irfft(1j * k * torch.fft.rfft(u), n=N)
du_fd = (torch.roll(u, -1) - torch.roll(u, 1)) / (2 * L / N) # 2nd-order finite difference
print(f"spectral error: {(du_spec - du_exact).abs().max().item():.1e}")
print(f"finite-diff error: {(du_fd - du_exact).abs().max().item():.1e}")

# convolution theorem: circular convolution = product of spectra
a = torch.randn(N, dtype=torch.float64)
b = torch.randn(N, dtype=torch.float64)
conv_fft = torch.fft.irfft(torch.fft.rfft(a) * torch.fft.rfft(b), n=N)
conv_direct = torch.stack([sum(a[j] * b[(n - j) % N] for j in range(N)) for n in range(N)])
print("convolution theorem:", torch.allclose(conv_fft, conv_direct))
```

**What you should see.** `spectral error: 1.2e-14`, `finite-diff error: 6.5e-03`, and `convolution theorem: True`. One trap: `fftfreq`/`rfftfreq` return the **default dtype** (float32) unless you pass `dtype=torch.float64`; with float32 wavenumbers the spectral error in this example is stuck at `1.1e-08`. Sixty-four points are enough for spectral accuracy on this smooth function; second-order finite differences would need about $10^7$ points for the same accuracy. The FFT-based convolution costs $O(N\log N)$ instead of $O(N^2)$; note that it is **circular** (pad with zeros to length $\ge N_a+N_b-1$ for a linear convolution), and that `F.conv1d` actually computes a cross-correlation (no kernel flip, [Chapter 13](13-cnns.md)).

### Autograd through the FFT

The FFT is linear, so its VJP is another FFT (the adjoint of the DFT is the inverse DFT up to scaling). Losses defined in Fourier space — spectral regularizers, power-spectrum matching, FNO layers — just work.

```python
import torch

torch.manual_seed(0)
signal = torch.randn(32, dtype=torch.float64, requires_grad=True)
power = torch.fft.rfft(signal).abs() ** 2
high_freq_energy = power[8:].sum()                    # penalize high frequencies
high_freq_energy.backward()
print("gradcheck through rfft:", torch.autograd.gradcheck(lambda s: torch.fft.rfft(s).abs().sum(), (signal.detach().clone().requires_grad_(),)))

# gradient descent on the penalty acts as a low-pass filter
s = signal.detach().clone().requires_grad_()
for _ in range(200):
    loss = (torch.fft.rfft(s).abs() ** 2)[8:].sum()
    (g,) = torch.autograd.grad(loss, s)
    with torch.no_grad():
        s -= 0.01 * g
print(f"high-frequency energy: {high_freq_energy.item():.2f} -> {loss.item():.2e}")
```

**What you should see.** `gradcheck through rfft: True` and `high-frequency energy: 170.55 -> 1.71e-30`: the gradient of the penalty lives only in the penalized frequencies, so gradient descent removes them and leaves the low frequencies untouched.

---

## 6.6 Random numbers and reproducibility

### Generators, seeds and state

PyTorch's random functions (`rand`, `randn`, `randint`, `randperm`, `normal`, `bernoulli`, `multinomial`, dropout, weight initialization, `DataLoader` shuffling, ...) draw from a **pseudo-random number generator** (a Philox or Mersenne-Twister stream) whose entire future is determined by its **state**. There is one default generator for the CPU and one per CUDA device.

* `torch.manual_seed(s)` seeds the CPU generator **and** all CUDA generators.
* `torch.Generator().manual_seed(s)` creates an independent, local generator; pass it with `generator=g` to any random function (and to `DataLoader` or samplers, [Chapter 9](09-data-pipelines.md)). Local generators keep one part of a program (data shuffling, say) from being perturbed by random calls elsewhere (an extra dropout layer).
* `torch.get_rng_state()` / `torch.set_rng_state(s)` save and restore the default CPU state (`torch.cuda.get_rng_state_all()` for GPUs); `g.get_state()`/`g.set_state()` for a local generator.
* `torch.random.fork_rng()` is a context manager that restores the global state on exit, so random calls inside it do not shift the random stream of the code that follows.

```python
import torch

torch.manual_seed(0)
a = torch.rand(3)
torch.manual_seed(0)
print("same seed, same numbers:", torch.equal(a, torch.rand(3)))

state = torch.get_rng_state()
b1 = torch.randn(2)
torch.set_rng_state(state)
print("restored state replays:", torch.equal(b1, torch.randn(2)))

g = torch.Generator().manual_seed(123)
torch.manual_seed(0)
x1 = torch.randn(2, generator=g)              # local stream
_ = torch.randn(1000)                          # global stream advanced a lot
g2 = torch.Generator().manual_seed(123)
print("local generator unaffected by global calls:", torch.equal(x1, torch.randn(2, generator=g2)))

torch.manual_seed(0)
with torch.random.fork_rng():
    _ = torch.randn(10)                        # consumes randomness inside
after_fork = torch.rand(3)
print("fork_rng isolates the global stream:", torch.equal(after_fork, a))
```

**What you should see.** Four `True` lines. The last one shows that after `fork_rng`, the global generator continues exactly as if the ten numbers inside the block had never been drawn (`after_fork` equals `a`, the first three numbers after `manual_seed(0)`).

### Full reproducibility

Bit-for-bit reproducible training requires controlling **every** source of randomness and non-determinism:

```python
# no-check  (a recipe; the CUDA lines matter only on GPUs)
import os, random
import numpy as np
import torch

def seed_everything(seed: int):
    random.seed(seed)                       # Python's random module
    np.random.seed(seed)                    # NumPy's global generator
    torch.manual_seed(seed)                 # CPU and all CUDA devices
    os.environ["PYTHONHASHSEED"] = str(seed)  # effective only for new processes (e.g. workers)

seed_everything(0)
torch.use_deterministic_algorithms(True)    # raise if an op has no deterministic implementation
torch.backends.cudnn.benchmark = False      # no autotuning (it can pick different kernels per run)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # needed for deterministic cuBLAS (set before CUDA init)
# DataLoader: pass generator=torch.Generator().manual_seed(0) and a worker_init_fn
# that seeds NumPy/random in each worker from torch.initial_seed() (Chapter 9).
```

Even then, results are reproducible only on the same hardware, the same PyTorch/CUDA versions and the same number of threads or devices, because floating-point reductions in a different order give different last bits (Section 6.1). Deterministic algorithms can be slower; some operations (certain `scatter_add_`/`index_add_` backward passes on CUDA) have no deterministic implementation and then raise an error under `use_deterministic_algorithms(True)`. For research, the realistic goal is **statistical** reproducibility: report means and spreads over several seeds ([Chapter 31](31-research-engineering.md)).

### Sampling from distributions: `sample` versus `rsample`

`torch.distributions` provides probability distributions with `sample`, `log_prob`, `entropy`, `mean`, `variance`, `cdf`/`icdf` (where defined), and KL divergences via `torch.distributions.kl_divergence`. The crucial distinction for learning is between:

* `sample()`: draws a value **without** a gradient path to the parameters;
* `rsample()`: the **reparameterized** sample, e.g. $x=\mu+\sigma\epsilon$ with $\epsilon\sim\mathcal N(0,1)$, which is a differentiable function of $\mu,\sigma$. Only distributions with `has_rsample=True` support it (continuous ones like `Normal`, `MultivariateNormal`, `Uniform`, `Beta` via implicit reparameterization; not discrete ones like `Categorical` or `Bernoulli`).

The reparameterization trick is the engine of the VAE ([Chapter 18](18-autoencoders-vaes.md)) and of many Bayesian methods ([Chapter 30](30-uncertainty-bayesian.md)). For discrete distributions, gradients need the score-function (REINFORCE) estimator $\nabla\mathbb E[f(x)]=\mathbb E[f(x)\nabla\log p(x)]$ ([Chapter 22](22-reinforcement-learning.md)) or a relaxation (Gumbel-softmax).

```python
import torch
from torch.distributions import Normal, Categorical, kl_divergence

torch.manual_seed(0)
mu = torch.tensor(1.0, requires_grad=True)
sigma = torch.tensor(0.5, requires_grad=True)
q = Normal(mu, sigma)

x_s = q.sample((4,))
x_r = q.rsample((4,))
print("sample requires_grad:", x_s.requires_grad, " rsample requires_grad:", x_r.requires_grad)

# Monte Carlo estimate of d/dmu E[x^2] with rsample; exact value is 2*mu = 2
torch.manual_seed(1)
est = (q.rsample((200000,)) ** 2).mean()
(g_mu,) = torch.autograd.grad(est, mu)
print("pathwise gradient estimate:", round(g_mu.item(), 3), " exact: 2.0")

print("log_prob(1.0):", round(q.log_prob(torch.tensor(1.0)).item(), 4))
print("KL(N(1,0.5) || N(0,1)):", round(kl_divergence(q, Normal(0.0, 1.0)).item(), 4))
print("Categorical has_rsample:", Categorical(logits=torch.zeros(3)).has_rsample)
```

**What you should see.** `sample requires_grad: False  rsample requires_grad: True`, `pathwise gradient estimate: 2.0  exact: 2.0` (a Monte Carlo average over 200,000 samples, accurate to about three digits; $\partial_\mu\mathbb E[x^2]=\partial_\mu(\mu^2+\sigma^2)=2\mu$), `log_prob(1.0): -0.2258` ($=-\log(0.5\sqrt{2\pi})$), `KL(N(1,0.5) || N(0,1)): 0.8181` ($=\log\frac{1}{0.5}+\frac{0.5^2+1^2}{2}-\frac12$), and `Categorical has_rsample: False`.

### Quasi-random numbers for integration

For low-dimensional integrals, **quasi-Monte Carlo** sequences (Sobol, Halton) fill space more evenly than pseudo-random points and converge like $O((\log N)^d/N)$ instead of $O(N^{-1/2})$. PyTorch has `torch.quasirandom.SobolEngine`.

```python
import math
import torch
from torch.quasirandom import SobolEngine

f = lambda p: torch.exp(-(p ** 2).sum(-1))                  # integrand on [0,1]^2
exact = (math.sqrt(math.pi) / 2 * math.erf(1.0)) ** 2

N = 4096
torch.manual_seed(0)
mc = f(torch.rand(N, 2, dtype=torch.float64)).mean().item()
qmc = f(SobolEngine(2, scramble=True, seed=0).draw(N, dtype=torch.float64)).mean().item()
print(f"exact {exact:.6f}  MC error {abs(mc - exact):.1e}  Sobol error {abs(qmc - exact):.1e}")
```

**What you should see.** `exact 0.557746  MC error 6.2e-04  Sobol error 5.5e-07`: with the same 4096 points, the scrambled Sobol estimate is three orders of magnitude more accurate than plain Monte Carlo. Use a power of 2 for `N`, as Sobol sequences are balanced at those sizes.

---

## 6.7 Sparse tensors

Many scientific matrices are **sparse**: graph adjacency matrices and Laplacians ([Chapter 17](17-graph-neural-networks.md)), finite-difference and finite-element operators, tight-binding Hamiltonians, neighbor lists. Storing only the non-zeros saves memory and makes products proportional to the number of non-zeros (nnz) rather than $n^2$.

### Layouts

* **COO** (coordinate): an `indices` tensor of shape `(ndim, nnz)` and a `values` tensor of shape `(nnz,)`. Easy to build; duplicates are allowed until you call `.coalesce()`, which sorts the indices and **sums** duplicate entries.
* **CSR** (compressed sparse row): `crow_indices` (length $n_{\text{rows}}+1$, where row $i$'s entries are `col_indices[crow[i]:crow[i+1]]`), `col_indices`, `values`. Faster row access and matrix–vector products. CSC/BSR/BSC exist as well.

```python
import torch

i = torch.tensor([[0, 1, 1, 0],          # row indices
                  [2, 0, 2, 2]])         # column indices: (0, 2) appears twice
v = torch.tensor([3.0, 4.0, 5.0, 1.0])
S = torch.sparse_coo_tensor(i, v, size=(2, 3))
print("coalesced?", S.is_coalesced(), " nnz:", S._nnz())
Sc = S.coalesce()
print("indices:\n", Sc.indices(), "\nvalues:", Sc.values())
print("dense:\n", Sc.to_dense())

C = Sc.to_sparse_csr()
print("CSR crow:", C.crow_indices().tolist(), " col:", C.col_indices().tolist(), " layout:", C.layout)
D = torch.randn(3, 2)
print("sparse @ dense == dense @ dense:", torch.allclose(C @ D, Sc.to_dense() @ D))
```

**What you should see.** `coalesced? False  nnz: 4`; after coalescing the indices are `[[0, 1, 1], [2, 0, 2]]` and the values `[4., 4., 5.]` — the two entries at $(0,2)$ were summed to 4 — the dense matrix `[[0, 0, 4], [4, 0, 5]]`, `CSR crow: [0, 1, 3]  col: [2, 0, 2]  layout: torch.sparse_csr`, and `True`.

### Autograd with sparse tensors

`torch.sparse.mm(S, D)` (and `S @ D`) supports backward with respect to the dense matrix and to the sparse matrix's **values** (the gradient of a sparse tensor is sparse, with the same sparsity pattern), so you can learn edge weights of a fixed graph or hopping amplitudes of a fixed lattice.

```python
import torch

idx = torch.tensor([[0, 1, 1], [2, 0, 2]])
vals = torch.tensor([4.0, 4.0, 5.0], requires_grad=True)
S = torch.sparse_coo_tensor(idx, vals, (2, 3))
D = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)

torch.sparse.mm(S, D).sum().backward()
print("grad wrt nonzero values:", vals.grad)          # row sums of D at the column of each nonzero
print("grad wrt dense:\n", D.grad)                     # column sums of S, broadcast
```

**What you should see.** `grad wrt nonzero values: tensor([11.,  3., 11.])` — the entry at $(i,j)$ multiplies row $j$ of `D`, and the loss sums everything, so its gradient is the sum of row $j$ of `D`: $5+6=11$, $1+2=3$, $11$ — and `D.grad = [[4, 4], [0, 0], [9, 9]]`, the column sums of $S$ repeated across the two columns.

### A sparse Hamiltonian and its lowest eigenvalues

The 1D tight-binding / finite-difference Laplacian $H=\operatorname{tridiag}(-1,2,-1)$ of size $n$ has eigenvalues $2-2\cos\frac{\pi k}{n+1}$. For large $n$, storing it densely is wasteful; `torch.lobpcg` finds a few extreme eigenpairs using only matrix products, and accepts sparse matrices.

```python
import math
import torch

n = 2000
k = torch.arange(n - 1)
rows = torch.cat([k, k + 1, torch.arange(n)])
cols = torch.cat([k + 1, k, torch.arange(n)])
vals = torch.cat([-torch.ones(n - 1), -torch.ones(n - 1), 2 * torch.ones(n)]).double()
H = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()

dense_bytes = n * n * 8
sparse_bytes = H._nnz() * (8 + 2 * 8)                   # value + two int64 indices
print(f"nnz = {H._nnz()},  dense {dense_bytes/2**20:.1f} MiB vs COO {sparse_bytes/2**10:.1f} KiB")

torch.manual_seed(0)
evals, evecs = torch.lobpcg(H, k=3, largest=False, tol=1e-10)
exact = [2 - 2 * math.cos(math.pi * m / (n + 1)) for m in (1, 2, 3)]
print("lobpcg :", [f"{v:.6e}" for v in evals.tolist()])
print("exact  :", [f"{v:.6e}" for v in exact])
```

**What you should see.**

```text
nnz = 5998,  dense 30.5 MiB vs COO 140.6 KiB
lobpcg : ['2.510146e-06', '1.015814e-05', '2.240575e-05']
exact  : ['2.464935e-06', '9.859734e-06', '2.218438e-05']
```

The sparse matrix takes 200 times less memory. The eigenvalues are right to within 1–3%, but **not** to the requested tolerance: these eigenvalues are tiny and extremely clustered relative to the spectral width (about 4), and LOBPCG returns without any warning: its stopping test is on residual norms $\|H\mathbf v-\lambda\mathbf v\|$, and for closely spaced eigenvalues a small residual does not guarantee accurate eigenvalues (or eigenvectors). Always check convergence against a known case, look at the gaps between eigenvalues, and prefer more robust solvers when the answer matters. For hard sparse eigenproblems, shift-invert with SciPy (`scipy.sparse.linalg.eigsh(..., sigma=0)`) on the CPU is often the practical choice. For harder sparse eigenproblems, a shift-invert strategy with SciPy (`scipy.sparse.linalg.eigsh`) on the CPU is often the practical choice.

!!! warning "Sparse support is uneven"
    Many operations are not implemented for sparse layouts, and autograd support varies between COO and CSR and between operators. Sparse products pay off only when the density is low (typically below 1–5%); for moderately sparse matrices a dense matmul on a GPU is often faster. For graph neural networks, the idiomatic PyTorch approach is usually **index-based message passing** with `index_add_` / `scatter_reduce` on dense edge lists ([Chapter 17](17-graph-neural-networks.md)) rather than sparse matrices.

---

## 6.8 Worked examples

### Worked example 6.1 — The quantum harmonic oscillator by finite differences

The dimensionless Schrödinger equation $-\tfrac12\psi''+\tfrac12x^2\psi=E\psi$ has eigenvalues $E_n=n+\tfrac12$. Discretizing $\psi''$ with the three-point stencil on a grid of spacing $h$ gives a symmetric tridiagonal matrix $H$, whose lowest eigenvalues approximate $E_n$ with error $O(h^2)$. We compare float64 and float32.

```python
import torch

def oscillator_levels(N, L=10.0, dtype=torch.float64, k=5):
    x = torch.linspace(-L / 2, L / 2, N, dtype=dtype)
    h = (x[1] - x[0]).item()
    main = 1.0 / h**2 + 0.5 * x**2
    off = -0.5 / h**2 * torch.ones(N - 1, dtype=dtype)
    H = torch.diag(main) + torch.diag(off, 1) + torch.diag(off, -1)
    E, psi = torch.linalg.eigh(H)
    return E[:k], psi[:, :k], x

for N in (100, 200, 400, 800):
    E, _, _ = oscillator_levels(N)
    err = (E - (torch.arange(5, dtype=torch.float64) + 0.5)).abs().max().item()
    print(f"N={N:4d}  E0..E4 = {[round(e, 5) for e in E.tolist()]}  max error {err:.2e}")

E32, _, _ = oscillator_levels(800, dtype=torch.float32)
print("float32, N=800:", [round(e, 5) for e in E32.tolist()])
```

**What you should see.**

```text
N= 100  E0..E4 = [0.49968, 1.4984, 2.49585, 3.49201, 4.48689]  max error 1.31e-02
N= 200  E0..E4 = [0.49992, 1.49961, 2.49897, 3.49803, 4.49677]  max error 3.23e-03
N= 400  E0..E4 = [0.49998, 1.4999, 2.49974, 3.49951, 4.49921]  max error 7.95e-04
N= 800  E0..E4 = [0.5, 1.49998, 2.49994, 3.49988, 4.49981]  max error 1.89e-04
float32, N=800: [0.49994, 1.4995, 2.49941, 3.49931, 4.49946]
```

The maximum error drops by a factor of 4 each time $N$ doubles — second-order convergence of the three-point stencil. The float32 run at $N=800$ is *worse* than float64 (errors around $5\times10^{-4}$ instead of $2\times10^{-4}$, and no longer monotone): its eigenvalue round-off is about $\varepsilon\|H\|\approx1.2\times10^{-7}\times2/h^2\approx3\times10^{-4}$ with $h\approx0.0125$, already larger than the discretization error. Refining the grid further would make float32 results *less* accurate — a typical reason why scientific codes use float64. The eigenvectors in `psi` are the discretized Hermite functions; the next chapter-level use of this idea is the differentiable tight-binding model of [Chapter 29](29-quantum-differentiable-physics.md).

### Worked example 6.2 — A spectral Poisson solver in 2D

On a periodic square, $\nabla^2u=f$ becomes $-(k_x^2+k_y^2)\hat u=\hat f$ in Fourier space. The $k=0$ mode is undetermined (add any constant), so we set $\hat u_{00}=0$, which selects the zero-mean solution (and requires $\hat f_{00}=0$, i.e. a zero-mean source). We test with $u=\sin(x)\cos(2y)$, for which $f=-5u$.

```python
import math
import torch

N, L = 64, 2 * math.pi
g = torch.arange(N, dtype=torch.float64) * L / N
X, Y = torch.meshgrid(g, g, indexing="ij")
u_exact = torch.sin(X) * torch.cos(2 * Y)
f = -5.0 * u_exact

kx = 2 * math.pi * torch.fft.fftfreq(N, d=L / N, dtype=torch.float64)
ky = 2 * math.pi * torch.fft.rfftfreq(N, d=L / N, dtype=torch.float64)
K2 = kx[:, None] ** 2 + ky[None, :] ** 2
K2[0, 0] = 1.0                                      # avoid 0/0; mode set to zero below
u_hat = -torch.fft.rfft2(f) / K2
u_hat[0, 0] = 0.0
u = torch.fft.irfft2(u_hat, s=(N, N))
print(f"max error: {(u - u_exact).abs().max().item():.1e}")
print("rfft2 shape:", tuple(torch.fft.rfft2(f).shape))
```

**What you should see.** `max error: 1.1e-15` (round-off) and `rfft2 shape: (64, 33)`: the real 2D FFT keeps the full first dimension and half (plus one) of the last. Note `fftfreq` for the first axis and `rfftfreq` for the last, matching the layout of `rfft2`, and the explicit `dtype=torch.float64` for the wavenumbers (Section 6.5).

### Worked example 6.3 — A stable Gaussian-mixture log-likelihood

The log-likelihood of a 1D Gaussian mixture is $\log p(x)=\log\sum_k\pi_k\mathcal N(x;\mu_k,\sigma_k)$. Evaluating the densities and then taking the log underflows for points far from all components; working in log space with `logsumexp` does not.

```python
import math
import torch

mu = torch.tensor([-2.0, 3.0])
sigma = torch.tensor([0.5, 1.0])
log_pi = torch.log(torch.tensor([0.3, 0.7]))
x = torch.tensor([0.0, 3.0, 40.0, -60.0])

def log_normal(x, mu, sigma):
    return -0.5 * ((x - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi)

comp = log_normal(x[:, None], mu, sigma) + log_pi          # (4, 2) log pi_k N_k
naive = torch.log(torch.exp(comp).sum(dim=1))
stable = torch.logsumexp(comp, dim=1)
print("naive :", naive.tolist())
print("stable:", [round(v, 3) for v in stable.tolist()])
```

**What you should see.** The first two entries agree, but for $x=40$ and $x=-60$ the naive version returns `-inf` (both densities underflow to 0 in float32), while the stable version returns large but finite log-likelihoods (`-685.776` and `-1985.776`, each dominated by the nearest component). A single `-inf` in a training batch would make the loss infinite and the gradients NaN; with `logsumexp` the gradient is a well-defined softmax of the component responsibilities ([Chapter 4](04-autograd-basics.md), Exercise 4.6).

### Worked example 6.4 — Graphene bands with batched complex Hermitian matrices

The nearest-neighbor tight-binding model of graphene has the $2\times2$ Bloch Hamiltonian
$$
H(\mathbf k)=\begin{pmatrix}0 & -t f(\mathbf k)\\ -t f^\*(\mathbf k) & 0\end{pmatrix},\qquad f(\mathbf k)=\sum_{j=1}^3e^{i\mathbf k\cdot\boldsymbol\delta_j},
$$
with bands $E=\pm t|f(\mathbf k)|$ touching at the Dirac points $K$. We build $H(\mathbf k)$ for many $\mathbf k$ at once as a `(nk, 2, 2)` complex tensor and diagonalise in one batched `eigvalsh` call.

```python
import math
import torch

t = 2.7                                                     # eV
a = 1.0                                                     # C-C distance
deltas = torch.tensor([[a, 0.0], [-a / 2, a * math.sqrt(3) / 2], [-a / 2, -a * math.sqrt(3) / 2]],
                      dtype=torch.float64)

def bands(k):                                               # k: (nk, 2)
    f = torch.exp(1j * (k @ deltas.T)).sum(dim=1)           # (nk,) complex128
    H = torch.zeros(k.shape[0], 2, 2, dtype=torch.complex128)
    H[:, 0, 1] = -t * f
    H[:, 1, 0] = -t * f.conj()
    return torch.linalg.eigvalsh(H)                         # (nk, 2), real, ascending

G = torch.zeros(2, dtype=torch.float64)
K = torch.tensor([2 * math.pi / (3 * a), 2 * math.pi / (3 * math.sqrt(3) * a)], dtype=torch.float64)
M = torch.tensor([2 * math.pi / (3 * a), 0.0], dtype=torch.float64)
s = torch.linspace(0, 1, 100, dtype=torch.float64)[:, None]
path = torch.cat([G + s * (K - G), K + s * (M - K), M + s * (G - M)])     # Gamma-K-M-Gamma

E = bands(path)
print("E at Gamma:", [round(v, 3) for v in E[0].tolist()], " (expected +-3t =", 3 * t, ")")
print("gap at K  :", f"{(E[99, 1] - E[99, 0]).item():.1e}")
print("E at M    :", [round(v, 3) for v in E[199].tolist()], " (expected +-t)")
print("eigvalsh output dtype:", E.dtype)
```

**What you should see.** `E at Gamma: [-8.1, 8.1]` ($\pm3t$), `gap at K  : 2.4e-15` (the Dirac point, zero up to round-off), `E at M: [-2.7, 2.7]` ($\pm t$), and `eigvalsh output dtype: torch.float64`: eigenvalues of a Hermitian complex matrix are real, returned in the corresponding real dtype. Because everything is differentiable, the same code can fit $t$ to measured bands or compute band-structure derivatives such as velocities and Berry curvature ([Chapter 29](29-quantum-differentiable-physics.md)) — as long as you watch out for the degeneracy at $K$ (Section 6.3).

---

## 6.9 Exercises with full solutions

**Exercise 6.1 ★ — Spacing of floating-point numbers.** Use `torch.nextafter` to find the gap between 1000 and the next representable number in float32, float16 and bfloat16, and compare with $1000\,\varepsilon$ rounded down to a power of 2.

<details markdown="1"><summary>Solution</summary>

```python
import torch

for dt in (torch.float32, torch.float16, torch.bfloat16):
    x = torch.tensor(1000.0, dtype=dt)
    gap = (torch.nextafter(x, torch.tensor(float("inf"), dtype=dt)) - x).item()
    print(f"{str(dt):15} gap above 1000 = {gap}   eps = {torch.finfo(dt).eps}")
```

Output:

```text
torch.float32   gap above 1000 = 6.103515625e-05   eps = 1.1920928955078125e-07
torch.float16   gap above 1000 = 0.5   eps = 0.0009765625
torch.bfloat16  gap above 1000 = 4.0   eps = 0.0078125
```

* $1000$ lies in $[2^9,2^{10})$, so the spacing is $2^9\varepsilon$: $512\times1.19\times10^{-7}=6.1\times10^{-5}$ (float32), $512\times2^{-10}=0.5$ (float16), $512\times2^{-7}=4$ (bfloat16).
* In bfloat16, `1000 + 1 == 1000`: counters, positions and accumulators must not live in bfloat16.

</details>

**Exercise 6.2 ★ — `log(sigmoid(z))`.** Evaluate $\log\sigma(z)$ for $z=-100$ and $z=-10$ with `torch.log(torch.sigmoid(z))` and with `F.logsigmoid`, and explain the difference.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

z = torch.tensor([-100.0, -10.0])
print("log(sigmoid):", torch.log(torch.sigmoid(z)).tolist())
print("logsigmoid  :", F.logsigmoid(z).tolist())
```

Output: `log(sigmoid): [-inf, -10.000045776367188]` and `logsigmoid  : [-100.0, -10.000045776367188]`.

* $\sigma(-100)=1/(1+e^{100})\approx3.7\times10^{-44}$. That number is representable only as a float32 *subnormal* (the smallest positive float32 is about $1.4\times10^{-45}$), and the computation $1/(1+e^{100})$ overflows $e^{100}$ to `inf` anyway; either way `sigmoid` returns 0, and $\log 0=$ `-inf`.
* `logsigmoid` uses $\log\sigma(z)=-\operatorname{softplus}(-z)=\min(z,0)-\log(1+e^{-|z|})$, which is exact to rounding for all $z$: $-100$.

</details>

**Exercise 6.3 ★ — Reproducible shuffling.** Produce the same random permutation of 10 items twice using a local `torch.Generator`, even though other random numbers are drawn in between from the global generator.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def shuffled(seed):
    g = torch.Generator().manual_seed(seed)
    _ = torch.randn(100)                         # unrelated global randomness
    return torch.randperm(10, generator=g)

p1, p2 = shuffled(7), shuffled(7)
print(p1.tolist(), torch.equal(p1, p2))
```

Output: `[5, 0, 3, 4, 1, 7, 9, 6, 8, 2] True`.

* `randperm(..., generator=g)` draws only from `g`, whose state depends only on its seed; the global calls do not affect it.
* This is exactly how `DataLoader(..., generator=g)` makes shuffling reproducible independently of model initialization.

</details>

**Exercise 6.4 ★ — Find the dominant frequency.** A signal sampled at 1 kHz for 1 s contains a 50 Hz sine of amplitude 1, a 120 Hz sine of amplitude 0.5 and noise. Find both frequencies with `rfft` and `rfftfreq`.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
fs, T = 1000, 1.0
t = torch.arange(int(fs * T), dtype=torch.float64) / fs
x = torch.sin(2 * math.pi * 50 * t) + 0.5 * torch.sin(2 * math.pi * 120 * t) + 0.3 * torch.randn(len(t), dtype=torch.float64)

amp = torch.fft.rfft(x).abs() * 2 / len(t)                      # single-sided amplitude
freqs = torch.fft.rfftfreq(len(t), d=1 / fs, dtype=torch.float64)
top = torch.topk(amp, 2)
for a, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"{freqs[i].item():.0f} Hz, amplitude {a:.2f}")
```

Output: `50 Hz, amplitude 1.00` and `120 Hz, amplitude 0.49` (the noise perturbs the second decimal).

* `d=1/fs` makes `rfftfreq` return frequencies in Hz; with 1 s of data the resolution is 1 Hz.
* Multiplying $|X_k|$ by $2/N$ converts the unnormalised DFT to the amplitude of a real sinusoid (the energy is split between $\pm f$, hence the 2).

</details>

**Exercise 6.5 ★★ — Welford's online variance.** Implement Welford's streaming algorithm for the mean and variance of chunks of data arriving one at a time (combine chunk statistics with Chan's parallel formula), in float32, and compare with the naive one-pass formula on data with mean $10^4$ and variance 1.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
data = 1e4 + torch.randn(100000, dtype=torch.float32)

n, mean, M2 = 0, torch.tensor(0.0), torch.tensor(0.0)
s1, s2 = torch.tensor(0.0), torch.tensor(0.0)
for chunk in data.split(1000):
    nb = chunk.numel()
    mb = chunk.mean()
    M2b = ((chunk - mb) ** 2).sum()
    delta = mb - mean
    tot = n + nb
    mean = mean + delta * nb / tot
    M2 = M2 + M2b + delta ** 2 * n * nb / tot          # Chan et al. combination
    n = tot
    s1 += chunk.sum(); s2 += (chunk ** 2).sum()         # naive running sums

print("Welford var :", (M2 / n).item())
print("naive var   :", (s2 / n - (s1 / n) ** 2).item())
print("float64 ref :", data.double().var(unbiased=False).item())
```

Output: `Welford var : 1.0024728775024414`, `naive var   : 16.0`, `float64 ref : 1.002477119562494`. Welford matches the reference to five digits; the naive formula returns 16 — a multiple of the float32 spacing near $10^8$, i.e. pure rounding noise.

* Welford/Chan keep the **centered** sum of squares $M_2$, which is of size $n\sigma^2$, not $n\mu^2$, so no catastrophic cancellation occurs.
* Combining per-chunk statistics with the $\delta^2 n n_b/(n+n_b)$ correction is exact; it is how distributed or streaming statistics (and batch-norm running statistics) should be computed.

</details>

**Exercise 6.6 ★★ — Kahan summation.** Sum $10^5$ copies of $0.1$ sequentially in float32, naively and with Kahan's compensated summation, and compare with the exact $10^4$.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np

x = np.full(100000, 0.1, dtype=np.float32)
naive = np.float32(0.0)
for v in x:
    naive = np.float32(naive + v)

s, c = np.float32(0.0), np.float32(0.0)
for v in x:
    y = np.float32(v - c)
    t = np.float32(s + y)
    c = np.float32((t - s) - y)      # the low-order bits lost in t = s + y
    s = t
print(f"naive {naive:.4f}  kahan {s:.4f}  exact {100000 * np.float32(0.1):.4f}")
```

Output: `naive 9998.5566  kahan 10000.0000  exact 10000.0000`. The naive sum is off by 1.44. The float32 value of $0.1$ is $0.100000001490116$, so the exact sum of the stored numbers is $10000.00015$; the float32 number nearest to it is $10000.0$ (the spacing there is $0.00098$), which is what Kahan returns.

* NumPy scalars are used for a fast, strictly sequential float32 loop (a Python loop over PyTorch 0-d tensors computes the same thing, just slower).
* The compensation `c` captures the rounding error of each addition and feeds it back into the next one, making the error bound independent of $n$. `torch.sum` achieves similar accuracy with blocked/pairwise summation (Section 6.1).

</details>

**Exercise 6.7 ★★ — Sampling a multivariate normal with Cholesky.** Draw $2\times10^5$ samples from $\mathcal N(\mathbf 0,\Sigma)$ with $\Sigma=\begin{pmatrix}2&0.8\\0.8&1\end{pmatrix}$ as $L\mathbf z$ and check the empirical covariance; then compare with `torch.distributions.MultivariateNormal`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
Sigma = torch.tensor([[2.0, 0.8], [0.8, 1.0]], dtype=torch.float64)
L = torch.linalg.cholesky(Sigma)
z = torch.randn(200000, 2, dtype=torch.float64)
x = z @ L.T                                         # each row is L z
print("empirical cov:\n", torch.cov(x.T).numpy().round(3))
mvn = torch.distributions.MultivariateNormal(torch.zeros(2, dtype=torch.float64), covariance_matrix=Sigma)
print("same L:", torch.allclose(mvn.scale_tril, L))
```

Output: an empirical covariance `[[1.989 0.797] [0.797 0.998]]` — $\Sigma$ within sampling error — and `same L: True`.

* $\operatorname{Cov}(L\mathbf z)=L\,\mathbb E[\mathbf z\mathbf z^\top]L^\top=LL^\top=\Sigma$.
* For row-stacked samples, $L\mathbf z$ for every row is `z @ L.T`.
* `MultivariateNormal` stores exactly this Cholesky factor as `scale_tril` and uses it for `rsample` and `log_prob`.

</details>

**Exercise 6.8 ★★ — Error amplification by the condition number.** For the $8\times8$ Hilbert matrix, perturb $\mathbf b$ by a random vector of relative size $10^{-10}$ and measure the relative change of the solution. Compare with the bound $\kappa(A)\,\|\delta\mathbf b\|/\|\mathbf b\|$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
n = 8
i = torch.arange(n, dtype=torch.float64)
A = 1.0 / (i[:, None] + i[None, :] + 1)
b = A @ torch.ones(n, dtype=torch.float64)
x = torch.linalg.solve(A, b)

worst = 0.0
for _ in range(200):
    db = torch.randn(n, dtype=torch.float64)
    db *= 1e-10 * b.norm() / db.norm()
    dx = torch.linalg.solve(A, b + db) - x
    worst = max(worst, (dx.norm() / x.norm()).item() / 1e-10)
kappa = torch.linalg.cond(A).item()
print(f"kappa = {kappa:.2e},  worst observed amplification = {worst:.2e}")

# the bound is attained along the smallest singular direction
U, S, Vh = torch.linalg.svd(A)
db = 1e-10 * b.norm() * U[:, -1]
dx = torch.linalg.solve(A, b + db) - x
print(f"amplification along u_min: {(dx.norm() / x.norm()).item() / 1e-10:.2e}")
```

Output: `kappa = 1.53e+10,  worst observed amplification = 1.14e+10` and `amplification along u_min: 1.32e+10`.

* $\|\delta\mathbf x\|/\|\mathbf x\|\le\kappa(A)\|\delta\mathbf b\|/\|\mathbf b\|$, with equality when $\delta\mathbf b$ points along $\mathbf u_{\min}$ and $\mathbf b$ along $\mathbf u_{\max}$.
* Here $\mathbf b=A\mathbf 1$ lies almost along $\mathbf u_{\max}$, so the ratio $\|\mathbf b\|/\|\mathbf x\|$ is close to $\sigma_{\max}$ and the bound is nearly tight. A random $\delta\mathbf b$ in 8 dimensions has a component of typical size $1/\sqrt8$ along $\mathbf u_{\min}$; the luckiest of 200 draws gets close to 1, giving amplification near $\kappa$. In high dimensions random perturbations are amplified much less than the worst case, but in ill-conditioned problems even "harmless-looking" noise can be magnified by $10^{10}$.

</details>

**Exercise 6.9 ★★ — Finding a complex root by gradient descent.** Minimize $|z^2+1|^2$ over $z\in\mathbb C$ with autograd, starting from $z=1+1j$. Which root do you reach?

<details markdown="1"><summary>Solution</summary>

```python
import torch

z = torch.tensor(1.0 + 1.0j, dtype=torch.complex128, requires_grad=True)
for it in range(200):
    loss = (z ** 2 + 1).abs() ** 2
    (g,) = torch.autograd.grad(loss, z)
    with torch.no_grad():
        z -= 0.05 * g
print("root:", complex(z.detach()), " residual:", f"{loss.item():.1e}")
```

Output: `root: (4.110932757314303e-45+0.9999999999999999j)  residual: 4.9e-32` — the root $+i$.

* The loss is real, so `z.grad` $=\partial_xL+i\partial_yL$ is the steepest-ascent direction and `z -= lr * grad` is gradient descent (Section 6.4).
* Starting in the upper half-plane, the iteration converges to $+i$; from the lower half-plane it would reach $-i$. On the real axis the gradient has no imaginary part and the iteration would stay on the real axis, where there is no root — a saddle-like line of the landscape.

</details>

**Exercise 6.10 ★★ — Linear convolution with the FFT.** Compute the linear (non-circular) convolution of two sequences of lengths 50 and 20 with `rfft`/`irfft` and zero padding, and compare with `numpy.convolve`.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch

torch.manual_seed(0)
a, b = torch.randn(50, dtype=torch.float64), torch.randn(20, dtype=torch.float64)
n = a.numel() + b.numel() - 1                        # 69: length of the full convolution
conv = torch.fft.irfft(torch.fft.rfft(a, n=n) * torch.fft.rfft(b, n=n), n=n)
ref = np.convolve(a.numpy(), b.numpy())
print(conv.shape, np.allclose(conv.numpy(), ref))
```

Output: `torch.Size([69]) True`.

* `rfft(a, n=n)` zero-pads to length $n$, so the circular convolution of the padded sequences equals the linear convolution (no wrap-around).
* For long kernels this is much faster than direct convolution; for the short kernels of CNNs, direct algorithms win ([Chapter 13](13-cnns.md)).

</details>

**Exercise 6.11 ★★ — A sparse graph Laplacian.** Build the Laplacian $L=D-A$ of a ring of 1000 nodes with random chords as a sparse COO tensor from an edge list, check that $L\mathbf 1=\mathbf 0$ and that $L$ is symmetric, and compare one product with its dense version.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
n = 1000
ring = torch.stack([torch.arange(n), (torch.arange(n) + 1) % n])
chords = torch.randint(0, n, (2, 200))
chords = chords[:, chords[0] != chords[1]]                          # no self-loops
edges = torch.cat([ring, chords], dim=1)
src = torch.cat([edges[0], edges[1]])                               # undirected: both directions
dst = torch.cat([edges[1], edges[0]])
A = torch.sparse_coo_tensor(torch.stack([src, dst]), torch.ones(src.numel()), (n, n)).coalesce()
deg = torch.sparse.sum(A, dim=1).to_dense()
D = torch.sparse_coo_tensor(torch.arange(n).repeat(2, 1), deg, (n, n))
Lap = (D - A).coalesce()

ones = torch.ones(n, 1)
print("L @ 1 == 0:", torch.allclose(torch.sparse.mm(Lap, ones), torch.zeros(n, 1)))
dense = Lap.to_dense()
print("symmetric:", torch.equal(dense, dense.T), " nnz:", Lap._nnz(), " density:", f"{Lap._nnz() / n**2:.4f}")
v = torch.randn(n, 1)
print("sparse == dense product:", torch.allclose(torch.sparse.mm(Lap, v), dense @ v, atol=1e-5))
```

Output: `L @ 1 == 0: True`, `symmetric: True  nnz: 3398  density: 0.0034`, and `sparse == dense product: True`.

* Duplicate chords (or a chord parallel to a ring edge) appear twice in the edge list; `coalesce` sums them, giving a weighted edge — usually what you want for a multigraph, otherwise deduplicate first.
* Each row of $L$ sums to zero because the degree on the diagonal equals the sum of the row's off-diagonal $-1$ entries: the constant vector is always in the null space of a graph Laplacian.

</details>

**Exercise 6.12 ★★★ — Fit a Gaussian mixture by gradient descent.** Generate 2000 points from a two-component 1D mixture, then fit means, log standard deviations and mixture logits by maximizing the `logsumexp` log-likelihood with Adam. Use unconstrained parameters so that $\sigma>0$ and $\pi$ sums to 1 automatically.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
x = torch.cat([torch.randn(600) * 0.5 - 2.0, torch.randn(1400) * 1.0 + 3.0])

mu = torch.tensor([-1.0, 1.0], requires_grad=True)
log_sigma = torch.zeros(2, requires_grad=True)
logits = torch.zeros(2, requires_grad=True)
opt = torch.optim.Adam([mu, log_sigma, logits], lr=0.05)

for step in range(600):
    sigma = log_sigma.exp()
    log_pi = torch.log_softmax(logits, dim=0)
    comp = (-0.5 * ((x[:, None] - mu) / sigma) ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)) + log_pi
    nll = -torch.logsumexp(comp, dim=1).mean()
    opt.zero_grad()
    nll.backward()
    opt.step()

print("means :", mu.detach().numpy().round(2))
print("sigmas:", log_sigma.exp().detach().numpy().round(2))
print("pis   :", torch.softmax(logits, 0).detach().numpy().round(2))
print("nll   :", round(nll.item(), 4))
```

Output: `means : [-1.98  3.01]`, `sigmas: [0.49 1.  ]`, `pis   : [0.3 0.7]`, `nll   : 1.8118` — the generating values $(-2,3)$, $(0.5,1)$, $(0.3,0.7)$ within sampling error.

* `log_sigma` and `logits` are unconstrained; `exp` and `log_softmax` map them to valid parameters.
* The whole likelihood is computed in log space: `log_pi` from `log_softmax` (never `log(softmax)`), component log densities written analytically, and the mixture via `logsumexp`. No step can underflow, whatever the initial parameters.
* The gradient of the loss with respect to `mu[k]` is weighted by the posterior responsibility of component $k$ — gradient descent on this objective is closely related to the EM algorithm.

</details>

**Exercise 6.13 ★★★ — Tune a band gap by differentiating eigenvalues.** For the two-level Hamiltonian $H=\begin{pmatrix}\epsilon&t\\t&-\epsilon\end{pmatrix}$ with fixed $\epsilon=0.5$, find $t$ such that the gap $E_1-E_0$ equals 3, by gradient descent through `torch.linalg.eigvalsh`. Check against the analytic answer $t=\sqrt{(3/2)^2-\epsilon^2}$.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

eps = 0.5
t = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
for it in range(100):
    H = torch.stack([torch.stack([torch.tensor(eps, dtype=torch.float64), t]),
                     torch.stack([t, torch.tensor(-eps, dtype=torch.float64)])])
    E = torch.linalg.eigvalsh(H)
    loss = (E[1] - E[0] - 3.0) ** 2
    (g,) = torch.autograd.grad(loss, t)
    with torch.no_grad():
        t -= 0.1 * g
print(f"t = {t.item():.6f},  analytic {math.sqrt(1.5**2 - eps**2):.6f}")
```

Output: `t = 1.414214,  analytic 1.414214` ($\sqrt2$).

* `torch.stack` builds $H$ from tensors so that the graph reaches `t` (Section 4.10 of [Chapter 4](04-autograd-basics.md)).
* The eigenvalues are non-degenerate for $t\ne0$ or $\epsilon\ne0$, so `eigvalsh` has a well-defined gradient: $\partial E_i/\partial t=\mathbf v_i^\top(\partial H/\partial t)\mathbf v_i$ (Hellmann–Feynman).
* The gap is $2\sqrt{\epsilon^2+t^2}$; setting it to 3 gives $t=\sqrt{2.25-0.25}=\sqrt2$.

</details>

**Exercise 6.14 ★★★ — Low-precision matmul error versus inner dimension.** Measure the relative error of `A @ B` computed in bfloat16 and float16 (inputs rounded, then multiplied) against a float64 reference, for inner dimensions $K=16,256,4096$. How does the error scale, and what does it say about where to accumulate?

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
for K in (16, 256, 4096):
    A = torch.randn(64, K, dtype=torch.float64)
    B = torch.randn(K, 64, dtype=torch.float64)
    ref = A @ B
    row = [f"K={K:5d}"]
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        C = (A.to(dt) @ B.to(dt)).double()
        row.append(f"{str(dt)[6:]} {((C - ref).norm() / ref.norm()).item():.1e}")
    print("  ".join(row))
```

Output:

```text
K=   16  float32 8.1e-08  bfloat16 2.8e-03  float16 3.5e-04
K=  256  float32 2.9e-07  bfloat16 2.9e-03  float16 3.6e-04
K= 4096  float32 3.5e-07  bfloat16 2.9e-03  float16 3.6e-04
```

The bfloat16 and float16 errors ($2.9\times10^{-3}$ and $3.6\times10^{-4}$, in the ratio of their epsilons, 8) are **independent of $K$**.

* The dominant error is the rounding of the inputs to the low-precision format (relative $u$ per entry), which gives a relative error of order $u$ in the product, not growing with $K$, because random rounding errors partly cancel. (The float32 error grows mildly with $K$ because there the accumulation error is no longer negligible compared with the input rounding.)
* The CPU (and GPU tensor cores) accumulate the products in float32 internally, so the summation over $K$ adds little error. If the accumulation itself were done in bfloat16, the error would grow with $K$ (absorption, Section 6.1). This is why mixed precision keeps accumulations, reductions and optimizer state in float32 ([Chapter 23](23-performance.md)).

</details>

---

## 6.10 Projects

!!! example "Project 6.1 — A numerical-stability test suite"
    Write a pytest suite that checks a dozen numerically delicate functions (log-sum-exp, softmax cross-entropy, BCE with logits, log-sigmoid, variance, norms, Gaussian log-likelihoods, log-determinants) at extreme inputs ($\pm10^3$, $10^{-30}$, exact zeros, ties, very large batch sizes) in float16, bfloat16, float32 and float64, comparing against float64 or `mpmath` references and checking gradients for NaN/Inf. Use it to audit one of your own models' loss functions. Report which naive formulations fail, where, and by how much.

!!! example "Project 6.2 — Differentiable spectral solver for the Gross–Pitaevskii equation (science)"
    Solve the 1D or 2D Gross–Pitaevskii equation $i\partial_t\psi=\left[-\tfrac12\nabla^2+V+g|\psi|^2\right]\psi$ with a split-step Fourier method in `complex128` using `torch.fft`. (1) Find the ground state by imaginary-time evolution and compare with the Thomas–Fermi approximation. (2) Check conservation of norm and energy in real-time evolution. (3) Make the trap potential $V(x;\boldsymbol\theta)$ learnable and use autograd through the time evolution to design a potential that produces a target density at time $T$. Discuss float32 versus float64 and the memory of backpropagating through many steps (checkpointing, [Chapter 5](05-autograd-advanced.md)).

!!! example "Project 6.3 — Reproducibility audit"
    Train the same small CNN or MLP ten times with identical seeds and ten times with different seeds, on CPU with 1, 2 and 4 threads (and on a GPU with and without `torch.use_deterministic_algorithms(True)` if you have one). Measure bitwise equality of the final weights, the spread of the final metrics, and the run-time cost of determinism. Write a short report recommending a reproducibility policy for your group's papers.

!!! example "Project 6.4 — Sparse versus dense crossover"
    Benchmark `torch.sparse.mm` (COO and CSR) against dense matmul for random sparse matrices of size $n\in\{10^3,10^4\}$ and densities from $10^{-4}$ to $0.3$, on CPU (and GPU if available), measuring forward and backward time and memory. Find the crossover density and compare with index-based message passing (`index_add_`). Use correct benchmarking practice ([Chapter 23](23-performance.md)).

---

## 6.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Training and inference in ever lower precision (FP8, FP4, integer) without accuracy loss | Per-tensor and per-block scaling, stochastic rounding, microscaling (MX) formats, precision-aware optimizers | ICML, NeurIPS, MLSys, IEEE ARITH |
| Numerically robust differentiation of eigen- and singular-value decompositions with degeneracies | Gauge-invariant losses, projector-based formulations, Lorentzian broadening of $1/(\lambda_i-\lambda_j)$, implicit differentiation of subspaces | Phys. Rev. X/B, J. Comput. Phys., NeurIPS |
| Reproducibility of large-scale training | Deterministic kernels and collectives, batch-invariant reductions, statistical reporting standards | MLSys, NeurIPS Datasets & Benchmarks, ICLR |
| Mixed-precision scientific computing on machine-learning accelerators | Iterative refinement (low-precision factorization + high-precision residuals), error-free transformations, tensor-core emulation of FP64 | SC, SIAM J. Sci. Comput., ACM TOMS |
| Fast structured linear algebra for kernels and operators | Sparse/low-rank/hierarchical matrices, randomized SVD and sketching, GPU-friendly preconditioners | SIAM J. Matrix Anal. Appl., NeurIPS, ICML |

---

## 6.12 Summary

* Floating point: $\operatorname{fl}(a\circ b)=(a\circ b)(1+\delta)$, $|\delta|\le u$. float64 ($\varepsilon\approx2\times10^{-16}$) for science; float32 ($10^{-7}$) default; bfloat16 ($8\times10^{-3}$, float32 range) and float16 ($10^{-3}$, max 65504) for fast training with care. Absorption, overflow/underflow, non-associativity and stagnation are the classic failure modes; accumulate in high precision.
* Stability: use `logsumexp`, `softmax`/`log_softmax`, `cross_entropy` on logits, `binary_cross_entropy_with_logits`, `log1p`/`expm1`, `softplus`, `logsigmoid`, `xlogy` and `torch.var` instead of their naive formulas, and rescale vectors before taking norms of extreme values.
* `torch.linalg`: solve instead of invert, Cholesky (with jitter) for SPD matrices, `lstsq`/QR rather than normal equations, `eigh` for symmetric/Hermitian matrices (ascending, eigenvectors in columns), `svd` returns `Vh`, `slogdet` for log-determinants. Error $\approx\kappa(A)u$. Eigenvector gradients are undefined at degeneracies; eigenvalue-only quantities are safe.
* Complex tensors: `complex64/128`, lazy `conj`, `view_as_real`; for real losses `z.grad` $=\partial_xL+i\partial_yL$, so ordinary gradient descent works.
* `torch.fft`: pair normalization modes, `rfft` for real data, `fftfreq` ordering and dtype, spectral derivatives via $ik$, circular convolution theorem (pad for linear convolution), differentiable throughout.
* Randomness: `manual_seed`, local `Generator`s, RNG state, `fork_rng`; determinism flags and their limits; `rsample` (reparameterized, differentiable) versus `sample`; Sobol sequences for low-dimensional integrals.
* Sparse tensors: COO (coalesce sums duplicates) and CSR; sparse–dense products with autograd on values; large memory savings at low density; check iterative eigensolver convergence.

**Quiz:** [100 questions on this chapter](../quizzes/06-numerics-linalg-quiz.md)

**Further reading:**

* PyTorch documentation: "torch.linalg", "torch.fft", "Complex Numbers", "Numerical accuracy", "Reproducibility", "torch.random" and "torch.Generator", "Probability distributions - torch.distributions", "torch.sparse" and "torch.special" (all at pytorch.org/docs).
* N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM.
* L. N. Trefethen and D. Bau (1997), *Numerical Linear Algebra*, SIAM.
* D. Goldberg (1991), "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23.
* P. Micikevicius et al. (2018), "Mixed precision training", ICLR.
* B. P. Welford (1962), "Note on a method for calculating corrected sums of squares and products", *Technometrics* 4; T. F. Chan, G. H. Golub, R. J. LeVeque (1983), "Algorithms for computing the sample variance", *The American Statistician* 37.
* D. P. Kingma and M. Welling (2014), "Auto-encoding variational Bayes", ICLR (reparameterization trick).
* L. N. Trefethen (2000), *Spectral Methods in MATLAB*, SIAM.
