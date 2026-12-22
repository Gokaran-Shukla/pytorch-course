# Chapter 5 — Autograd II: higher-order derivatives, torch.func and custom gradients

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Compute second and higher derivatives with `create_graph=True`, and Hessian–vector products without ever forming a Hessian.
    2. Compute Jacobians, Hessians, JVPs and VJPs with `torch.autograd.functional` and with forward-mode AD (dual numbers).
    3. Use the composable transforms of `torch.func` — `grad`, `grad_and_value`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `jvp`, `vjp`, `linearize` — and choose between forward and reverse mode by the shape of the problem.
    4. Call `nn.Module`s functionally with `functional_call`, compute per-example gradients, and vectorize over model ensembles.
    5. Write custom `torch.autograd.Function`s with correct `forward`, `setup_context`/`backward`, `save_for_backward`, `needs_input_grad`, non-differentiable outputs, double-backward and `vmap` support.
    6. Test any gradient with `gradcheck` and `gradgradcheck`, understanding why float64 and small perturbations are required.
    7. Trade compute for memory with activation checkpointing and saved-tensor hooks, and know their pitfalls (RNG state, `use_reentrant`).
    8. Differentiate through linear solves and fixed points with implicit differentiation.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) (graphs, `backward`, `autograd.grad`, hooks). Multivariate calculus: Jacobians, Hessians, the implicit function theorem (recalled where used).

---

## 5.1 Higher-order derivatives with `create_graph=True`

In [Chapter 4](04-autograd-basics.md) the backward pass was a computation that produced numbers. If we ask autograd to **record the backward pass itself** as a graph, the gradient becomes an ordinary differentiable tensor, and we can differentiate it again. That is what `create_graph=True` does, in both `backward()` and `torch.autograd.grad()`.

$$
f(x)=x^3\quad\Rightarrow\quad f'(x)=3x^2,\quad f''(x)=6x,\quad f'''(x)=6 .
$$

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
f = x ** 3
(d1,) = torch.autograd.grad(f, x, create_graph=True)    # 3x^2, itself has a grad_fn
(d2,) = torch.autograd.grad(d1, x, create_graph=True)   # 6x
(d3,) = torch.autograd.grad(d2, x)                      # 6
print(d1.item(), d2.item(), d3.item())
print("d1.grad_fn:", type(d1.grad_fn).__name__, " d3.requires_grad:", d3.requires_grad)
```

**What you should see.** `12.0 12.0 6.0` ($3\cdot2^2=12$, $6\cdot2=12$, $6$) and `d1.grad_fn: MulBackward0  d3.requires_grad: False`. The first derivative was built out of ordinary ops (`pow`, `mul`) while autograd recorded them, so it has a `grad_fn`. The last call did not ask for `create_graph`, so `d3` is a plain tensor.

Every backward formula in PyTorch is written in terms of differentiable tensor operations, so *any* depth of derivative works, as long as each operation's backward is itself differentiable (Section 5.8 explains how custom functions can opt out with `once_differentiable`).

### Hessian–vector products: the double-backward trick

The Hessian $H=\nabla^2 f\in\mathbb R^{n\times n}$ of a function of $n=10^6$ variables has $10^{12}$ entries — impossible to store. But many algorithms (Newton–CG, Lanczos for the spectrum, influence functions, sharpness measures, natural-gradient approximations) only need **products** $H\mathbf v$. Since
$$
H\mathbf v=\nabla_{\mathbf x}\big(\nabla_{\mathbf x}f\cdot\mathbf v\big),
$$
one backward pass with `create_graph=True` followed by a second backward pass of the scalar $\mathbf g\cdot\mathbf v$ gives $H\mathbf v$ at about twice the cost of a gradient, never forming $H$.

```python
import torch

torch.manual_seed(0)
n = 5
A = torch.randn(n, n, dtype=torch.float64)
A = A @ A.T + n * torch.eye(n, dtype=torch.float64)       # symmetric positive definite
b = torch.randn(n, dtype=torch.float64)

def f(x):
    return 0.5 * x @ A @ x - b @ x + torch.cos(x).sum()   # Hessian = A - diag(cos x)

x = torch.randn(n, dtype=torch.float64, requires_grad=True)
v = torch.randn(n, dtype=torch.float64)

(g,) = torch.autograd.grad(f(x), x, create_graph=True)   # gradient, differentiable
(Hv,) = torch.autograd.grad(g @ v, x)                    # H v
H_exact = A - torch.diag(torch.cos(x.detach()))
print("Hv matches:", torch.allclose(Hv, H_exact @ v))
```

**What you should see.** `Hv matches: True`. The Hessian of $\tfrac12\mathbf x^\top A\mathbf x-\mathbf b^\top\mathbf x+\sum\cos x_i$ is $A-\operatorname{diag}(\cos\mathbf x)$, and the double-backward product matches it.

### Gradient penalties

A gradient that appears **inside a loss** requires `create_graph=True`, because the optimizer needs to differentiate the loss — including the gradient term — with respect to the parameters. Examples: the WGAN-GP penalty $\big(\|\nabla_{\mathbf x}D(\mathbf x)\|-1\big)^2$ ([Chapter 19](19-gans-flows.md)), input-gradient regularization for robustness, physics-informed residuals with $\partial u/\partial x$ ([Chapter 27](27-physics-informed-operators.md)), and force matching for interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)), where the loss contains $\mathbf F=-\nabla_{\mathbf r}E_\theta$.

```python
import torch

torch.manual_seed(0)
W = torch.randn(1, 3, requires_grad=True)
x = torch.randn(16, 3, requires_grad=True)          # inputs: we need d out / d x
out = torch.tanh(x @ W.T).sum()

(gx,) = torch.autograd.grad(out, x, create_graph=True)     # (16, 3), depends on W
penalty = ((gx.norm(dim=1) - 1.0) ** 2).mean()
penalty.backward()                                         # differentiates through gx
print("penalty:", round(penalty.item(), 4), " W.grad:", W.grad)

# Without create_graph the penalty is a constant to autograd:
(gx_const,) = torch.autograd.grad(torch.tanh(x @ W.T).sum(), x)
print("requires_grad without create_graph:", gx_const.requires_grad)
```

**What you should see.** `penalty: 0.7331  W.grad: tensor([[ 0.0084, -0.7711, -0.5148]])` — a non-zero gradient with respect to `W` that comes *only* from the penalty, i.e. from differentiating the input gradient — followed by `requires_grad without create_graph: False`. Forgetting `create_graph=True` in a gradient penalty is a classic bug: the code runs, the penalty is reported, but it contributes **nothing** to the parameter update — or raises "element 0 of tensors does not require grad" if it is the only term in the loss.

!!! warning "Costs of `create_graph=True`"
    Recording the backward pass doubles (or more) the memory held by the graph, and the backward graph keeps references to forward tensors, so `create_graph=True` also implies `retain_graph=True`. Calling `loss.backward(create_graph=True)` on an ordinary loss also creates a **reference cycle** between parameters and their `.grad` (which now has a `grad_fn` pointing back to the parameters); PyTorch warns about this. Prefer `torch.autograd.grad(..., create_graph=True)` for the inner derivative, and plain `backward()` for the outer one.

---

## 5.2 `torch.autograd.functional`: Jacobians, Hessians and products

For small and medium problems, `torch.autograd.functional` packages the loops of [Chapter 4](04-autograd-basics.md) into functions that take a Python function and its inputs:

| Function | Returns | Cost (reverse mode) |
|---|---|---|
| `vjp(f, x, v)` | $(f(x), \mathbf v^\top J)$ | 1 backward |
| `jvp(f, x, v)` | $(f(x), J\mathbf v)$ | 2 backward (double-vjp trick) |
| `jacobian(f, x)` | $J$, shape `out.shape + in.shape` | $m$ backwards, or vectorized |
| `hessian(f, x)` | $\nabla^2f$, shape `in.shape + in.shape` | $n$ HVPs, or vectorized |
| `hvp(f, x, v)` / `vhp(f, x, v)` | $(f(x), H\mathbf v)$ / $(f(x),\mathbf v^\top H)$ | double backward |

All accept `create_graph` (to differentiate the result further) and `strict`. `jacobian` and `hessian` take `vectorize=True`, which uses `vmap` internally to batch the backward passes instead of looping in Python, and `strategy="forward-mode"` (with `vectorize=True`) to build Jacobians column by column with forward-mode AD.

```python
import torch
from torch.autograd.functional import jacobian, hessian, vjp, jvp, hvp

def f(x):                                   # R^3 -> R^2
    return torch.stack([x[0] * x[1] * x[2], torch.sin(x[0]) + x[2] ** 2])

def scalar(x):                              # R^3 -> R
    return (x ** 3).sum() + x[0] * x[1]

x = torch.tensor([1.0, 2.0, 3.0])
J = jacobian(f, x)
print("J =\n", J)
print("J (vectorized) equal:", torch.allclose(J, jacobian(f, x, vectorize=True)))
print("J (forward-mode) equal:", torch.allclose(J, jacobian(f, x, vectorize=True, strategy="forward-mode")))

H = hessian(scalar, x)
print("H =\n", H)
_, vJ = vjp(f, x, torch.tensor([1.0, 0.0]))
_, Jv = jvp(f, x, torch.tensor([0.0, 0.0, 1.0]))
_, Hv = hvp(scalar, x, torch.tensor([1.0, 0.0, 0.0]))
print("v^T J:", vJ, " J v:", Jv, " H v:", Hv)
```

**What you should see.**

```text
J =
 tensor([[6.0000, 3.0000, 2.0000],
        [0.5403, 0.0000, 6.0000]])
J (vectorized) equal: True
J (forward-mode) equal: True
H =
 tensor([[ 6.,  1.,  0.],
        [ 1., 12.,  0.],
        [ 0.,  0., 18.]])
v^T J: tensor([6., 3., 2.])  J v: tensor([2., 6.])  H v: tensor([6., 1., 0.])
```

Check by hand: $\partial(x_0x_1x_2)/\partial\mathbf x=(x_1x_2,x_0x_2,x_0x_1)=(6,3,2)$; $\partial(\sin x_0+x_2^2)/\partial\mathbf x=(\cos1,0,2x_2)=(0.5403,0,6)$; the Hessian of $\sum x_i^3+x_0x_1$ is $\operatorname{diag}(6x_i)$ plus 1 in the $(0,1)$ and $(1,0)$ entries. $\mathbf e_0^\top J$ is the first row, $J\mathbf e_2$ the third column, $H\mathbf e_0$ the first column.

!!! tip "Shapes of Jacobians of tensors"
    For `f` mapping a tensor of shape `(a, b)` to shape `(c,)`, `jacobian` returns shape `(c, a, b)`: output dimensions first, then input dimensions. With several inputs (a tuple), it returns a tuple of Jacobians, one per input. Reshape to `(c, a*b)` if you want the matrix.

---

## 5.3 Forward-mode AD

Reverse mode gives rows of the Jacobian; **forward mode** gives columns: it propagates a *tangent* $\dot{\mathbf x}$ alongside every value, so that each intermediate carries a pair $(z,\dot z)$ with $\dot z = J_z\dot{\mathbf x}$. Algebraically this is arithmetic with **dual numbers** $a+b\varepsilon$, $\varepsilon^2=0$:
$$
f(a+b\varepsilon)=f(a)+f'(a)\,b\,\varepsilon .
$$
Forward mode needs no stored intermediates (each tangent is consumed immediately), so its memory overhead is a constant factor, and one pass costs about as much as the function itself.

PyTorch exposes forward mode through `torch.autograd.forward_ad`:

```python
import torch
import torch.autograd.forward_ad as fwAD

x = torch.tensor([1.0, 2.0, 3.0])
tangent = torch.tensor([1.0, 0.0, 0.0])          # direction e_0

with fwAD.dual_level():
    dual_x = fwAD.make_dual(x, tangent)
    y = torch.stack([dual_x[0] * dual_x[1] * dual_x[2], torch.sin(dual_x[0]) + dual_x[2] ** 2])
    primal, jvp = fwAD.unpack_dual(y)
print("f(x):", primal, " J e0:", jvp)
```

**What you should see.** `f(x): tensor([6.0000, 9.8415])  J e0: tensor([6.0000, 0.5403])` — the value $(x_0x_1x_2,\ \sin x_0+x_2^2)=(6,\ 0.8415+9)$ and the first column of the Jacobian computed in Section 5.2, obtained in a single forward pass without any graph. Ordinary (non-dual) tensors mix freely with duals; their tangent counts as zero.

When is forward mode the right choice?

* Few inputs, many outputs (a sensitivity of a whole field with respect to one or a few parameters).
* Jacobian–vector products inside iterative solvers (Newton–Krylov), and directional derivatives.
* Forward-over-reverse Hessian–vector products: the JVP of the gradient, which avoids storing the backward graph twice and is usually the fastest HVP (`torch.func` makes it a one-liner, Section 5.6).

!!! note "Coverage"
    Not every operator has a forward-mode formula yet (most common ones do). An operator without one raises a `NotImplementedError` mentioning forward AD. Custom `autograd.Function`s get forward mode by implementing a `jvp` static method (Section 5.8).

---

## 5.4 `torch.func`: composable function transforms

`torch.func` (formerly the separate *functorch* library) brings JAX-style **function transforms** to PyTorch. A transform takes a Python function and returns a new function:

| Transform | Input → output |
|---|---|
| `grad(f)` | scalar `f(x)` → function returning $\nabla f(x)$ |
| `grad_and_value(f)` | → function returning $(\nabla f(x), f(x))$ |
| `vjp(f, x)` | → $(f(x),$ `vjp_fn`$)$, with `vjp_fn(v)` $=\mathbf v^\top J$ |
| `jvp(f, (x,), (v,))` | → $(f(x), J\mathbf v)$ (forward mode) |
| `linearize(f, x)` | → $(f(x),$ `jvp_fn`$)$ for repeated JVPs at the same point |
| `jacrev(f)`, `jacfwd(f)` | → function returning the Jacobian (reverse / forward mode) |
| `hessian(f)` | → function returning the Hessian (forward-over-reverse) |
| `vmap(f)` | → function vectorized over a batch dimension |
| `functional_call(module, params, args)` | call an `nn.Module` with explicit parameters |

The key property is **composability**: `vmap(grad(f))` gives per-example gradients, `jacfwd(jacrev(f))` a Hessian, `vmap(jacrev(f))` batched Jacobians, `grad(grad(f))` a second derivative — each transform treats the function produced by another as an ordinary function.

Transforms work on **pure functions of tensors**: they do not read `.grad`, they do not need `requires_grad=True` on inputs, and the function should not have side effects (printing is fine; mutating global state or calling `.backward()` inside is not).

```python
import torch
from torch.func import grad, grad_and_value

def f(x):
    return torch.sin(x) * x ** 2           # scalar input -> scalar output

x = torch.tensor(1.0)                      # note: no requires_grad needed
df = grad(f)
d2f = grad(grad(f))
print("f'(1)  =", round(df(x).item(), 6), " expected", round((torch.cos(x) * x**2 + 2 * x * torch.sin(x)).item(), 6))
print("f''(1) =", round(d2f(x).item(), 6),
      " expected", round((-torch.sin(x) * x**2 + 4 * x * torch.cos(x) + 2 * torch.sin(x)).item(), 6))

def loss(w, b, x, y):
    pred = x @ w + b
    mse = ((pred - y) ** 2).mean()
    return mse, {"pred_mean": pred.mean()}           # (output, auxiliary)

torch.manual_seed(0)
w, b = torch.randn(3), torch.tensor(0.0)
x, y = torch.randn(10, 3), torch.randn(10)
(gw, gb), (val, aux) = grad_and_value(loss, argnums=(0, 1), has_aux=True)(w, b, x, y)
print("grad shapes:", tuple(gw.shape), tuple(gb.shape), " loss:", round(val.item(), 4), " aux:", round(aux["pred_mean"].item(), 4))
```

**What you should see.** `f'(1)  = 2.223244  expected 2.223244` and `f''(1) = 3.00268  expected 3.00268`, then `grad shapes: (3,) ()  loss: 7.3889  aux: 0.3381`. Three API details:

* `argnums` selects which positional arguments to differentiate (default `0`); with a tuple, the result is a tuple of gradients.
* `has_aux=True` lets the function return `(output, aux)`; only `output` is differentiated and `aux` is passed through — the standard way to return logging values without differentiating them.
* `grad` requires a **0-dimensional** output. It is stricter than `backward()`, which accepts any one-element tensor: a loss of shape `(1,)` makes `grad` raise *"Expected f(\*args) to return a scalar Tensor, got tensor with 1 dims"*, with a hint to use `vjp` or `jacrev` instead. Use `.sum()`, `.mean()` or `.squeeze()`.

!!! warning "Do not mix `.backward()` with transforms"
    Inside a function given to `grad` or `vmap`, use only functional operations. Calling `.backward()`, reading `.grad`, or relying on `requires_grad` inside the transformed function either raises or silently computes the wrong thing. Conversely, outside transforms, the usual `nn.Module` + `optimizer` workflow is unchanged; you can mix both styles at the boundary (for example compute per-example gradients with `torch.func` and then set `p.grad` yourself).

---

## 5.5 `vmap`: automatic vectorization

`vmap(f)` takes a function written for **one** example and returns a function that processes a **batch**, as if you had looped over the batch dimension and stacked the results — but without the Python loop: each operation inside `f` is replaced by its batched version ("batching rules"). It is the PyTorch counterpart of JAX's `vmap`.

```python
import torch
from torch.func import vmap

torch.manual_seed(0)
def dot(a, b):                   # written for single vectors
    return (a * b).sum()

A = torch.randn(5, 3)
B = torch.randn(5, 3)
looped = torch.stack([dot(a, b) for a, b in zip(A, B)])
batched = vmap(dot)(A, B)
print(batched.shape, torch.allclose(looped, batched))

# in_dims: map over dim 0 of A, broadcast the same w to every example
w = torch.randn(3)
print(vmap(dot, in_dims=(0, None))(A, w).shape)

# map over dim 1 instead, and put the batch dim last in the output
M = torch.randn(3, 7)
out = vmap(lambda col: col * 2, in_dims=1, out_dims=1)(M)
print(out.shape, torch.equal(out, M * 2))
```

**What you should see.** `torch.Size([5]) True`, then `torch.Size([5])`, then `torch.Size([3, 7]) True`.

* `in_dims` says, per argument, which dimension is the batch dimension, or `None` for "do not map, give every example the same value". Nested structures (tuples, dicts) of tensors are supported with matching nested `in_dims`.
* `out_dims` says where the batch dimension goes in each output.
* Inside `f`, the mapped tensor **does not have** the batch dimension: `a.shape` is `(3,)` in `dot`. That is the whole point — you write the per-example code.

### What `vmap` can and cannot do

* Python control flow that depends on tensor **values** cannot be vectorized (each example might take a different branch). `if x.sum() > 0:` inside `vmap` raises an error about data-dependent control flow; rewrite it with `torch.where`.
* `.item()` and in-place operations that would write a batched value into an unbatched tensor raise.
* Random operations need `randomness="different"` (each example gets its own random numbers) or `"same"`; the default `"error"` raises so you decide consciously.
* `chunk_size=k` processes the batch in chunks of `k`, trading speed for peak memory.
* Most `torch` operators have batching rules; for the rest, `vmap` falls back to a slow loop with a performance warning.

```python
import torch
from torch.func import vmap

torch.manual_seed(0)
x = torch.randn(4, 3)

def bad(v):
    return v * 2 if v.sum() > 0 else -v          # data-dependent branch

try:
    vmap(bad)(x)
except RuntimeError as err:
    print("RuntimeError:", str(err)[:70], "...")

def good(v):
    return torch.where(v.sum() > 0, v * 2, -v)   # both branches, then select
print(torch.allclose(vmap(good)(x), torch.stack([bad(v) for v in x])))

def noisy(v):
    return v + torch.randn(())
try:
    vmap(noisy)(x)
except RuntimeError as err:
    print("RuntimeError:", str(err)[:60], "...")
out = vmap(noisy, randomness="different")(x)
print("different noise per row:", (out - x)[:, 0].unique().numel() == 4)
```

**What you should see.**

```text
RuntimeError: vmap: It looks like you're attempting to use a Tensor in some data-dep ...
True
RuntimeError: vmap: called random operation while in randomness error mode ...
different noise per row: True
```

!!! tip "How `vmap` works"
    Under the hood each mapped tensor is wrapped in a `BatchedTensor` that remembers which physical dimension is the batch. Every operator call is intercepted and dispatched to a batching rule that operates on the full physical tensor (for example `sum(dim=0)` on a batched tensor becomes `sum(dim=1)` on the physical one). No Python loop runs, so `vmap` is usually as fast as hand-batched code.

---

## 5.6 Jacobians and Hessians with `torch.func`

`torch.func.jacrev(f)` builds the Jacobian row by row with reverse mode, but vectorized with `vmap` over the cotangent vectors (one batched backward pass instead of $m$ separate ones). `jacfwd(f)` builds it column by column with forward mode, vectorized over tangents. `hessian(f)` is `jacfwd(jacrev(f))` — forward-over-reverse, usually the most efficient combination.

**Choosing a mode.** For $f:\mathbb R^n\to\mathbb R^m$:

* $m\ll n$ (wide Jacobian, e.g. gradients of a few losses): `jacrev`.
* $m\gg n$ (tall Jacobian, few inputs): `jacfwd`.
* Hessians of scalar functions: `hessian` (= `jacfwd(jacrev)`).

```python
import torch
from torch.func import jacrev, jacfwd, hessian, jvp, vjp, linearize

def f(x):                                   # R^3 -> R^2
    return torch.stack([x[0] * x[1] * x[2], torch.sin(x[0]) + x[2] ** 2])

x = torch.tensor([1.0, 2.0, 3.0])
Jr, Jf = jacrev(f)(x), jacfwd(f)(x)
print("jacrev == jacfwd:", torch.allclose(Jr, Jf), tuple(Jr.shape))

def energy(x):
    return (x ** 3).sum() + x[0] * x[1]
print("hessian diag:", torch.diagonal(hessian(energy)(x)))

out, jv = jvp(f, (x,), (torch.tensor([0.0, 0.0, 1.0]),))      # J v  (forward mode)
out, vjp_fn = vjp(f, x)                                         # reverse mode
(vj,) = vjp_fn(torch.tensor([1.0, 0.0]))                        # v^T J
print("J v:", jv, " v^T J:", vj)

out, jvp_fn = linearize(f, x)                                    # reuse the linearization
print("linearize:", jvp_fn(torch.tensor([1.0, 0.0, 0.0])))

# argnums: Jacobian with respect to the second argument
g = lambda a, b: a * b.sum()
print(jacrev(g, argnums=1)(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0])))
```

**What you should see.**

```text
jacrev == jacfwd: True (2, 3)
hessian diag: tensor([ 6., 12., 18.])
J v: tensor([2., 6.])  v^T J: tensor([6., 3., 2.])
linearize: tensor([6.0000, 0.5403])
tensor([[1., 1., 1.],
        [2., 2., 2.]])
```

All the numbers agree with the `torch.autograd.functional` results of Section 5.2. In the last line, $\partial(a_i\sum_j b_j)/\partial b_k=a_i$, giving a `(2, 3)` Jacobian whose rows are constant.

### Batched Jacobians: composing with `vmap`

A common need is the Jacobian of a per-example function at many points — for example the Jacobian of a neural field $u_\theta(\mathbf x)$ at every collocation point, or forces at every configuration. Composing `vmap(jacrev(f))` does it in one vectorized call:

```python
import torch
from torch.func import vmap, jacrev, hessian

torch.manual_seed(0)
W1, W2 = torch.randn(16, 2), torch.randn(1, 16)

def u(x):                         # a tiny "neural field" R^2 -> R
    return (W2 @ torch.tanh(W1 @ x)).squeeze()

pts = torch.randn(100, 2)
grads = vmap(jacrev(u))(pts)                     # (100, 2): grad u at each point
lap = vmap(lambda p: torch.trace(hessian(u)(p)))(pts)   # Laplacian at each point
print(grads.shape, lap.shape)

# check one point against plain autograd
p = pts[0].clone().requires_grad_()
(g,) = torch.autograd.grad(u(p), p, create_graph=True)
lap0 = sum(torch.autograd.grad(g[i], p, retain_graph=True)[0][i] for i in range(2))
print(torch.allclose(grads[0], g.detach()), torch.allclose(lap[0], lap0.detach(), atol=1e-5))
```

**What you should see.** `torch.Size([100, 2]) torch.Size([100])` and `True True`. The Laplacian $\nabla^2u=\operatorname{tr}\nabla\nabla u$ at 100 points is exactly what a physics-informed loss for the Poisson equation needs ([Chapter 27](27-physics-informed-operators.md)); with `torch.func` it is one line.

!!! note "`torch.func` versus `torch.autograd.functional`"
    Both compute the same quantities. `torch.autograd.functional` runs on top of the ordinary autograd engine (needs no special support, and works with any operator), while `torch.func` transforms are composable with `vmap` and with each other, and are usually faster for Jacobians and Hessians. New code should prefer `torch.func`.

---

## 5.7 `functional_call`, per-example gradients and model ensembles

`torch.func` transforms differentiate **function arguments**, but an `nn.Module` keeps its parameters inside itself. `torch.func.functional_call(module, params_and_buffers, args)` bridges the gap: it runs the module's `forward` with the parameters **replaced** by the tensors you pass in a dictionary, without modifying the module. The module becomes a pure function of its parameters.

### Per-example gradients

A minibatch loss gives the **sum** of per-example gradients; the individual ones are lost ([Chapter 4](04-autograd-basics.md), Exercise 4.15). With `functional_call`, `grad` and `vmap`, per-example gradients take three lines and run as fast as one batched backward pass:

```python
import torch
from torch import nn
from torch.func import functional_call, grad, vmap

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
params = {k: v.detach() for k, v in model.named_parameters()}

X, Y = torch.randn(32, 4), torch.randn(32, 1)

def loss_one(params, x, y):                       # loss for ONE example
    pred = functional_call(model, params, (x.unsqueeze(0),))
    return ((pred - y.unsqueeze(0)) ** 2).mean()

per_ex = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, X, Y)
print({k: tuple(v.shape) for k, v in per_ex.items()})

# check: the mean of per-example grads equals the batch gradient
model.zero_grad()
((model(X) - Y) ** 2).mean().backward()
print(all(torch.allclose(per_ex[k].mean(0), p.grad, atol=1e-6) for k, p in model.named_parameters()))
```

**What you should see.**

```text
{'0.weight': (32, 8, 4), '0.bias': (32, 8), '2.weight': (32, 1, 8), '2.bias': (32, 1)}
True
```

Each parameter's gradient gained a leading batch dimension of 32. Per-example gradients are the core of DP-SGD (clip each example's gradient, then add noise), of gradient-noise and influence diagnostics, and of methods that need the empirical Fisher matrix ([Chapter 30](30-uncertainty-bayesian.md)). `in_dims=(None, 0, 0)` means: same parameters for every example, map over dim 0 of `X` and `Y`.

!!! warning "Batch norm and per-example functions"
    Inside `vmap`, a module sees **one example at a time**. Layers that mix examples (batch norm in training mode) cannot be expressed per example; `vmap` raises. Use evaluation mode, group/layer norm, or `torch.func.replace_all_batch_norm_modules_` to switch batch norm to not track running statistics.

### Ensembles: `stack_module_state` + `vmap`

Training $K$ small models (an ensemble for uncertainty, [Chapter 30](30-uncertainty-bayesian.md), or $K$ hyperparameter settings) one after the other wastes the parallelism of the hardware. `torch.func.stack_module_state` stacks the parameters of $K$ identical-architecture models into tensors with a leading dimension $K$, and `vmap` over that dimension evaluates all models at once:

```python
import copy
import torch
from torch import nn
from torch.func import stack_module_state, functional_call, vmap

torch.manual_seed(0)
K = 5
models = [nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1)) for _ in range(K)]
params, buffers = stack_module_state(models)            # each param: (K, ...)
base = copy.deepcopy(models[0]).to("meta")              # architecture only, no storage

def run(p, b, x):
    return functional_call(base, (p, b), (x,))

x = torch.randn(10, 3)
out = vmap(run, in_dims=(0, 0, None))(params, buffers, x)     # same x for all models
print(out.shape)
print(torch.allclose(out[2], models[2](x), atol=1e-6))
print("stacked params require grad:", params["0.weight"].requires_grad, tuple(params["0.weight"].shape))
```

**What you should see.** `torch.Size([5, 10, 1])`, `True`, and `stacked params require grad: True (5, 16, 3)`. The stacked parameters are new leaf tensors (`stack_module_state` copies them), so you train them directly with an optimizer over `params.values()`. The "meta" device copy carries the architecture without allocating memory; `functional_call` supplies all real tensors.

---

## 5.8 Custom `torch.autograd.Function`

Sometimes the backward pass that autograd would derive is not the one you want:

* the operation is implemented outside PyTorch (NumPy, SciPy, a C library, a simulator) and autograd cannot see inside it;
* the automatic backward is numerically unstable or wasteful, and you know a better formula;
* you want a deliberately "wrong" gradient: straight-through estimators, gradient reversal, gradient clipping inside the graph;
* you want to save memory by recomputing instead of saving, or save something cleverer than autograd would.

A custom operation is a subclass of `torch.autograd.Function` with **static** methods. The modern (PyTorch 2.x) form separates `forward` from `setup_context`, which is required for compatibility with `torch.func` transforms:

```python
import torch

class MyExp(torch.autograd.Function):
    @staticmethod
    def forward(x):                         # pure computation, no ctx
        return torch.exp(x)

    @staticmethod
    def setup_context(ctx, inputs, output):  # decide what to save
        ctx.save_for_backward(output)        # exp' = exp: save the OUTPUT

    @staticmethod
    def backward(ctx, grad_out):             # one grad per output in, one per input out
        (y,) = ctx.saved_tensors
        return grad_out * y

x = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
y = MyExp.apply(x)                           # always call .apply, never forward directly
y.sum().backward()
print(y.grad_fn.__class__.__name__, x.grad)
print(torch.autograd.gradcheck(MyExp.apply, (torch.randn(4, dtype=torch.float64, requires_grad=True),)))
```

**What you should see.** `MyExpBackward tensor([1.0000, 2.7183, 7.3891])` and `True`. The node is named after the class, and `gradcheck` (Section 5.9) confirms the backward formula against finite differences.

The rules of the protocol:

1. `forward` receives the inputs (tensors and any other Python objects) and returns one tensor or a tuple of tensors. It runs **without** recording a graph (in "no-grad" mode internally), so whatever happens inside is invisible to autograd.
2. `setup_context(ctx, inputs, output)` stores what `backward` needs. Tensors go through `ctx.save_for_backward(*tensors)` (which checks versions for in-place corruption, exactly like built-in nodes); non-tensor values go directly on `ctx` (`ctx.dim = dim`).
3. `backward(ctx, *grad_outputs)` receives one gradient per output and returns **one gradient per input of `forward`**, in order. Return `None` for inputs that are not tensors or do not need gradients.
4. `ctx.needs_input_grad` is a tuple of booleans, one per input, telling you which gradients are actually needed, so you can skip expensive work.
5. The older single-method style `forward(ctx, x)` (saving inside `forward`) still works with ordinary autograd, but not with `torch.func` transforms.

### A complete example with several inputs and non-tensor arguments

A scaled softplus $y=\frac1\beta\log(1+e^{\beta x})$ with a numerically stable implementation, a non-tensor argument `beta`, and a learnable shift `s`:

$$
y=\tfrac1\beta\operatorname{softplus}(\beta(x-s)),\qquad \frac{\partial y}{\partial x}=\sigma(\beta(x-s)),\qquad\frac{\partial y}{\partial s}=-\sigma(\beta(x-s)).
$$

```python
import torch
import torch.nn.functional as F

class ShiftedSoftplus(torch.autograd.Function):
    @staticmethod
    def forward(x, s, beta):
        return F.softplus(beta * (x - s)) / beta

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, s, beta = inputs
        ctx.save_for_backward(x, s)
        ctx.beta = beta                               # a Python float: store on ctx

    @staticmethod
    def backward(ctx, grad_out):
        x, s = ctx.saved_tensors
        sig = torch.sigmoid(ctx.beta * (x - s))
        gx = grad_out * sig if ctx.needs_input_grad[0] else None
        gs = None
        if ctx.needs_input_grad[1]:
            gs = -(grad_out * sig).sum().reshape(s.shape)  # s was broadcast: reduce
        return gx, gs, None                           # no gradient for beta

x = torch.linspace(-3, 3, 7, dtype=torch.float64, requires_grad=True)
s = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
print(torch.autograd.gradcheck(lambda x, s: ShiftedSoftplus.apply(x, s, 2.0), (x, s)))

x2 = torch.randn(5, dtype=torch.float64)                       # data: no grad
y = ShiftedSoftplus.apply(x2, s, 2.0)
y.sum().backward()
print("s.grad:", round(s.grad.item(), 4), " needs grad for x? -> x2.grad is", x2.grad)
```

**What you should see.** `True` from `gradcheck`, then `s.grad: -2.6174  needs grad for x? -> x2.grad is None`. The gradient with respect to the shift is negative (shifting the softplus to the right lowers it everywhere), and `x2.grad` stays `None`. Because `x2` does not require grad, `ctx.needs_input_grad[0]` was `False` and the gradient for `x` was never computed. Note how the gradient of the broadcast scalar `s` is **reduced** to `s.shape`, the VJP of broadcasting ([Chapter 4](04-autograd-basics.md)). If you forget, the engine rescues you only partly: it sums a returned gradient whose shape is broadcast-compatible with the input (`sum_to`), but raises for any other shape mismatch (Exercise 5.9). Reducing explicitly is clearer and also correct for `torch.func` transforms.

### Gradient reversal and gradient clipping as functions

Two classic "wrong gradient" layers. Gradient reversal (domain-adversarial training) is the identity in the forward pass and multiplies the gradient by $-\lambda$ in the backward pass; a gradient clamp is the identity forward and clamps the gradient backward.

```python
import torch

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(x, lam):
        return x.view_as(x)                 # identity (a view, so it is a new tensor object)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.lam = inputs[1]

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None

class GradClamp(torch.autograd.Function):
    @staticmethod
    def forward(x, bound):
        return x.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.bound = inputs[1]

    @staticmethod
    def backward(ctx, g):
        return g.clamp(-ctx.bound, ctx.bound), None

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
(GradReverse.apply(x, 0.5) * 4).sum().backward()
print("reversed:", x.grad)
x.grad = None
(GradClamp.apply(x, 1.0) * torch.tensor([0.5, 3.0, -7.0])).sum().backward()
print("clamped :", x.grad)
```

**What you should see.** `reversed: tensor([-2., -2., -2.])` (the gradient $4$ times $-0.5$) and `clamped : tensor([ 0.5000,  1.0000, -1.0000])`.

### Non-differentiable outputs, materialized gradients and in-place functions

* `ctx.mark_non_differentiable(*outputs)` declares outputs (such as integer indices returned alongside values) that should not require grad; their incoming gradient in `backward` is then zeros or `None`.
* `ctx.set_materialize_grads(False)` lets `backward` receive `None` instead of zero tensors for outputs that were not used — saves allocations when a function has many outputs.
* `ctx.mark_dirty(*tensors)` must be called if `forward` modifies an input **in place** (and returns it), so that autograd updates its version and history.

```python
import torch

class SortWithIndex(torch.autograd.Function):
    @staticmethod
    def forward(x):
        vals, idx = torch.sort(x)
        return vals, idx

    @staticmethod
    def setup_context(ctx, inputs, output):
        vals, idx = output
        ctx.mark_non_differentiable(idx)
        ctx.save_for_backward(idx)
        ctx.n = inputs[0].numel()

    @staticmethod
    def backward(ctx, g_vals, g_idx):           # g_idx is ignored
        (idx,) = ctx.saved_tensors
        g = torch.zeros(ctx.n, dtype=g_vals.dtype)
        g[idx] = g_vals                           # route gradients back through the permutation
        return g

x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
vals, idx = SortWithIndex.apply(x)
print(vals.requires_grad, idx.requires_grad, idx.dtype)
(vals * torch.tensor([1.0, 10.0, 100.0])).sum().backward()
print(x.grad)
```

**What you should see.** `True False torch.int64` and `tensor([100.,   1.,  10.])`: the smallest value (`x[1]`) is weighted by 1, the middle (`x[2]`) by 10, the largest (`x[0]`) by 100.

### Double backward and `once_differentiable`

If `backward` is written with differentiable PyTorch operations, autograd records it when `create_graph=True`, and the custom function supports second derivatives automatically. If your `backward` cannot be differentiated (it calls NumPy, or you have not thought about it), decorate it with `@torch.autograd.function.once_differentiable`: a second differentiation then raises a clear error instead of silently returning a wrong result.

```python
import numpy as np
import torch
from torch.autograd.function import once_differentiable

class Cube(torch.autograd.Function):              # backward uses torch ops: twice differentiable
    @staticmethod
    def forward(x):
        return x ** 3
    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * 3 * x ** 2

class CubeNumpy(torch.autograd.Function):         # backward leaves PyTorch: only once differentiable
    @staticmethod
    def forward(x):
        return x ** 3
    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.from_numpy(np.asarray(3 * x.detach().numpy() ** 2))

x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
(d1,) = torch.autograd.grad(Cube.apply(x), x, create_graph=True)
(d2,) = torch.autograd.grad(d1, x)
print("Cube: f' =", d1.item(), " f'' =", d2.item())
print("gradgradcheck:", torch.autograd.gradgradcheck(Cube.apply, (torch.randn(3, dtype=torch.float64, requires_grad=True),)))

y = CubeNumpy.apply(x)
(d1n,) = torch.autograd.grad(y ** 2, x, create_graph=True)   # d(x^6)/dx, through CubeNumpy
print("CubeNumpy: f' =", d1n.item(), " grad_fn:", type(d1n.grad_fn).__name__)
try:
    d1n.backward()                                         # second derivative
except RuntimeError as err:
    print("RuntimeError:", err)
```

**What you should see.** `Cube: f' = 12.0  f'' = 12.0`, `gradgradcheck: True`, then `CubeNumpy: f' = 192.0  grad_fn: Error` ($d(x^6)/dx=6x^5=192$ is correct) and `RuntimeError: trying to differentiate twice a function that was marked with @once_differentiable`. Because the incoming gradient $2y$ requires grad, PyTorch attached an `Error` node instead of a real backward graph; it raises only if someone actually tries to differentiate again. (If nothing upstream requires grad, the first derivative simply comes back as a constant.)

### Forward mode and `vmap` for custom functions

* Implement `@staticmethod def jvp(ctx, *tangents)` to support forward-mode AD (`torch.func.jvp`, `jacfwd`). Values needed there are stored on `ctx` in `setup_context` (e.g. `ctx.save_for_forward(...)`).
* Set the class attribute `generate_vmap_rule = True` to let `vmap` batch the function automatically (works when `forward`/`backward` use only PyTorch operations and `setup_context` is separate), or write a `vmap` static method by hand.

```python
import torch
from torch.func import vmap, grad, jacfwd

class Square(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(x):
        return x ** 2

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return 2 * x * g

    @staticmethod
    def jvp(ctx, x_t):
        (x,) = ctx.saved_tensors
        return 2 * x * x_t

xs = torch.tensor([1.0, 2.0, 3.0])
print("vmap(grad):", vmap(grad(lambda x: Square.apply(x)))(xs))
print("jacfwd    :", jacfwd(Square.apply)(xs))
```

**What you should see.** `vmap(grad): tensor([2., 4., 6.])` and a diagonal Jacobian `diag(2, 4, 6)` from forward mode.

!!! warning "Common mistakes in custom Functions"
    * Calling `MyFn.forward(...)` instead of `MyFn.apply(...)`: your `backward` is silently bypassed. The body of `forward` then runs as ordinary code in grad mode, so autograd records its internal operations (if they are differentiable) or the gradient stops (if they are not, e.g. NumPy calls) — either way, not what you wrote.
    * Returning the wrong **number** of gradients from `backward` (one per `forward` input, including non-tensors as `None`).
    * Returning a gradient of the wrong **shape**: the engine sums broadcast-compatible gradients for you but raises on other mismatches; reduce over broadcast dimensions yourself.
    * Saving tensors as `ctx.x = x` instead of `save_for_backward`: you lose in-place checks and can create reference cycles that leak memory. (Inputs and outputs must go through `save_for_backward`; intermediate tensors created in `forward` may be stored on `ctx` in the single-method style.)
    * Modifying an input in place inside `forward` without `ctx.mark_dirty(x)`: autograd's record of that tensor's history and version is then wrong. Simple cases may even give the right numbers, which makes the bug hard to find. (Returning an input unchanged, `return x`, is handled: PyTorch returns a new alias, but `x.view_as(x)` makes the intent explicit.)

---

## 5.9 Testing gradients: `gradcheck` and `gradgradcheck`

`torch.autograd.gradcheck(fn, inputs)` compares the analytic Jacobian produced by your backward pass with a numerical Jacobian obtained by central finite differences, for every input that requires grad, and returns `True` or raises with a detailed report. `gradgradcheck` does the same for the second derivatives (it checks the backward of the backward).

Its defaults are `eps=1e-6`, `atol=1e-5`, `rtol=1e-3`. They only make sense in **float64**: in float32 the finite differences themselves have errors around $\varepsilon_{32}/h\approx0.1$, so `gradcheck` fails even for correct code (PyTorch warns when inputs are not double precision).

```python
import torch

class BuggySigmoid(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return torch.sigmoid(x)
    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)
    @staticmethod
    def backward(ctx, g):
        (s,) = ctx.saved_tensors
        return g * s * (1 + s)                 # BUG: should be s * (1 - s)

torch.manual_seed(0)
x64 = torch.randn(4, dtype=torch.float64, requires_grad=True)
try:
    torch.autograd.gradcheck(BuggySigmoid.apply, (x64,))
except Exception as err:
    print(type(err).__name__, "->", str(err).splitlines()[0])

# A correct function in float32 can still fail gradcheck
x32 = torch.randn(4, dtype=torch.float32, requires_grad=True)
ok32 = torch.autograd.gradcheck(torch.sigmoid, (x32,), raise_exception=False)
ok64 = torch.autograd.gradcheck(torch.sigmoid, (x64,))
print("sigmoid float32:", ok32, " float64:", ok64)
```

**What you should see.** `GradcheckError -> Jacobian mismatch for output 0 with respect to input 0,` for the buggy function (the full message prints both the numerical and the analytical Jacobian), then `sigmoid float32: False  float64: True` (with a warning about non-double inputs).

Practical advice:

* Test with **small** random inputs (a few elements) in float64; `gradcheck` costs one forward pass per input element.
* Avoid inputs at kinks (`relu` at 0, `abs` at 0): finite differences straddle the kink and disagree with the subgradient.
* `fast_mode=True` checks a random projection $\mathbf u^\top J\mathbf v$ instead of the full Jacobian, which is much cheaper for large inputs.
* For complex functions, `gradcheck` checks the conjugate Wirtinger derivatives ([Chapter 6](06-numerics-linalg.md)).
* Run `gradcheck` in a unit test for every custom `Function`, custom operator ([Chapter 25](25-custom-ops-extensions.md)) and hand-written backward in your codebase ([Chapter 31](31-research-engineering.md)).

---

## 5.10 Trading compute for memory: checkpointing and saved-tensor hooks

### Activation checkpointing

Reverse mode stores activations for the backward pass ([Chapter 4](04-autograd-basics.md)). **Activation checkpointing** (also "gradient checkpointing" or rematerialization) stores only the **inputs** of selected segments, discards everything computed inside them, and recomputes the segment's forward pass during the backward pass. For a chain of $L$ layers split into $\sqrt L$ segments, memory drops from $O(L)$ to $O(\sqrt L)$ at the cost of roughly one extra forward pass (about 30% more compute).

`torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)` wraps one segment. Always pass `use_reentrant=False` explicitly: it is the recommended implementation (it supports `autograd.grad`, keyword arguments, inputs that do not require grad and nested checkpoints), and PyTorch warns if you omit the argument.

We can **measure** what autograd saves with `torch.autograd.graph.saved_tensors_hooks`, which calls a `pack` function whenever a tensor is saved for backward (and an `unpack` function when backward needs it):

```python
import torch
from torch.utils.checkpoint import checkpoint

torch.manual_seed(0)
layers = [torch.nn.Linear(256, 256) for _ in range(8)]

def block(h, ls):
    for lin in ls:
        h = torch.tanh(lin(h))
    return h

def saved_bytes(fn):
    total = [0]
    def pack(t):
        total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, total[0]

x = torch.randn(512, 256, requires_grad=True)
out_plain, b_plain = saved_bytes(lambda: block(x, layers))
out_ckpt, b_ckpt = saved_bytes(lambda: checkpoint(block, x, layers, use_reentrant=False))
print(f"saved without checkpoint: {b_plain/2**20:.1f} MiB, with: {b_ckpt/2**20:.1f} MiB")

g_plain = torch.autograd.grad(out_plain.sum(), layers[0].weight)[0]
g_ckpt = torch.autograd.grad(out_ckpt.sum(), layers[0].weight)[0]
print("same gradient:", torch.allclose(g_plain, g_ckpt))
```

**What you should see.** `saved without checkpoint: 10.0 MiB, with: 0.5 MiB` and `same gradient: True`. Without checkpointing, each of the 8 layers saves its input and its `tanh` output (two $512\times256$ float32 tensors of 0.5 MiB each) plus its $256\times256$ weight (0.25 MiB): $8\times1.25=10$ MiB; with checkpointing, only the segment's input is saved during the forward pass. The recomputation happens inside the backward pass and gives bit-for-bit the same gradient.

Things to know:

* **Randomness.** A segment with dropout must produce the same mask when recomputed. `checkpoint` saves and restores the RNG state by default (`preserve_rng_state=True`), at a small cost; turn it off only for deterministic segments.
* **Side effects run twice.** Anything in the segment (printing, updating batch-norm running statistics, appending to a list) happens again during recomputation.
* **Granularity.** Checkpoint whole transformer blocks or residual stages, not single cheap ops. `torch.utils.checkpoint.checkpoint_sequential(modules, segments, input, use_reentrant=False)` splits an `nn.Sequential` into equal segments automatically.
* Performance-oriented memory planning (selective checkpointing, `torch.compile`'s automatic rematerialization, CPU offloading) is in [Chapter 23](23-performance.md).

### Saved-tensor hooks: offloading and compression

The same `saved_tensors_hooks(pack, unpack)` mechanism lets you change **how** saved tensors are stored: move them to CPU (`pack`) and back (`unpack`), compress them to lower precision, or write them to disk. PyTorch ships `torch.autograd.graph.save_on_cpu(pin_memory=True)` for offloading activations of a GPU model to host memory. Here is a lossy example that stores saved activations in bfloat16:

```python
import torch

torch.manual_seed(0)
W = torch.randn(64, 64, requires_grad=True)
x = torch.randn(32, 64)

def pack(t):
    return (t.dtype, t.to(torch.bfloat16))        # store compressed
def unpack(packed):
    dtype, t = packed
    return t.to(dtype)                            # restore for backward

def loss_fn():
    return torch.tanh(x @ W).pow(2).sum()

(g_exact,) = torch.autograd.grad(loss_fn(), W)
with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
    loss = loss_fn()
(g_bf16,) = torch.autograd.grad(loss, W)
rel = ((g_bf16 - g_exact).norm() / g_exact.norm()).item()
print(f"relative gradient error with bf16 activations: {rel:.1e}")
```

**What you should see.** `relative gradient error with bf16 activations: 1.1e-02`. bfloat16 keeps only 8 significant bits (relative rounding error up to $2^{-8}\approx4\times10^{-3}$ per element, [Chapter 6](06-numerics-linalg.md)), and the error is amplified through the `tanh` derivative $1-\tanh^2$ computed from the rounded output: halving activation memory costs about two significant digits in the gradient, which is often acceptable for training and never acceptable for `gradcheck`.

---

## 5.11 Implicit differentiation: linear solves and fixed points

Some outputs are defined **implicitly** — as the solution of an equation — and computed by an iterative algorithm: a fixed point of a layer (deep equilibrium models), the minimizer of an inner optimization, a self-consistent field, a steady state. Backpropagating through all solver iterations is expensive in memory and differentiates the *algorithm* rather than the *solution*. The implicit function theorem gives the derivative of the solution directly.

If $\mathbf z^\*$ satisfies $\mathbf z^\*=f(\mathbf z^\*,\boldsymbol\theta)$, differentiate both sides: $d\mathbf z^\*=J_z\,d\mathbf z^\*+J_\theta\,d\boldsymbol\theta$, so $\frac{d\mathbf z^\*}{d\boldsymbol\theta}=(I-J_z)^{-1}J_\theta$. For a scalar loss $\mathcal L(\mathbf z^\*)$, the VJP is computed by first solving the **adjoint** linear system
$$
\mathbf w^\top=\mathbf g^\top(I-J_z)^{-1}\quad\Longleftrightarrow\quad \mathbf w=J_z^\top\mathbf w+\mathbf g,\qquad\mathbf g=\nabla_{\mathbf z^\*}\mathcal L,
$$
and then $\nabla_{\boldsymbol\theta}\mathcal L=J_\theta^\top\mathbf w$. Both $J_z^\top\mathbf w$ and $J_\theta^\top\mathbf w$ are ordinary VJPs of $f$ at the solution, so the adjoint system can itself be solved by fixed-point iteration using autograd. Memory is independent of the number of forward iterations.

```python
import torch

torch.manual_seed(0)
n = 6
W = (0.3 * torch.randn(n, n, dtype=torch.float64) / n**0.5).requires_grad_()   # contraction
x = torch.randn(n, dtype=torch.float64, requires_grad=True)

def f(z, W, x):
    return torch.tanh(W @ z + x)

class FixedPoint(torch.autograd.Function):
    @staticmethod
    def forward(W, x):
        z = torch.zeros(n, dtype=torch.float64)
        for _ in range(200):                      # plain fixed-point iteration, no graph
            z = f(z, W, x)
        return z

    @staticmethod
    def setup_context(ctx, inputs, output):
        W, x = inputs
        ctx.save_for_backward(W, x, output)

    @staticmethod
    def backward(ctx, g):
        W, x, z = ctx.saved_tensors
        with torch.enable_grad():
            z = z.detach().requires_grad_()
            Wd, xd = W.detach().requires_grad_(), x.detach().requires_grad_()
            fz = f(z, Wd, xd)
            w = g.clone()
            for _ in range(200):                  # solve w = J_z^T w + g
                (Jt_w,) = torch.autograd.grad(fz, z, w, retain_graph=True)
                w = Jt_w + g
            gW, gx = torch.autograd.grad(fz, (Wd, xd), w)
        return gW, gx

z_star = FixedPoint.apply(W, x)
loss = (z_star ** 2).sum()
gW_impl, gx_impl = torch.autograd.grad(loss, (W, x))

# reference: unrolled backprop through all 200 iterations
z = torch.zeros(n, dtype=torch.float64)
for _ in range(200):
    z = f(z, W, x)
gW_unr, gx_unr = torch.autograd.grad((z ** 2).sum(), (W, x))
print("residual |z - f(z)|:", f"{(z_star - f(z_star, W, x)).abs().max().item():.1e}")
print("implicit == unrolled:", torch.allclose(gW_impl, gW_unr), torch.allclose(gx_impl, gx_unr))
```

**What you should see.** `residual |z - f(z)|: 0.0e+00` (the iteration has converged to machine precision) and `implicit == unrolled: True True`. For a converged fixed point the two gradients coincide, but the implicit version stores only $\mathbf z^\*$, whereas unrolling stores 200 iterations of activations. The same reasoning gives the gradient of a linear solve $A\mathbf x=\mathbf b$ — $\bar{\mathbf b}=A^{-\top}\bar{\mathbf x}$, $\bar A=-\bar{\mathbf b}\mathbf x^\top$ — which is exactly what `torch.linalg.solve`'s built-in backward does ([Chapter 6](06-numerics-linalg.md)), and the gradient of the minimizer of an inner optimization problem (differentiable optimization, meta-learning, bilevel problems).

---

## 5.12 Worked examples

### Worked example 5.1 — Newton's method with an exact Hessian

Gradient descent uses only first derivatives; Newton's method uses the Hessian, $\mathbf x\leftarrow\mathbf x-H^{-1}\nabla f$, and converges quadratically near a minimum. On the Rosenbrock function $f(x,y)=(1-x)^2+100(y-x^2)^2$, whose curved, narrow valley defeats plain gradient descent, `torch.func` gives both derivatives in two lines.

```python
import torch
from torch.func import grad, hessian

def rosen(p):
    x, y = p[0], p[1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

g_fn, H_fn = grad(rosen), hessian(rosen)

p = torch.tensor([-1.2, 1.0], dtype=torch.float64)
for it in range(8):
    p = p - torch.linalg.solve(H_fn(p), g_fn(p))
    print(f"newton {it}: f = {rosen(p).item():.3e}")

q = torch.tensor([-1.2, 1.0], dtype=torch.float64)
for it in range(2000):
    q = q - 1e-3 * g_fn(q)
print(f"gradient descent after 2000 steps: f = {rosen(q).item():.3e}, p = {q.numpy().round(3)}")
```

**What you should see.** The Newton sequence of $f$ values is `4.732e+00`, `1.412e+03`, `5.597e-02`, `3.132e-01`, `1.853e-11`, `3.433e-20`, `0.000e+00`, `0.000e+00`: pure Newton is not monotone far from the minimum (the second step overshoots badly, because the Hessian there is indefinite in the direction taken), but once it enters the quadratic region the number of correct digits doubles each step and it lands exactly on $(1,1)$. Meanwhile 2000 gradient-descent steps end at `f = 7.821e-02, p = [0.721 0.518]`, still crawling along the valley. Practical Newton methods add a line search or trust region to fix the early overshoot. The Hessian of a two-variable function is $2\times2$ and cheap; for $n$ variables it costs $n$ Hessian–vector products and $O(n^3)$ for the solve, which is why large-scale methods use Hessian-free Newton–CG with HVPs instead.

### Worked example 5.2 — Vibrational modes of a cluster from the Hessian

Near an equilibrium geometry $\mathbf r_0$, the energy is $E\approx E_0+\tfrac12\boldsymbol\delta^\top H\boldsymbol\delta$, and the equations of motion $m\ddot{\boldsymbol\delta}=-H\boldsymbol\delta$ give normal modes with frequencies $\omega_k=\sqrt{\lambda_k/m}$, where $\lambda_k$ are the eigenvalues of the Hessian $H=\nabla^2E(\mathbf r_0)$. We relax a 2D cluster of four Lennard-Jones atoms, compute its $8\times8$ Hessian by autograd, and check the expected zero modes: in 2D there are two translations and one rotation, so exactly 3 eigenvalues must vanish.

```python
import torch
from torch.func import grad, hessian

torch.manual_seed(0)
def lj(flat):
    pos = flat.view(-1, 2)
    n = pos.shape[0]
    i, j = torch.triu_indices(n, n, offset=1)
    r = torch.linalg.vector_norm(pos[i] - pos[j], dim=-1)
    sr6 = r ** -6
    return (4 * (sr6 ** 2 - sr6)).sum()

# start from a perturbed rhombus and relax with Newton steps on the gradient
a = 2 ** (1 / 6)
pos0 = torch.tensor([[0, 0], [a, 0], [a / 2, a * 3**0.5 / 2], [3 * a / 2, a * 3**0.5 / 2]], dtype=torch.float64)
x = (pos0 + 0.02 * torch.randn(4, 2, dtype=torch.float64)).flatten()
for _ in range(30):                                   # damped Newton with pseudo-inverse
    H = hessian(lj)(x)
    x = x - torch.linalg.pinv(H, hermitian=True, rtol=1e-8) @ grad(lj)(x)

print(f"energy {lj(x).item():.6f}, max |force| {grad(lj)(x).abs().max().item():.1e}")
evals = torch.linalg.eigvalsh(hessian(lj)(x))
print("Hessian eigenvalues:", [f"{v:.3f}" for v in evals.tolist()])
print("number of ~zero modes:", int((evals.abs() < 1e-6).sum()))
```

**What you should see.** `energy -5.073421, max |force| 1.4e-14` — five bonds near the pair minimum of $-1$ each, plus a small attractive contribution from the sixth, longer pair — then the eigenvalues `['-0.000', '0.000', '0.000', '55.430', '59.713', '119.381', '171.298', '178.118']` and `number of ~zero modes: 3`. Three eigenvalues vanish to round-off and five are positive (the vibrational modes). Positive non-zero eigenvalues confirm a true minimum (a saddle point would show a negative one); the three zero modes are the rigid-body motions, a sanity check that the energy is translation- and rotation-invariant. This is the "frozen-phonon" calculation of solid-state physics, done with autograd instead of finite displacements.

### Worked example 5.3 — Per-example gradient clipping (the core of DP-SGD)

Differentially private SGD bounds each example's influence by clipping **per-example** gradients to norm $C$ before averaging and adding Gaussian noise. With `vmap(grad(...))` this costs about as much as an ordinary step.

```python
import torch
from torch import nn
from torch.func import functional_call, grad, vmap

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
X = torch.randn(64, 10)
y = torch.randint(0, 2, (64,))
X[0] *= 50                                            # one outlier with a huge gradient

params = {k: v.detach() for k, v in model.named_parameters()}

def loss_one(p, x, t):
    logits = functional_call(model, p, (x.unsqueeze(0),))
    return nn.functional.cross_entropy(logits, t.unsqueeze(0))

per_ex = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, X, y)
norms = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in per_ex.values()))   # (64,)
C, sigma = 1.0, 0.5
scale = (C / (norms + 1e-12)).clamp(max=1.0)                                     # clip factor
private_grads = {k: (g * scale.view(-1, *[1] * (g.dim() - 1))).sum(0) / len(X)
                    + sigma * C / len(X) * torch.randn_like(g[0])
                 for k, g in per_ex.items()}

print(f"largest per-example norm: {norms.max().item():.1f} (example {norms.argmax().item()})")
print(f"median per-example norm : {norms.median().item():.2f}")
clipped = torch.sqrt(sum((g * scale.view(-1, *[1] * (g.dim() - 1))).flatten(1).pow(2).sum(1) for g in per_ex.values()))
print("all clipped norms <= C:", bool((clipped <= C + 1e-5).all()))
print({k: tuple(v.shape) for k, v in private_grads.items()})
```

**What you should see.** `largest per-example norm: 225.5 (example 0)` — the outlier — against `median per-example norm : 2.28`, then `all clipped norms <= C: True`, and the private gradients have the parameters' shapes. Without per-example gradients this clipping is impossible: a batch gradient has already mixed the outlier with everybody else.

### Worked example 5.4 — Sharpness: the top Hessian eigenvalue by power iteration

The largest eigenvalue of the loss Hessian ("sharpness") is a key quantity in the study of optimization dynamics (for gradient descent to be stable, the learning rate must satisfy $\eta<2/\lambda_{\max}$). Power iteration needs only Hessian–vector products, so it scales to any model. We compare it with the exact spectrum of a small network whose full Hessian we can still form.

```python
import torch
from torch.func import functional_call, hessian, jvp, grad

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)).double()
X, Y = torch.randn(64, 3, dtype=torch.float64), torch.randn(64, 1, dtype=torch.float64)
names = [k for k, _ in model.named_parameters()]
shapes = [p.shape for p in model.parameters()]
sizes = [p.numel() for p in model.parameters()]
theta0 = torch.cat([p.detach().flatten() for p in model.parameters()])

def loss_flat(theta):
    chunks = torch.split(theta, sizes)
    params = {n: c.view(s) for n, c, s in zip(names, chunks, shapes)}
    return ((functional_call(model, params, (X,)) - Y) ** 2).mean()

def hvp(v):                                     # forward-over-reverse HVP
    return jvp(grad(loss_flat), (theta0,), (v,))[1]

v = torch.randn_like(theta0)
for it in range(100):
    v = hvp(v)
    lam = v.norm()
    v = v / lam
rayleigh = (v @ hvp(v)).item()

H = hessian(loss_flat)(theta0)                  # (41, 41): small enough to form
evals = torch.linalg.eigvalsh(H)
print(f"parameters: {theta0.numel()}, power iteration: {rayleigh:.6f}, exact max: {evals.max().item():.6f}")
print(f"min eigenvalue: {evals.min().item():.4f}  (negative => not a convex region)")
```

**What you should see.** `parameters: 41, power iteration: 4.041953, exact max: 4.041953` — power iteration with HVPs reproduces the exact largest eigenvalue to all printed digits — and `min eigenvalue: -0.9511`, negative: at a random initialization the loss surface of a network is not locally convex. The HVP here is **forward-over-reverse** (`jvp` of `grad`), which avoids building and storing the double-backward graph.

---

## 5.13 Exercises with full solutions

**Exercise 5.1 ★ — Second derivative of tanh.** Use `create_graph=True` to compute $\frac{d^2}{dx^2}\tanh x$ at $x=0.5$ and compare with $-2\tanh x\,(1-\tanh^2x)$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

x = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
(d1,) = torch.autograd.grad(torch.tanh(x), x, create_graph=True)
(d2,) = torch.autograd.grad(d1, x)
t = torch.tanh(x.detach())
print(round(d2.item(), 10), round((-2 * t * (1 - t ** 2)).item(), 10))
```

Output: `-0.7268619814 -0.7268619814`.

* The first `grad` with `create_graph=True` returns $1-\tanh^2x$ as a differentiable tensor (it was computed by `TanhBackward0`'s formula from the saved output).
* Differentiating that again gives $-2\tanh x(1-\tanh^2 x)$; both printed numbers agree.

</details>

**Exercise 5.2 ★ — Jacobian shapes.** Let `f` map a tensor of shape `(2, 3)` to a vector of shape `(4,)`. Predict the shape of `torch.func.jacrev(f)(x)` and of `torch.autograd.functional.jacobian(f, x)`, then check with `f = lambda x: (W @ x.flatten())` for a `(4, 6)` matrix `W`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import jacrev
from torch.autograd.functional import jacobian

torch.manual_seed(0)
W = torch.randn(4, 6)
f = lambda x: W @ x.flatten()
x = torch.randn(2, 3)
J1, J2 = jacrev(f)(x), jacobian(f, x)
print(J1.shape, J2.shape, torch.allclose(J1.reshape(4, 6), W))
```

Output: `torch.Size([4, 2, 3]) torch.Size([4, 2, 3]) True`.

* Both conventions put **output dimensions first, input dimensions second**: `(4,) + (2, 3)`.
* Reshaping to `(4, 6)` recovers the matrix $W$, the Jacobian of a linear map.

</details>

**Exercise 5.3 ★ — Vectorize a per-point function.** Write `dist_to_set(p, S)` returning the minimum Euclidean distance from a single point `p` (shape `(2,)`) to a set `S` (shape `(M, 2)`), then evaluate it for 1000 query points at once with `vmap`, and compare with an explicit loop on the first 5 points.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import vmap

torch.manual_seed(0)
S = torch.randn(50, 2)
P = torch.randn(1000, 2)

def dist_to_set(p, S):
    return torch.linalg.vector_norm(S - p, dim=-1).min()

d = vmap(dist_to_set, in_dims=(0, None))(P, S)
loop = torch.stack([dist_to_set(p, S) for p in P[:5]])
print(d.shape, torch.allclose(d[:5], loop))
```

Output: `torch.Size([1000]) True`.

* `in_dims=(0, None)` maps over the rows of `P` and passes the same `S` to every call.
* Inside the function `p` has shape `(2,)`; `S - p` broadcasts as usual.

</details>

**Exercise 5.4 ★ — `argnums` and `has_aux`.** For $L(w,b)=\operatorname{mean}((Xw+b-y)^2)$, use `torch.func.grad` to obtain both gradients in one call **and** return the predictions as auxiliary output. Check $\partial L/\partial b=2\,\operatorname{mean}(Xw+b-y)$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import grad

torch.manual_seed(0)
X, y = torch.randn(20, 3), torch.randn(20)
w, b = torch.randn(3), torch.tensor(0.3)

def L(w, b):
    pred = X @ w + b
    return ((pred - y) ** 2).mean(), pred

(gw, gb), pred = grad(L, argnums=(0, 1), has_aux=True)(w, b)
print(gw.shape, torch.allclose(gb, 2 * (pred - y).mean()), pred.shape)
```

Output: `torch.Size([3]) True torch.Size([20])`.

* `argnums=(0, 1)` returns a tuple of two gradients.
* `has_aux=True`: the function returns `(loss, aux)`; `grad` returns `(gradients, aux)`, and `aux` is not differentiated.

</details>

**Exercise 5.5 ★★ — Three ways to a Hessian–vector product.** For $f(\mathbf x)=\sum_i\sin(x_i)x_{i+1}$ (cyclic), compute $H\mathbf v$ by (a) double backward, (b) `torch.autograd.functional.hvp`, (c) forward-over-reverse `jvp(grad(f))`, and (d) the explicit Hessian; show that all agree.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import jvp, grad, hessian
from torch.autograd.functional import hvp

torch.manual_seed(0)
def f(x):
    return (torch.sin(x) * torch.roll(x, -1)).sum()

x = torch.randn(6, dtype=torch.float64)
v = torch.randn(6, dtype=torch.float64)

xr = x.clone().requires_grad_()
(g,) = torch.autograd.grad(f(xr), xr, create_graph=True)
(a,) = torch.autograd.grad(g @ v, xr)                  # (a) double backward
_, b = hvp(f, x, v)                                    # (b) autograd.functional
_, c = jvp(grad(f), (x,), (v,))                        # (c) forward-over-reverse
d = hessian(f)(x) @ v                                  # (d) explicit Hessian
print(torch.allclose(a, b), torch.allclose(a, c), torch.allclose(a, d))
```

Output: `True True True`.

* (a) is reverse-over-reverse: it records the backward graph and backpropagates $\mathbf g\cdot\mathbf v$.
* (b) does the same internally.
* (c) pushes the tangent $\mathbf v$ forward through the gradient computation; it needs no second backward graph and is typically the fastest.
* (d) builds the full $n\times n$ matrix, feasible only for small $n$.

</details>

**Exercise 5.6 ★★ — Per-example gradient norms for logistic regression.** For logistic regression with BCE loss, the per-example gradient with respect to $\mathbf w$ is $(p_i-y_i)\mathbf x_i$. Compute all per-example gradients with `vmap(grad(...))` and verify them against this formula.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F
from torch.func import grad, vmap

torch.manual_seed(0)
X = torch.randn(100, 5, dtype=torch.float64)
y = (torch.rand(100, dtype=torch.float64) > 0.5).double()
w = torch.randn(5, dtype=torch.float64)

def loss_one(w, x, t):
    return F.binary_cross_entropy_with_logits(x @ w, t)

G = vmap(grad(loss_one), in_dims=(None, 0, 0))(w, X, y)
p = torch.sigmoid(X @ w)
print(G.shape, torch.allclose(G, (p - y)[:, None] * X))
print("norms of first 3:", G.norm(dim=1)[:3].numpy().round(4))
```

Output: `torch.Size([100, 5]) True` and `norms of first 3: [0.003  0.0677 0.4581]` — per-example gradient norms vary by two orders of magnitude, because $|p_i-y_i|$ is tiny for confidently correct examples.

* `binary_cross_entropy_with_logits` uses the stable form $\operatorname{softplus}(z)-tz$, whose derivative in $z$ is $\sigma(z)-t$.
* By the chain rule, $\nabla_{\mathbf w}=(\sigma(\mathbf x_i^\top\mathbf w)-y_i)\mathbf x_i$, matching `G` row by row.

</details>

**Exercise 5.7 ★★ — A straight-through clamp.** Write a custom `Function` `STEClamp(x, lo, hi)` whose forward pass clamps and whose backward pass is the identity (the gradient passes even outside $[lo,hi]$). Compare its gradient with `torch.clamp`'s.

<details markdown="1"><summary>Solution</summary>

```python
import torch

class STEClamp(torch.autograd.Function):
    @staticmethod
    def forward(x, lo, hi):
        return x.clamp(lo, hi)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass                                  # nothing needed for an identity backward

    @staticmethod
    def backward(ctx, g):
        return g, None, None                  # one entry per forward input

x = torch.tensor([-2.0, 0.5, 3.0], requires_grad=True)
STEClamp.apply(x, 0.0, 1.0).sum().backward()
print("STE   :", x.grad)
x.grad = None
x.clamp(0.0, 1.0).sum().backward()
print("clamp :", x.grad)
```

Output: `STE   : tensor([1., 1., 1.])` and `clamp : tensor([0., 1., 0.])`.

* The forward pass is identical; only the backward rule differs.
* `backward` returns three values because `forward` took three arguments; the two Python floats get `None`.
* STEs are used in quantization-aware training and to keep "dead" clamped units trainable; they are biased estimators, so use them deliberately.

</details>

**Exercise 5.8 ★★ — A norm with a defined gradient at zero.** Write `SafeNorm` (Euclidean norm of a vector) whose backward returns $\mathbf x/\|\mathbf x\|$ and $\mathbf 0$ at $\mathbf x=\mathbf 0$. Check it with `gradcheck` at a non-zero point and show the gradient at zero.

<details markdown="1"><summary>Solution</summary>

```python
import torch

class SafeNorm(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return torch.sqrt((x * x).sum())

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0], output)

    @staticmethod
    def backward(ctx, g):
        x, n = ctx.saved_tensors
        safe_n = torch.where(n > 0, n, torch.ones_like(n))
        return torch.where(n > 0, g * x / safe_n, torch.zeros_like(x))

x = torch.randn(4, dtype=torch.float64, requires_grad=True)
print("gradcheck:", torch.autograd.gradcheck(SafeNorm.apply, (x,)))
z = torch.zeros(3, dtype=torch.float64, requires_grad=True)
SafeNorm.apply(z).backward()
print("grad at 0:", z.grad)
```

Output: `gradcheck: True` and `grad at 0: tensor([0., 0., 0.], dtype=torch.float64)`.

* The backward uses the double-`where` trick of [Chapter 4](04-autograd-basics.md) so no $0/0$ appears.
* `gradcheck` must avoid the non-differentiable point itself; at a random non-zero point the formula $\mathbf x/\|\mathbf x\|$ is exact.

</details>

**Exercise 5.9 ★★ — Catching a backward bug with `gradcheck`.** The function below computes $\mathbf y=\mathbf x\odot\mathbf a+b$ with a scalar bias `b`, but its backward pass contains a bug that does not raise any error during ordinary training. Find it with `gradcheck` and fix it. Then explain what the autograd engine does when a backward returns a gradient of shape `(5,)` for the scalar `b`.

```python
# no-check
class AffineBug(torch.autograd.Function):
    @staticmethod
    def forward(x, a, b):
        return x * a + b
    @staticmethod
    def setup_context(ctx, inputs, output):
        x, a, b = inputs
        ctx.save_for_backward(x, a)
    @staticmethod
    def backward(ctx, g):
        x, a = ctx.saved_tensors
        return g * x, g * a, g.sum()
```

<details markdown="1"><summary>Solution</summary>

```python
import torch

class AffineBug(torch.autograd.Function):
    @staticmethod
    def forward(x, a, b):
        return x * a + b
    @staticmethod
    def setup_context(ctx, inputs, output):
        x, a, b = inputs
        ctx.save_for_backward(x, a)
    @staticmethod
    def backward(ctx, g):
        x, a = ctx.saved_tensors
        return g * x, g * a, g.sum()       # BUG: the first two are swapped

class AffineFixed(AffineBug):
    @staticmethod
    def backward(ctx, g):
        x, a = ctx.saved_tensors
        return g * a, g * x, g.sum()       # d/dx (x a) = a,  d/da (x a) = x

class AffineAutoSum(AffineBug):
    @staticmethod
    def backward(ctx, g):
        x, a = ctx.saved_tensors
        return g * a, g * x, g             # shape (5,) for a scalar input

torch.manual_seed(0)
inp = (torch.randn(5, dtype=torch.float64, requires_grad=True),
       torch.randn(5, dtype=torch.float64, requires_grad=True),
       torch.tensor(0.7, dtype=torch.float64, requires_grad=True))
try:
    torch.autograd.gradcheck(AffineBug.apply, inp)
except RuntimeError as err:
    print("bug detected:", str(err).splitlines()[0])
print("fixed:", torch.autograd.gradcheck(AffineFixed.apply, inp))
print("auto-summed bias gradient:", torch.autograd.gradcheck(AffineAutoSum.apply, inp))
```

Output:

```text
bug detected: Jacobian mismatch for output 0 with respect to input 0,
fixed: True
auto-summed bias gradient: True
```

* The buggy backward returns gradients of the correct **shapes** (both `x` and `a` have shape `(5,)`), so nothing complains during training — the model just learns with wrong gradients. `gradcheck` compares numbers and immediately reports the mismatch for input 0.
* The fix uses $\partial(x_ia_i)/\partial x_i=a_i$ and $\partial(x_ia_i)/\partial a_i=x_i$.
* The third class returns a `(5,)` gradient for the scalar `b`. The autograd engine checks every returned gradient against the input's shape; when the gradient is **broadcast-compatible** with it, the engine reduces it with `sum_to` automatically, so the result is still correct. If the shapes are incompatible (say `(5,)` for an input of shape `(3,)`), it raises `returned an invalid gradient at index ... expected shape compatible with ...`. Reducing explicitly, as in `AffineFixed`, is still clearer.

</details>

**Exercise 5.10 ★★ — Choosing `jacrev` or `jacfwd`.** For $f:\mathbb R^2\to\mathbb R^{2000}$, $f(\boldsymbol\theta)_k=\sin(\theta_0 t_k)e^{-\theta_1t_k}$ on a grid $t_k$, compute the Jacobian with both transforms, check they agree, and explain which is cheaper. Then use the Jacobian for one Gauss–Newton step fitting noisy data.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import jacrev, jacfwd

t = torch.linspace(0, 10, 2000, dtype=torch.float64)
def model(theta):
    return torch.sin(theta[0] * t) * torch.exp(-theta[1] * t)

theta_true = torch.tensor([2.0, 0.3], dtype=torch.float64)
torch.manual_seed(0)
data = model(theta_true) + 0.01 * torch.randn(2000, dtype=torch.float64)

theta = torch.tensor([1.9, 0.25], dtype=torch.float64)
Jf, Jr = jacfwd(model)(theta), jacrev(model)(theta)
print(Jf.shape, torch.allclose(Jf, Jr))

for it in range(5):                                   # Gauss-Newton iterations
    r = model(theta) - data
    J = jacfwd(model)(theta)
    theta = theta - torch.linalg.solve(J.T @ J, J.T @ r)
print("fitted:", theta.numpy().round(4), " true:", theta_true.numpy())
```

Output: `torch.Size([2000, 2]) True`, then `fitted: [2.     0.2998]  true: [2.  0.3]`.

* The Jacobian is tall ($2000\times2$): forward mode needs 2 passes (one per input), reverse mode 2000 (vectorized by `jacrev`, but still 2000 cotangents). `jacfwd` is the natural choice.
* Gauss–Newton uses $J^\top J$ as a Hessian approximation for least squares; it converges in a few iterations from a reasonable start.

</details>

**Exercise 5.11 ★★ — `checkpoint_sequential`.** Wrap a 12-layer `nn.Sequential` MLP with `torch.utils.checkpoint.checkpoint_sequential` in 3 segments. Verify that the gradients equal those of the plain model and count saved bytes with `saved_tensors_hooks`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint_sequential

torch.manual_seed(0)
layers = []
for _ in range(12):
    layers += [nn.Linear(128, 128), nn.GELU()]
model = nn.Sequential(*layers)
x = torch.randn(256, 128, requires_grad=True)

def run(fn):
    saved = [0]
    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    model.zero_grad()
    out.pow(2).mean().backward()
    return saved[0], [p.grad.clone() for p in model.parameters()]

b_plain, g_plain = run(lambda: model(x))
b_ckpt, g_ckpt = run(lambda: checkpoint_sequential(model, 3, x, use_reentrant=False))
print(f"saved: {b_plain/2**20:.2f} MiB vs {b_ckpt/2**20:.2f} MiB")
print("same grads:", all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g_plain, g_ckpt)))
```

Output: `saved: 3.75 MiB vs 1.50 MiB` and `same grads: True`.

* Plain: each `Linear` saves its input ($256\times128$ floats, 0.125 MiB) and weight (0.0625 MiB), each `GELU` its input (0.125 MiB): $12\times0.3125=3.75$ MiB.
* Checkpointed: the 24 modules form 3 segments of 8. `checkpoint_sequential` checkpoints the first two segments (saving only their inputs, $2\times0.125$ MiB) and runs the **last** segment normally, since its activations are needed immediately by the backward pass anyway ($4\times0.3125=1.25$ MiB): 1.50 MiB in total. With more segments, or a long network, the saving approaches the full activation memory.
* During backward, each segment is recomputed with a temporary graph, so peak memory is one segment's activations, not twelve layers'.

</details>

**Exercise 5.12 ★★★ — Hyperparameter gradient by implicit differentiation.** Ridge regression $\mathbf w(\lambda)=\arg\min\|X\mathbf w-\mathbf y\|^2+\lambda\|\mathbf w\|^2=(X^\top X+\lambda I)^{-1}X^\top\mathbf y$. Compute $\frac{d}{d\lambda}\mathcal L_{\text{val}}(\mathbf w(\lambda))$ (a) by autograd through `torch.linalg.solve` and (b) by the implicit-function formula $\frac{d\mathbf w}{d\lambda}=-(X^\top X+\lambda I)^{-1}\mathbf w$. Then do 50 steps of gradient descent on $\log\lambda$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
n, d = 40, 30
w_true = torch.randn(d, dtype=torch.float64)
Xtr = torch.randn(n, d, dtype=torch.float64); ytr = Xtr @ w_true + 2.0 * torch.randn(n, dtype=torch.float64)
Xva = torch.randn(200, d, dtype=torch.float64); yva = Xva @ w_true + 2.0 * torch.randn(200, dtype=torch.float64)
I = torch.eye(d, dtype=torch.float64)

def val_loss(log_lam):
    lam = torch.exp(log_lam)
    w = torch.linalg.solve(Xtr.T @ Xtr + lam * I, Xtr.T @ ytr)
    return ((Xva @ w - yva) ** 2).mean(), w, lam

log_lam = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
L, w, lam = val_loss(log_lam)
(g_auto,) = torch.autograd.grad(L, log_lam)

with torch.no_grad():                                     # implicit formula
    A = Xtr.T @ Xtr + lam * I
    dw_dlam = -torch.linalg.solve(A, w)
    dL_dw = 2 * Xva.T @ (Xva @ w - yva) / len(yva)
    g_impl = (dL_dw @ dw_dlam) * lam                      # chain rule for log(lambda)
print("autograd:", round(g_auto.item(), 6), " implicit:", round(g_impl.item(), 6))

for it in range(50):
    L, _, lam = val_loss(log_lam)
    (g,) = torch.autograd.grad(L, log_lam)
    with torch.no_grad():
        log_lam -= 0.5 * g
print(f"tuned lambda = {lam.item():.2f}, validation MSE = {L.item():.3f}")
```

Output: `autograd: -1.946553  implicit: -1.946553`, then `tuned lambda = 1.92, validation MSE = 10.189`. The negative derivative at $\lambda=1$ says more regularization helps, and gradient descent moves $\lambda$ to about 1.9.

* Differentiating $A(\lambda)\mathbf w=X^\top\mathbf y$ gives $A\,d\mathbf w+\mathbf w\,d\lambda=0$, hence $d\mathbf w/d\lambda=-A^{-1}\mathbf w$; one extra linear solve gives the hypergradient.
* Autograd obtains the same number through the built-in backward of `torch.linalg.solve`, which implements exactly this implicit rule.
* Optimizing $\log\lambda$ keeps $\lambda>0$ and makes the steps scale-free. This is gradient-based hyperparameter optimization; for iterative inner solvers, implicit differentiation (Section 5.11) avoids storing the inner iterations.

</details>

**Exercise 5.13 ★★★ — Train an ensemble in one vectorized loop.** Train $K=4$ small MLPs with **different learning rates** on the same 1D regression data, simultaneously, using `stack_module_state`, `functional_call`, `vmap` and `grad`. Report each member's final loss.

<details markdown="1"><summary>Solution</summary>

```python
import copy
import torch
from torch import nn
from torch.func import stack_module_state, functional_call, vmap, grad

torch.manual_seed(0)
X = torch.linspace(-2, 2, 64).unsqueeze(1)
Y = torch.sin(2 * X)
K = 4
members = [nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1)) for _ in range(K)]
params, buffers = stack_module_state(members)
params = {k: v.detach() for k, v in params.items()}      # plain tensors, updated by hand
base = copy.deepcopy(members[0]).to("meta")
lr_list = [0.003, 0.01, 0.03, 0.1]
lrs = torch.tensor(lr_list)

def loss_fn(p, b):
    return ((functional_call(base, (p, b), (X,)) - Y) ** 2).mean()

grad_all = vmap(grad(loss_fn), in_dims=(0, 0))
loss_all = vmap(loss_fn, in_dims=(0, 0))
for step in range(500):
    g = grad_all(params, buffers)
    params = {k: v - lrs.view(-1, *[1] * (v.dim() - 1)) * g[k] for k, v in params.items()}
print("final losses per learning rate:")
for lr, l in zip(lr_list, loss_all(params, buffers).tolist()):
    print(f"  lr={lr:<6} loss={l:.4f}")
```

Output:

```text
final losses per learning rate:
  lr=0.003  loss=0.3665
  lr=0.01   loss=0.1981
  lr=0.03   loss=0.0221
  lr=0.1    loss=0.0024
```

Over this range, the larger the learning rate, the more progress in 500 steps.

* `stack_module_state` gives tensors with a leading `K` dimension; `vmap` over dimension 0 of both `params` and `buffers` runs all members at once.
* Per-member learning rates are applied by broadcasting `lrs` against each stacked parameter.
* The whole ensemble costs about as much as one larger batched model, instead of $K$ sequential runs.

</details>

**Exercise 5.14 ★★★ — A custom Function that supports `jacfwd`, `jacrev` and `vmap`.** Implement softsign $y=x/(1+|x|)$ as a custom Function with `setup_context`, `backward`, `jvp` and `generate_vmap_rule = True`. Show that `jacfwd` and `jacrev` agree with the analytic diagonal Jacobian $1/(1+|x|)^2$, and run `gradcheck` with forward mode enabled.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import jacfwd, jacrev

class Softsign(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(x):
        return x / (1 + x.abs())

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1 + x.abs()) ** 2

    @staticmethod
    def jvp(ctx, x_t):
        (x,) = ctx.saved_tensors
        return x_t / (1 + x.abs()) ** 2

x = torch.tensor([-2.0, -0.5, 0.3, 4.0], dtype=torch.float64)
D = torch.diag(1 / (1 + x.abs()) ** 2)
print(torch.allclose(jacfwd(Softsign.apply)(x), D), torch.allclose(jacrev(Softsign.apply)(x), D))
print(torch.autograd.gradcheck(Softsign.apply, (x.clone().requires_grad_(),), check_forward_ad=True))
```

Output: `True True` and `True`.

* `jacfwd` calls the `jvp` method (forward mode) once per input direction, vectorized by the generated vmap rule; `jacrev` calls `backward` once per output direction.
* `ctx.save_for_forward` makes `x` available to `jvp` (and `saved_tensors` exposes it there as well).
* `check_forward_ad=True` makes `gradcheck` also compare the `jvp` implementation with finite differences.

</details>

**Exercise 5.15 ★★★ — Square root by Newton's method, differentiated implicitly.** Compute $y=\sqrt a$ by 30 Newton iterations $y\leftarrow\tfrac12(y+a/y)$ inside a custom Function, with a backward pass from the implicit equation $y^2-a=0$, i.e. $dy/da=1/(2y)$. Compare with unrolled autograd through the iterations and with `torch.sqrt`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def newton_sqrt(a, iters=30):
    y = torch.ones_like(a)
    for _ in range(iters):
        y = 0.5 * (y + a / y)
    return y

class ImplicitSqrt(torch.autograd.Function):
    @staticmethod
    def forward(a):
        return newton_sqrt(a)              # runs without recording a graph

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        return g / (2 * y)                 # from d(y^2 - a) = 0

a = torch.tensor([0.25, 2.0, 9.0], dtype=torch.float64, requires_grad=True)
(g_impl,) = torch.autograd.grad(ImplicitSqrt.apply(a).sum(), a)
(g_unroll,) = torch.autograd.grad(newton_sqrt(a).sum(), a)
(g_ref,) = torch.autograd.grad(torch.sqrt(a).sum(), a)
print(g_impl.numpy().round(8), torch.allclose(g_impl, g_ref), torch.allclose(g_unroll, g_ref))
```

Output: `[1.         0.35355339 0.16666667] True True`.

* At convergence $y=\sqrt a$, so $1/(2y)$ is the exact derivative: $1/(2\cdot0.5)=1$, $1/(2\sqrt2)=0.3536$, $1/6=0.1667$.
* Unrolled differentiation through 30 Newton steps also converges to the right derivative (Newton's map is contracting near the root), but stores 30 iterations of intermediates; the implicit version stores one tensor and does not depend on how the root was found.

</details>

---

## 5.14 Projects

!!! example "Project 5.1 — A Hessian toolkit for neural networks"
    Build a small library on `torch.func` that, for any `nn.Module` and loss, provides: Hessian–vector products (forward-over-reverse), the top-$k$ eigenvalues by Lanczos iteration, the trace by Hutchinson's estimator $\operatorname{tr}H\approx\frac1S\sum_s\mathbf z_s^\top H\mathbf z_s$ with Rademacher vectors, and the spectral density by stochastic Lanczos quadrature. Validate everything against the explicit Hessian of a 100-parameter model. Then track sharpness during training of a small CNN or MLP with several learning rates and look for the "edge of stability" phenomenon ($\lambda_{\max}\approx2/\eta$).

!!! example "Project 5.2 — Phonons of a 2D crystal from an automatic Hessian (science)"
    Take a 2D triangular lattice of Lennard-Jones atoms in a periodic supercell. Compute the force-constant matrix as the Hessian of the total energy with `torch.func.hessian`, build the dynamical matrix $D(\mathbf q)$ by Fourier transforming the force constants, and plot the phonon dispersion along $\Gamma$–M–K–$\Gamma$. Verify the acoustic sum rule (zero frequencies at $\Gamma$) and compare the long-wavelength slope with the elastic constants obtained from the second derivative of the energy with respect to strain. Repeat with a learned potential from [Chapter 28](28-ml-interatomic-potentials.md) once you have one.

!!! example "Project 5.3 — Deep equilibrium layer with implicit gradients"
    Implement a deep equilibrium (DEQ) layer $\mathbf z^\*=f_\theta(\mathbf z^\*,\mathbf x)$ as a custom `autograd.Function` with Anderson acceleration in the forward pass and an implicit backward pass (Section 5.11). Train it on a small classification task, compare memory and accuracy with an explicit network of similar parameter count unrolled for $K$ steps, and study what happens to the gradient when the forward solver is not converged.

!!! example "Project 5.4 — Per-example gradient analysis and DP-SGD"
    Using `vmap(grad(...))`, implement DP-SGD (per-example clipping + Gaussian noise) for an MLP on a synthetic dataset with label noise. Plot the distribution of per-example gradient norms during training, identify the mislabeled examples from their gradient norms, and study the privacy–utility trade-off as a function of the clipping norm and noise multiplier.

---

## 5.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Scalable second-order optimization for large networks | Kronecker-factored curvature (K-FAC, Shampoo), Hessian-free Newton–CG with HVPs, sketching the Hessian | ICML, NeurIPS, ICLR |
| Understanding training dynamics through curvature | Hessian spectra via Lanczos, edge-of-stability analysis, sharpness-aware minimization | NeurIPS, ICLR, JMLR |
| Differentiating through solvers, optimizers and physical equilibria | Implicit differentiation, DEQs, differentiable convex optimization layers, adjoint methods for PDEs and self-consistent fields | NeurIPS, ICML, J. Comput. Phys., Phys. Rev. |
| Memory-optimal reverse mode | Optimal checkpointing schedules, compiler rematerialization, activation compression and offloading, invertible networks | MLSys, NeurIPS, SC |
| Composable transforms at scale | Batching rules for every operator, `vmap` over distributed and sparse tensors, compiling `torch.func` programs | MLSys, PLDI, OSDI |

---

## 5.16 Summary

* `create_graph=True` records the backward pass so derivatives can be differentiated again; Hessian–vector products cost about two gradients and never form the Hessian. Gradient penalties need `create_graph=True`.
* `torch.autograd.functional` offers `jacobian`, `hessian`, `vjp`, `jvp`, `hvp` (with `vectorize=True` for speed).
* Forward mode (`torch.autograd.forward_ad`, dual numbers) computes Jacobian–vector products in one pass with constant memory overhead; it is best for few inputs, many outputs.
* `torch.func` provides composable transforms: `grad` (with `argnums`, `has_aux`), `vmap` (with `in_dims`, `out_dims`, `randomness`, `chunk_size`), `jacrev`/`jacfwd`/`hessian`, `jvp`/`vjp`/`linearize`. Use `jacrev` for wide Jacobians, `jacfwd` for tall ones, `hessian` (= forward-over-reverse) for Hessians.
* `functional_call` makes a module a pure function of its parameters; with `vmap(grad(...))` it yields per-example gradients, and with `stack_module_state` it vectorizes ensembles.
* Custom `autograd.Function`: `forward` + `setup_context` + `backward` (+ `jvp`, `generate_vmap_rule`); call with `.apply`; return one gradient per input with the input's shape; use `save_for_backward`, `needs_input_grad`, `mark_non_differentiable`, `mark_dirty`, `once_differentiable` as needed.
* `gradcheck` and `gradgradcheck` compare with finite differences and need float64 and points away from kinks.
* Activation checkpointing (`checkpoint(..., use_reentrant=False)`, `checkpoint_sequential`) trades recomputation for memory and preserves RNG state; `saved_tensors_hooks` and `save_on_cpu` control how saved tensors are stored.
* Implicit differentiation gives gradients of solutions of equations (fixed points, linear solves, inner optimization) without storing solver iterations.

**Quiz:** [100 questions on this chapter](../quizzes/05-autograd-advanced-quiz.md)

**Further reading:**

* PyTorch documentation: "torch.func" (including "UX limitations" and "Patterns"), "Extending PyTorch" (custom `autograd.Function`, "Extending torch.func with autograd.Function"), "Double backward with custom functions", "torch.autograd.functional", "Forward-mode automatic differentiation", "torch.utils.checkpoint" and "Hooks for saved tensors" (all at pytorch.org/docs).
* B. A. Pearlmutter (1994), "Fast exact multiplication by the Hessian", *Neural Computation* 6.
* A. Griewank and A. Walther (2000), "Algorithm 799: Revolve: an implementation of checkpointing for the reverse or adjoint mode of computational differentiation", *ACM TOMS* 26.
* T. Chen, B. Xu, C. Zhang, C. Guestrin (2016), "Training deep nets with sublinear memory cost", arXiv:1604.06174.
* S. Bai, J. Z. Kolter, V. Koltun (2019), "Deep equilibrium models", NeurIPS.
* M. Abadi et al. (2016), "Deep learning with differential privacy", ACM CCS.
* M. Blondel et al. (2022), "Efficient and modular implicit differentiation", NeurIPS.
* J. Bradbury et al. (2018), JAX: composable transformations of Python+NumPy programs (the design that `torch.func` follows).
