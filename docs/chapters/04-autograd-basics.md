# Chapter 4 — Autograd I: computational graphs and gradients

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain what automatic differentiation is, how it differs from symbolic and numerical differentiation, and why reverse mode is the right choice for training neural networks.
    2. Read and walk the dynamic computational graph that PyTorch records (`grad_fn`, `next_functions`, `AccumulateGrad`, saved tensors).
    3. Predict which tensors are leaves, which require gradients, and where `.grad` will (and will not) be populated.
    4. Use `backward()` and `torch.autograd.grad` correctly for scalar and non-scalar outputs, as vector–Jacobian products.
    5. Control the life of the graph: gradient accumulation, `zero_grad`, `retain_graph`, `create_graph` (preview), and freeing memory.
    6. Switch tracking off and on with `torch.no_grad`, `torch.enable_grad`, `torch.set_grad_enabled`, `torch.inference_mode` and `detach`, and know what each costs and forbids.
    7. Diagnose the classic autograd errors: in-place modification of saved tensors, backward twice, leaf in-place, integer tensors, `None` gradients, and NaN gradients from `torch.where`.
    8. Attach tensor hooks to inspect, clip or reroute gradients, and compute physical quantities such as forces as gradients of an energy.

**Prerequisites:** [Chapter 2](02-tensors-basics.md) (tensors, dtypes) and [Chapter 3](03-tensors-advanced.md) (views, in-place ops, version counters). Calculus at the level of the chain rule for functions of several variables.

---

## 4.1 Why automatic differentiation?

Almost everything in deep learning comes down to one task: given a scalar loss $\mathcal{L}(\boldsymbol\theta)$ that depends on millions of parameters $\boldsymbol\theta$, compute the gradient $\nabla_{\boldsymbol\theta}\mathcal{L}$ quickly and exactly. There are three ways to get derivatives from a computer program.

**1. Symbolic differentiation.** Treat the formula as an expression tree and apply the rules of calculus to produce a new formula (this is what a computer-algebra system does). It is exact, but the derivative expression can grow exponentially ("expression swell"): the derivative of a product of $n$ factors has $n$ terms, each with $n-1$ factors. It also cannot handle code with loops, branches and data-dependent control flow without first unrolling it.

**2. Numerical (finite) differences.** Approximate
$$
\frac{\partial f}{\partial \theta_i}\approx\frac{f(\boldsymbol\theta+h\mathbf{e}_i)-f(\boldsymbol\theta-h\mathbf{e}_i)}{2h}.
$$
This needs two function evaluations **per parameter**, so $2P$ evaluations for $P$ parameters — hopeless for $P=10^8$. It also has an unavoidable error: the truncation error is $O(h^2)$, the round-off error is $O(\varepsilon/h)$ with machine epsilon $\varepsilon$, and the best you can do is about $\varepsilon^{2/3}$, i.e. roughly $10^{-5}$ relative accuracy in float32 at best and often much worse. Finite differences are still the gold standard for *testing* gradients ([Chapter 5](05-autograd-advanced.md) covers `gradcheck`).

**3. Automatic differentiation (AD).** Every program, however complicated, is a composition of elementary operations (`add`, `mul`, `exp`, `matmul`, ...) whose derivatives are known. AD applies the chain rule **to the numbers** flowing through the program, not to formulas. The result is exact up to floating-point round-off, and the cost is a small constant multiple of the cost of evaluating the function.

### Forward mode and reverse mode

Write the program as a chain $\mathbf{x}\xrightarrow{f_1}\mathbf{z}_1\xrightarrow{f_2}\mathbf{z}_2\xrightarrow{f_3}y$. By the chain rule the Jacobian is a product of Jacobians:
$$
\frac{\partial y}{\partial \mathbf{x}}=J_3\,J_2\,J_1,\qquad J_k=\frac{\partial f_k}{\partial \mathbf{z}_{k-1}}.
$$
Matrix multiplication is associative, so we may evaluate this product from the right or from the left:

* **Forward mode** multiplies right-to-left, $J_3(J_2(J_1\mathbf{v}))$: it pushes a *tangent* vector $\mathbf{v}$ from inputs to outputs, giving a Jacobian–vector product (JVP). One pass gives one column of the Jacobian, so a full gradient of a scalar with respect to $n$ inputs costs $n$ passes.
* **Reverse mode** multiplies left-to-right, $((\mathbf{u}^\top J_3)J_2)J_1$: it pulls a *cotangent* (adjoint) vector $\mathbf{u}$ from outputs back to inputs, giving a vector–Jacobian product (VJP). One pass gives one **row** of the Jacobian. For a scalar loss there is only one row, so **one backward pass gives the whole gradient**, whatever the number of parameters.

That asymmetry is the whole story of why deep learning uses reverse mode ("backpropagation"): $n$ inputs, one output. The price is memory: the backward pass needs the intermediate values $\mathbf{z}_k$ (to evaluate $J_k$), so they must be stored during the forward pass. For physicists: reverse-mode AD is the adjoint method; the stored intermediates are exactly the "forward trajectory" you keep for an adjoint sensitivity calculation.

| Method | Cost for $\nabla f$, $f:\mathbb{R}^n\to\mathbb{R}$ | Accuracy | Handles control flow? |
|---|---|---|---|
| Symbolic | can explode | exact | poorly |
| Finite differences | $2n$ evaluations | $\sim10^{-5}$ to $10^{-8}$ relative | yes |
| Forward-mode AD | $n$ passes, $\sim$ cost of $f$ each | exact (round-off) | yes |
| Reverse-mode AD | 1 forward + 1 backward, $\lesssim 3\text{–}4\times$ cost of $f$ | exact (round-off) | yes |

PyTorch's `torch.autograd` is a **reverse-mode, define-by-run (dynamic)** AD system. "Define-by-run" means the graph is recorded while your Python code executes, operation by operation, so ordinary Python `if`, `for` and recursion just work: each run records whatever path was actually taken. Forward mode also exists in PyTorch (`torch.autograd.forward_ad`, `torch.func.jvp`) and is covered in [Chapter 5](05-autograd-advanced.md).

Let us see the difference in cost directly: one backward pass gives a gradient that finite differences would need $2n$ evaluations for.

```python
import time
import torch

torch.manual_seed(0)
n = 2000
A = torch.randn(n, n, dtype=torch.float64) / n**0.5
x = torch.randn(n, dtype=torch.float64)

def f(x):
    # a smooth scalar function of n variables
    return torch.tanh(A @ x).pow(2).sum()

# reverse-mode AD: one forward + one backward
xr = x.clone().requires_grad_(True)
t0 = time.perf_counter()
y = f(xr)
y.backward()
t_ad = time.perf_counter() - t0

# central finite differences on the first 50 coordinates only
h = 1e-6
t0 = time.perf_counter()
fd = torch.empty(50, dtype=torch.float64)
for i in range(50):
    e = torch.zeros(n, dtype=torch.float64); e[i] = h
    fd[i] = (f(x + e) - f(x - e)) / (2 * h)
t_fd50 = time.perf_counter() - t0

err = (fd - xr.grad[:50]).abs().max().item()
print(f"max |FD - AD| on 50 coords: {err:.1e}")
print(f"AD full gradient faster than FD for all {n} coords: {t_ad < t_fd50 * n / 50}")
```

**What you should see.** `max |FD - AD| on 50 coords: 1.4e-07` (the size of this number is set entirely by the round-off of the finite differences: with $h=10^{-6}$ and $|f|\sim 10^3$ the error $\varepsilon|f|/h$ is about $10^{-7}$) and `AD full gradient faster than FD for all 2000 coords: True`. The autograd gradient agrees with finite differences to the accuracy that finite differences can deliver, and one backward pass costs about as much as two or three evaluations of $f$, whereas finite differences would need 4000.

!!! warning "Exact does not mean infinitely precise"
    "Exact" in AD means *no truncation error*: the derivative of the floating-point program is computed with the same round-off as the program itself. If the function is evaluated in float32, the gradient carries float32 round-off; if the function is numerically unstable, so is its gradient ([Chapter 6](06-numerics-linalg.md)).

---

## 4.2 The computational graph: `grad_fn`, `next_functions` and saved tensors

When at least one input of an operation requires gradients, PyTorch does two things: it computes the output as usual, and it creates a **backward node** — a C++ object that knows how to compute the VJP of that operation — and attaches it to the output as `output.grad_fn`. Each node holds pointers to the nodes of its inputs (`next_functions`), so the nodes form a directed acyclic graph that points **backwards**, from the outputs towards the inputs. The leaves of this graph are special nodes of type `AccumulateGrad`, one per leaf tensor, whose job is to add the incoming gradient into `leaf.grad`.

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

z = w * x          # MulBackward0
y = z + b          # AddBackward0
L = y ** 2         # PowBackward0

print("L.grad_fn           :", L.grad_fn)
print("L.grad_fn.next      :", L.grad_fn.next_functions)
add = L.grad_fn.next_functions[0][0]
print("add.next            :", add.next_functions)
mul = add.next_functions[0][0]
print("mul.next            :", mul.next_functions)
print("x.grad_fn (leaf)    :", x.grad_fn)
print("x.is_leaf, z.is_leaf:", x.is_leaf, z.is_leaf)
```

**What you should see.**

```text
L.grad_fn           : <PowBackward0 object at 0x...>
L.grad_fn.next      : ((<AddBackward0 object at 0x...>, 0),)
add.next            : ((<MulBackward0 object at 0x...>, 0), (<AccumulateGrad object at 0x...>, 0))
mul.next            : ((<AccumulateGrad object at 0x...>, 0), (<AccumulateGrad object at 0x...>, 0))
x.grad_fn (leaf)    : None
x.is_leaf, z.is_leaf: True False
```

(the memory addresses differ on every run). Read it backwards: `PowBackward0` feeds `AddBackward0`, whose two inputs are the `MulBackward0` node (for `z`) and the `AccumulateGrad` node of `b`; `MulBackward0` in turn feeds the `AccumulateGrad` nodes of `w` and `x`. Each entry of `next_functions` is a pair `(node, input_nr)`: the second number says which output of that node the gradient belongs to (it matters for operations with several outputs, such as `torch.unbind` or `torch.linalg.eigh`). The `0` suffix in names like `MulBackward0` distinguishes overloads of the same operator.

### Drawing the graph yourself

You do not need any external package to visualize a graph: a short recursive walk over `next_functions` prints it.

```python
import torch

def show(fn, depth=0, seen=None):
    seen = set() if seen is None else seen
    name = type(fn).__name__
    if name == "AccumulateGrad":
        name += f" (leaf shape {tuple(fn.variable.shape)})"
    print("    " * depth + name)
    if fn in seen:
        return
    seen.add(fn)
    for nxt, _ in fn.next_functions:
        if nxt is not None:
            show(nxt, depth + 1, seen)

torch.manual_seed(0)
W = torch.randn(3, 4, requires_grad=True)
b = torch.zeros(3, requires_grad=True)
x = torch.randn(4)                     # data: no gradient wanted
y = torch.relu(W @ x + b).sum()
show(y.grad_fn)
```

**What you should see.**

```text
SumBackward0
    ReluBackward0
        AddBackward0
            MvBackward0
                AccumulateGrad (leaf shape (3, 4))
            AccumulateGrad (leaf shape (3,))
```

The data vector `x` does not appear at all: it does not require gradients, so `MvBackward0` has `None` in the slot that would lead to `x` (our printer skips `None`). This is an important optimization — autograd only records and differentiates the parts of the computation that lead to tensors with `requires_grad=True`.

### Saved tensors: what the graph keeps alive

To compute its VJP, each node stores the values it needs. For $z=w\,x$, the VJPs are $\bar w=\bar z\,x$ and $\bar x=\bar z\,w$, so `MulBackward0` saves **both** inputs. For $y=e^x$ the VJP is $\bar x=\bar y\,e^x=\bar y\,y$, so `ExpBackward0` saves its **output**. For `z = x + b` nothing needs saving. You can look at these saved values through attributes that start with `_saved_`:

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
w = torch.tensor([3.0, 4.0], requires_grad=True)
z = x * w
e = torch.exp(x)
s = torch.sin(x)

print([a for a in dir(z.grad_fn) if a.startswith("_saved")])
print(z.grad_fn._saved_self, z.grad_fn._saved_other)
print([a for a in dir(e.grad_fn) if a.startswith("_saved")])
print(e.grad_fn._saved_result)
print([a for a in dir(s.grad_fn) if a.startswith("_saved")])
```

**What you should see.**

```text
['_saved_other', '_saved_self']
tensor([1., 2.], requires_grad=True) tensor([3., 4.], requires_grad=True)
['_saved_result']
tensor([2.7183, 7.3891], grad_fn=<ExpBackward0>)
['_saved_self']
```

`mul` saves both of its inputs (here they are the leaves themselves), `exp` saves its result, `sin` saves its input (it needs $\cos x$ in the backward pass and recomputes it from $x$). This is why training a network needs much more memory than running it: every activation that some backward formula depends on is kept alive until the backward pass has used it. Activation checkpointing ([Chapter 5](05-autograd-advanced.md) and [Chapter 23](23-performance.md)) trades this memory for recomputation.

!!! note "Graphs are built per forward pass"
    The graph is not a static object you compile once. Every forward pass creates a fresh graph; a backward pass consumes it and (by default) frees it. A `for` loop that runs 3 times in one forward pass and 7 times in the next simply produces graphs of different depth. This is what makes debugging with `print` and `pdb` so easy in PyTorch, and it is also why `torch.compile` ([Chapter 23](23-performance.md)) has to work hard to recover a static graph.

---

## 4.3 `requires_grad` and leaf tensors

### The rules

1. A tensor created by the user (by `torch.tensor`, `torch.randn`, `torch.zeros`, loading from NumPy, ...) is a **leaf**. It has `grad_fn is None`. By default `requires_grad=False`.
2. You can ask for gradients when creating the tensor (`torch.randn(3, requires_grad=True)`) or later in place (`t.requires_grad_()`, or `t.requires_grad = True` on a leaf).
3. The output of an operation requires gradients **if and only if at least one input does** (and grad mode is on, Section 4.7). Such an output is **not** a leaf: it has a `grad_fn`.
4. The output of an operation whose inputs do not require gradients is a leaf again (with `requires_grad=False`).
5. Only floating-point and complex tensors can require gradients. Integer and boolean tensors are not differentiable.
6. After `backward()`, `.grad` is populated **only for leaves that require gradients**. Intermediate (non-leaf) tensors do not keep their gradients unless you call `.retain_grad()` on them.

`nn.Parameter` (used inside `nn.Module`, [Chapter 7](07-nn-module.md)) is simply a leaf tensor with `requires_grad=True` by default and a flag that makes modules register it automatically.

```python
import torch

a = torch.randn(3)                          # user-created, no grad
b = torch.randn(3, requires_grad=True)      # user-created, grad
c = a * 2                                   # op on non-grad input
d = a + b                                   # op with a grad input
e = d.detach()                              # cut from the graph (Section 4.8)
p = torch.nn.Parameter(torch.randn(3))

for name, t in [("a", a), ("b", b), ("c", c), ("d", d), ("e", e), ("p", p)]:
    print(f"{name}: requires_grad={t.requires_grad!s:5}  is_leaf={t.is_leaf!s:5}  grad_fn={type(t.grad_fn).__name__}")

try:
    torch.tensor([1, 2, 3], requires_grad=True)
except RuntimeError as err:
    print("RuntimeError:", err)
```

**What you should see.**

```text
a: requires_grad=False  is_leaf=True   grad_fn=NoneType
b: requires_grad=True   is_leaf=True   grad_fn=NoneType
c: requires_grad=False  is_leaf=True   grad_fn=NoneType
d: requires_grad=True   is_leaf=False  grad_fn=AddBackward0
e: requires_grad=False  is_leaf=True   grad_fn=NoneType
p: requires_grad=True   is_leaf=True   grad_fn=NoneType
RuntimeError: Only Tensors of floating point and complex dtype can require gradients
```

Note that `c` is a leaf: "leaf" means "has no `grad_fn`", and a result computed purely from non-grad tensors has none.

### The most common leaf mistake: moving or casting after `requires_grad`

Operations such as `.to(device)`, `.double()`, `.cuda()` and `* 1.0` are **operations**, so if you apply them after setting `requires_grad=True`, the result is a non-leaf and its `.grad` stays `None`. The gradient instead flows back to the original tensor, which you probably threw away.

```python
import torch
import warnings

w_bad = torch.randn(3, requires_grad=True).double()   # cast AFTER requires_grad
w_good = torch.randn(3, dtype=torch.float64, requires_grad=True)

loss = (w_bad ** 2).sum() + (w_good ** 2).sum()
loss.backward()

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print("w_bad.is_leaf :", w_bad.is_leaf, " w_bad.grad :", w_bad.grad)
print("warning issued:", len(caught) > 0)
print("w_good.is_leaf:", w_good.is_leaf, " w_good.grad is None:", w_good.grad is None)
```

**What you should see.** `w_bad.is_leaf : False  w_bad.grad : None`, `warning issued: True` (PyTorch warns: *"The .grad attribute of a Tensor that is not a leaf Tensor is being accessed..."*), and `w_good.is_leaf: True  w_good.grad is None: False`. The fix is to create the tensor with the right dtype and device first and only then ask for gradients: `torch.randn(3, dtype=torch.float64, device=dev, requires_grad=True)` or `torch.randn(3).double().requires_grad_()`.

### Freezing and unfreezing

Setting `requires_grad=False` on a leaf excludes it from the graph: its `AccumulateGrad` node is never created and no gradient is computed for it. This is how you freeze part of a model for fine-tuning ([Chapter 21](21-self-supervised-finetuning.md)). You can only change `requires_grad` on leaves; on a non-leaf, PyTorch raises *"you can only change requires_grad flags of leaf variables"*, with a hint to use `detach()` if you want a non-grad version.

```python
import torch

torch.manual_seed(0)
W1 = torch.randn(4, 4, requires_grad=True)
W2 = torch.randn(4, 1, requires_grad=True)
x = torch.randn(8, 4)

W1.requires_grad_(False)                   # freeze the first layer
out = torch.tanh(x @ W1) @ W2
out.sum().backward()
print("W1.grad:", W1.grad, " W2.grad shape:", tuple(W2.grad.shape))

h = x @ W2.expand(4, 4)                    # a non-leaf
try:
    h.requires_grad = False
except RuntimeError as err:
    print("RuntimeError:", str(err).split(".")[0])
```

**What you should see.** `W1.grad: None  W2.grad shape: (4, 1)` and `RuntimeError: you can only change requires_grad flags of leaf variables`. No work was spent on `W1`'s gradient at all.

!!! warning "`requires_grad` on data is almost always a mistake"
    Inputs `x` and targets `y` should not require gradients unless you really want $\partial\mathcal{L}/\partial x$ (adversarial examples, saliency maps, physics-informed losses, forces in [Chapter 28](28-ml-interatomic-potentials.md)). Asking for them by accident makes autograd store extra tensors and compute extra gradients.

---

## 4.4 `backward()`, `torch.autograd.grad` and vector–Jacobian products

### Scalar outputs

For a scalar $L$, `L.backward()` computes $\partial L/\partial\theta$ for every leaf $\theta$ that requires gradients and **adds** it into `theta.grad`. Internally the engine starts with the seed $\bar L = 1$ and walks the graph in reverse topological order, calling each node's VJP. Let us check the textbook example $L=(wx+b)^2$ by hand: with $x=2$, $w=3$, $b=1$ we have $y=wx+b=7$, $L=49$, and
$$
\frac{\partial L}{\partial w}=2y\,x=28,\qquad\frac{\partial L}{\partial x}=2y\,w=42,\qquad\frac{\partial L}{\partial b}=2y=14 .
$$

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
L = (w * x + b) ** 2
L.backward()
print(L.item(), w.grad.item(), x.grad.item(), b.grad.item())
```

**What you should see.** `49.0 28.0 42.0 14.0`, exactly the hand computation.

### Non-scalar outputs: the `gradient` argument is a cotangent vector

If $\mathbf{y}=f(\mathbf{x})\in\mathbb{R}^m$ is not a scalar, "the gradient" is not defined — the derivative is a Jacobian $J\in\mathbb{R}^{m\times n}$, and reverse mode computes **vector–Jacobian products** $\mathbf{v}^\top J$. So `y.backward()` on a non-scalar raises *"grad can be implicitly created only for scalar outputs"*, and you must pass the vector: `y.backward(gradient=v)`. The result in `x.grad` is $J^\top\mathbf{v}$, which equals the gradient of the scalar $\mathbf{v}\cdot\mathbf{y}$. With $\mathbf{v}=\mathbf{1}$ that is the gradient of `y.sum()`.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2                              # J = diag(2x)
try:
    y.backward()
except RuntimeError as err:
    print("RuntimeError:", err)

v = torch.tensor([1.0, 0.1, 0.01])
y.backward(gradient=v)                  # x.grad = J^T v = 2x * v
print("J^T v       :", x.grad)

x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
(x2 ** 2 * v).sum().backward()          # same thing as a scalar
print("grad(v . y) :", x2.grad)
```

**What you should see.**

```text
RuntimeError: grad can be implicitly created only for scalar outputs
J^T v       : tensor([2.0000, 0.4000, 0.0600])
grad(v . y) : tensor([2.0000, 0.4000, 0.0600])
```

The two are identical: passing `gradient=v` is the same as backpropagating the scalar $\mathbf{v}\cdot\mathbf{y}$. This is not a detail. Every node in the graph receives an upstream cotangent with the shape of its output and returns cotangents with the shapes of its inputs; `gradient=` merely seeds the first one.

!!! tip "Shapes in the backward pass"
    The gradient of a scalar with respect to a tensor always has the **same shape** as that tensor: `w.grad.shape == w.shape`. Every VJP preserves this invariant, which is a powerful debugging check. When an operation broadcasts in the forward pass (`x + b` with `b` of shape `(3,)` and `x` of shape `(8, 3)`), its VJP **sums over the broadcast dimensions** so that `b.grad` has shape `(3,)` again ([Chapter 3](03-tensors-advanced.md)).

### Building a full Jacobian row by row

Since one backward pass gives one row $\mathbf{e}_i^\top J$, a full Jacobian of $f:\mathbb{R}^n\to\mathbb{R}^m$ costs $m$ backward passes. Here is the loop written by hand (Chapter 5 shows `torch.autograd.functional.jacobian` and `torch.func.jacrev`, which do the same thing faster with `vmap`):

```python
import torch

def f(x):
    return torch.stack([x[0] * x[1], torch.sin(x[2]), x.sum() ** 2])

x = torch.tensor([1.0, 2.0, 0.0], requires_grad=True)
y = f(x)
rows = []
for i in range(y.numel()):
    (g,) = torch.autograd.grad(y[i], x, retain_graph=True)
    rows.append(g)
J = torch.stack(rows)
print(J)
```

**What you should see.**

```text
tensor([[2., 1., 0.],
        [0., 0., 1.],
        [6., 6., 6.]])
```

Row 1: $\partial(x_0x_1)/\partial\mathbf{x}=(x_1,x_0,0)=(2,1,0)$. Row 2: $\partial\sin x_2/\partial\mathbf{x}=(0,0,\cos 0)=(0,0,1)$. Row 3: $\partial(\sum x)^2/\partial x_j=2\sum x=6$. Note `retain_graph=True`: we backpropagate through the same graph three times (Section 4.6).

### `torch.autograd.grad`: gradients as return values

`backward()` has a side effect (it accumulates into `.grad` of all leaves). `torch.autograd.grad(outputs, inputs)` is the functional alternative: it returns a tuple of gradients for exactly the `inputs` you list, and does **not** touch `.grad`. Its main arguments:

| Argument | Meaning |
|---|---|
| `outputs` | tensor(s) to differentiate |
| `inputs` | tensor(s) to differentiate with respect to (need not be leaves!) |
| `grad_outputs` | the cotangent $\mathbf{v}$ for non-scalar outputs (like `gradient=` in `backward`) |
| `retain_graph` | keep the graph for another backward pass (default: same as `create_graph`) |
| `create_graph` | record the backward pass itself, enabling higher derivatives ([Chapter 5](05-autograd-advanced.md)) |
| `allow_unused` | return `None` for inputs that do not influence the outputs instead of raising |
| `materialize_grads` | (PyTorch 2.x) return zeros instead of `None` for unused inputs |

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
u = torch.tensor(5.0, requires_grad=True)
h = x ** 2              # intermediate, not a leaf
y = h * 4

(dy_dh, dy_dx) = torch.autograd.grad(y, (h, x), retain_graph=True)
print("dy/dh =", dy_dh.item(), " dy/dx =", dy_dx.item(), " x.grad =", x.grad)

try:
    torch.autograd.grad(y, (x, u), retain_graph=True)
except RuntimeError as err:
    print("RuntimeError:", str(err)[:60], "...")

print(torch.autograd.grad(y, (x, u), allow_unused=True, retain_graph=True))
print(torch.autograd.grad(y, (x, u), materialize_grads=True))
```

**What you should see.**

```text
dy/dh = 4.0  dy/dx = 24.0  x.grad = None
RuntimeError: The differentiated Tensor at index 1 appears to not have bee ...
(tensor(24.), None)
(tensor(24.), tensor(0.))
```

`autograd.grad` can differentiate with respect to an intermediate (`h`), which `backward()` cannot report without `retain_grad()`, and `x.grad` was left untouched. Use `torch.autograd.grad` whenever the gradient is a *value in your computation* (a force, a penalty term, a meta-learning step, a physics residual) rather than something an optimizer will consume.

### What the engine does, in order

Calling `L.backward()` (or `autograd.grad`) runs the C++ autograd engine:

1. Collect the graph reachable from `L.grad_fn`, count dependencies of every node (how many gradients it must wait for).
2. Seed the root with $\bar L=1$ (or your `gradient`).
3. Execute nodes in a topological order: a node runs once **all** gradients flowing into it have arrived and been summed. If a tensor was used twice in the forward pass (`y = x * x` or a residual connection), its gradients from both uses are summed here — this is the multivariate chain rule.
4. At `AccumulateGrad` nodes, add the gradient into `leaf.grad` (create it if `None`).
5. Unless `retain_graph=True`, free the saved tensors of every node as soon as it has run.

On CPU the engine runs on the calling thread; with CUDA tensors it uses one worker thread per device. Gradient computations are ordinary tensor operations, so they run on the same device as the forward pass.

---

## 4.5 Gradient accumulation, `zero_grad` and non-leaf gradients

### `.grad` accumulates — by design

`AccumulateGrad` **adds** into `leaf.grad`; it never overwrites an existing gradient. Calling `backward()` twice (on two graphs) therefore sums the two gradients. This is deliberate: it is what lets you split a large batch into micro-batches and sum their gradients before one optimizer step ("gradient accumulation", [Chapter 10](10-training-loop.md)), and it is what makes a parameter shared between two parts of a network receive the sum of both gradients. The flip side is that you must **reset** gradients before each new step, otherwise they keep growing.

```python
import torch

w = torch.tensor(1.0, requires_grad=True)
for step in range(3):
    loss = 3 * w            # dloss/dw = 3
    loss.backward()
    print(f"step {step}: w.grad = {w.grad.item()}")

w.grad = None               # reset (what optimizer.zero_grad() does by default)
(3 * w).backward()
print("after reset:", w.grad.item())
```

**What you should see.** `step 0: w.grad = 3.0`, `step 1: w.grad = 6.0`, `step 2: w.grad = 9.0`, then `after reset: 3.0`. A forgotten `zero_grad()` is one of the classic silent bugs: training still "works", but the effective learning rate grows linearly with the step count until the loss explodes.

### Zeroing: `None` versus zeros

There are two ways to reset:

* `w.grad = None` (or `optimizer.zero_grad()`, whose default since PyTorch 2.0 is `set_to_none=True`): frees the gradient tensor. The next backward pass allocates a fresh one and simply **writes** into it, which saves a memory pass and a kernel launch.
* `w.grad.zero_()` (or `zero_grad(set_to_none=False)`): keeps the tensor and fills it with zeros, so the next backward pass adds into zeros.

The results are numerically identical, but code that reads `p.grad` must cope with `None` (for example a parameter that did not take part in this forward pass, which keeps `grad=None`). Optimizers in `torch.optim` skip parameters whose `.grad is None`; this is subtly different from a zero gradient for optimizers with momentum or weight decay ([Chapter 8](08-losses-optimizers.md)), because a zero gradient still triggers a momentum and decay update.

### Shared parameters receive summed gradients

```python
import torch

w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(5.0)
y = w * x + w ** 3          # w used twice
y.backward()
print(w.grad.item(), "=", x.item(), "+ 3 * 2**2 =", x.item() + 3 * 2.0 ** 2)
```

**What you should see.** `17.0 = 5.0 + 3 * 2**2 = 17.0`. The two paths contribute $x=5$ and $3w^2=12$, and the engine sums them at `w`'s `AccumulateGrad` node.

### Gradients of non-leaf tensors: `retain_grad()`

Intermediate tensors receive gradients during the backward pass (they flow through their `grad_fn`), but by default those gradients are discarded once used, to save memory. To keep one, call `.retain_grad()` on it **before** `backward()`:

```python
import torch

x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
h = x * 2
h.retain_grad()
y = torch.relu(h)
y.retain_grad()
loss = (y ** 2).sum()
loss.backward()
print("dL/dy:", y.grad)       # 2y
print("dL/dh:", h.grad)       # 2y * 1[h > 0]
print("dL/dx:", x.grad)       # 2 * dL/dh
print("h.retains_grad:", h.retains_grad, " x.retains_grad:", x.retains_grad)
```

**What you should see.**

```text
dL/dy: tensor([ 4.,  0., 12.])
dL/dh: tensor([ 4.,  0., 12.])
dL/dx: tensor([ 8.,  0., 24.])
h.retains_grad: True  x.retains_grad: False
```

For the negative entry, $h=-4$ so $y=0$, $\partial L/\partial y=0$ and the ReLU blocks the gradient anyway. (`retains_grad` is `False` for leaves because they keep their gradient through `AccumulateGrad`, not through retention.) If you want the gradient with respect to an intermediate as a *value* rather than an attribute, `torch.autograd.grad(loss, h)` is cleaner.

---

## 4.6 The life of a graph: `retain_graph` and freed buffers

After a backward pass the engine frees each node's saved tensors (the default `retain_graph=False`). The graph's nodes may still exist (they are referenced by `loss.grad_fn`), but they are empty shells. A second backward through the same nodes then fails:

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.exp(x) * x        # saves tensors
y.backward()
print("first :", x.grad.item())
try:
    y.backward()
except RuntimeError as err:
    print("RuntimeError:", str(err)[:72], "...")

x.grad = None
y = torch.exp(x) * x
y.backward(retain_graph=True)
y.backward()                 # fine now; gradients accumulate
print("twice :", x.grad.item(), "= 2 *", (torch.exp(x) * (1 + x)).item())
```

**What you should see.**

```text
first : 22.16716766357422
RuntimeError: Trying to backward through the graph a second time (or directly access s ...
twice : 44.33433532714844 = 2 * 22.16716766357422
```

(the derivative is $e^x(1+x)=3e^2\approx22.167$.) The full error message also suggests `retain_graph=True`. Before following that advice, ask *why* you are going backwards twice:

* **Legitimate:** you need several VJPs of the same forward pass (rows of a Jacobian, two losses whose gradients you want separately, GAN tricks). Then `retain_graph=True` on all but the last call is correct.
* **A bug (most common):** some tensor from the *previous* iteration is still part of the current graph. The textbook case is an RNN hidden state or a running total carried across training steps without `detach()`: the second iteration's graph reaches back into the first iteration's already-freed graph. Adding `retain_graph=True` "fixes" the error but makes every step backpropagate through **all** previous steps, so memory and time grow without bound. The right fix is to `detach()` the carried state (Section 4.8; truncated backpropagation through time in [Chapter 14](14-rnns.md)).

```python
import torch

torch.manual_seed(0)
W = torch.randn(4, 4, requires_grad=True)
h = torch.zeros(4)
for step in range(3):
    h = torch.tanh(W @ h + 1.0)
    loss = h.pow(2).sum()
    try:
        loss.backward()
        print(f"step {step}: ok")
    except RuntimeError:
        print(f"step {step}: RuntimeError (graph of step {step-1} already freed)")
    h = h.detach() if step >= 1 else h    # fix applied only from step 1 on
```

**What you should see.** `step 0: ok`, `step 1: RuntimeError (graph of step 0 already freed)`, `step 2: ok`. At step 1, `h` still carried step 0's graph, which had been freed by step 0's backward. From step 1 on we detach the hidden state, so step 2 builds a self-contained graph.

!!! warning "Memory leaks from keeping graphs alive"
    A graph lives as long as some Python object references its root. `total_loss += loss` (instead of `total_loss += loss.item()`) keeps **every** iteration's graph alive through the chain of `AddBackward0` nodes, and memory grows each step until you run out. When you log or accumulate a loss, use `.item()` or `.detach()`. [Chapter 12](12-debugging-profiling.md) shows how to find such leaks.

---

## 4.7 Turning tracking off: `no_grad`, `enable_grad`, `set_grad_enabled`, `inference_mode`

Recording a graph costs time and memory. When you do not need gradients — evaluation, inference, updating parameters in an optimizer, computing metrics — switch it off.

### `torch.no_grad()`

Inside `with torch.no_grad():`, operations do not record a graph: outputs have `requires_grad=False` and no `grad_fn`, even if their inputs require gradients. It also works as a decorator. Its two main uses:

1. **Inference/evaluation**: no saved tensors means far less memory.
2. **Parameter updates**: `w -= lr * w.grad` must not be recorded (and in-place updates of a leaf that requires grad are forbidden outside `no_grad`, Section 4.8).

```python
import torch

torch.manual_seed(0)
w = torch.randn(3, requires_grad=True)
x = torch.randn(3)

with torch.no_grad():
    y = (w * x).sum()
print("inside no_grad :", y.requires_grad, y.grad_fn)

@torch.no_grad()
def evaluate(w, x):
    return (w * x).sum()
print("decorated      :", evaluate(w, x).requires_grad)

with torch.no_grad():
    with torch.enable_grad():          # re-enable locally
        z = (w * x).sum()
print("enable_grad    :", z.requires_grad)

for flag in (True, False):
    with torch.set_grad_enabled(flag):  # conditional switch
        u = w * 2
    print(f"set_grad_enabled({flag}):", u.requires_grad)
print("is_grad_enabled outside:", torch.is_grad_enabled())
```

**What you should see.**

```text
inside no_grad : False None
decorated      : False
enable_grad    : True
set_grad_enabled(True): True
set_grad_enabled(False): False
is_grad_enabled outside: True
```

`torch.set_grad_enabled(is_train)` is handy in a single loop that serves both training and validation. Grad mode is **thread-local**: switching it off in one thread does not affect others.

!!! warning "`model.eval()` is not `no_grad()`"
    `model.eval()` changes the *behavior* of layers such as dropout and batch norm ([Chapter 11](11-init-norm-regularization.md)); it does nothing to gradient tracking. `torch.no_grad()` turns off tracking but leaves dropout active. For evaluation you almost always want **both**.

### `torch.inference_mode()`

`inference_mode` is a stricter, faster `no_grad`. Besides not recording graphs, it also skips the bookkeeping of **version counters and view tracking** on the tensors it creates. Tensors created inside are *inference tensors*, and they carry a permanent restriction: they can never be used later in an operation that autograd records (because autograd could not check whether they were modified). Use it for pure inference and serving code; use `no_grad` when the results may later feed a computation that requires gradients.

```python
import torch

torch.manual_seed(0)
w = torch.randn(3, requires_grad=True)

with torch.inference_mode():
    feats = torch.randn(3) * 2
print("is_inference:", feats.is_inference(), " requires_grad:", feats.requires_grad)

try:
    loss = (w * feats).sum()      # feats would have to be saved for backward
    loss.backward()
except RuntimeError as err:
    print("RuntimeError:", str(err)[:52], "...")

ok = (w * feats.clone()).sum()    # a normal clone is fine
ok.backward()
print("with clone, grad =", w.grad)
```

**What you should see.** `is_inference: True  requires_grad: False`, then `RuntimeError: Inference tensors cannot be saved for backward. Plea ...` (the message goes on to suggest cloning) and finally `with clone, grad = tensor([ 1.1369, -2.1690, -2.7972])`, the cloned features themselves, since $\partial(\mathbf{w}\cdot\mathbf{f})/\partial\mathbf{w}=\mathbf{f}$. Cloning an inference tensor *outside* inference mode produces a normal tensor, which is the documented way out.

| Context | Records graph | Version counters / view tracking | Results usable in autograd later | Typical use |
|---|---|---|---|---|
| default (grad mode) | yes | yes | yes | training |
| `no_grad` | no | yes | yes | evaluation, optimizer updates |
| `inference_mode` | no | no | **no** (inference tensors) | serving, pure inference |

---

## 4.8 `detach`, `.data`, and in-place operations

### `detach()`

`t.detach()` returns a **new tensor that shares storage** with `t` but is cut out of the graph: `requires_grad=False`, `grad_fn=None`, a leaf. Gradients will not flow through it. Uses:

* stopping gradients deliberately (a target network in DQN, [Chapter 22](22-reinforcement-learning.md); a "stop-gradient" branch in BYOL, [Chapter 21](21-self-supervised-finetuning.md); the "straight-through estimator" below);
* carrying state between iterations without carrying the graph (Section 4.6);
* converting to NumPy: `t.detach().cpu().numpy()` (`.numpy()` refuses a tensor that requires grad).

Because storage is shared, modifying the detached tensor in place also modifies the original — and autograd will notice, because both share the same **version counter** ([Chapter 3](03-tensors-advanced.md)).

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 3
d = y.detach()
print(d.requires_grad, d.is_leaf, d.data_ptr() == y.data_ptr())

try:
    x.numpy()
except RuntimeError as err:
    print("RuntimeError:", str(err)[:48], "...")
print(x.detach().numpy())

# straight-through estimator: forward = round(y), backward = identity
y_st = y + (torch.round(y / 4) * 4 - y).detach()
y_st.sum().backward()
print("forward value:", y_st.detach(), " grad:", x.grad)
```

**What you should see.**

```text
False True True
RuntimeError: Can't call numpy() on Tensor that requires grad. ...
[1. 2.]
forward value: tensor([4., 8.])  grad: tensor([3., 3.])
```

The straight-through estimator is a widely used idiom: in the forward pass the detached correction turns `y` into its rounded value, but in the backward pass the correction is a constant, so the gradient is that of `y` itself ($\partial(3x)/\partial x=3$). It is how quantization-aware training ([Chapter 26](26-deployment.md)) and VQ-VAEs push gradients through non-differentiable rounding.

### Why `.data` is dangerous

`t.data` is the old (pre-2018) way to get an untracked view. It is like `detach()` but **does not share the version counter**, so autograd cannot detect in-place changes made through it and will silently compute wrong gradients:

```python
import torch

for method in ("detach", "data"):
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = x.exp()                       # ExpBackward0 saves its output y
    alias = y.detach() if method == "detach" else y.data
    alias.zero_()                     # in-place change of the saved tensor
    try:
        y.sum().backward()
        print(f"{method:6}: grad = {x.grad}  (true grad is exp(x) = {torch.exp(torch.tensor([1.0, 2.0]))})")
    except RuntimeError as err:
        print(f"{method:6}: RuntimeError: {str(err)[:60]} ...")
```

**What you should see.**

```text
detach: RuntimeError: one of the variables needed for gradient computation has bee ...
data  : grad = tensor([0., 0.])  (true grad is exp(x) = tensor([2.7183, 7.3891]))
```

With `detach()`, the shared version counter lets autograd catch the corruption and raise. With `.data`, the gradient is silently **wrong**: zero instead of $e^x$. Never use `.data` in new code; inside `torch.no_grad()` you can modify parameters directly (`p.mul_(0.9)`), which is what `torch.optim` does.

### In-place operations and the version counter

Every tensor has a version counter (`t._version`) that increments on each in-place modification. When a node saves a tensor for backward, it also records the version at that moment; during backward it compares, and raises if the saved tensor has been modified since. This catches the most dangerous class of autograd bugs.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = torch.sigmoid(x)            # SigmoidBackward0 saves its OUTPUT y
print("version before:", y._version)
y.mul_(2)                       # in-place on a saved tensor
print("version after :", y._version)
try:
    y.sum().backward()
except RuntimeError as err:
    msg = str(err)
    print(msg[:66])
    print("..." + msg[msg.find("is at version"):msg.find("is at version") + 47])

# The same in-place op is harmless when nothing saved y:
x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
z = x2 + 1                      # AddBackward0 saves nothing
z.mul_(2)                       # fine: MulBackward0 saves the scalar 2, not z
z.sum().backward()
print("grad through add + in-place mul:", x2.grad)
```

**What you should see.**

```text
version before: 0
version after : 1
one of the variables needed for gradient computation has been modi
...is at version 1; expected version 0 instead. Hi
grad through add + in-place mul: tensor([2., 2., 2.])
```

The full message names the offending tensor's shape and the node (`SigmoidBackward0`) and hints at `torch.autograd.set_detect_anomaly(True)` to locate the forward operation responsible ([Chapter 12](12-debugging-profiling.md)). Whether an in-place op is safe depends on whether **some node saved** the tensor you overwrite, which in turn depends on the backward formula of the neighboring ops: `sigmoid`, `exp`, `tanh` save outputs; `mul`, `pow`, `sin`, `log` save inputs; `add`, `sub` save nothing. When in doubt, use the out-of-place version — the memory saving of in-place ops is usually small and PyTorch's caching allocator recycles memory anyway.

### In-place on a leaf that requires grad

A leaf that requires gradients cannot be modified in place in grad mode: its `AccumulateGrad` node would be meaningless if the value it accumulates into changed under it.

```python
import torch

w = torch.ones(3, requires_grad=True)
try:
    w.add_(1)
except RuntimeError as err:
    print("RuntimeError:", err)
with torch.no_grad():
    w.add_(1)               # allowed: this is how optimizers update parameters
print(w, w.is_leaf)
```

**What you should see.** `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.`, then `tensor([2., 2., 2.], requires_grad=True) True`. In-place updates under `no_grad` keep the tensor a leaf, so the next forward pass builds a fresh graph from it.

---

## 4.9 Tensor hooks

A **hook** is a function that autograd calls during the backward pass. Tensor hooks are registered with `t.register_hook(fn)`; `fn(grad)` is called with the gradient flowing into `t` and may return a **replacement** gradient (or `None` to leave it unchanged). The call returns a handle whose `.remove()` method unregisters the hook. Hooks let you inspect, log, clip or modify gradients without touching the model code. (Module-level hooks — forward, forward-pre and full backward hooks on `nn.Module` — are covered in [Chapter 7](07-nn-module.md).)

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
h = x * 2
seen = []
handle_log = h.register_hook(lambda g: seen.append(g.clone()))   # inspect
handle_mod = h.register_hook(lambda g: g * 10)                     # modify
(h ** 2).sum().backward()
print("seen in h  :", seen[0])          # 2h = 4x
print("x.grad     :", x.grad)           # 10 * 4x * 2

handle_mod.remove()
x.grad = None
h = x * 2
h.register_hook(lambda g: print("hook on new h got", g))
(h ** 2).sum().backward()
print("x.grad     :", x.grad)
```

**What you should see.**

```text
seen in h  : tensor([ 4.,  8., 12.])
x.grad     : tensor([ 80., 160., 240.])
hook on new h got tensor([ 4.,  8., 12.])
x.grad     : tensor([ 8., 16., 24.])
```

Hooks registered on the same tensor run in registration order, each receiving the output of the previous one. Notice that the second half needs a *new* `h`: hooks belong to a tensor, and the old `h` (with its logging hook) is no longer in the graph.

### Where hooks fire, and leaf hooks

* A hook on a **non-leaf** fires when the gradient with respect to that tensor has been fully accumulated (all paths summed), before it is passed on to its `grad_fn`. Modifying it changes everything upstream.
* A hook on a **leaf** fires before the gradient is accumulated into `.grad`; its return value is what gets accumulated.
* `t.register_post_accumulate_grad_hook(fn)` (leaves only, PyTorch 2.1+) fires **after** `.grad` has been updated, and `fn(t)` receives the tensor itself. This is the building block for "optimizer in the backward pass", which updates each parameter as soon as its gradient is ready and frees the gradient immediately to save memory.

```python
import torch

torch.manual_seed(0)
w = torch.randn(3, requires_grad=True)
lr = 0.1
w0 = w.detach().clone()

def sgd_in_backward(p):
    with torch.no_grad():
        p.add_(p.grad, alpha=-lr)
    p.grad = None               # free the gradient right away

w.register_post_accumulate_grad_hook(sgd_in_backward)
loss = (w ** 2).sum()           # grad = 2w
loss.backward()
print("updated as w - 0.1*2w :", torch.allclose(w.detach(), w0 * 0.8))
print("grad freed            :", w.grad is None)
```

**What you should see.** `updated as w - 0.1*2w : True` and `grad freed : True`. The parameter was updated during the backward pass, and its gradient never sat in memory alongside the others.

### Practical recipe: per-tensor gradient clipping and gradient statistics

```python
import torch

torch.manual_seed(0)
W1 = torch.randn(16, 8, requires_grad=True)
W2 = torch.randn(1, 16, requires_grad=True)
x = torch.randn(32, 8) * 10                       # badly scaled input -> large grads
stats = {}

def make_hook(name, max_norm):
    def hook(g):
        stats[name] = g.norm().item()
        n = g.norm()
        return g * (max_norm / n) if n > max_norm else g
    return hook

handles = [W1.register_hook(make_hook("W1", 1.0)), W2.register_hook(make_hook("W2", 1.0))]
loss = (torch.tanh(x @ W1.T) @ W2.T).pow(2).mean()
loss.backward()
print({k: round(v, 1) for k, v in stats.items()})
print("norms after hooks:", round(W1.grad.norm().item(), 4), round(W2.grad.norm().item(), 4))
for h in handles:
    h.remove()
```

**What you should see.** `{'W2': 7.1, 'W1': 11.4}` — the raw gradient norms, both well above 1 because of the badly scaled input (note that `W2`'s hook fired first: it is closer to the loss) — then `norms after hooks: 1.0 1.0`. For global norm clipping across all parameters, use `torch.nn.utils.clip_grad_norm_` after `backward()` ([Chapter 8](08-losses-optimizers.md)); hooks are for when you need per-tensor or per-layer behavior.

!!! warning "Hooks must not modify their argument in place"
    `def hook(g): g.mul_(2)` modifies a tensor that autograd may still need elsewhere (it may be shared between several consumers). Always **return** a new tensor. Hooks also live as long as the tensor: registering a hook inside a training loop on a persistent tensor (a parameter) adds another hook every iteration. Keep the handles and call `.remove()`.

---

## 4.10 Differentiating through tricky operations

Autograd differentiates the **program**, not the mathematical function you had in mind. At points where the function is not differentiable, or where the program takes a non-differentiable path, you get whatever the backward formula of each elementary op returns. Knowing these conventions saves hours of debugging.

### Kinks: `relu`, `abs`, `max`, `clamp`

At a kink the derivative is not defined; PyTorch picks a **subgradient** convention:

| Operation | Gradient at the kink | Convention |
|---|---|---|
| `relu(x)` at $x=0$ | 0 | $\mathbb{1}[x>0]$ |
| `abs(x)` at $x=0$ | 0 | $\operatorname{sign}(0)=0$ |
| `clamp(x, lo, hi)` at $x=lo$ or $hi$ | 0 with Python-number bounds (½ with tensor bounds) | version-dependent: do not rely on it |
| `torch.max(x)` (full reduction) with ties | split evenly among the tied maxima | gradient is distributed |
| `torch.max(x, dim)` / `argmax` with ties | all to the one index returned | index-based |
| `torch.round`, `floor`, `sign` | 0 everywhere | piecewise constant |

```python
import torch

x = torch.tensor([0.0, 0.0, 0.0, 2.0, 2.0], requires_grad=True)
parts = {
    "relu(0)": torch.relu(x[0]),
    "abs(0)": torch.abs(x[1]),
    "clamp(0, 0, 1)": torch.clamp(x[2], 0.0, 1.0),
}
for name, val in parts.items():
    (g,) = torch.autograd.grad(val, x, retain_graph=True)
    print(f"{name:15}", g.tolist())

(g,) = torch.autograd.grad(torch.max(x), x)            # tie between x[3] and x[4]
print("max (tie)      ", g.tolist())
(g,) = torch.autograd.grad(torch.max(x, dim=0).values, x)
print("max(dim) (tie) ", g.tolist())
(g,) = torch.autograd.grad(torch.round(x * 1.3).sum(), x)
print("round          ", g.tolist())
```

**What you should see.**

```text
relu(0)         [0.0, 0.0, 0.0, 0.0, 0.0]
abs(0)          [0.0, 0.0, 0.0, 0.0, 0.0]
clamp(0, 0, 1)  [0.0, 0.0, 0.0, 0.0, 0.0]
max (tie)       [0.0, 0.0, 0.0, 0.5, 0.5]
max(dim) (tie)  [0.0, 0.0, 0.0, 1.0, 0.0]
round           [0.0, 0.0, 0.0, 0.0, 0.0]
```

Sitting exactly on a clamp boundary gives zero gradient in current PyTorch 2.x releases (when the bounds are tensors that require grad, the gradient is split ½–½ between the input and the bound; older releases returned 1). Such conventions are implementation details, so never build an algorithm that depends on the gradient exactly at a kink. The full reduction `max` splits the gradient between the two tied entries (each gets 0.5), whereas `max(dim=...)` sends it all to the index it returned. Rounding has zero gradient everywhere — which is why the straight-through estimator of Section 4.8 is needed when you want to learn through it.

### Integer-valued outputs stop gradients

`argmax`, `argsort`, comparisons (`x > 0`), `.long()` and `torch.nonzero` return integer or boolean tensors, which cannot carry gradients: anything computed from them alone is a constant to autograd. Indexing **with** an integer tensor is fine, though — the gradient flows into the indexed values (and is scattered back to the selected positions). Likewise `sort` and `topk` are differentiable in their **values** output.

```python
import torch

x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
idx = torch.argmax(x)
print("argmax requires_grad:", idx.requires_grad, idx.dtype)

vals, order = torch.sort(x, descending=True)
loss = vals[0] * 10 + vals[1]               # largest * 10 + second
loss.backward()
print("sorted:", vals.tolist(), " order:", order.tolist(), " grad:", x.grad.tolist())

x.grad = None
picked = x[torch.tensor([0, 0, 2])]         # x[0] picked twice
picked.sum().backward()
print("index with repeats grad:", x.grad.tolist())
```

**What you should see.**

```text
argmax requires_grad: False torch.int64
sorted: [3.0, 2.0, 1.0]  order: [0, 2, 1]  grad: [10.0, 0.0, 1.0]
index with repeats grad: [2.0, 0.0, 1.0]
```

The gradient of the sorted values is routed back through the permutation: the largest element (`x[0]`) gets 10, the second largest (`x[2]`) gets 1. Repeated indices **accumulate**: `x[0]` was picked twice, so its gradient is 2. (This is the `index_put_(accumulate=True)` / `scatter_add` in the backward of indexing, [Chapter 3](03-tensors-advanced.md).)

### The `torch.where` NaN trap

A very common bug: you guard against an invalid value with `torch.where`, the forward pass is clean, yet the gradient is NaN. The reason is that **both branches are computed** and both are differentiated; the backward of `where` multiplies the unselected branch's gradient by zero — but $0\times\infty=\text{NaN}$ and $0\times\text{NaN}=\text{NaN}$.

```python
import torch

x = torch.tensor([-1.0, 0.0, 4.0], requires_grad=True)

# Naive: sqrt(x) where x > 0, else 0
y = torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))
y.sum().backward()
print("naive  forward:", y.tolist(), " grad:", x.grad.tolist())

# Safe: make the input of the dangerous op valid everywhere first ("double where")
x.grad = None
safe_x = torch.where(x > 0, x, torch.ones_like(x))
y = torch.where(x > 0, torch.sqrt(safe_x), torch.zeros_like(x))
y.sum().backward()
print("safe   forward:", y.tolist(), " grad:", x.grad.tolist())
```

**What you should see.**

```text
naive  forward: [0.0, 0.0, 2.0]  grad: [nan, nan, 0.25]
safe   forward: [0.0, 0.0, 2.0]  grad: [0.0, 0.0, 0.25]
```

At $x=-1$, $\sqrt{x}=\text{NaN}$ and its derivative is NaN; at $x=0$, $\frac{1}{2\sqrt{x}}=\infty$, and $0\cdot\infty=\text{NaN}$. The fix ("double `where`") feeds the dangerous operation a harmless value where its result will be discarded anyway. The same trap appears with `log(x)` at $x\le0$, `x / y` at $y=0$, and `acos` at $\pm1$.

### Norms and square roots at zero

$\|\mathbf{r}\|=\sqrt{\sum r_i^2}$ is not differentiable at $\mathbf{r}=\mathbf{0}$. PyTorch's `torch.linalg.vector_norm` defines the gradient there as zero (a subgradient), but writing the norm by hand as `torch.sqrt((r**2).sum())` gives NaN, because $\frac{1}{2\sqrt{0}}=\infty$ multiplies a zero. In molecular simulations this bites when a distance between an atom and **itself** enters the computation (the diagonal of a distance matrix).

```python
import torch

r = torch.zeros(3, requires_grad=True)
(g1,) = torch.autograd.grad(torch.linalg.vector_norm(r), r)
(g2,) = torch.autograd.grad(torch.sqrt((r ** 2).sum()), r)
(g3,) = torch.autograd.grad(torch.sqrt((r ** 2).sum() + 1e-12), r)
print("vector_norm  :", g1.tolist())
print("manual sqrt  :", g2.tolist())
print("sqrt + eps   :", g3.tolist())
```

**What you should see.** `vector_norm  : [0.0, 0.0, 0.0]`, `manual sqrt  : [nan, nan, nan]`, `sqrt + eps   : [0.0, 0.0, 0.0]`. Prefer the library function, add a small $\epsilon$ inside the square root, or mask the diagonal before taking the root.

### Leaving the graph without noticing

Anything that converts to a Python number or a NumPy array leaves the autograd world: `.item()`, `.tolist()`, `float(t)`, `t.numpy()`, `np.exp(t.detach().numpy())`, and creating a new tensor from values with `torch.tensor(...)`. The result is a constant. Python control flow on tensor values is fine (the branch taken is recorded), but its *condition* is not differentiated.

```python
import math
import torch

x = torch.tensor(1.0, requires_grad=True)
a = torch.tensor(math.exp(x.item()))        # left the graph
b = torch.exp(x)                            # stays in the graph
c = torch.tensor([x, 2 * x])                # torch.tensor copies the VALUES
d = torch.stack([x, 2 * x])                 # stack keeps the graph
print(a.requires_grad, b.requires_grad, c.requires_grad, d.requires_grad)

y = x ** 2 if x > 0 else -x                 # data-dependent control flow
y.backward()
print("branch taken: x**2, grad =", x.grad.item())
```

**What you should see.** `False True False True` (PyTorch also prints a `UserWarning` for `torch.tensor(...)` on tensors that require grad, recommending `detach().clone()`), then `branch taken: x**2, grad = 2.0`. To assemble tensors from pieces of other tensors, use `torch.stack`, `torch.cat`, or index assignment into a tensor created by an op (`out = x.new_zeros(...)` then `out[0] = x`, which records `CopySlices`).

---

## 4.11 Putting it together: training with raw autograd

With these pieces, a complete training loop needs no `nn` or `optim` at all. We fit $y=\sin(2\pi x)$ with a one-hidden-layer network, using only tensors, autograd and manual SGD updates. Every line maps onto a concept from this chapter.

```python
import math
import torch

torch.manual_seed(0)
X = torch.linspace(-1, 1, 128).unsqueeze(1)          # data: no grad
Y = torch.sin(2 * math.pi * X)

H = 32
W1 = (torch.randn(1, H) * 1.0).requires_grad_()       # leaves: create, THEN require grad
b1 = torch.zeros(H, requires_grad=True)
W2 = (torch.randn(H, 1) / H**0.5).requires_grad_()
b2 = torch.zeros(1, requires_grad=True)
params = [W1, b1, W2, b2]

lr = 0.1
for step in range(3001):
    pred = torch.tanh(X @ W1 + b1) @ W2 + b2          # forward: graph is recorded
    loss = ((pred - Y) ** 2).mean()
    for p in params:                                  # zero (set to None)
        p.grad = None
    loss.backward()                                   # reverse sweep, fills p.grad
    with torch.no_grad():                             # update is not part of the graph
        for p in params:
            p -= lr * p.grad
    if step % 1000 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")   # .item(): no graph kept alive

print("all params still leaves:", all(p.is_leaf for p in params))
```

**What you should see.** `step    0  loss 0.4924`, `step 1000  loss 0.1077`, `step 2000  loss 0.0690`, `step 3000  loss 0.0589` — a steady decrease (plain SGD on this problem is slow; Adam in [Chapter 8](08-losses-optimizers.md) reaches $10^{-3}$ in far fewer steps) — and `all params still leaves: True`. Note the order of the pieces: zero, backward, update under `no_grad`, log with `.item()`. [Chapter 7](07-nn-module.md) and [Chapter 8](08-losses-optimizers.md) wrap exactly these steps in `nn.Module` and `torch.optim`.

---

## 4.12 Worked examples

### Worked example 4.1 — Forces from a Lennard-Jones potential

In atomistic simulation the force on atom $i$ is minus the gradient of the potential energy, $\mathbf{F}_i=-\partial E/\partial\mathbf{r}_i$. With autograd we only write the energy; forces come for free and are automatically consistent with it (energy conservation in molecular dynamics depends on that consistency). This is the core idea behind machine-learned interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)).

The Lennard-Jones pair energy is $\phi(r)=4\epsilon\left[(\sigma/r)^{12}-(\sigma/r)^6\right]$ and the total energy is $E=\sum_{i<j}\phi(r_{ij})$. The analytic force on atom $i$ is
$$
\mathbf{F}_i=-\sum_{j\ne i}\phi'(r_{ij})\frac{\mathbf{r}_i-\mathbf{r}_j}{r_{ij}},\qquad
\phi'(r)=\frac{24\epsilon}{r}\left[(\sigma/r)^6-2(\sigma/r)^{12}\right].
$$

```python
import torch

torch.manual_seed(0)
eps, sig = 1.0, 1.0
# 8 atoms on a slightly perturbed cube of side 1.12 (near the LJ minimum 2^(1/6))
grid = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.float64)
pos = (1.12 * grid + 0.05 * torch.randn(8, 3, dtype=torch.float64)).requires_grad_()

def lj_energy(pos):
    diff = pos[:, None, :] - pos[None, :, :]                 # (N, N, 3)
    n = pos.shape[0]
    iu = torch.triu_indices(n, n, offset=1)                  # i < j pairs only: no self-distance
    r = torch.linalg.vector_norm(diff[iu[0], iu[1]], dim=-1)
    sr6 = (sig / r) ** 6
    return (4 * eps * (sr6 ** 2 - sr6)).sum()

E = lj_energy(pos)
(grad,) = torch.autograd.grad(E, pos)
F_ad = -grad

# analytic forces for comparison
with torch.no_grad():
    diff = pos[:, None, :] - pos[None, :, :]
    r = diff.norm(dim=-1) + torch.eye(8, dtype=torch.float64)     # avoid 0 on the diagonal
    sr6 = (sig / r) ** 6
    dphi = 24 * eps / r * (sr6 - 2 * sr6 ** 2)
    dphi.fill_diagonal_(0.0)
    F_an = -(dphi[..., None] * diff / r[..., None]).sum(dim=1)

print(f"E = {E.item():.6f}")
print("max |F_ad - F_an| =", f"{(F_ad - F_an).abs().max().item():.2e}")
print("total force (Newton's 3rd law):", f"{F_ad.sum(0).abs().max().item():.2e}")
```

**What you should see.** `E = -13.564306`, `max |F_ad - F_an| = 3.55e-15` (float64 round-off) and a total force of `2.89e-15`: autograd reproduces the analytic forces, and momentum conservation ($\sum_i\mathbf{F}_i=0$) holds automatically because the energy depends only on differences of positions.

Three details matter. (1) We used only pairs $i<j$, so no zero distance enters a norm (Section 4.10). (2) We asked for `torch.autograd.grad`, not `backward`, because the forces are a *value* we use, not something to accumulate. (3) Float64 is the norm in molecular simulation; [Chapter 6](06-numerics-linalg.md) explains why.

### Worked example 4.2 — Logistic regression: autograd versus the textbook gradient

For logistic regression with $p_i=\sigma(\mathbf{x}_i^\top\mathbf{w}+b)$ and the mean binary cross-entropy, the gradient is $\nabla_{\mathbf{w}}\mathcal{L}=\frac{1}{N}X^\top(\mathbf{p}-\mathbf{y})$ and $\partial\mathcal{L}/\partial b=\frac{1}{N}\sum_i(p_i-y_i)$. We check autograd against it and then train.

```python
import torch

torch.manual_seed(0)
N, D = 200, 2
X = torch.randn(N, D)
w_true = torch.tensor([2.0, -3.0])
y = (torch.sigmoid(X @ w_true + 0.5) > torch.rand(N)).float()

w = torch.zeros(D, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

def loss_fn():
    logits = X @ w + b
    # stable form of BCE: softplus(z) - y*z  (Chapter 6 explains why)
    return (torch.nn.functional.softplus(logits) - y * logits).mean()

loss = loss_fn()
loss.backward()
with torch.no_grad():
    p = torch.sigmoid(X @ w + b)
    gw = X.T @ (p - y) / N
    gb = (p - y).mean()
print("grad w matches:", torch.allclose(w.grad, gw, atol=1e-6), " grad b matches:", torch.allclose(b.grad, gb.view(1), atol=1e-6))

for step in range(500):
    w.grad = None; b.grad = None
    loss = loss_fn()
    loss.backward()
    with torch.no_grad():
        w -= 1.0 * w.grad
        b -= 1.0 * b.grad
with torch.no_grad():
    acc = ((X @ w + b > 0).float() == y).float().mean()
print(f"final loss {loss.item():.3f}, w = {w.detach().numpy().round(2)}, b = {b.item():.2f}, acc = {acc:.2f}")
```

**What you should see.** `grad w matches: True  grad b matches: True`, then a final line with `final loss 0.315, w = [ 2.37 -3.06], b = 0.53, acc = 0.88`: the weights point along the true $(2,-3)$ and the bias is close to the true $0.5$. Labels were sampled from the true model, so perfect accuracy is impossible.

### Worked example 4.3 — Differentiable simulation: aiming a projectile with air drag

Autograd differentiates through loops, so a time-stepping simulator is just a deep computational graph. A projectile with quadratic drag obeys $\dot{\mathbf{v}}=-g\hat{\mathbf{z}}-k|\mathbf{v}|\mathbf{v}$. We integrate it with explicit Euler for a fixed time, and find the launch angle that lands it at a target distance by gradient descent on the squared miss distance — backpropagating through 300 time steps.

```python
import math
import torch

g, k, speed, dt, steps = 9.81, 0.05, 20.0, 0.01, 300
target = 15.0

def landing_x(theta):
    pos = torch.zeros(2, dtype=torch.float64)
    vel = speed * torch.stack([torch.cos(theta), torch.sin(theta)])
    x_land = pos[0]
    for _ in range(steps):
        acc = torch.tensor([0.0, -g], dtype=torch.float64) - k * vel.norm() * vel
        new_pos = pos + dt * vel
        vel = vel + dt * acc
        # linear interpolation of the crossing of y = 0 (differentiable)
        if pos[1] >= 0 and new_pos[1] < 0:
            frac = pos[1] / (pos[1] - new_pos[1])
            x_land = pos[0] + frac * (new_pos[0] - pos[0])
            break
        pos = new_pos
    return x_land

theta = torch.tensor(math.radians(10.0), dtype=torch.float64, requires_grad=True)
lr = 5e-4
for it in range(40):
    miss = (landing_x(theta) - target) ** 2
    (g_theta,) = torch.autograd.grad(miss, theta)
    with torch.no_grad():
        theta -= lr * g_theta
    if it % 10 == 0:
        print(f"iter {it:2d}: angle {math.degrees(theta.item()):6.2f} deg, miss^2 {miss.item():8.4f}")
print(f"final: angle {math.degrees(theta.item()):.2f} deg, lands at {landing_x(theta).item():.3f} m")
```

**What you should see.**

```text
iter  0: angle  21.33 deg, miss^2  26.1527
iter 10: angle  20.52 deg, miss^2   0.0000
iter 20: angle  20.51 deg, miss^2   0.0000
iter 30: angle  20.51 deg, miss^2   0.0000
final: angle 20.51 deg, lands at 15.000 m
```

Starting from 10° the shot lands about 5 m short (miss² = 26.15); after the first step the angle jumps to 21.3° and within ten iterations the projectile lands on target at 20.51°. Three points: the `if` statement inside the loop is ordinary Python, evaluated on tensor values (the branch decision is not differentiated, but the interpolation formula is); the graph is about 300 steps deep and is freed after each `autograd.grad`; and the low launch angle is the *nearer* of the two solutions because we started below it (with this drag the maximum range is about 17.8 m at roughly 40°, so a 15 m target has a second, high-angle solution, and an 18 m target is unreachable — gradient descent would then stall at the maximum-range angle). The same pattern — simulate, compare with a target, backpropagate through time — underlies differentiable physics and inverse design ([Chapter 29](29-quantum-differentiable-physics.md)).

### Worked example 4.4 — Watching gradients vanish with hooks

A deep stack of `tanh` layers with small weights is the classic setting for vanishing gradients. We attach a hook to each layer's activation to record the norm of the gradient arriving there, without changing the network code.

```python
import torch

torch.manual_seed(0)
depth, width = 12, 64
Ws = [torch.randn(width, width) * 0.5 / width**0.5 for _ in range(depth)]
for W in Ws:
    W.requires_grad_()

x = torch.randn(16, width)
grad_norms = {}
h = x
for layer, W in enumerate(Ws):
    h = torch.tanh(h @ W)
    h.register_hook(lambda g, layer=layer: grad_norms.__setitem__(layer, g.norm().item()))
h.pow(2).sum().backward()

for layer in range(depth):
    print(f"layer {layer:2d}: |dL/dh| = {grad_norms[layer]:.2e}")
```

**What you should see.** `layer 11: |dL/dh| = 1.29e-02` at the top, then `9.09e-03`, `5.70e-03`, ... down to `layer  0: |dL/dh| = 2.95e-05`: the norm shrinks by a factor of about 1.8 per layer, more than two orders of magnitude over 12 layers. Each layer multiplies the cotangent by $W^\top\operatorname{diag}(1-\tanh^2)$, whose typical gain here is about $0.5$–$0.6$. Two details of the hook code: `lambda g, layer=layer:` freezes the loop variable (a bare `lambda g: ... layer ...` would see only the final value, 11), and the hook returns `None` (the return value of `__setitem__`), so the gradient passes through unchanged. Initialization schemes that prevent this ([Chapter 11](11-init-norm-regularization.md)) are derived exactly from this product of Jacobians.

---

## 4.13 Exercises with full solutions

**Exercise 4.1 ★ — First gradient.** Let $f(x)=x^3+2x$ at $x=2$. Compute $f'(2)$ with autograd and check it against the formula.

<details markdown="1"><summary>Solution</summary>

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
f = x ** 3 + 2 * x
f.backward()
print(x.grad.item(), 3 * 2.0 ** 2 + 2)
```

Output: `14.0 14.0`.

* `requires_grad=True` makes `x` a leaf whose gradient will be accumulated.
* `x ** 3 + 2 * x` builds a graph: `PowBackward0`, `MulBackward0`, `AddBackward0`.
* `f.backward()` seeds $\bar f=1$ and sums the two paths into `x.grad`: $3x^2=12$ and $2$, total $14$.

</details>

**Exercise 4.2 ★ — Leaf or not?** Without running it, predict `requires_grad` and `is_leaf` for `a`–`f`, then check.

```python
import torch
a = torch.ones(2)
b = torch.ones(2, requires_grad=True)
c = b * 2
d = a * 2
e = c.detach()
f = torch.ones(2, requires_grad=True).cuda() if torch.cuda.is_available() else torch.ones(2, requires_grad=True) * 1.0
for n, t in zip("abcdef", (a, b, c, d, e, f)):
    print(n, t.requires_grad, t.is_leaf)
```

<details markdown="1"><summary>Solution</summary>

```python
import torch
a = torch.ones(2)
b = torch.ones(2, requires_grad=True)
c = b * 2
d = a * 2
e = c.detach()
f = torch.ones(2, requires_grad=True) * 1.0
for n, t in zip("abcdef", (a, b, c, d, e, f)):
    print(n, t.requires_grad, t.is_leaf)
```

Output:

```text
a False True
b True True
c True False
d False True
e False True
f True False
```

* `a`: user-created, no gradient requested → leaf, no grad.
* `b`: user-created with `requires_grad=True` → leaf that requires grad.
* `c`: result of an op with a grad input → non-leaf with `MulBackward0`.
* `d`: result of an op whose inputs do not require grad → leaf (no `grad_fn`), no grad.
* `e`: `detach()` always returns a leaf that does not require grad.
* `f`: `* 1.0` (or `.cuda()`) applied after `requires_grad=True` is an op → non-leaf; its `.grad` will be `None` after backward. This is the bug of Section 4.3.

</details>

**Exercise 4.3 ★ — The forgotten `zero_grad`.** The loop below is meant to minimize $(w-3)^2$ by gradient descent, but it prints `5.175759315490723` instead of a number close to 3. Find the bug and fix it.

```python
import torch
w = torch.tensor(0.0, requires_grad=True)
for step in range(50):
    loss = (w - 3) ** 2
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad
print(w.item())
```

<details markdown="1"><summary>Solution</summary>

```python
import torch

w = torch.tensor(0.0, requires_grad=True)
for step in range(50):
    loss = (w - 3) ** 2
    w.grad = None                 # the fix: reset before backward
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad
print(round(w.item(), 6))
```

Output: `2.999957`.

* Without the reset, `w.grad` is the **sum** of all past gradients, so the step uses $\sum_t 2(w_t-3)$ rather than $2(w_t-3)$. That is gradient descent with heavy, undamped "momentum", which overshoots and oscillates with growing amplitude.
* With the reset, each step is $w\leftarrow w-0.2(w-3)$, so the error shrinks by $0.8$ per step: $3\cdot0.8^{50}\approx4.3\times10^{-5}$, matching the output.

</details>

**Exercise 4.4 ★ — VJP of a linear map.** For $\mathbf{y}=A\mathbf{x}$ with $A\in\mathbb{R}^{3\times4}$, show numerically that `y.backward(v)` puts $A^\top\mathbf{v}$ into `x.grad`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
A = torch.randn(3, 4)
x = torch.randn(4, requires_grad=True)
v = torch.randn(3)
y = A @ x
y.backward(v)
print(torch.allclose(x.grad, A.T @ v))
```

Output: `True`.

* The Jacobian of $\mathbf{y}=A\mathbf{x}$ is $J=A$.
* Reverse mode returns $J^\top\mathbf{v}=A^\top\mathbf{v}$; this is literally the backward formula of `MvBackward0`.
* Equivalently, it is the gradient of the scalar $\mathbf{v}^\top A\mathbf{x}$ with respect to $\mathbf{x}$.

</details>

**Exercise 4.5 ★★ — Matrix calculus check.** For $f(X)=\operatorname{tr}(X^\top A X)$, the gradient is $\nabla_X f=(A+A^\top)X$. Verify with autograd for random non-symmetric $A$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
A = torch.randn(4, 4, dtype=torch.float64)
X = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
f = torch.trace(X.T @ A @ X)
f.backward()
print(torch.allclose(X.grad, (A + A.T) @ X.detach()))
```

Output: `True`.

* $f=\sum_{ijk}X_{ji}A_{jk}X_{ki}$; differentiating with respect to $X_{ab}$ hits both factors, giving $(AX)_{ab}+(A^\top X)_{ab}$.
* Autograd obtains the same result by chaining `MmBackward0` and `TraceBackward0`, without any matrix-calculus identities. This is a convenient way to check derivations in papers.

</details>

**Exercise 4.6 ★★ — Log-sum-exp and softmax.** Show that the gradient of $\operatorname{LSE}(\mathbf{z})=\log\sum_i e^{z_i}$ is $\operatorname{softmax}(\mathbf{z})$, and that `torch.logsumexp` is safe for $\mathbf{z}=(1000,1001,1002)$ whereas the naive formula is not.

<details markdown="1"><summary>Solution</summary>

```python
import torch

z = torch.tensor([1000.0, 1001.0, 1002.0], requires_grad=True)
lse = torch.logsumexp(z, dim=0)
(g,) = torch.autograd.grad(lse, z)
print("logsumexp:", lse.item(), " grad:", g.tolist())
print("softmax  :", torch.softmax(z.detach(), 0).tolist())

naive = torch.log(torch.exp(z).sum())
(g_naive,) = torch.autograd.grad(naive, z)
print("naive    :", naive.item(), " grad:", g_naive.tolist())
```

Output:

```text
logsumexp: 1002.4075927734375  grad: [0.09003175795078278, 0.24473169445991516, 0.6652497053146362]
softmax  : [0.09003057330846786, 0.2447284758090973, 0.6652409434318542]
naive    : inf  grad: [nan, nan, nan]
```

* $\partial\operatorname{LSE}/\partial z_k=e^{z_k}/\sum_ie^{z_i}=\operatorname{softmax}(\mathbf z)_k$. The two printed vectors agree to about $10^{-5}$ relative: the backward of `logsumexp` computes $e^{z_k-\operatorname{LSE}}$, and the float32 value $1002.4076$ carries an absolute rounding error of order $6\times10^{-5}$, which reappears as a relative error in the exponential. In float64 they agree to $10^{-13}$.
* `torch.logsumexp` subtracts the maximum before exponentiating ($\operatorname{LSE}(\mathbf z)=m+\log\sum e^{z_i-m}$), so nothing overflows and its backward is the stable softmax.
* The naive version overflows: $e^{1000}=\infty$ in float32, so the value is `inf` and the gradient $\infty/\infty=$ NaN. [Chapter 6](06-numerics-linalg.md) treats stability systematically.

</details>

**Exercise 4.7 ★★ — Fix the carried state.** The loop below runs a recurrent update and calls `backward` every step. It raises on step 1. Fix it **without** `retain_graph=True` and explain why `retain_graph=True` would be the wrong fix.

```python
# no-check  (raises on purpose)
import torch
torch.manual_seed(0)
W = torch.randn(3, 3, requires_grad=True)
h = torch.zeros(3)
for step in range(5):
    h = torch.tanh(W @ h + 1)
    h.sum().backward()
```

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
W = torch.randn(3, 3, requires_grad=True)
h = torch.zeros(3)
for step in range(5):
    h = torch.tanh(W @ h + 1)
    W.grad = None
    h.sum().backward()
    h = h.detach()                 # truncate the graph here
    print(step, round(W.grad.norm().item(), 4))
```

The loop now runs all 5 steps and prints `0 0.0`, `1 1.6475`, `2 1.6134`, `3 0.7425`, `4 1.0926`. The step-0 gradient is zero because the incoming state is $\mathbf h=\mathbf 0$ and $\partial(W\mathbf h)/\partial W=\mathbf h^\top$.

* At step 1, `h` from step 0 is still attached to step 0's graph, whose saved tensors were freed by step 0's backward → "Trying to backward through the graph a second time".
* `h = h.detach()` keeps the **value** of the state but cuts the graph, so each step's graph has depth one (truncated backpropagation through time with window 1).
* `retain_graph=True` would silence the error, but step $t$ would then backpropagate through all $t$ previous steps (cost $O(t)$ per step, $O(T^2)$ total) and keep every graph in memory: a memory leak and a different, probably unintended, gradient.

</details>

**Exercise 4.8 ★★ — Masking gradients with a hook.** Freeze only the first row of a weight matrix `W` (shape `(3, 4)`) during training, using a tensor hook. Verify that after an SGD step the first row is unchanged and the others changed.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
W = torch.randn(3, 4, requires_grad=True)
mask = torch.ones(3, 4)
mask[0] = 0.0
handle = W.register_hook(lambda g: g * mask)

W_before = W.detach().clone()
x = torch.randn(8, 4)
loss = (x @ W.T).pow(2).mean()
loss.backward()
with torch.no_grad():
    W -= 0.1 * W.grad
print("row 0 unchanged :", torch.equal(W[0], W_before[0]))
print("rows 1-2 changed:", not torch.equal(W[1:], W_before[1:]))
handle.remove()
```

Output: `row 0 unchanged : True` and `rows 1-2 changed: True`.

* A hook on a leaf runs before accumulation; its return value (`g * mask`) is what lands in `W.grad`, so row 0 of the gradient is exactly zero.
* `requires_grad` is per tensor, not per element, so a hook (or multiplying the gradient by a mask after backward) is the standard way to freeze part of a tensor. Beware optimizers with weight decay or momentum: they can still move "frozen" entries ([Chapter 8](08-losses-optimizers.md)); plain SGD does not.

</details>

**Exercise 4.9 ★★ — Safe division.** Implement $f(x,y)=x/y$ for $y\neq0$ and $f=0$ for $y=0$ such that gradients are finite everywhere. Test on $y=(0,2)$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

x = torch.tensor([1.0, 3.0], requires_grad=True)
y = torch.tensor([0.0, 2.0], requires_grad=True)

nonzero = y != 0
y_safe = torch.where(nonzero, y, torch.ones_like(y))
f = torch.where(nonzero, x / y_safe, torch.zeros_like(x))
f.sum().backward()
print("f:", f.tolist(), " df/dx:", x.grad.tolist(), " df/dy:", y.grad.tolist())
```

Output: `f: [0.0, 1.5]  df/dx: [0.0, 0.5]  df/dy: [0.0, -0.75]`.

* A single `where(y != 0, x / y, 0)` would compute $1/0=\infty$ in the unselected branch, and its backward would give $0\cdot\infty=$ NaN in `x.grad` and `y.grad`.
* Replacing `y` by 1 where it is zero *before* dividing makes both branches finite; the outer `where` then discards the dummy value. For $y=2$: $\partial f/\partial x=1/y=0.5$, $\partial f/\partial y=-x/y^2=-0.75$.

</details>

**Exercise 4.10 ★★ — Jacobi's formula.** For an invertible matrix $A$, $\partial\det A/\partial A=\det(A)\,A^{-\top}$. Verify with autograd, then explain why `torch.logdet` (or `slogdet`) is preferable for large matrices.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
A = (torch.randn(5, 5, dtype=torch.float64) + 5 * torch.eye(5, dtype=torch.float64)).requires_grad_()
d = torch.linalg.det(A)
(g,) = torch.autograd.grad(d, A)
print(torch.allclose(g, d.detach() * torch.linalg.inv(A.detach()).T))

sign, logabs = torch.linalg.slogdet(A)
(g_log,) = torch.autograd.grad(logabs, A)
print(torch.allclose(g_log, torch.linalg.inv(A.detach()).T))
```

Output: `True` and `True`.

* Jacobi's formula: $d(\det A)=\det A\operatorname{tr}(A^{-1}dA)$, so the gradient is $\det(A)A^{-\top}$.
* For $\log|\det A|$ the gradient is simply $A^{-\top}$. For large matrices $\det A$ overflows or underflows (it is a product of $n$ eigenvalues), whereas $\log|\det A|$ is a sum of logs and stays representable. Gaussian likelihoods and normalizing flows ([Chapter 19](19-gans-flows.md)) therefore always use `slogdet` or a Cholesky factor.

</details>

**Exercise 4.11 ★★ — Forces on a harmonic chain.** Five particles on a line are connected by springs of stiffness $k=2$ and rest length $1$: $E=\frac{k}{2}\sum_{i}(x_{i+1}-x_i-1)^2$. Compute the forces with autograd and compare with the analytic expression.

<details markdown="1"><summary>Solution</summary>

```python
import torch

k = 2.0
x = torch.tensor([0.0, 1.2, 1.9, 3.1, 4.0], requires_grad=True)
ext = x[1:] - x[:-1] - 1.0            # spring extensions
E = 0.5 * k * (ext ** 2).sum()
(g,) = torch.autograd.grad(E, x)
F_ad = -g

with torch.no_grad():
    t = k * ext                       # spring tensions
    F_an = torch.zeros(5)
    F_an[:-1] += t                    # a stretched spring pulls its left end to the right
    F_an[1:] -= t                     # ... and its right end to the left
print("autograd:", [round(v, 6) for v in F_ad.tolist()])
print("analytic:", [round(v, 6) for v in F_an.tolist()])
print("sum of forces:", round(F_ad.sum().item(), 6))
```

Output:

```text
autograd: [0.4, -1.0, 1.0, -0.6, 0.2]
analytic: [0.4, -1.0, 1.0, -0.6, 0.2]
sum of forces: 0.0
```

* Extensions are $(0.2,-0.3,0.2,-0.1)$, tensions $k\cdot$ext $=(0.4,-0.6,0.4,-0.2)$.
* Spring $s$ (between particles $s$ and $s+1$) adds $+t_s$ to its left particle and $-t_s$ to its right particle. So $F_0=t_0=0.4$, $F_1=-t_0+t_1=-0.4-0.6=-1.0$, $F_2=-t_1+t_2=0.6+0.4=1.0$, $F_3=-t_2+t_3=-0.4-0.2=-0.6$, $F_4=-t_3=0.2$.
* Autograd performs exactly this bookkeeping through the backward of the two slices `x[1:]` and `x[:-1]`, which scatter the cotangent of `ext` back into the full vector with signs $+$ and $-$.
* Forces sum to zero because $E$ depends only on differences of positions (translation invariance).

</details>

**Exercise 4.12 ★★★ — Build a tiny reverse-mode AD.** Write a minimal scalar AD class `Value` supporting `+`, `*`, `tanh` and `backward()` (topological sort + chain rule), and check it against PyTorch on $f(a,b)=\tanh(ab+a)\cdot b$.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

class Value:
    def __init__(self, data, parents=(), local_grads=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._local = parents, local_grads   # d self / d parent

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t * t,))

    def backward(self):
        order, seen = [], set()
        def visit(v):                      # depth-first topological sort
            if id(v) not in seen:
                seen.add(id(v))
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0                    # seed
        for v in reversed(order):          # outputs before inputs
            for p, lg in zip(v._parents, v._local):
                p.grad += v.grad * lg      # chain rule, ACCUMULATED

a, b = Value(0.5), Value(-1.5)
f = (a * b + a).tanh() * b
f.backward()

ta = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
tb = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
tf = torch.tanh(ta * tb + ta) * tb
tf.backward()
print(f"mine : f={f.data:.6f} df/da={a.grad:.6f} df/db={b.grad:.6f}")
print(f"torch: f={tf.item():.6f} df/da={ta.grad.item():.6f} df/db={tb.grad.item():.6f}")
```

Output:

```text
mine : f=0.367378 df/da=0.705011 df/db=-0.949930
torch: f=0.367378 df/da=0.705011 df/db=-0.949930
```

* Each `Value` stores its parents and the **local** derivatives $\partial(\text{self})/\partial(\text{parent})$ — the analogue of saved tensors.
* `backward` sorts the graph topologically so that a node's gradient is complete (all consumers have contributed) before it is propagated — exactly the dependency counting of PyTorch's engine.
* `p.grad += ...` accumulates; `b` is used twice (in `a*b` and in the final product), and both contributions add up.
* PyTorch does the same with tensors, vectorized VJPs instead of scalar local derivatives, and in C++.

</details>

**Exercise 4.13 ★★★ — Gradient accumulation equals the full-batch gradient.** Show that splitting a batch of 64 into 4 micro-batches of 16 and calling `backward` on each (with the right scaling) gives the same gradient as one backward on the full batch, for a mean-squared-error loss.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
X, Y = torch.randn(64, 5), torch.randn(64, 1)
w = torch.randn(5, 1, requires_grad=True)

((X @ w - Y) ** 2).mean().backward()
g_full = w.grad.clone()

w.grad = None
n_micro = 4
for Xm, Ym in zip(X.chunk(n_micro), Y.chunk(n_micro)):
    loss = ((Xm @ w - Ym) ** 2).mean() / n_micro   # scale each micro-batch mean
    loss.backward()                                # accumulates into w.grad
print("equal:", torch.allclose(w.grad, g_full, atol=1e-6))
```

Output: `equal: True`.

* The full-batch loss is $\frac{1}{64}\sum_{i=1}^{64}\ell_i=\frac{1}{4}\sum_{m=1}^{4}\big(\frac{1}{16}\sum_{i\in m}\ell_i\big)$.
* Each micro-batch loss is its own mean divided by the number of micro-batches; gradients are linear, and `.grad` accumulation performs the outer sum.
* Forgetting the `/ n_micro` multiplies the gradient by 4 (equivalent to a 4× learning rate). With unequal micro-batch sizes, weight each by its size divided by the total. Batch normalization breaks this equivalence because its statistics depend on the micro-batch ([Chapter 11](11-init-norm-regularization.md)).

</details>

**Exercise 4.14 ★★★ — Learning binary weights with a straight-through estimator.** Fit $y=X\mathbf{w}^\*$ where $\mathbf{w}^\*\in\{-1,+1\}^8$, using real-valued "latent" weights $\mathbf{u}$ and forward weights $\operatorname{sign}(\mathbf{u})$. Use the straight-through estimator to train, and report how many signs are recovered.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
D = 8
w_star = torch.tensor([1., -1., 1., 1., -1., -1., 1., -1.])
X = torch.randn(256, D)
Y = X @ w_star

u = (0.1 * torch.randn(D)).requires_grad_()
for step in range(200):
    w_bin = u + (torch.sign(u) - u).detach()     # forward: sign(u); backward: identity
    loss = ((X @ w_bin - Y) ** 2).mean()
    u.grad = None
    loss.backward()
    with torch.no_grad():
        u -= 0.01 * u.grad
        u.clamp_(-1, 1)                          # keep latent weights bounded
print("recovered signs:", int((torch.sign(u) == w_star).sum()), "of", D, " final loss:", round(loss.item(), 4))
```

Output: `recovered signs: 8 of 8  final loss: 0.0`.

* `torch.sign` has zero gradient almost everywhere (Section 4.10), so training $\operatorname{sign}(\mathbf u)$ directly would never move.
* `u + (sign(u) - u).detach()` has the forward value $\operatorname{sign}(\mathbf u)$ but the gradient of the identity, so the update uses $\partial\mathcal L/\partial\mathbf w$ evaluated at the binary weights.
* Clamping the latent weights stops them drifting far from zero, which would make sign flips impossible (a standard trick in binary networks).

</details>

**Exercise 4.15 ★★★ — Per-example gradients the slow way.** For a linear model with MSE loss, compute the gradient of each example's loss separately (a `(N, D)` matrix) by looping, and verify that (a) their mean equals the batch gradient, and (b) they equal the analytic $2(\mathbf x_i^\top\mathbf w-y_i)\mathbf x_i$. Why can't a single `backward()` give per-example gradients?

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
N, D = 6, 3
X, Y = torch.randn(N, D), torch.randn(N)
w = torch.randn(D, requires_grad=True)

per_ex = torch.stack([torch.autograd.grad((X[i] @ w - Y[i]) ** 2, w)[0] for i in range(N)])
(g_batch,) = torch.autograd.grad(((X @ w - Y) ** 2).mean(), w)
analytic = 2 * (X @ w.detach() - Y)[:, None] * X
print(per_ex.shape, torch.allclose(per_ex.mean(0), g_batch), torch.allclose(per_ex, analytic, atol=1e-6))
```

Output: `torch.Size([6, 3]) True True`.

* Reverse mode computes **one** VJP per backward pass. A scalar batch loss is a sum (or mean) over examples, so its gradient is the **sum** of per-example gradients: the individual terms are added inside the engine and cannot be separated afterwards.
* Getting all $N$ rows of the "per-example Jacobian" costs $N$ backward passes with this loop. [Chapter 5](05-autograd-advanced.md) shows `torch.func.vmap(grad(...))`, which vectorizes exactly this loop. Per-example gradients are needed for differential privacy (per-example clipping), influence functions and some uncertainty methods ([Chapter 30](30-uncertainty-bayesian.md)).

</details>

---

## 4.14 Projects

!!! example "Project 4.1 — A mini autograd library"
    Extend the `Value` class of Exercise 4.12 into a small **tensor** autograd library on top of NumPy: a `Tensor` class with `+`, `*`, `@`, `sum`, `exp`, `log`, `relu`, broadcasting-aware backward (sum over broadcast axes), and `backward()` with dependency counting. Train a two-layer MLP on a synthetic spiral dataset with your library and verify every gradient against `torch.autograd` on random inputs (`allclose` at `1e-6` in float64). Stretch goals: `no_grad` as a context manager, `retain_graph`, tensor hooks, and a graph printer like the one in Section 4.2.

!!! example "Project 4.2 — Molecular dynamics with autograd forces (science)"
    Simulate 64 Lennard-Jones atoms in a periodic box (minimum-image convention) with velocity-Verlet integration, computing forces only by `torch.autograd.grad` of the total energy. (1) Check energy conservation as a function of time step and dtype (float32 vs float64). (2) Add a smooth cutoff and show what a non-smooth cutoff does to energy conservation. (3) Measure how the cost of the autograd force evaluation compares to the energy evaluation alone. Report a radial distribution function at a liquid-state temperature. This is the direct precursor of [Chapter 28](28-ml-interatomic-potentials.md).

!!! example "Project 4.3 — Inverse design by differentiable simulation"
    Generalize Worked example 4.3: a 1D heat equation $u_t=\kappa(x)u_{xx}$ discretized with explicit finite differences. Given a target temperature profile at time $T$, recover the conductivity profile $\kappa(x)$ (parameterized by 20 values) by backpropagating through the whole simulation. Study (a) memory as a function of the number of time steps, (b) the effect of truncating the backward pass with `detach()` every $K$ steps, and (c) the conditioning of the problem (add a smoothness penalty). Compare autograd gradients with finite differences.

!!! example "Project 4.4 — A gradient-flow dashboard with hooks"
    Write a reusable utility that, given a list of tensors (parameters or activations), registers hooks that record gradient norms, means, the fraction of exact zeros (dead ReLUs) and NaN/Inf counts, and produces a matplotlib figure per training step. Use it on deep MLPs with `tanh`, `sigmoid` and `relu` activations and different weight scales to reproduce vanishing and exploding gradients, and show that the hooks are removed cleanly (no memory growth over 1000 steps).

---

## 4.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Memory cost of reverse mode for very deep or long computations (long simulations, long sequences) | Checkpointing schedules (Griewank's revolve), reversible architectures that recompute activations from outputs, adjoint ODE methods, compression of saved activations | NeurIPS, ICML, SIAM J. Sci. Comput., ACM TOMS |
| Gradients through discrete and non-differentiable operations (sorting, ranking, rounding, sampling) | Straight-through and relaxed estimators (Gumbel-softmax), differentiable sorting, perturbed optimizers, implicit differentiation | ICML, NeurIPS, ICLR |
| Differentiating chaotic or stiff physical simulations, where long-horizon gradients explode | Shadowing and least-squares shadowing sensitivities, truncated backpropagation, spectral regularization, adjoint methods with stabilization | J. Comput. Phys., PRL/PRE, NeurIPS |
| Correctness of AD at non-smooth points and in the presence of control flow | Formal semantics of AD, Clarke subdifferentials and "conservative fields", verified AD | POPL, ICFP, NeurIPS, Math. Programming |
| Making autograd cooperate with compilers and distributed execution | Ahead-of-time graph capture of the backward pass (AOTAutograd), compiled autograd, rematerialization in compilers | MLSys, OSDI, ASPLOS |

---

## 4.16 Summary

* PyTorch's autograd is **reverse-mode, define-by-run** AD: the graph is recorded during the forward pass and walked backwards to compute vector–Jacobian products. One backward pass gives the full gradient of a scalar, at a few times the cost of the forward pass, but saved intermediates cost memory.
* Every non-leaf tensor has a `grad_fn`; nodes link via `next_functions`; leaves that require grad end in `AccumulateGrad`. Nodes keep **saved tensors** for their backward formulas.
* A tensor requires grad iff some input does (in grad mode). `.grad` is filled only for leaves; use `retain_grad()` or `torch.autograd.grad` for intermediates. Casting or moving after `requires_grad=True` creates a non-leaf.
* `backward(gradient=v)` and `autograd.grad(..., grad_outputs=v)` compute $J^\top\mathbf v$; non-scalar outputs need an explicit `v`.
* `.grad` **accumulates**: zero it (preferably by setting it to `None`) every step. Shared tensors receive summed gradients.
* Graphs are freed after backward; `retain_graph=True` is for legitimate repeated backward passes, not for carried state — `detach()` that instead. Accumulating losses without `.item()` leaks graphs.
* `no_grad` stops recording; `inference_mode` also skips version tracking and produces tensors that can never enter autograd; `model.eval()` is unrelated to either.
* `detach()` shares storage *and* the version counter; `.data` does not and can silently corrupt gradients. In-place changes to saved tensors raise; in-place changes to leaves that require grad must happen under `no_grad`.
* Tensor hooks (`register_hook`, `register_post_accumulate_grad_hook`) inspect or replace gradients; return new tensors and remove handles.
* At kinks PyTorch uses subgradient conventions; integer outputs stop gradients; `torch.where` evaluates and differentiates both branches (use the double-`where` trick); hand-written norms and square roots give NaN at zero.

**Quiz:** [100 questions on this chapter](../quizzes/04-autograd-basics-quiz.md)

**Further reading:**

* PyTorch documentation: "Autograd mechanics" (pytorch.org/docs/stable/notes/autograd.html), "torch.autograd" API reference, "Locally disabling gradient computation", and "Inference mode".
* A. Griewank and A. Walther (2008), *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd ed., SIAM.
* A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind (2018), "Automatic differentiation in machine learning: a survey", *Journal of Machine Learning Research* 18.
* A. Paszke et al. (2017), "Automatic differentiation in PyTorch", NIPS Autodiff Workshop; and A. Paszke et al. (2019), "PyTorch: An imperative style, high-performance deep learning library", NeurIPS.
* D. E. Rumelhart, G. E. Hinton, R. J. Williams (1986), "Learning representations by back-propagating errors", *Nature* 323.
* Y. Bengio, N. Léonard, A. Courville (2013), "Estimating or propagating gradients through stochastic neurons for conditional computation" (straight-through estimator), arXiv:1308.3432.
