# Chapter 7 — nn.Module in depth

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain what `nn.Module.__setattr__` does when you assign a `Parameter`, a `Module` or a plain tensor, and predict which tensors a model owns, moves, saves and optimizes.
    2. Use parameters, buffers (persistent and non-persistent) and submodules correctly, including weight tying, freezing and lazy modules.
    3. Choose between `Sequential`, `ModuleList`, `ModuleDict`, `ParameterList` and `ParameterDict`, and avoid the "plain Python list" bug.
    4. Read, write, filter, remap and version a `state_dict`, and load it with `strict`, `assign` and the meta device.
    5. Explain exactly what `train()` and `eval()` change and what they do not change.
    6. Attach forward, forward-pre, backward and backward-pre hooks (module-level and global) for feature extraction, statistics and gradient surgery, and remove them cleanly.
    7. Initialize models with `nn.init`, `apply` and `reset_parameters`, and constrain weights with `torch.nn.utils.parametrize` (orthogonal, symmetric, spectral norm, weight norm).
    8. Call a module with substituted weights through `torch.func.functional_call`, and write custom modules that are idiomatic, printable and serializable.

**Prerequisites:** [Chapter 2](02-tensors-basics.md) and [Chapter 3](03-tensors-advanced.md) (tensors, views, devices), [Chapter 4](04-autograd-basics.md) (autograd, leaf tensors, `requires_grad`), and the `torch.func` part of [Chapter 5](05-autograd-advanced.md) for Section 7.10.

---

## 7.1 What a Module really is

Every model in PyTorch, from a single `nn.Linear` to a 70-billion-parameter transformer, is an instance of `torch.nn.Module`. It is worth being precise about what this class gives you, because almost every confusing bug in model code (parameters that do not train, buffers that stay on the CPU, checkpoints that do not load) comes from a wrong mental model of it.

A module is **a Python object that owns state and defines a computation**. The state lives in three ordered dictionaries that `Module.__init__` creates:

| Dictionary | Holds | Moved by `.to()` | In `state_dict()` | Returned by `.parameters()` |
|---|---|---|---|---|
| `_parameters` | `nn.Parameter` objects (trainable tensors) | yes | yes | yes |
| `_buffers` | plain tensors registered with `register_buffer` | yes | yes (unless `persistent=False`) | no |
| `_modules` | child `nn.Module` objects | recursively | recursively, with a `child.` prefix | recursively |

The computation lives in `forward`. You never call `forward` directly; you call the module, `model(x)`, which runs `Module.__call__` (internally `_call_impl`). That wrapper does more than forward: it runs forward-pre hooks, then `forward`, then forward hooks, and it wires up backward hooks. Calling `model.forward(x)` silently skips all hooks, which breaks feature extractors, profilers, pruning and quantization utilities that rely on them.

### The `__setattr__` magic

How does `self.fc = nn.Linear(3, 4)` end up in `_modules`? `nn.Module` overrides `__setattr__`. On every attribute assignment it checks the type of the value:

1. If the value is an `nn.Parameter`, it is stored in `self._parameters[name]` (and removed from the instance `__dict__`, buffers and modules if present).
2. Else if the value is an `nn.Module`, it is stored in `self._modules[name]`.
3. Else if `name` is already a registered buffer, the tensor (or `None`) replaces that buffer.
4. Otherwise it becomes an ordinary Python attribute in `self.__dict__`.

Attribute lookup goes the other way: `nn.Module.__getattr__` is only called when normal lookup fails, and it searches `_parameters`, `_buffers` and `_modules` in turn. That is why `self.fc` still works even though `fc` is not in `self.__dict__`.

This has a consequence that you must memorize: **you must call `super().__init__()` before assigning any parameter or submodule**, because the three dictionaries do not exist yet.

```python
import torch
from torch import nn

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()                      # creates _parameters, _buffers, _modules
        self.w = nn.Parameter(torch.ones(2))    # -> _parameters
        self.fc = nn.Linear(2, 1)               # -> _modules
        self.register_buffer("scale", torch.tensor(3.0))  # -> _buffers
        self.plain = torch.zeros(2)             # -> __dict__ (NOT tracked!)
        self.name = "tiny"                      # -> __dict__

    def forward(self, x):
        return self.fc(x * self.w * self.scale + self.plain)

m = Tiny()
print("parameters :", list(m._parameters.keys()))
print("buffers    :", list(m._buffers.keys()))
print("modules    :", list(m._modules.keys()))
print("in __dict__:", "w" in m.__dict__, "plain" in m.__dict__)
print("named_parameters:", [n for n, _ in m.named_parameters()])
print("state_dict keys :", list(m.state_dict().keys()))
print(m(torch.ones(4, 2)).shape)
```

What you should see:

```text
parameters : ['w']
buffers    : ['scale']
modules    : ['fc']
in __dict__: False True
named_parameters: ['w', 'fc.weight', 'fc.bias']
state_dict keys : ['w', 'scale', 'fc.weight', 'fc.bias']
torch.Size([4, 1])
```

`plain` is nowhere: it is not a parameter (the optimizer will never see it), not a buffer (`.to("cuda")` will not move it, and it is not saved). The `state_dict` lists parameters of the module itself first, then buffers, then children with a dotted prefix.

```python
import torch
from torch import nn

class Broken(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(2, 2)   # super().__init__() not called yet
        super().__init__()

try:
    Broken()
except AttributeError as e:
    print("AttributeError:", e)
```

What you should see:

```text
AttributeError: cannot assign module before Module.__init__() call
```

!!! warning "Calling `forward` directly"
    `model.forward(x)` bypasses `__call__`, so every registered hook is skipped and nothing warns you. Always write `model(x)`. Inside your own `forward`, call children as `self.child(x)` for the same reason.

### Anatomy of `__call__`

A simplified version of what `Module._call_impl` does on each call:

```python
# no-check  (simplified pseudo-code of torch.nn.Module._call_impl)
def __call__(self, *args, **kwargs):
    for hook in global_forward_pre_hooks + self._forward_pre_hooks:
        result = hook(self, args)            # may replace args
        if result is not None:
            args = result if isinstance(result, tuple) else (result,)
    if self._backward_hooks or global_backward_hooks:
        args = BackwardHook.setup_input_hook(args)   # wraps inputs
    output = self.forward(*args, **kwargs)
    for hook in global_forward_hooks + self._forward_hooks:
        result = hook(self, args, output)    # may replace output
        if result is not None:
            output = result
    if self._backward_hooks or global_backward_hooks:
        output = BackwardHook.setup_output_hook(output)
    return output
```

When there are no hooks at all, PyTorch takes a fast path that calls `forward` almost directly, so the overhead of `__call__` is a few microseconds. That overhead matters only for very small modules called millions of times (and `torch.compile`, [Chapter 23](23-performance.md), removes it).

### Modules are ordinary Python objects

Because a module is an object, everything Python offers works: inheritance, properties, class attributes, `copy.deepcopy`, pickling. A model is not a static graph; `forward` can contain loops, `if` statements on tensor values, recursion and calls into NumPy (the latter breaks autograd, of course). This "define-by-run" design is the reason PyTorch is pleasant for research code.

```python
import copy
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
twin = copy.deepcopy(net)                       # independent parameters
print(twin[0].weight is net[0].weight)          # False: new tensors
print(torch.equal(twin[0].weight, net[0].weight))  # True: same values
with torch.no_grad():
    twin[0].weight.add_(1.0)
print(torch.equal(twin[0].weight, net[0].weight))  # False now
alias = net                                     # just another name
print(alias[0].weight is net[0].weight)         # True
```

What you should see:

```text
False
True
False
True
```

`copy.deepcopy` is the standard way to make a target network (DQN, [Chapter 22](22-reinforcement-learning.md)), an exponential-moving-average model ([Chapter 11](11-init-norm-regularization.md)) or a frozen teacher for distillation.

---

## 7.2 Parameters

### What `nn.Parameter` is

`nn.Parameter` is a subclass of `torch.Tensor` with two differences: it has `requires_grad=True` by default, and assigning it to a module attribute registers it. Mathematically a parameter is a coordinate $\theta_i$ of the vector $\boldsymbol\theta$ over which the loss $\mathcal{L}(\boldsymbol\theta)$ is minimized; `model.parameters()` is the iterator that hands that vector, block by block, to an optimizer.

```python
import torch
from torch import nn

p = nn.Parameter(torch.randn(3))
t = torch.randn(3)
print(type(p).__name__, p.requires_grad, p.is_leaf)
print(isinstance(p, torch.Tensor))
q = nn.Parameter(torch.randn(3), requires_grad=False)   # frozen from birth
print(q.requires_grad)
y = p * 2              # result of an op is a plain Tensor, not a Parameter
print(type(y).__name__, y.is_leaf)
```

What you should see:

```text
Parameter True True
True
False
Tensor False
```

Note that `p * 2` is a plain tensor: only the leaf is a parameter. If you write `self.w = nn.Parameter(torch.randn(3)) * 2` you have assigned a non-leaf plain tensor, which is not registered and is not trained. This is a common bug when scaling an initial value; scale the data *inside* the constructor call instead: `nn.Parameter(torch.randn(3) * 2)`.

### Iterating and counting

`parameters()` and `named_parameters()` walk the module tree depth first, in registration order, and **deduplicate** shared tensors by identity (so a tied weight is returned once). `recurse=False` restricts to the module's own parameters. `named_parameters(remove_duplicate=False)` shows the duplicates.

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
)
for name, p in model.named_parameters():
    print(f"{name:10s} {tuple(p.shape)!s:10s} {p.numel():5d}")
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("total", total, "trainable", trainable)
```

What you should see:

```text
0.weight   (32, 10)     320
0.bias     (32,)         32
2.weight   (32, 32)    1024
2.bias     (32,)         32
4.weight   (2, 32)       64
4.bias     (2,)           2
total 1474 trainable 1474
```

Check the count by hand: a `Linear(in, out)` has $\text{in}\cdot\text{out}+\text{out}$ parameters, so $10\cdot32+32=352$, $32\cdot32+32=1056$ and $32\cdot2+2=66$, total $1474$. `nn.ReLU` owns nothing, which is why indices 1 and 3 are missing from the names.

### Freezing

To freeze a parameter, set `requires_grad_(False)`. Its `.grad` then stays `None`, autograd does not record operations that only involve frozen tensors, and backward is cheaper. The optimizer may still hold the tensor, but optimizers in `torch.optim` skip parameters whose `.grad` is `None`.

```python
import torch
from torch import nn

torch.manual_seed(0)
backbone = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
head = nn.Linear(16, 3)
model = nn.Sequential(backbone, head)

model[0].requires_grad_(False)          # freeze the whole backbone
x = torch.randn(5, 8)
loss = model(x).pow(2).mean()
loss.backward()
for name, p in model.named_parameters():
    print(f"{name:12s} requires_grad={p.requires_grad!s:5s} grad is None: {p.grad is None}")
```

What you should see:

```text
0.0.weight   requires_grad=False grad is None: True
0.0.bias     requires_grad=False grad is None: True
0.2.weight   requires_grad=False grad is None: True
0.2.bias     requires_grad=False grad is None: True
1.weight     requires_grad=True  grad is None: False
1.bias       requires_grad=True  grad is None: False
```

`Module.requires_grad_(flag)` applies the flag to every parameter in the subtree; it does not touch buffers. Two further points matter for fine-tuning ([Chapter 21](21-self-supervised-finetuning.md)):

* Freezing does not switch the module to eval mode. A frozen `BatchNorm` in train mode still updates its running statistics (they are buffers, updated in `forward`, not by the optimizer). Call `.eval()` on frozen normalization layers as well.
* It is cleaner to give the optimizer only the trainable parameters: `torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)`. Otherwise AdamW's decoupled weight decay is skipped for frozen tensors anyway (no grad), but state bookkeeping and later unfreezing get confusing.

### Weight sharing and tying

Assigning the same `Parameter` (or the same submodule) to two places shares it. Gradients from both uses accumulate into the single `.grad`, exactly as the multivariate chain rule requires: if $\mathcal{L}$ depends on $W$ through two paths, $\partial\mathcal{L}/\partial W=\sum_{\text{paths}}\partial\mathcal{L}/\partial W|_{\text{path}}$.

The classic example is tying input embeddings and the output projection of a language model ([Chapter 16](16-language-models.md)): the embedding matrix $E\in\mathbb{R}^{V\times d}$ and the output layer weight (also $V\times d$) are the same tensor.

```python
import torch
from torch import nn

class TiedLM(nn.Module):
    def __init__(self, vocab=50, d=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.out = nn.Linear(d, vocab, bias=False)
        self.out.weight = self.emb.weight        # tie: same Parameter object

    def forward(self, idx):
        return self.out(torch.tanh(self.emb(idx)))

torch.manual_seed(0)
m = TiedLM()
print(m.out.weight is m.emb.weight)
print("unique params:", sum(p.numel() for p in m.parameters()))
print("names:", [n for n, _ in m.named_parameters()])
print("names (with dups):", [n for n, _ in m.named_parameters(remove_duplicate=False)])
print("state_dict keys:", list(m.state_dict().keys()))
logits = m(torch.tensor([[1, 2, 3]]))
logits.sum().backward()
print("grad shape:", tuple(m.emb.weight.grad.shape))
```

What you should see:

```text
True
unique params: 800
names: ['emb.weight']
names (with dups): ['emb.weight', 'out.weight']
state_dict keys: ['emb.weight', 'out.weight']
grad shape: (50, 16)
```

The parameter is counted once ($50\times16=800$), but the `state_dict` stores both keys (pointing to the same storage). When saved with `torch.save`, shared storage is written once and the sharing is restored on load into a freshly constructed tied model, because `load_state_dict` copies *values* into the already-tied tensor.

!!! warning "Tying breaks under some operations"
    `model.to(device)` preserves tying because it modifies parameters in place by default. But replacing one of the attributes later (for example `m.out = nn.Linear(...)` in a fine-tuning script) silently unties them. After surgery, check `m.out.weight is m.emb.weight`.

### Lazy modules and uninitialized parameters

`nn.LazyLinear(out_features)` (and `LazyConv2d`, `LazyBatchNorm1d`, ...) infers `in_features` from the first input. Until then its weight is an `UninitializedParameter` with no shape. This is convenient for convolutional stacks where the flattened size is tedious to compute, but you must run one dummy forward before building the optimizer or loading a checkpoint.

```python
import torch
from torch import nn

net = nn.Sequential(nn.LazyLinear(4), nn.ReLU(), nn.LazyLinear(2))
print(type(net[0].weight).__name__)
net(torch.randn(3, 7))                  # materializes shapes from the input
print(type(net[0].weight).__name__, tuple(net[0].weight.shape), tuple(net[2].weight.shape))
print(type(net[0]).__name__)            # Lazy module turns into the regular class
```

What you should see:

```text
UninitializedParameter
Parameter (4, 7) (2, 4)
Linear
```

After the first call the module mutates its own class to the regular `Linear`, so the rest of the code sees a normal model.

!!! warning "Parameter pitfalls"
    * `self.w = torch.randn(3, requires_grad=True)` does **not** register `w`. Use `nn.Parameter`.
    * `nn.Parameter(t)` shares storage with `t` (it does not copy). Modifying `t` in place later changes the parameter.
    * Creating parameters inside `forward` (for example `nn.Linear(...)(x)` inside forward) makes fresh random weights on every call that no optimizer ever sees.
    * The optimizer stores references to the parameter objects. If you replace a parameter (`m.fc.weight = nn.Parameter(...)`) after building the optimizer, the optimizer keeps updating the old one.

---

## 7.3 Buffers

A **buffer** is a tensor that is part of the model state but is not optimized by gradient descent. Typical buffers:

* running statistics of `BatchNorm` (`running_mean`, `running_var`, `num_batches_tracked`);
* fixed normalization constants (data mean and standard deviation, physical constants, unit conversions);
* fixed lookup tables: a sinusoidal positional encoding, a causal attention mask, a neighbor list template, Clebsch-Gordan coefficients in an equivariant network ([Chapter 17](17-graph-neural-networks.md));
* counters and EMA statistics updated in `forward`.

Register a buffer with `self.register_buffer(name, tensor, persistent=True)`. Persistent buffers are saved in the `state_dict`; non-persistent ones (`persistent=False`) are moved with the module but not saved, which is right for anything you can recompute from the constructor arguments (a causal mask, a frequency table) and keeps checkpoints small and robust to changes of sequence length.

```python
import math
import torch
from torch import nn

class Standardize(nn.Module):
    """y = (x - mean) / std, with statistics stored as buffers."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, 8, 2) / 8)
        self.register_buffer("freqs", freqs, persistent=False)   # recomputable

    def forward(self, x):
        return (x - self.mean) / self.std

s = Standardize([1.0, 2.0], [0.5, 4.0])
print([n for n, _ in s.named_buffers()])
print(list(s.state_dict().keys()))        # freqs is not saved
print(list(s.parameters()))                # no parameters at all
print(s(torch.tensor([[2.0, 6.0]])))
s = s.double()                             # dtype casts apply to float buffers too
print(s.mean.dtype, s.freqs.dtype)
```

What you should see:

```text
['mean', 'std', 'freqs']
['mean', 'std']
[]
tensor([[2., 1.]])
torch.float64 torch.float64
```

### Why not just a tensor attribute?

The difference shows up the moment you move the model. `.to(device)`, `.cuda()`, `.double()`, `.half()` and `.to(dtype)` apply a function to every parameter and buffer through `Module._apply`. Plain tensor attributes are invisible to it.

```python
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.register_buffer("good", torch.ones(2))
        self.bad = torch.ones(2)                 # plain attribute

    def forward(self, x):
        return self.lin(x) * self.good + self.bad

m = Model().to(torch.float64)     # stand-in for .to("cuda"): a cast we can run on CPU
print("lin.weight", m.lin.weight.dtype)
print("good      ", m.good.dtype)
print("bad       ", m.bad.dtype)
x = torch.randn(3, 2, dtype=torch.float64)
print(m(x).dtype)                 # type promotion hides the bug here ...
```

What you should see:

```text
lin.weight torch.float64
good       torch.float64
bad        torch.float32
torch.float64
```

On a GPU the same bug is not hidden: `self.bad` stays on the CPU and `forward` raises "Expected all tensors to be on the same device". Rule: **any tensor that a module uses in `forward` and that is not an input must be a parameter or a buffer.**

### How `.to()` treats parameters

`Module._apply(fn)` computes `fn(param)` for each parameter. By default (`torch.__future__.get_overwrite_module_params_on_conversion()` is `False`) it then sets `param.data = new_tensor`, so the `Parameter` *object* survives and optimizer references and weight ties remain valid. For buffers it replaces the tensor in `_buffers`. Integer and boolean buffers are not affected by floating-point casts like `.double()` or `.half()` (the cast only applies to floating-point tensors), which is why `num_batches_tracked` stays `int64`.

```python
import torch
from torch import nn

torch.manual_seed(0)
bn = nn.BatchNorm1d(3)
pid = id(bn.weight)
bn = bn.half()
print({n: b.dtype for n, b in bn.named_buffers()})
print("weight object kept:", id(bn.weight) == pid, bn.weight.dtype)
```

What you should see:

```text
{'running_mean': torch.float16, 'running_var': torch.float16, 'num_batches_tracked': torch.int64}
weight object kept: True torch.float16
```

!!! tip "Build the optimizer after moving the model"
    Because `.to()` keeps parameter identities, building the optimizer before `.to(device)` works in current PyTorch. It is still the recommended habit to move the model first and then create the optimizer: some wrappers (FSDP, [Chapter 24](24-distributed-training.md)) replace parameters, and code that assumes otherwise is fragile.

### Updating buffers in `forward`

Buffers that are updated in `forward` (running averages) must be updated without recording autograd history, and usually only in training mode. This is exactly what `BatchNorm` does. Here is a running mean/variance tracker using Welford-style exponential averaging:

```python
import torch
from torch import nn

class RunningNorm(nn.Module):
    def __init__(self, dim, momentum=0.1, eps=1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        if self.training:
            mean, var = x.mean(0), x.var(0, unbiased=False)
            with torch.no_grad():
                m = self.momentum
                self.running_mean.mul_(1 - m).add_(m * mean)
                self.running_var.mul_(1 - m).add_(m * var)
                self.count += 1
        else:
            mean, var = self.running_mean, self.running_var
        return (x - mean) / torch.sqrt(var + self.eps)

torch.manual_seed(0)
norm = RunningNorm(2)
for _ in range(200):
    norm(torch.randn(64, 2) * torch.tensor([2.0, 0.5]) + torch.tensor([3.0, -1.0]))
print("count", norm.count.item())
print("running_mean", norm.running_mean.numpy().round(2))
print("running_var ", norm.running_var.numpy().round(2))
norm.eval()
print(norm(torch.tensor([[3.0, -1.0]])).detach().numpy().round(3))
```

What you should see:

```text
count 200
running_mean [ 2.97 -1.01]
running_var  [4.05 0.24]
[[0.016 0.015]]
```

The running statistics converge to the true mean $(3,-1)$ and variance $(4,0.25)$ of the generating distribution, and in eval mode an input at the mean is mapped to approximately zero.

!!! warning "Buffer pitfalls"
    * Reassigning a buffer with `self.count = self.count + 1` is allowed (the name is already a buffer, so `__setattr__` routes it to `_buffers`), but writing `self.count += 1` on a Python int attribute is not a buffer at all. Register first.
    * In-place updates of a buffer that was used earlier in the same graph will trigger "one of the variables needed for gradient computation has been modified by an inplace operation" (the version counter of [Chapter 3](03-tensors-advanced.md)). Update after use, or use out-of-place assignment.
    * `register_buffer(name, None)` is legal: it reserves the name and is skipped by `state_dict` and `.to()`.

---

## 7.4 Submodules and containers

### Registering children

Assigning a module to an attribute registers it. So does `self.add_module(name, module)` (or the newer alias `register_module`), which is useful when names are generated at run time. The tree can then be walked with:

| Method | Yields |
|---|---|
| `children()` / `named_children()` | direct children only |
| `modules()` / `named_modules()` | the module itself and all descendants, depth first, deduplicated |
| `get_submodule("a.b.0")` | one module by dotted path |
| `get_parameter("a.b.0.weight")`, `get_buffer(...)` | one tensor by dotted path |

```python
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.act = nn.GELU()
    def forward(self, x):
        return x + self.act(self.lin(x))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(3, 8)
        self.blocks = nn.Sequential(Block(8), Block(8))
        self.out = nn.Linear(8, 1)
    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))

net = Net()
print([n for n, _ in net.named_children()])
print([n for n, _ in net.named_modules()])
print(net.get_submodule("blocks.1.lin"))
print(tuple(net.get_parameter("blocks.0.lin.bias").shape))
```

What you should see:

```text
['inp', 'blocks', 'out']
['', 'inp', 'blocks', 'blocks.0', 'blocks.0.lin', 'blocks.0.act', 'blocks.1', 'blocks.1.lin', 'blocks.1.act', 'out']
Linear(in_features=8, out_features=8, bias=True)
(8,)
```

`named_modules()` starts with the empty name `""` for the root. Dotted names are the same strings that appear in the `state_dict`, which is what makes targeted surgery (replace a layer, freeze a block, apply LoRA, [Chapter 21](21-self-supervised-finetuning.md)) straightforward.

### `nn.Sequential`

`Sequential` chains modules: `forward(x)` feeds `x` through each child in order. It accepts positional modules (named `"0"`, `"1"`, ...) or an `OrderedDict` for named children. It supports indexing, slicing (which returns a new `Sequential` sharing the same children), `len`, iteration, `append`, `insert`, `extend` and `pop`.

```python
from collections import OrderedDict
import torch
from torch import nn

torch.manual_seed(0)
mlp = nn.Sequential(OrderedDict([
    ("fc1", nn.Linear(4, 16)),
    ("act1", nn.SiLU()),
    ("fc2", nn.Linear(16, 16)),
    ("act2", nn.SiLU()),
    ("head", nn.Linear(16, 1)),
]))
print(mlp.fc2)                     # access by name
print(len(mlp), type(mlp[:2]).__name__)
features = mlp[:4]                 # a feature extractor that shares weights
print(features[0].weight is mlp.fc1.weight)
x = torch.randn(2, 4)
print(features(x).shape, mlp(x).shape)
mlp.append(nn.Sigmoid())
print(list(dict(mlp.named_children()).keys()))
```

What you should see:

```text
Linear(in_features=16, out_features=16, bias=True)
5 Sequential
True
torch.Size([2, 16]) torch.Size([2, 1])
['fc1', 'act1', 'fc2', 'act2', 'head', '5']
```

`Sequential` is perfect when the data flow is a straight line with one input and one output. As soon as you need skip connections, several inputs, or keyword arguments, write a custom module.

### `nn.ModuleList` and `nn.ModuleDict`

`ModuleList` is a list that registers its elements; `ModuleDict` is a dictionary that registers its values. Neither has a `forward`: you decide how to use the children.

```python
import torch
from torch import nn

class DeepResMLP(nn.Module):
    def __init__(self, d, depth):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(depth)])
        self.heads = nn.ModuleDict({"energy": nn.Linear(d, 1), "dipole": nn.Linear(d, 3)})

    def forward(self, x, task):
        for layer in self.layers:
            x = x + torch.tanh(layer(x))
        return self.heads[task](x)

torch.manual_seed(0)
m = DeepResMLP(8, depth=4)
x = torch.randn(5, 8)
print(m(x, "energy").shape, m(x, "dipole").shape)
print(sum(p.numel() for p in m.parameters()))
```

What you should see:

```text
torch.Size([5, 1]) torch.Size([5, 3])
324
```

Count: four layers of $8\cdot8+8=72$ give 288, the energy head $9$ and the dipole head $27$, total $324$.

### The plain-list bug

The single most common `nn.Module` bug: storing layers in a Python `list` or `dict`. The layers work in `forward`, the loss is finite, but they are not registered: not in `parameters()`, not moved by `.to()`, not saved.

```python
import torch
from torch import nn

class Wrong(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]    # plain list!
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

class Right(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

print("Wrong params:", sum(p.numel() for p in Wrong().parameters()))
print("Right params:", sum(p.numel() for p in Right().parameters()))
```

What you should see:

```text
Wrong params: 0
Right params: 60
```

With `Wrong`, `torch.optim.SGD(model.parameters(), lr=...)` raises "optimizer got an empty parameter list"; if the model also has other registered layers, the bug is silent and only those layers train.

### `ParameterList` and `ParameterDict`

The same idea for raw parameters: `nn.ParameterList([nn.Parameter(...), ...])` and `nn.ParameterDict({...})` register a variable number of tensors, for example one learnable scale per atomic species or per layer.

```python
import torch
from torch import nn

class SpeciesEnergy(nn.Module):
    """E = sum_i e0[Z_i] + scale[Z_i] * f(x_i): per-element reference energies."""
    def __init__(self, elements):
        super().__init__()
        self.e0 = nn.ParameterDict({el: nn.Parameter(torch.zeros(())) for el in elements})
        self.scale = nn.ParameterDict({el: nn.Parameter(torch.ones(())) for el in elements})

    def forward(self, species, features):
        terms = [self.e0[s] + self.scale[s] * f for s, f in zip(species, features)]
        return torch.stack(terms).sum()

m = SpeciesEnergy(["H", "C", "O"])
print([n for n, _ in m.named_parameters()])
E = m(["C", "O", "H", "H"], torch.tensor([0.5, -1.0, 0.2, 0.2]))
E.backward()
print(E.item(), m.scale["H"].grad.item(), m.e0["H"].grad.item())
```

What you should see:

```text
['e0.C', 'e0.H', 'e0.O', 'scale.C', 'scale.H', 'scale.O']
-0.10000000894069672 0.4000000059604645 2.0
```

Note that `named_parameters` reports the `ParameterDict` entries in the key order shown above (here alphabetical), so never rely on positional order when you match these parameters to something else; use the names. The gradients check by hand: $\partial E/\partial s_{\mathrm{H}}=0.2+0.2=0.4$ and $\partial E/\partial e_{0,\mathrm{H}}=2$ (two hydrogens).

!!! warning "Container pitfalls"
    * `nn.Sequential` with a module that returns a tuple passes the tuple as the single argument to the next module. Multi-output layers (`nn.LSTM`, `nn.MultiheadAttention`) do not fit in a `Sequential` without a wrapper.
    * Slicing a `Sequential` shares children; deep-copy if you need independent weights.
    * `ModuleDict` keys must be strings and cannot contain `"."` (dots are reserved for paths).
    * Do not reuse the same module instance in a `ModuleList` twice by accident (`[layer] * 3`): that shares the weights three times.

---

## 7.5 The state_dict: saving, loading and surgery

### What it is

`model.state_dict()` returns an `OrderedDict` mapping dotted names to tensors: every parameter and every persistent buffer in the tree. It is the canonical serialized form of a model's *state*, deliberately separate from the model's *code*. You save it with `torch.save(model.state_dict(), path)` and restore it by constructing the model from code and calling `model.load_state_dict(torch.load(path))`.

Why not pickle the whole model with `torch.save(model)`? Pickling a module stores a reference to its class by import path. The checkpoint then breaks if you rename a file, move a class or refactor the code, and loading it executes arbitrary pickled code. The `state_dict` contains only tensors (plus simple containers), which is why `torch.load` defaults to `weights_only=True` in recent PyTorch 2.x releases (2.6 and later): it refuses to unpickle arbitrary objects.

The tensors in a `state_dict` are **detached views of the live parameters**: they share storage, carry no autograd history, and change when the model trains. If you want a snapshot (for "best model so far" logic in [Chapter 10](10-training-loop.md)), clone it.

```python
import copy
import io
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
sd = model.state_dict()
for k, v in sd.items():
    print(f"{k:28s} {tuple(v.shape)!s:8s} requires_grad={v.requires_grad}")

live = model.state_dict()["0.bias"]
snap = copy.deepcopy(model.state_dict())          # a real snapshot
with torch.no_grad():
    model[0].bias.add_(1.0)
print("view follows the model:", torch.equal(live, model[0].bias))
print("snapshot unchanged    :", not torch.equal(snap["0.bias"], model[0].bias))

buf = io.BytesIO()                                # in-memory "file"
torch.save(model.state_dict(), buf)
buf.seek(0)
fresh = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
result = fresh.load_state_dict(torch.load(buf, weights_only=True))
print(result)
print("weights equal:", torch.equal(fresh[0].bias, model[0].bias))
```

What you should see:

```text
0.weight                     (4, 3)   requires_grad=False
0.bias                       (4,)     requires_grad=False
1.weight                     (4,)     requires_grad=False
1.bias                       (4,)     requires_grad=False
1.running_mean               (4,)     requires_grad=False
1.running_var                (4,)     requires_grad=False
1.num_batches_tracked        ()       requires_grad=False
2.weight                     (1, 4)   requires_grad=False
2.bias                       (1,)     requires_grad=False
view follows the model: True
snapshot unchanged    : True
<All keys matched successfully>
weights equal: True
```

`BatchNorm1d` contributes three buffers besides its two parameters. `load_state_dict` returns a named tuple `(missing_keys, unexpected_keys)`, both empty here. Values are **copied into** the existing tensors of `fresh` (`param.copy_(value)` under `no_grad`), so the parameter objects of `fresh` keep their identity, dtype and device: loading a CPU checkpoint into a GPU model puts the values on the GPU.

### `strict`, missing and unexpected keys

With the default `strict=True`, any key mismatch raises a `RuntimeError` that lists the missing and unexpected keys. Shape mismatches always raise, even with `strict=False`. `strict=False` is for deliberate partial loading (a pretrained backbone into a model with a new head), and you should then inspect the returned keys rather than ignore them.

```python
import torch
from torch import nn

def make(n_out):
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, n_out))

torch.manual_seed(0)
pretrained = make(10).state_dict()
model = make(3)                                   # new head, different shape

try:
    model.load_state_dict(pretrained)
except RuntimeError as e:
    print(str(e).splitlines()[0])

backbone_only = {k: v for k, v in pretrained.items() if not k.startswith("2.")}
res = model.load_state_dict(backbone_only, strict=False)
print("missing   :", res.missing_keys)
print("unexpected:", res.unexpected_keys)
print("backbone loaded:", torch.equal(model[0].weight, pretrained["0.weight"]))
```

What you should see:

```text
Error(s) in loading state_dict for Sequential:
missing   : ['2.weight', '2.bias']
unexpected: []
backbone loaded: True
```

### Remapping keys

Keys are just strings, so any renaming is a dictionary comprehension. Three common cases:

1. A checkpoint saved from `nn.DataParallel` or a `torch.compile`d model has prefixes `module.` or `_orig_mod.`. Strip them.
2. You refactored `self.fc` into `self.head.fc`. Rename `fc.` to `head.fc.`.
3. You load only a submodule: `model.encoder.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")})`.

```python
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 2))
wrapped_sd = {"module." + k: v for k, v in net.state_dict().items()}   # as saved by DataParallel
print(list(wrapped_sd))
clean = {k.removeprefix("module."): v for k, v in wrapped_sd.items()}
print(nn.Sequential(nn.Linear(2, 2)).load_state_dict(clean))
# the same thing with the helper PyTorch ships
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
consume_prefix_in_state_dict_if_present(wrapped_sd, "module.")
print(list(wrapped_sd))
```

What you should see:

```text
['module.0.weight', 'module.0.bias']
<All keys matched successfully>
['0.weight', '0.bias']
```

### Versioning: `_version` and extra state

Each module class has a class attribute `_version`; it is stored in the `state_dict` metadata (`sd._metadata`), and the hook `_load_from_state_dict` receives it, so a class can upgrade old checkpoints (BatchNorm did this when `num_batches_tracked` was introduced). For non-tensor state (a vocabulary, a config dict, a Python int), override `get_extra_state` / `set_extra_state`; the result is stored under the key `"_extra_state"`.

```python
import io
import torch
from torch import nn

class Scaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(1))
        self.units = "eV"                      # non-tensor config

    def get_extra_state(self):
        return {"units": self.units}

    def set_extra_state(self, state):
        self.units = state["units"]

    def forward(self, x):
        return x * self.scale

a = Scaler(); a.units = "Hartree"; a.scale.fill_(27.2114)
print(list(a.state_dict().keys()))
buf = io.BytesIO(); torch.save(a.state_dict(), buf); buf.seek(0)
b = Scaler()
b.load_state_dict(torch.load(buf, weights_only=True))
print(b.units, b.scale.item())
```

What you should see:

```text
['scale', '_extra_state']
Hartree 27.21139907836914
```

(Extra state must itself be picklable by the `weights_only` unpickler: plain dicts, lists, strings and numbers are fine; arbitrary classes are not.)

### Building big models without allocating: the meta device and `assign=True`

For a model with billions of parameters, constructing it on the CPU (random initialization) and then overwriting every weight from a checkpoint wastes time and memory. Two tools fix that:

* **The meta device.** Tensors on `device="meta"` have shape and dtype but no data. Constructing a model inside `with torch.device("meta"):` is nearly free.
* **`load_state_dict(sd, assign=True)`** replaces the parameters with the checkpoint tensors instead of copying into them (so it works when the destination is on meta). Alternatively, `model.to_empty(device="cpu")` allocates uninitialized storage that you then fill or initialize.

```python
import torch
from torch import nn

torch.manual_seed(0)
ref = nn.Sequential(nn.Linear(1000, 1000), nn.ReLU(), nn.Linear(1000, 10))
sd = ref.state_dict()

with torch.device("meta"):
    big = nn.Sequential(nn.Linear(1000, 1000), nn.ReLU(), nn.Linear(1000, 10))
print(big[0].weight.device, big[0].weight.is_meta)

big.load_state_dict(sd, assign=True)              # adopt the checkpoint tensors
print(big[0].weight.device, torch.equal(big[0].weight, ref[0].weight))
print(type(big[0].weight).__name__, big[0].weight.requires_grad)

with torch.device("meta"):
    other = nn.Linear(4, 4)
other = other.to_empty(device="cpu")              # real but uninitialized storage
other.reset_parameters()                          # now properly initialized
print(other.weight.device, bool(torch.isfinite(other.weight).all()))
```

What you should see:

```text
meta True
cpu True
Parameter True
cpu True
```

With `assign=True`, PyTorch wraps the loaded tensors as `Parameter`s and keeps the `requires_grad` of the module's parameters. Note one subtlety: because the parameter *objects* are replaced, build the optimizer after this step.

!!! warning "state_dict pitfalls"
    * `torch.save(model.state_dict(), ...)` during training saves views; that is fine for writing to disk (the data are copied to the file), but keeping `best = model.state_dict()` in memory keeps a *live* view. Use `copy.deepcopy` or `{k: v.clone() for ...}`.
    * A model saved on GPU loads onto GPU by default. On a CPU-only machine use `torch.load(path, map_location="cpu")`.
    * Saving the full module (`torch.save(model)`) requires `weights_only=False` to load, which executes pickled code: only for files you trust.
    * The optimizer and scheduler have their own `state_dict`s. A resumable checkpoint needs all of them ([Chapter 10](10-training-loop.md)).

---

## 7.6 Training and evaluation modes

Every module has a boolean attribute `training`. `model.train()` sets it to `True` on the module and all descendants; `model.eval()` is exactly `model.train(False)`. That is **all** these methods do. The flag only matters to modules whose `forward` reads it:

| Module | `training=True` | `training=False` |
|---|---|---|
| `nn.Dropout`, `nn.Dropout2d`, `AlphaDropout` | zero activations with probability $p$, scale the rest by $1/(1-p)$ | identity |
| `nn.BatchNorm*` | normalize with batch statistics, update running statistics | normalize with running statistics, no update |
| `nn.RNN`/`LSTM`/`GRU` with `dropout>0` | dropout between layers | none |
| `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` | attention dropout; some fast paths are disabled | fast inference path allowed |
| your own modules | whatever `if self.training:` says | |

The $1/(1-p)$ scaling ("inverted dropout") keeps the expectation of each activation unchanged: $\mathbb{E}[m_i x_i/(1-p)]=x_i$ for $m_i\sim\mathrm{Bernoulli}(1-p)$, so no rescaling is needed at evaluation time.

```python
import torch
from torch import nn

torch.manual_seed(0)
drop = nn.Dropout(p=0.5)
x = torch.ones(10)
print("train:", drop(x))
drop.eval()
print("eval :", drop(x))

bn = nn.BatchNorm1d(1)
batch = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
print("train BN:", bn(batch).squeeze().detach().numpy().round(3), "running_mean", bn.running_mean.item())
bn.eval()
print("eval  BN:", bn(batch).squeeze().detach().numpy().round(3))
```

What you should see:

```text
train: tensor([0., 0., 2., 0., 0., 0., 2., 2., 0., 2.])
eval : tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])
train BN: [-1.342 -0.447  0.447  1.342] running_mean 0.25
eval  BN: [0.726 1.694 2.663 3.631]
```

In train mode the kept entries are scaled to 2. BatchNorm in train mode standardizes the batch (biased variance $1.25$ gives $\pm1.342$ and $\pm0.447$) and moves its running mean from 0 towards the batch mean $2.5$ by the momentum $0.1$, giving $0.25$. In eval mode it uses running mean $0.25$ and running variance $0.9\cdot1+0.1\cdot\tfrac{5}{3}=1.0667$ (the running variance uses the *unbiased* batch variance $5/3$), so the outputs are $(x-0.25)/\sqrt{1.0667+10^{-5}}$.

### `eval()` is not `no_grad()`

These two are independent and you usually want both at inference:

* `model.eval()` changes *what the layers compute* (dropout off, BN uses running stats).
* `torch.no_grad()` / `torch.inference_mode()` changes *whether autograd records* the computation ([Chapter 4](04-autograd-basics.md)): no graph, less memory, faster.

Evaluating with `eval()` but without `no_grad()` gives correct numbers but wastes memory. Evaluating with `no_grad()` but without `eval()` gives **wrong numbers** (random dropout masks, batch-dependent BN outputs) and, worse, BN running statistics get updated with validation data. Both are frequent bugs; the second is silent.

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))
x = torch.randn(8, 4)

def predict(m):
    with torch.no_grad():
        return m(x)

before = model[1].running_mean.clone()
a, b = predict(model), predict(model)            # forgot eval()
print("train-mode predictions identical:", torch.allclose(a, b))
print("BN stats changed by 'evaluation':", not torch.equal(before, model[1].running_mean))
model.eval()
c, d = predict(model), predict(model)
print("eval-mode predictions identical :", torch.allclose(c, d))
print("mode flags:", {n or "root": m.training for n, m in list(model.named_modules())[:3]})
```

What you should see:

```text
train-mode predictions identical: False
BN stats changed by 'evaluation': True
eval-mode predictions identical : True
mode flags: {'root': False, '0': False, '1': False}
```

### Mixed modes and custom behavior

Because `train(mode)` is recursive, you can put a subtree in a different mode after the call: `model.train(); model.backbone.eval()` trains the head while the (frozen) backbone's BatchNorm keeps its pretrained statistics. If your custom module must enforce such a policy, override `train`:

```python
import torch
from torch import nn

class FrozenBNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU())
    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()                       # BN always in eval mode
        return self
    def forward(self, x):
        return self.body(x)

net = nn.Sequential(FrozenBNBackbone(), nn.Linear(8, 2))
net.train()
print("Linear training:", net[1].training, "| BN training:", net[0].body[1].training)
```

What you should see:

```text
Linear training: True | BN training: False
```

!!! warning "Mode pitfalls"
    * Forgetting `model.train()` after a validation pass leaves dropout off for the rest of training. Put `model.train()` at the top of every training epoch.
    * BatchNorm with batch size 1 in train mode raises "Expected more than 1 value per channel when training". At inference use `eval()`.
    * `requires_grad_(False)` does not imply `eval()`, and `eval()` does not imply frozen parameters.

---

## 7.7 Hooks

Hooks are callbacks that PyTorch calls at fixed points of a module's forward or backward pass. They let you observe or modify activations and gradients **without editing the model's code**, which is essential when the model comes from a library. Each registration returns a `RemovableHandle`; call `handle.remove()` when done.

| Registration | Called | Signature | Return value |
|---|---|---|---|
| `register_forward_pre_hook(h)` | before `forward` | `h(module, args)` | `None` or new args |
| `register_forward_hook(h)` | after `forward` | `h(module, args, output)` | `None` or new output |
| `register_full_backward_pre_hook(h)` | before the module's input gradients are computed | `h(module, grad_output)` | `None` or new `grad_output` |
| `register_full_backward_hook(h)` | after gradients w.r.t. module inputs are computed | `h(module, grad_input, grad_output)` | `None` or new `grad_input` |
| `torch.nn.modules.module.register_module_forward_hook(h)` (and `_pre_`, `_full_backward_`) | for **every** module call | same as above | same |
| `register_state_dict_post_hook`, `register_load_state_dict_pre_hook` / `_post_hook` | around (de)serialization | see docs | |

Options: `prepend=True` runs the hook before existing ones; `with_kwargs=True` passes keyword arguments to forward (pre-)hooks; `always_call=True` makes a forward hook run even if `forward` raised.

Tensor-level hooks (`tensor.register_hook`, [Chapter 4](04-autograd-basics.md)) act on one tensor's gradient; module hooks act on a module's inputs and outputs.

### Forward hooks for feature extraction and statistics

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(16, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
features, handles = {}, []

def save_output(name):
    def hook(module, args, output):
        features[name] = output.detach()           # detach: do not keep the graph alive
    return hook

for name, module in model.named_modules():
    if isinstance(module, nn.ReLU):
        handles.append(module.register_forward_hook(save_output(name)))

x = torch.randn(256, 16)
model(x)
for name, act in features.items():
    dead = (act == 0).all(dim=0).float().mean().item()
    print(f"layer {name}: shape {tuple(act.shape)}, mean {act.mean():.4f}, "
          f"fraction of units dead on this batch {dead:.3f}")

for h in handles:
    h.remove()
features.clear(); model(x)
print("after remove, captured:", len(features))
```

What you should see:

```text
layer 1: shape (256, 64), mean 0.2456, fraction of units dead on this batch 0.000
layer 3: shape (256, 64), mean 0.0850, fraction of units dead on this batch 0.000
after remove, captured: 0
```

The closure `save_output(name)` gives each hook its own name. The `detach()` is important: storing `output` itself keeps every intermediate tensor and the whole autograd graph alive until the dictionary is cleared, a classic memory leak in evaluation loops.

### Modifying inputs and outputs

A forward pre-hook that returns a value replaces the positional arguments; a forward hook that returns a value replaces the output. This is how utilities like pruning masks, weight noise or activation steering are implemented.

```python
import torch
from torch import nn

lin = nn.Linear(3, 3, bias=False)
with torch.no_grad():
    lin.weight.copy_(torch.eye(3))

h1 = lin.register_forward_pre_hook(lambda m, args: (args[0] * 10,))
h2 = lin.register_forward_hook(lambda m, args, out: out + 1)
print(lin(torch.ones(1, 3)))          # (1*10) @ I + 1
h1.remove(); h2.remove()
print(lin(torch.ones(1, 3)))

def kw_hook(module, args, kwargs):    # with_kwargs=True: see and edit keyword args
    kwargs = dict(kwargs); kwargs["scale"] = 0.5
    return args, kwargs

class Scaled(nn.Module):
    def forward(self, x, scale=1.0):
        return x * scale
s = Scaled()
s.register_forward_pre_hook(kw_hook, with_kwargs=True)
print(s(torch.ones(2), scale=3.0))
```

What you should see:

```text
tensor([[11., 11., 11.]], grad_fn=<AddBackward0>)
tensor([[1., 1., 1.]], grad_fn=<MmBackward0>)
tensor([0.5000, 0.5000])
```

### Backward hooks

`register_full_backward_hook(h)` calls `h(module, grad_input, grad_output)` where `grad_output` are the gradients of the loss with respect to the module's outputs, and `grad_input` with respect to the module's **inputs** (not its parameters). For parameter gradients, use tensor hooks on the parameters or, after backward, simply read `.grad`. The "full" variant is correct for any module; the old non-full `register_backward_hook` was only correct for single-operation modules and is deprecated.

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
grad_norms = {}

def record(name):
    def hook(module, grad_input, grad_output):
        grad_norms[name] = grad_output[0].norm().item()
    return hook

for name, m in model.named_children():
    if isinstance(m, nn.Linear):
        m.register_full_backward_hook(record(name))

x = torch.randn(64, 8)
model(x).pow(2).mean().backward()
for k in sorted(grad_norms, key=int):
    print(f"layer {k}: |dL/d(output)| = {grad_norms[k]:.5f}")

# a backward pre-hook can rescale the incoming gradient (gradient surgery)
lin = nn.Linear(2, 1)
lin.register_full_backward_pre_hook(lambda m, gout: (gout[0] * 0.0,))
inp = torch.randn(4, 2, requires_grad=True)
lin(inp).sum().backward()
print("input grad after zeroing:", inp.grad.abs().sum().item(), "| weight grad:", lin.weight.grad.abs().sum().item())
```

What you should see:

```text
layer 0: |dL/d(output)| = 0.00947
layer 2: |dL/d(output)| = 0.02105
layer 4: |dL/d(output)| = 0.03725
input grad after zeroing: 0.0 | weight grad: 0.0
```

Zeroing `grad_output` in the pre-hook zeroes every gradient that flows *through* the module, including the parameter gradients, because they are computed from `grad_output`.

### Global hooks

`torch.nn.modules.module.register_module_forward_hook(h)` installs a hook on every module call in the process, including modules created later. This is how you can write a tiny profiler or a shape tracer that works on any model:

```python
import torch
from torch import nn
from torch.nn.modules.module import register_module_forward_hook

torch.manual_seed(0)
log = []
def shape_tracer(module, args, output):
    if len(list(module.children())) == 0:           # leaves only
        log.append(f"{type(module).__name__:12s} {tuple(args[0].shape)} -> {tuple(output.shape)}")

handle = register_module_forward_hook(shape_tracer)
net = nn.Sequential(nn.Conv1d(2, 4, kernel_size=3, padding=1), nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(4, 3))
net(torch.randn(5, 2, 20))
handle.remove()
print("\n".join(log))
```

What you should see:

```text
Conv1d       (5, 2, 20) -> (5, 4, 20)
ReLU         (5, 4, 20) -> (5, 4, 20)
AdaptiveAvgPool1d (5, 4, 20) -> (5, 4, 1)
Flatten      (5, 4, 1) -> (5, 4)
Linear       (5, 4) -> (5, 3)
```

!!! warning "Hook pitfalls"
    * Store `detach()`ed (and, if needed, `.cpu()`) activations, and remove handles when you are done. A hook that appends to a list on every batch leaks memory for the whole run.
    * Full backward hooks wrap the module's inputs and outputs in special autograd nodes. Modifying those inputs or outputs **in place** inside the module (for example `nn.ReLU(inplace=True)` as the hooked module) raises an error. Use `inplace=False` on hooked modules.
    * A module used twice in one forward pass fires its hooks twice. Key your storage by call, not only by module.
    * Hooks are not part of the `state_dict` and are not pickled by `torch.save(model.state_dict())`; re-register them after loading.

---

## 7.8 Initialization, `apply` and `reset_parameters`

### Default initialization

Every built-in layer initializes itself in `reset_parameters()`, called from its constructor. `nn.Linear(in, out)` draws the weight from `kaiming_uniform_(w, a=math.sqrt(5))`, which works out to $U(-1/\sqrt{\text{in}},\,1/\sqrt{\text{in}})$, and the bias from the same interval. Let us verify that claim: with $a=\sqrt5$ the Kaiming gain is $\sqrt{2/(1+a^2)}=\sqrt{1/3}$, the standard deviation is $\text{gain}/\sqrt{\text{fan\_in}}$, and a uniform distribution $U(-b,b)$ has standard deviation $b/\sqrt3$, so $b=\sqrt3\cdot\sqrt{1/3}/\sqrt{\text{fan\_in}}=1/\sqrt{\text{fan\_in}}$.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
lin = nn.Linear(400, 300)
bound = 1 / math.sqrt(400)
print(f"bound 1/sqrt(fan_in) = {bound:.4f}")
print(f"weight min/max = {lin.weight.min():.4f} / {lin.weight.max():.4f}")
print(f"weight std = {lin.weight.std():.5f}, theory b/sqrt(3) = {bound / math.sqrt(3):.5f}")
print(f"bias   min/max = {lin.bias.min():.4f} / {lin.bias.max():.4f}")
```

What you should see:

```text
bound 1/sqrt(fan_in) = 0.0500
weight min/max = -0.0500 / 0.0500
weight std = 0.02885, theory b/sqrt(3) = 0.02887
bias   min/max = -0.0499 / 0.0498
```

Why initialization matters, and how to derive Xavier and Kaiming scalings from variance propagation, is the subject of [Chapter 11](11-init-norm-regularization.md). Here we focus on the *mechanics* of applying an initialization scheme.

### `torch.nn.init`

The functions in `torch.nn.init` modify a tensor **in place** (trailing underscore) under `torch.no_grad()`: `uniform_`, `normal_`, `constant_`, `zeros_`, `ones_`, `eye_`, `dirac_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `sparse_`. `nn.init.calculate_gain(nonlinearity)` gives the recommended gain ($\sqrt2$ for ReLU, $5/3$ for tanh, 1 for linear/sigmoid).

### `Module.apply(fn)`

`model.apply(fn)` calls `fn(m)` on every submodule (children first, then the module itself) and returns the model. The idiom is a function that dispatches on type:

```python
import torch
from torch import nn

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(), nn.Linear(512, 512))
order = []
model.apply(lambda m: order.append(type(m).__name__))
print("apply order:", order)
model.apply(init_weights)
w = model[0].weight
print(f"std {w.std():.4f} vs sqrt(2/fan_in) = {(2 / 512) ** 0.5:.4f}; bias sum {model[0].bias.sum().item()}")

# propagate a signal: with Kaiming init the ReLU activations keep their scale
h = torch.randn(1024, 512)
with torch.no_grad():
    for _ in range(20):
        h = torch.relu(model[0](h))       # reuse one layer for a quick depth test
print(f"mean square after 20 ReLU layers: {h.pow(2).mean():.3f}")
```

What you should see:

```text
apply order: ['Linear', 'LayerNorm', 'ReLU', 'Linear', 'Sequential']
std 0.0624 vs sqrt(2/fan_in) = 0.0625; bias sum 0.0
mean square after 20 ReLU layers: 0.495
```

With Kaiming initialization for ReLU, the second moment of the activations stays of order one through depth (the derivation: $\mathbb{E}[h_{l}^2]=\tfrac12\,\text{fan\_in}\,\mathrm{Var}(w)\,\mathbb{E}[h_{l-1}^2]$, equal to 1 when $\mathrm{Var}(w)=2/\text{fan\_in}$). Because we reused the same random matrix twenty times the product is not exactly 1, but it neither explodes nor vanishes.

### `reset_parameters` for re-initialization

To re-initialize a model to its default state (for multiple random restarts, or for "re-initialize the head" in fine-tuning), call `reset_parameters()` on every module that has it:

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
model(torch.randn(16, 4))                           # BN stats move away from (0, 1)
before = model[0].weight.clone()

def reset_all(m):
    if hasattr(m, "reset_parameters") and m is not model:
        m.reset_parameters()
model.apply(reset_all)
print("weights changed:", not torch.equal(before, model[0].weight))
print("BN running stats reset:", model[1].running_mean.abs().sum().item(), model[1].running_var.mean().item())
```

What you should see:

```text
weights changed: True
BN running stats reset: 0.0 1.0
```

`BatchNorm.reset_parameters()` also calls `reset_running_stats()`, so its buffers return to mean 0 and variance 1.

!!! warning "Initialization pitfalls"
    * Writing `m.weight = torch.randn(...)` raises a `TypeError` (you cannot assign a plain tensor to a parameter name). Use `nn.init.*_` or `with torch.no_grad(): m.weight.copy_(...)`.
    * Modifying `m.weight.data` works but bypasses autograd's version tracking; prefer `torch.no_grad()` blocks. `.data` survives in old code; avoid it in new code.
    * `apply` visits every module, including containers and your custom modules. Dispatch with `isinstance` on the leaves you mean.
    * Seed before constructing the model (`torch.manual_seed`) if you need reproducible initial weights. Constructing modules consumes random numbers in construction order, so adding a layer changes the initialization of all later layers.

---

## 7.9 Parametrizations: constraining weights

Sometimes the weight matrix should live on a constrained set: orthogonal matrices (stable RNNs, normalizing flows, [Chapter 19](19-gans-flows.md)), symmetric or positive-definite matrices (a learned Hamiltonian, a covariance, a metric tensor), matrices of bounded spectral norm (Lipschitz-constrained GAN discriminators). Projecting after each optimizer step is one option; **reparametrization** is cleaner: store an unconstrained tensor $A$ and define the weight as $W=f(A)$, so gradient descent on $A$ automatically stays on the constraint set.

`torch.nn.utils.parametrize.register_parametrization(module, "weight", P)` does this for any module. After registration:

* `module.weight` is computed as `P(original)` every time it is accessed (or once per forward with caching);
* the trainable tensor is `module.parametrizations.weight.original`;
* the `state_dict` key becomes `parametrizations.weight.original`;
* if `P` defines `right_inverse(W)`, then assigning `module.weight = W` sets `original = right_inverse(W)`.

### A symmetric weight: a learnable Hamiltonian

Physical Hamiltonians are Hermitian. For a real tight-binding model we want a real symmetric $H$; the map $f(A)=\tfrac12(A+A^\top)$ is a projection onto symmetric matrices, and its eigenvalues are then guaranteed real.

```python
import torch
from torch import nn
import torch.nn.utils.parametrize as P

class Symmetric(nn.Module):
    def forward(self, A):
        return 0.5 * (A + A.transpose(-1, -2))
    def right_inverse(self, W):            # used when we assign module.weight = W
        return W

torch.manual_seed(0)
layer = nn.Linear(4, 4, bias=False)
P.register_parametrization(layer, "weight", Symmetric())
W = layer.weight
print("symmetric:", torch.allclose(W, W.T))
print("keys:", list(layer.state_dict().keys()))
print("is parametrized:", P.is_parametrized(layer, "weight"))

# fit a target spectrum: eigenvalues of H should be (-2, -1, 1, 2)
target = torch.tensor([-2.0, -1.0, 1.0, 2.0])
opt = torch.optim.Adam(layer.parameters(), lr=0.05)
for step in range(400):
    evals = torch.linalg.eigvalsh(layer.weight)
    loss = (evals - target).pow(2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
print("final loss:", round(loss.item(), 6))
print("eigenvalues:", torch.linalg.eigvalsh(layer.weight).detach().numpy().round(4))
```

What you should see:

```text
symmetric: True
keys: ['parametrizations.weight.original']
is parametrized: True
final loss: 0.0
eigenvalues: [-2. -1.  1.  2.]
```

`eigvalsh` is only valid for symmetric matrices; the parametrization guarantees that at every step, so the inverse spectral problem is solved without any projection step.

### Built-in parametrizations

`torch.nn.utils.parametrizations` ships `orthogonal`, `spectral_norm` and `weight_norm`, all implemented with the mechanism above (the older `torch.nn.utils.spectral_norm` / `weight_norm` functions use hooks and are deprecated).

* `orthogonal(module)` keeps $W^\top W=I$ through a matrix exponential, Cayley map or Householder product of an unconstrained matrix.
* `spectral_norm(module)` divides $W$ by an estimate of its largest singular value $\sigma_{\max}(W)$ obtained by power iteration (one iteration per forward in training mode, with the vectors $u,v$ stored as buffers), so $\|W\|_2\approx1$ and the layer is 1-Lipschitz.
* `weight_norm(module)` writes $W=g\,V/\|V\|$ with separate magnitude $g$ and direction $V$ (Salimans and Kingma, 2016).

```python
import torch
from torch import nn
from torch.nn.utils import parametrizations as PZ

torch.manual_seed(0)
q = PZ.orthogonal(nn.Linear(5, 5))
Wq = q.weight
print("orthogonal error:", (Wq.T @ Wq - torch.eye(5)).abs().max().item() < 1e-5)

s = PZ.spectral_norm(nn.Linear(20, 10))
for _ in range(20):                       # power iterations run in train-mode forwards
    s(torch.randn(1, 20))
print(f"spectral norm after power iteration: {torch.linalg.matrix_norm(s.weight, ord=2):.4f}")
print("spectral_norm buffers:", [n for n, _ in s.named_buffers()])

w = PZ.weight_norm(nn.Linear(3, 2))
print("weight_norm params:", [n for n, _ in w.named_parameters()])
```

What you should see:

```text
orthogonal error: True
spectral norm after power iteration: 1.0000
spectral_norm buffers: ['parametrizations.weight.0._u', 'parametrizations.weight.0._v']
weight_norm params: ['bias', 'parametrizations.weight.original0', 'parametrizations.weight.original1']
```

### Caching and removal

Accessing a parametrized weight recomputes $f(A)$. If a module uses the weight several times in one forward (an RNN cell applied over 100 time steps), wrap the computation in `with P.cached():` so $f$ is evaluated once. When training is over, `P.remove_parametrizations(module, "weight", leave_parametrized=True)` bakes the current $W$ into a plain parameter, which removes the overhead at inference and gives a standard `state_dict`.

```python
import torch
from torch import nn
import torch.nn.utils.parametrize as P

class Counted(nn.Module):
    calls = 0
    def forward(self, A):
        Counted.calls += 1
        return A.triu() + A.triu(1).T       # another way to build a symmetric matrix

torch.manual_seed(0)
cell = nn.Linear(3, 3, bias=False)
P.register_parametrization(cell, "weight", Counted())
Counted.calls = 0
h = torch.zeros(1, 3)
for _ in range(50):
    h = torch.tanh(cell(h) + 1)
print("calls without cache:", Counted.calls)
Counted.calls = 0
with P.cached():
    h = torch.zeros(1, 3)
    for _ in range(50):
        h = torch.tanh(cell(h) + 1)
print("calls with cache   :", Counted.calls)
P.remove_parametrizations(cell, "weight", leave_parametrized=True)
print("after removal keys:", list(cell.state_dict().keys()), torch.allclose(cell.weight, cell.weight.T))
```

What you should see:

```text
calls without cache: 50
calls with cache   : 1
after removal keys: ['weight'] True
```

!!! warning "Parametrization pitfalls"
    * The state_dict key changes from `weight` to `parametrizations.weight.original`. Checkpoints made before and after adding a parametrization are not interchangeable without remapping or without `remove_parametrizations`.
    * `spectral_norm` updates its power-iteration buffers only in training mode; at evaluation the stored estimate is used.
    * `f` must be differentiable (it is part of the graph) and should be cheap, since it runs on every access unless cached.

---

## 7.10 Functional calls and writing idiomatic modules

### `torch.func.functional_call`

A module is a function of two things: its inputs and its state. `torch.func.functional_call(module, params_and_buffers, args)` runs `module.forward` with the tensors in the given dictionary *temporarily substituted* for the module's own. This makes a module a pure function $f(\theta, x)$, which is what meta-learning (inner-loop updated weights), ensembles with `vmap`, per-sample gradients and Hessians with respect to parameters need ([Chapter 5](05-autograd-advanced.md)).

```python
import torch
from torch import nn
from torch.func import functional_call, grad, vmap

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
params = {k: v.detach() for k, v in model.named_parameters()}
x = torch.randn(4, 3)

# 1) same result as a normal call
print(torch.allclose(functional_call(model, params, (x,)), model(x)))

# 2) one SGD step done functionally (MAML-style inner loop): no in-place updates
def loss_fn(p, x, y):
    return (functional_call(model, p, (x,)) - y).pow(2).mean()
y = torch.randn(4, 1)
g = grad(loss_fn)(params, x, y)
fast = {k: params[k] - 0.1 * g[k] for k in params}
print(f"loss before {loss_fn(params, x, y):.4f}  after {loss_fn(fast, x, y):.4f}")

# 3) per-sample gradients with vmap
def sample_loss(p, xi, yi):
    return loss_fn(p, xi.unsqueeze(0), yi.unsqueeze(0))
per_sample = vmap(grad(sample_loss), in_dims=(None, 0, 0))(params, x, y)
print({k: tuple(v.shape) for k, v in per_sample.items()})
print("mean of per-sample grads == batch grad:",
      torch.allclose(per_sample["0.weight"].mean(0), g["0.weight"], atol=1e-6))
```

What you should see:

```text
True
loss before 2.1752  after 1.5848
{'0.weight': (4, 8, 3), '0.bias': (4, 8), '2.weight': (4, 1, 8), '2.bias': (4, 1)}
mean of per-sample grads == batch grad: True
```

The model object is untouched: its parameters are the original ones after every call. `functional_call` is stateless, which is exactly what composable transforms require.

### Modules versus `torch.nn.functional`

Every stateful layer has a stateless counterpart in `torch.nn.functional` (`F.linear`, `F.conv2d`, `F.dropout`, `F.batch_norm`, ...). Use modules for anything that owns parameters or buffers; use `F.*` for parameter-free operations (`F.relu`, `F.softmax`, `F.pad`) inside `forward`. Two traps:

* `F.dropout(x, p)` defaults to `training=True`. Inside a module write `F.dropout(x, p, training=self.training)`, or use `nn.Dropout`, which reads the flag for you.
* Parameter-free activation *modules* (`nn.ReLU()`) are still worth using inside `Sequential`, and they make forward hooks possible on activations, as in Section 7.7.

### Writing a good custom module

A checklist, illustrated by a radial-basis-function expansion layer of the kind used in machine-learned interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)):

1. Call `super().__init__()` first; store hyperparameters as plain attributes.
2. Register every tensor `forward` needs as a `Parameter` or buffer.
3. Put initialization in `reset_parameters()` and call it from `__init__`, so `apply`-based re-initialization works.
4. Implement `extra_repr()` so `print(model)` shows the hyperparameters.
5. Keep `forward` free of device and dtype assumptions: create new tensors with `x.new_*` or `torch.*(..., device=x.device, dtype=x.dtype)`.
6. Read `self.training` if the behavior differs between modes.

```python
import math
import torch
from torch import nn

class GaussianRBF(nn.Module):
    """Expand distances r (any shape) into n Gaussians exp(-gamma (r - mu_k)^2),
    smoothly cut off at r_cut with a cosine envelope."""
    def __init__(self, n=16, r_cut=5.0, trainable=False):
        super().__init__()
        self.n, self.r_cut = n, r_cut
        centers = torch.linspace(0.0, r_cut, n)
        if trainable:
            self.mu = nn.Parameter(centers)
        else:
            self.register_buffer("mu", centers)
        self.log_gamma = nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self):
        spacing = self.r_cut / (self.n - 1)
        nn.init.constant_(self.log_gamma, math.log(1.0 / spacing ** 2))

    def extra_repr(self):
        return f"n={self.n}, r_cut={self.r_cut}, trainable_centers={isinstance(self.mu, nn.Parameter)}"

    def forward(self, r):
        r = r.unsqueeze(-1)
        envelope = 0.5 * (torch.cos(math.pi * r / self.r_cut) + 1.0) * (r < self.r_cut)
        return torch.exp(-self.log_gamma.exp() * (r - self.mu) ** 2) * envelope

rbf = GaussianRBF(n=8, r_cut=4.0)
print(rbf)
r = torch.tensor([[0.5, 1.0, 3.9], [4.5, 2.0, 0.0]])
out = rbf(r)
print(tuple(out.shape), out[1, 0].abs().max().item())    # beyond cutoff -> zeros
print(rbf.double()(r.double()).dtype)                     # dtype-agnostic
print([n for n, _ in rbf.named_parameters()], [n for n, _ in rbf.named_buffers()])
```

What you should see:

```text
GaussianRBF(n=8, r_cut=4.0, trainable_centers=False)
(2, 3, 8) 0.0
torch.float64
['log_gamma'] ['mu']
```

### Other utilities worth knowing

```python
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

torch.manual_seed(0)
m = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
vec = parameters_to_vector(m.parameters())          # flatten all params: useful for
print(vec.shape)                                    # Hessians, L-BFGS, Laplace approx.
vector_to_parameters(torch.zeros_like(vec), m.parameters())
print(m[0].weight.abs().sum().item())

m(torch.randn(4, 3)).sum().backward()
m.zero_grad()                                       # default set_to_none=True
print(m[1].weight.grad)

print(m)                                            # repr built from extra_repr of each child
print(next(m.parameters()).device, next(m.parameters()).dtype)
```

What you should see:

```text
torch.Size([11])
0.0
None
Sequential(
  (0): Linear(in_features=3, out_features=2, bias=True)
  (1): Linear(in_features=2, out_features=1, bias=True)
)
cpu torch.float32
```

`zero_grad()` sets gradients to `None` by default (since PyTorch 2.0), which saves memory and a kernel launch; code that reads `p.grad` right after `zero_grad()` must handle `None`. The idiom `next(model.parameters()).device` is how a module finds "its" device (assuming a single-device model).

!!! warning "Custom module pitfalls"
    * Creating tensors in `forward` with `torch.zeros(n)` puts them on the CPU in float32, regardless of the input; use `x.new_zeros(n)` or pass `device=x.device, dtype=x.dtype`.
    * Calling `.item()`, `.numpy()` or Python `if` on tensor values inside `forward` forces a device synchronization and causes graph breaks under `torch.compile` ([Chapter 23](23-performance.md)).
    * Returning a Python dict or a dataclass from `forward` is fine, but hooks then receive that object as `output`; write hooks accordingly.

---

## 7.11 Worked examples

### Worked example 1 — A pair-potential model with physical units, normalization buffers and forces

We fit a neural network to the Lennard-Jones dimer energy $E(r)=4\varepsilon\,[(\sigma/r)^{12}-(\sigma/r)^6]$ with $\varepsilon=\sigma=1$, and we want the model to carry everything needed to use it later: input normalization (buffers), output scale and shift (buffers), the units (extra state). Forces come from autograd as $F=-\mathrm{d}E/\mathrm{d}r$, which is why the activation is the smooth SiLU and not ReLU (a ReLU network has piecewise-constant derivatives and therefore discontinuous forces).

```python
import io
import torch
from torch import nn

def lj(r):
    return 4 * (r ** -12 - r ** -6)

class PairPotential(nn.Module):
    def __init__(self, r_mean, r_std, e_mean, e_std, hidden=64, units="eV"):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
        for name, val in dict(r_mean=r_mean, r_std=r_std, e_mean=e_mean, e_std=e_std).items():
            self.register_buffer(name, torch.tensor(float(val)))
        self.units = units

    def get_extra_state(self):
        return {"units": self.units}

    def set_extra_state(self, state):
        self.units = state["units"]

    def forward(self, r):                       # r: (N,) distances -> (N,) energies
        z = (r.unsqueeze(-1) - self.r_mean) / self.r_std
        return (self.net(z).squeeze(-1) * self.e_std + self.e_mean)

    def energy_and_force(self, r):
        r = r.detach().requires_grad_(True)
        E = self(r)
        (dEdr,) = torch.autograd.grad(E.sum(), r, create_graph=self.training)
        return E, -dEdr

torch.manual_seed(0)
r_train = torch.linspace(0.95, 2.5, 400)
e_train = lj(r_train)
model = PairPotential(r_train.mean(), r_train.std(), e_train.mean(), e_train.std())
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(1500):
    loss = (model(r_train) - e_train).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"final energy MSE: {loss.item():.2e}")

# save and restore through the state_dict
buf = io.BytesIO(); torch.save(model.state_dict(), buf); buf.seek(0)
restored = PairPotential(0, 1, 0, 1, units="?")          # wrong stats on purpose
restored.load_state_dict(torch.load(buf, weights_only=True))
restored.eval()
print("restored units:", restored.units, "| r_mean buffer:", round(restored.r_mean.item(), 4))

r_test = torch.tensor([1.0, 2 ** (1 / 6), 1.5])
E, F = restored.energy_and_force(r_test)
r_ref = r_test.clone().requires_grad_(True)
F_ref = -torch.autograd.grad(lj(r_ref).sum(), r_ref)[0]
print("E model:", E.detach().numpy().round(3), " E exact:", lj(r_test).numpy().round(3))
print("F model:", F.numpy().round(2), " F exact:", F_ref.numpy().round(2))
```

What you should see:

```text
final energy MSE: 1.85e-05
restored units: eV | r_mean buffer: 1.725
E model: [-0.008 -1.002 -0.319]  E exact: [ 0.   -1.   -0.32]
F model: [24.38 -0.   -1.18]  F exact: [24.   -0.   -1.16]
```

Points to note. (1) The constructor arguments of `restored` were wrong on purpose, but the buffers were overwritten by `load_state_dict`, so the restored model is exact: normalization statistics belong in buffers, not in Python floats. (2) The force at the minimum $r=2^{1/6}\approx1.1225$ is close to zero, and the model reproduces the strongly repulsive force at $r=1$ (exact value 24) to within the accuracy of this short fit. (3) `create_graph=self.training` builds a differentiable force only when training on forces would need it ([Chapter 28](28-ml-interatomic-potentials.md) trains on energies and forces together).

### Worked example 2 — A reusable model inspector built from hooks

We package forward and backward hooks into a context manager that records the mean, standard deviation and fraction of zeros of every leaf module's output, and the norm of the gradient flowing out of it, and that always removes its hooks. We use it to compare a deep tanh network initialized with the PyTorch default and with Xavier initialization.

```python
import contextlib
import torch
from torch import nn

@contextlib.contextmanager
def inspect(model, types=(nn.Linear,)):
    stats, handles = {}, []
    for name, m in model.named_modules():
        if isinstance(m, types):
            def fwd(mod, args, out, name=name):
                o = out.detach()
                stats.setdefault(name, {}).update(std=o.std().item())
            def bwd(mod, gin, gout, name=name):
                stats.setdefault(name, {}).update(grad=gout[0].norm().item())
            handles += [m.register_forward_hook(fwd), m.register_full_backward_hook(bwd)]
    try:
        yield stats
    finally:
        for h in handles:
            h.remove()

def deep_tanh(depth=12, width=128, xavier=False):
    layers = []
    for _ in range(depth):
        lin = nn.Linear(width, width)
        if xavier:
            nn.init.xavier_uniform_(lin.weight, gain=nn.init.calculate_gain("tanh"))
            nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
    return nn.Sequential(*layers)

torch.manual_seed(0)
x = torch.randn(256, 128)
for xavier in (False, True):
    model = deep_tanh(xavier=xavier)
    with inspect(model) as st:
        model(x).pow(2).mean().backward()
    names = list(st)
    first, last = st[names[0]], st[names[-1]]
    print(f"xavier={xavier!s:5s} output std: first {first['std']:.3f} last {last['std']:.3f} | "
          f"grad norm: first {first['grad']:.2e} last {last['grad']:.2e}")
    print("   hooks left after exit:", sum(len(m._forward_hooks) + len(m._backward_hooks) for m in model.modules()))
```

What you should see:

```text
xavier=False output std: first 0.580 last 0.062 | grad norm: first 1.53e-06 last 6.79e-04
   hooks left after exit: 0
xavier=True  output std: first 1.669 last 1.094 | grad norm: first 7.25e-03 last 2.98e-03
   hooks left after exit: 0
```

With the default initialization (weights $\sim U(\pm1/\sqrt{\text{fan\_in}})$, i.e. variance $1/(3\,\text{fan\_in})$) the signal shrinks layer by layer: the pre-activation standard deviation of the last layer is several times smaller than that of the first, and the gradient reaching the first layer is far smaller than at the last. With Xavier initialization and the tanh gain $5/3$ the scale is preserved through depth and the gradients at the two ends are of comparable size. The `finally` clause guarantees zero leftover hooks even if the body raises. Initialization theory is in [Chapter 11](11-init-norm-regularization.md); debugging gradient flow in [Chapter 12](12-debugging-profiling.md).

### Worked example 3 — Fine-tuning surgery: new head, frozen backbone, BatchNorm in eval

A common recipe ([Chapter 21](21-self-supervised-finetuning.md)): take a "pretrained" network, replace its classifier for a new number of classes, freeze the backbone, keep its BatchNorm statistics fixed, and train only the head. We verify that the backbone is bit-for-bit unchanged afterwards.

```python
import copy
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(10, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                      nn.Linear(32, 32), nn.BatchNorm1d(32), nn.ReLU())
        self.head = nn.Linear(32, n_classes)
    def forward(self, x):
        return self.head(self.backbone(x))

torch.manual_seed(0)
pre = Net(n_classes=100)
pre(torch.randn(64, 10))                                  # pretend: pretrained stats
ckpt = copy.deepcopy(pre.state_dict())

model = Net(n_classes=3)
res = model.load_state_dict({k: v for k, v in ckpt.items() if not k.startswith("head.")}, strict=False)
print("missing:", res.missing_keys)

model.backbone.requires_grad_(False)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
print("optimized tensors:", sum(1 for g in opt.param_groups for _ in g["params"]))

X = torch.randn(300, 10); y = (X[:, 0] > 0).long() + (X[:, 1] > 1).long()
for epoch in range(50):
    model.train(); model.backbone.eval()                 # BN stats frozen too
    loss = nn.functional.cross_entropy(model(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"final loss {loss.item():.3f}")
same = all(torch.equal(v, ckpt[k]) for k, v in model.state_dict().items() if k.startswith("backbone."))
print("backbone (params AND BN buffers) unchanged:", same)
```

What you should see:

```text
missing: ['head.weight', 'head.bias']
optimized tensors: 2
final loss 0.911
backbone (params AND BN buffers) unchanged: True
```

Remove `model.backbone.eval()` and the last check prints `False`: the parameters would still be unchanged, but the BN running statistics (buffers) would drift towards the new data.

### Worked example 4 — An ensemble evaluated in one call with `stack_module_state` and `vmap`

Deep ensembles ([Chapter 30](30-uncertainty-bayesian.md)) train $M$ copies of a network from different initializations. Looping over $M$ modules is slow for small models; `torch.func.stack_module_state` stacks their parameters along a new leading dimension and `vmap` over `functional_call` evaluates all members in one vectorized call.

```python
import copy
import torch
from torch import nn
from torch.func import stack_module_state, functional_call, vmap

torch.manual_seed(0)
M = 5
members = [nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1)) for _ in range(M)]
params, buffers = stack_module_state(members)
print({k: tuple(v.shape) for k, v in params.items()})

base = copy.deepcopy(members[0]).to("meta")          # a stateless "skeleton"
def call_one(p, b, x):
    return functional_call(base, (p, b), (x,))

x = torch.linspace(-2, 2, 7).unsqueeze(-1)
preds = vmap(call_one, in_dims=(0, 0, None))(params, buffers, x)    # (M, 7, 1)
loop = torch.stack([m(x) for m in members])
print(tuple(preds.shape), "matches loop:", torch.allclose(preds, loop, atol=1e-6))
mean, std = preds.mean(0).squeeze(-1), preds.std(0).squeeze(-1)
print("ensemble mean:", mean.detach().numpy().round(3))
print("ensemble std :", std.detach().numpy().round(3))
```

What you should see:

```text
{'0.weight': (5, 32, 1), '0.bias': (5, 32), '2.weight': (5, 1, 32), '2.bias': (5, 1)}
(5, 7, 1) matches loop: True
ensemble mean: [-0.015 -0.001  0.027  0.057  0.073  0.076  0.077]
ensemble std : [0.456 0.404 0.296 0.156 0.204 0.361 0.477]
```

The skeleton lives on the meta device, so it costs no memory; all the real tensors come from the stacked dictionaries. Training the stacked parameters directly (they are leaves with `requires_grad=True`) trains the whole ensemble with one optimizer.

---

## 7.12 Exercises with full solutions

**Exercise 7.1 ★ — Count by hand, then by code.** A model is `nn.Sequential(nn.Conv1d(3, 8, kernel_size=5), nn.ReLU(), nn.Flatten(), nn.LazyLinear(4))` applied to inputs of shape `(B, 3, 20)`. Compute the number of parameters by hand, then verify in code (remember the lazy layer).

<details markdown="1"><summary>Solution</summary>

`Conv1d(3, 8, 5)`: weight $8\times3\times5=120$, bias $8$, total $128$. The output length is $20-5+1=16$, so `Flatten` gives $8\cdot16=128$ features, and `LazyLinear(4)` becomes `Linear(128, 4)`: $128\cdot4+4=516$. Total $644$.

```python
import torch
from torch import nn

model = nn.Sequential(nn.Conv1d(3, 8, kernel_size=5), nn.ReLU(), nn.Flatten(), nn.LazyLinear(4))
model(torch.randn(2, 3, 20))            # materialize the lazy layer first
for n, p in model.named_parameters():
    print(n, tuple(p.shape), p.numel())
print("total", sum(p.numel() for p in model.parameters()))
```

```text
0.weight (8, 3, 5) 120
0.bias (8,) 8
3.weight (4, 128) 512
3.bias (4,) 4
total 644
```

Line by line: the dummy forward is mandatory, since before it `LazyLinear`'s weight has no shape and `numel()` raises. `named_parameters` lists the conv parameters as `0.*` and the linear ones as `3.*` (indices of the `Sequential`).

</details>

**Exercise 7.2 ★ — Find the three bugs.** The following module trains "fine" on CPU but only part of it learns, and it crashes on a GPU. Find and fix all registration bugs.

```python
# no-check
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(8, 8) for _ in range(3)]
        self.offset = torch.zeros(8)
        self.gain = torch.ones(8, requires_grad=True)
        self.out = nn.Linear(8, 1)
    def forward(self, x):
        for b in self.blocks:
            x = torch.relu(b(x))
        return self.out(x * self.gain + self.offset)
```

<details markdown="1"><summary>Solution</summary>

1. `self.blocks` is a Python list: the three linear layers are not registered. Use `nn.ModuleList`.
2. `self.offset` is a constant tensor used in `forward`: it must be a buffer, or it will stay on the CPU.
3. `self.gain` is meant to be learned, but a tensor with `requires_grad=True` is not registered: use `nn.Parameter`.

```python
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(3))
        self.register_buffer("offset", torch.zeros(8))
        self.gain = nn.Parameter(torch.ones(8))
        self.out = nn.Linear(8, 1)
    def forward(self, x):
        for b in self.blocks:
            x = torch.relu(b(x))
        return self.out(x * self.gain + self.offset)

m = Model()
print([n for n, _ in m.named_parameters()])
print(list(m.state_dict().keys()))
print(sum(p.numel() for p in m.parameters()))   # 3*72 + 8 + 9
```

```text
['gain', 'blocks.0.weight', 'blocks.0.bias', 'blocks.1.weight', 'blocks.1.bias', 'blocks.2.weight', 'blocks.2.bias', 'out.weight', 'out.bias']
['gain', 'offset', 'blocks.0.weight', 'blocks.0.bias', 'blocks.1.weight', 'blocks.1.bias', 'blocks.2.weight', 'blocks.2.bias', 'out.weight', 'out.bias']
233
```

The count is $3\cdot(64+8)+8+(8+1)=233$. In the buggy version only `out` (9 parameters) was trained.

</details>

**Exercise 7.3 ★ — Predict the state_dict.** Without running it, write down the keys of `m.state_dict()` and of `m.named_buffers()` for the module below. Then check.

```python
# no-check
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.tril(torch.ones(4, 4)), persistent=False)
        self.register_buffer("steps", torch.tensor(0))
        self.norm = nn.LayerNorm(4)
        self.register_buffer("unused", None)
```

<details markdown="1"><summary>Solution</summary>

`state_dict`: own persistent buffers first (`steps`; `mask` is non-persistent; `unused` is `None` and skipped), then the child's parameters `norm.weight`, `norm.bias` (LayerNorm has no buffers). `named_buffers` yields `mask` and `steps` (non-persistent buffers are still buffers; `None` ones are skipped).

```python
import torch
from torch import nn

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.tril(torch.ones(4, 4)), persistent=False)
        self.register_buffer("steps", torch.tensor(0))
        self.norm = nn.LayerNorm(4)
        self.register_buffer("unused", None)

m = M()
print(list(m.state_dict().keys()))
print([n for n, _ in m.named_buffers()])
```

```text
['steps', 'norm.weight', 'norm.bias']
['mask', 'steps']
```

</details>

**Exercise 7.4 ★ — Freeze all but the last layer.** For `nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))`, freeze everything except the last `Linear`, run one SGD step, and prove that only the last layer changed.

<details markdown="1"><summary>Solution</summary>

```python
import copy
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))
model.requires_grad_(False)          # freeze everything ...
model[-1].requires_grad_(True)       # ... then unfreeze the last layer
before = copy.deepcopy(model.state_dict())
opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.5)
loss = nn.functional.cross_entropy(model(torch.randn(8, 4)), torch.randint(0, 2, (8,)))
loss.backward(); opt.step()
for k, v in model.state_dict().items():
    print(f"{k:9s} changed: {not torch.equal(v, before[k])}")
```

```text
0.weight  changed: False
0.bias    changed: False
2.weight  changed: False
2.bias    changed: False
4.weight  changed: True
4.bias    changed: True
```

`requires_grad_(False)` on the root freezes the whole tree; `model[-1]` indexes the last child of the `Sequential`. The `deepcopy` of the `state_dict` is essential: without it `before` would be live views and every comparison would print `False`.

</details>

**Exercise 7.5 ★★ — A configurable residual MLP.** Write `ResMLP(d_in, d_hidden, d_out, depth, dropout)` with an input projection, `depth` residual blocks `x + Dropout(GELU(LayerNorm(Linear(x))))` stored in a `ModuleList`, and an output layer. Check the parameter count formula $d_\text{in}d_h+d_h + \text{depth}\,(d_h^2+d_h+2d_h) + d_hd_\text{out}+d_\text{out}$ and that eval mode is deterministic.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

class ResBlock(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.lin, self.norm = nn.Linear(d, d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        return x + self.drop(nn.functional.gelu(self.norm(self.lin(x))))

class ResMLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, depth, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList(ResBlock(d_hidden, dropout) for _ in range(depth))
        self.out = nn.Linear(d_hidden, d_out)
    def forward(self, x):
        x = self.inp(x)
        for blk in self.blocks:
            x = blk(x)
        return self.out(x)

torch.manual_seed(0)
d_in, d_h, d_out, depth = 5, 32, 2, 4
m = ResMLP(d_in, d_h, d_out, depth)
formula = d_in * d_h + d_h + depth * (d_h * d_h + d_h + 2 * d_h) + d_h * d_out + d_out
print(sum(p.numel() for p in m.parameters()), formula)
x = torch.randn(3, d_in)
m.eval()
print("eval deterministic:", torch.equal(m(x), m(x)))
m.train()
print("train deterministic:", torch.equal(m(x), m(x)))
```

```text
4738 4738
eval deterministic: True
train deterministic: False
```

Each block has $d_h^2+d_h$ (linear) and $2d_h$ (LayerNorm weight and bias). The dropout makes train-mode outputs random; eval mode switches it off.

</details>

**Exercise 7.6 ★★ — A general key-remapping loader.** Write `load_remapped(model, sd, rules)` where `rules` is a list of `(old_prefix, new_prefix)`; it should rename keys, load with `strict=False`, and raise if any key of the model is still missing. Use it to load a checkpoint saved from a compiled model (`_orig_mod.` prefix) whose `fc` was later renamed `head.fc`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

def load_remapped(model, sd, rules):
    new = {}
    for k, v in sd.items():
        for old, rep in rules:
            if k.startswith(old):
                k = rep + k[len(old):]
        new[k] = v
    res = model.load_state_dict(new, strict=False)
    if res.missing_keys:
        raise KeyError(f"still missing: {res.missing_keys}")
    return res.unexpected_keys

class Old(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(3, 3); self.fc = nn.Linear(3, 1)

class New(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(3, 3); self.head = nn.Sequential()
        self.head.add_module("fc", nn.Linear(3, 1))

torch.manual_seed(0)
old_sd = {"_orig_mod." + k: v for k, v in Old().state_dict().items()}
print(list(old_sd))
new = New()
extra = load_remapped(new, old_sd, [("_orig_mod.", ""), ("fc.", "head.fc.")])
print("unexpected:", extra, "| fc loaded:", torch.equal(new.head.fc.weight, old_sd["_orig_mod.fc.weight"]))
```

```text
['_orig_mod.body.weight', '_orig_mod.body.bias', '_orig_mod.fc.weight', '_orig_mod.fc.bias']
unexpected: [] | fc loaded: True
```

Rules are applied in order, so the prefix of the compiled model is stripped before the rename. Raising on missing keys turns a silent partial load into a loud error, which is what you want in a resume-from-checkpoint path.

</details>

**Exercise 7.7 ★★ — Dead-ReLU detector.** Using forward hooks, write a function `dead_fraction(model, loader_batches)` that returns, for each `nn.ReLU`, the fraction of units that output zero for **every** example across several batches. Test it on a network where you deliberately kill units by setting a large negative bias.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

@torch.no_grad()
def dead_fraction(model, batches):
    alive, handles = {}, []
    for name, m in model.named_modules():
        if isinstance(m, nn.ReLU):
            def hook(mod, args, out, name=name):
                fired = (out > 0).flatten(0, -2).any(0)            # any example fired?
                alive[name] = alive.get(name, torch.zeros_like(fired)) | fired
            handles.append(m.register_forward_hook(hook))
    try:
        for xb in batches:
            model(xb)
    finally:
        for h in handles:
            h.remove()
    return {k: 1 - v.float().mean().item() for k, v in alive.items()}

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 20), nn.ReLU(), nn.Linear(20, 20), nn.ReLU())
with torch.no_grad():
    net[0].bias[:5] = -100.0             # kill 5 of the 20 first-layer units
batches = [torch.randn(32, 4) for _ in range(5)]
print({k: round(v, 3) for k, v in dead_fraction(net, batches).items()})
```

```text
{'1': 0.25, '3': 0.05}
```

The OR over batches accumulates "has this unit ever fired". The first layer reports $5/20=0.25$ dead units, as constructed; the second layer has one unit in twenty ($0.05$) that happened never to fire on these 160 examples, which is the kind of finding this tool is for. `flatten(0, -2)` makes the hook work for outputs with extra dimensions (sequences, images flattened to rows).

</details>

**Exercise 7.8 ★★ — Write your own Dropout.** Implement `MyDropout(p)` that obeys `self.training`, uses inverted scaling, and check on a large tensor that the train-mode mean is preserved and the fraction of zeros is close to $p$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

class MyDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("p must be in [0, 1)")
        self.p = p
    def extra_repr(self):
        return f"p={self.p}"
    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        mask = (torch.rand_like(x) >= self.p).to(x.dtype)
        return x * mask / (1 - self.p)

torch.manual_seed(0)
d = MyDropout(0.3)
x = torch.ones(1_000_000)
y = d(x)
print(d, f"mean {y.mean():.4f}, zero fraction {(y == 0).float().mean():.4f}")
d.eval()
print("eval is identity:", torch.equal(d(x), x))
```

```text
MyDropout(p=0.3) mean 1.0003, zero fraction 0.2998
eval is identity: True
```

`rand_like(x) >= p` is true with probability $1-p$; dividing by $1-p$ keeps $\mathbb{E}[y]=x$. `rand_like` inherits device and dtype from `x`, so the module is device-agnostic.

</details>

**Exercise 7.9 ★★ — A positive-definite parametrization.** Write a parametrization `SPD` with $W=AA^\top+\epsilon I$, register it on a `Linear(4, 4, bias=False)`, and verify that `torch.linalg.cholesky(layer.weight)` succeeds before and after 100 steps of training toward a random symmetric target (whose own Cholesky fails).

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
import torch.nn.utils.parametrize as P

class SPD(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps
    def forward(self, A):
        n = A.shape[-1]
        return A @ A.transpose(-1, -2) + self.eps * torch.eye(n, dtype=A.dtype, device=A.device)

torch.manual_seed(0)
layer = nn.Linear(4, 4, bias=False)
P.register_parametrization(layer, "weight", SPD())
B = torch.randn(4, 4); target = B + B.T                  # symmetric, generally indefinite
print("target eigenvalues:", torch.linalg.eigvalsh(target).numpy().round(2))
print("cholesky(target) ok:", torch.linalg.cholesky_ex(target).info.item() == 0)
opt = torch.optim.Adam(layer.parameters(), lr=0.05)
for _ in range(100):
    loss = (layer.weight - target).pow(2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
print("cholesky(W) ok:", torch.linalg.cholesky_ex(layer.weight).info.item() == 0)
print("W eigenvalues:", torch.linalg.eigvalsh(layer.weight).detach().numpy().round(3))
```

```text
target eigenvalues: [-7.15 -2.93  0.4   1.84]
cholesky(target) ok: False
cholesky(W) ok: True
W eigenvalues: [1.000e-03 1.000e-03 3.980e-01 1.837e+00]
```

The target has negative eigenvalues, so the best SPD approximation in the Frobenius norm clips them towards zero (to $\epsilon$ in the limit); the parametrized weight stays positive definite throughout, which a projection step would have needed extra code to guarantee.

</details>

**Exercise 7.10 ★★ — Orthogonal initialization via `apply`.** Initialize every `nn.Linear` of a model with `nn.init.orthogonal_` and zero bias. Verify orthogonality of square layers and that for a rectangular layer the *rows* (or columns) are orthonormal.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

def ortho_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 4)).apply(ortho_init)
W0, W1 = model[0].weight, model[2].weight          # (16,16) and (4,16)
print("square  W W^T = I:", torch.allclose(W0 @ W0.T, torch.eye(16), atol=1e-5))
print("wide    W W^T = I:", torch.allclose(W1 @ W1.T, torch.eye(4), atol=1e-5))
print("wide    W^T W = I:", torch.allclose(W1.T @ W1, torch.eye(16), atol=1e-5))
print("biases zero:", all(m.bias.abs().sum() == 0 for m in model if isinstance(m, nn.Linear)))
```

```text
square  W W^T = I: True
wide    W W^T = I: True
wide    W^T W = I: False
biases zero: True
```

A $4\times16$ matrix can have at most 4 orthonormal rows; $W^\top W$ is then a rank-4 projector, not the identity. `apply` returns the model, which allows the chained construction.

</details>

**Exercise 7.11 ★★★ — A tied autoencoder.** Write an autoencoder whose decoder uses the transpose of the encoder weight, $\hat x=W^\top\sigma(Wx+b)+c$, with only one weight matrix. Show (a) the parameter count, (b) that the gradient of $W$ equals the sum of the gradients it would get as two separate (untied) matrices.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
import torch.nn.functional as F

class TiedAE(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.W = nn.Parameter(torch.randn(k, d) / d ** 0.5)
        self.b = nn.Parameter(torch.zeros(k))
        self.c = nn.Parameter(torch.zeros(d))
    def forward(self, x):
        h = torch.sigmoid(F.linear(x, self.W, self.b))
        return F.linear(h, self.W.t(), self.c)

class UntiedAE(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.W1 = nn.Parameter(tied.W.detach().clone())
        self.W2 = nn.Parameter(tied.W.detach().clone())
        self.b = nn.Parameter(tied.b.detach().clone()); self.c = nn.Parameter(tied.c.detach().clone())
    def forward(self, x):
        return F.linear(torch.sigmoid(F.linear(x, self.W1, self.b)), self.W2.t(), self.c)

torch.manual_seed(0)
d, k = 10, 3
tied = TiedAE(d, k); untied = UntiedAE(tied)
print("params tied:", sum(p.numel() for p in tied.parameters()),
      "untied:", sum(p.numel() for p in untied.parameters()))
x = torch.randn(32, d)
F.mse_loss(tied(x), x).backward()
F.mse_loss(untied(x), x).backward()
print("grad(W) == grad(W1) + grad(W2):",
      torch.allclose(tied.W.grad, untied.W1.grad + untied.W2.grad, atol=1e-6))
```

```text
params tied: 43 untied: 73
grad(W) == grad(W1) + grad(W2): True
```

Tied: $kd+k+d=43$; untied: $2kd+k+d=73$. The second check is the multivariate chain rule: $W$ influences the loss through the encoder and through the decoder, and autograd sums the two contributions into one `.grad`.

</details>

**Exercise 7.12 ★★★ — Build `MiniModule` from scratch.** To make the internals concrete, implement a class `MiniModule` (not inheriting from `nn.Module`) with `__setattr__` registration of `nn.Parameter`s and `MiniModule` children, `named_parameters()` with dotted names, `state_dict()`, `to(dtype)` and `__call__` with forward hooks. Build a two-layer network with it and train it for a few steps with `torch.optim.SGD`.

<details markdown="1"><summary>Solution</summary>

```python
from collections import OrderedDict
import torch
from torch import nn

class MiniModule:
    def __init__(self):
        object.__setattr__(self, "_params", OrderedDict())
        object.__setattr__(self, "_children", OrderedDict())
        object.__setattr__(self, "_fhooks", [])

    def __setattr__(self, name, value):
        if isinstance(value, nn.Parameter):
            self._params[name] = value
        elif isinstance(value, MiniModule):
            self._children[name] = value
        else:
            object.__setattr__(self, name, value)

    def __getattr__(self, name):                 # only called if normal lookup fails
        for d in ("_params", "_children"):
            store = self.__dict__[d]
            if name in store:
                return store[name]
        raise AttributeError(name)

    def named_parameters(self, prefix=""):
        for n, p in self._params.items():
            yield prefix + n, p
        for cn, c in self._children.items():
            yield from c.named_parameters(prefix + cn + ".")

    def parameters(self):
        return (p for _, p in self.named_parameters())

    def state_dict(self):
        return OrderedDict((n, p.detach()) for n, p in self.named_parameters())

    def to(self, dtype):
        for p in self.parameters():
            p.data = p.data.to(dtype)              # keep the Parameter object
        return self

    def register_forward_hook(self, h):
        self._fhooks.append(h)

    def __call__(self, *args):
        out = self.forward(*args)
        for h in self._fhooks:
            r = h(self, args, out)
            out = out if r is None else r
        return out

class MiniLinear(MiniModule):
    def __init__(self, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(o, i) / i ** 0.5)
        self.bias = nn.Parameter(torch.zeros(o))
    def forward(self, x):
        return x @ self.weight.T + self.bias

class MiniMLP(MiniModule):
    def __init__(self):
        super().__init__()
        self.l1, self.l2 = MiniLinear(2, 16), MiniLinear(16, 1)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))

torch.manual_seed(0)
net = MiniMLP()
print([n for n, _ in net.named_parameters()])
seen = []
net.l1.register_forward_hook(lambda m, a, o: seen.append(tuple(o.shape)))
X = torch.randn(64, 2); y = (X[:, :1] * X[:, 1:]).sin()
opt = torch.optim.SGD(net.parameters(), lr=0.3)
for step in range(300):
    loss = (net(X) - y).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"loss {loss.item():.4f}, hook calls {len(seen)}, first {seen[0]}")
net.to(torch.float64)
print(net.l1.weight.dtype, list(net.state_dict())[:2])
```

```text
['l1.weight', 'l1.bias', 'l2.weight', 'l2.bias']
loss 0.0466, hook calls 300, first (64, 16)
torch.float64 ['l1.weight', 'l1.bias']
```

Key lines: `object.__setattr__` in `__init__` avoids recursion into our own `__setattr__` before the dictionaries exist (the very reason `nn.Module` requires `super().__init__()` first). `__getattr__` is consulted only after normal attribute lookup fails, exactly like `nn.Module.__getattr__`. `to` replaces `p.data` so that the optimizer's references stay valid, mirroring `Module._apply`.

</details>

**Exercise 7.13 ★★★ — Gradient-norm logger with post-accumulate hooks.** `Tensor.register_post_accumulate_grad_hook(h)` calls `h(param)` after `.grad` has been accumulated for that parameter. Use it to log every parameter's gradient norm during backward, and to clip each parameter's gradient individually to norm 1 **during** backward (a per-parameter clipping, which is also the trick behind optimizer-in-backward memory savings).

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 1))
log = {}
name_of = {p: n for n, p in model.named_parameters()}

def hook(p):
    n = p.grad.norm()
    log[name_of[p]] = n.item()
    if n > 1.0:
        p.grad.mul_(1.0 / n)                 # per-parameter clipping, in place

handles = [p.register_post_accumulate_grad_hook(hook) for p in model.parameters()]
x = torch.randn(256, 8) * 5
(model(x) - 3).pow(2).mean().backward()
for n, v in log.items():
    print(f"{n:9s} raw norm {v:8.3f} -> stored {model.get_parameter(n).grad.norm():.3f}")
for h in handles:
    h.remove()
```

```text
2.bias    raw norm    5.533 -> stored 1.000
2.weight  raw norm   52.407 -> stored 1.000
0.bias    raw norm    1.696 -> stored 1.000
0.weight  raw norm    7.594 -> stored 1.000
```

The dictionary `name_of` uses tensors as keys, which works because `Tensor.__hash__` is identity-based. The order of the log is the order in which backward finishes each gradient: the last layer first. Clipping per parameter differs from `clip_grad_norm_` (global norm over all parameters, [Chapter 8](08-losses-optimizers.md)).

</details>

**Exercise 7.14 ★★★ — An EMA copy of a model.** Implement `EMA(model, decay)` that holds a deep copy of the model with `requires_grad=False`, updates its parameters as $\theta_\text{ema}\leftarrow d\,\theta_\text{ema}+(1-d)\,\theta$ after each step, and copies buffers (BatchNorm statistics) directly. Verify the formula after three updates against a hand computation.

<details markdown="1"><summary>Solution</summary>

```python
import copy
import torch
from torch import nn

class EMA(nn.Module):
    def __init__(self, model, decay=0.9):
        super().__init__()
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.shadow.parameters(), model.parameters()):
            e.lerp_(p, 1 - self.decay)            # e + (1-d)(p - e) = d e + (1-d) p
        for e, b in zip(self.shadow.buffers(), model.buffers()):
            e.copy_(b)

    def forward(self, x):
        return self.shadow(x)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(1, 1), nn.BatchNorm1d(1))
ema = EMA(model, decay=0.9)
history = [model[0].weight.item()]
for k in range(3):
    with torch.no_grad():
        model[0].weight.add_(1.0)                 # pretend an optimizer step
    model(torch.randn(4, 1))                      # BN stats change
    ema.update(model)
    history.append(model[0].weight.item())
w = history[0]
for t in history[1:]:
    w = 0.9 * w + 0.1 * t
print(f"EMA weight {ema.shadow[0].weight.item():.6f}  hand {w:.6f}")
print("buffers copied:", torch.equal(ema.shadow[1].running_mean, model[1].running_mean))
print("EMA params trainable?", any(p.requires_grad for p in ema.parameters()))
```

```text
EMA weight 0.553513  hand 0.553513
buffers copied: True
EMA params trainable? False
```

`lerp_(p, 1-d)` is the fused form of the EMA update. Because `EMA` is itself a module with `shadow` registered as a child, `ema.state_dict()` saves the averaged weights with a `shadow.` prefix, and `ema.to(device)` moves them. EMA as a regularizer is discussed in [Chapter 11](11-init-norm-regularization.md).

</details>

**Exercise 7.15 ★★★ — Meta-device construction and timing.** Construct a model with ten `Linear(1024, 1024)` layers (a) normally and (b) on the meta device followed by `load_state_dict(sd, assign=True)` from a saved checkpoint. Compare wall-clock times of construction plus loading and confirm the outputs agree.

<details markdown="1"><summary>Solution</summary>

```python
import time
import torch
from torch import nn

def make():
    return nn.Sequential(*[nn.Linear(1024, 1024) for _ in range(10)])

torch.manual_seed(0)
sd = make().state_dict()                            # stands in for a checkpoint on disk
with torch.device("meta"):
    make()                                          # warm-up: first meta construction is slow

t0 = time.perf_counter()
a = make(); a.load_state_dict(sd)                   # random init, then overwrite
t1 = time.perf_counter()
with torch.device("meta"):
    b = make()                                      # shapes only, no allocation
b.load_state_dict(sd, assign=True)
t2 = time.perf_counter()
x = torch.randn(2, 1024)
print("outputs agree:", torch.allclose(a(x), b(x)))
print("meta path faster:", (t2 - t1) < (t1 - t0))
print("b shares the checkpoint storage:", b[0].weight.data_ptr() == sd["0.weight"].data_ptr())
```

```text
outputs agree: True
meta path faster: True
b shares the checkpoint storage: True
```

The normal path spends most of its time in `kaiming_uniform_` for ten million weights, only to overwrite them. The meta path allocates nothing and adopts the checkpoint tensors directly (`assign=True`), so `b` even shares storage with `sd`; clone the dictionary first if you need them independent. Timings vary from machine to machine, but the ordering is robust once the one-time warm-up is excluded: the very first construction on the meta device in a process pays a start-up cost of the order of a second, which is why the block constructs one throwaway model first.

</details>

---

## 7.13 Projects

!!! example "Project 7.1 — A model-surgery toolkit"
    Write a small library with functions `replace_modules(model, predicate, factory)` (swap every matching submodule, e.g. every `nn.ReLU` by `nn.SiLU`, every `nn.Linear` by a LoRA-wrapped linear), `freeze(model, patterns)` with glob patterns on parameter names, `summary(model, example_input)` that prints a per-layer table of output shapes, parameter counts and memory (built on global forward hooks), and `diff_state_dicts(a, b)` reporting missing, unexpected, shape-mismatched and changed tensors. Test it on three architectures from later chapters. Deliverable: the library, unit tests (see [Chapter 31](31-research-engineering.md)) and a short README.

!!! example "Project 7.2 — Learnable tight-binding Hamiltonians with symmetry constraints (science)"
    Build an `nn.Module` that represents a tight-binding Hamiltonian $H(\mathbf{k})=\sum_{\mathbf{R}} t(\mathbf{R})\,e^{i\mathbf{k}\cdot\mathbf{R}}$ for a 1D or 2D lattice, with hopping matrices as parameters, Hermiticity enforced by a parametrization ($t(-\mathbf{R})=t(\mathbf{R})^\dagger$), and on-site energies as a symmetric matrix. Fit it to band energies generated from a reference model (for example graphene with next-nearest-neighbor hopping), using `torch.linalg.eigvalsh` in the loss. Study: how many hoppings are needed, whether adding a symmetry constraint (e.g. $C_3$) as a second parametrization speeds up fitting, and how the result depends on band ordering at crossings. [Chapter 29](29-quantum-differentiable-physics.md) extends this to Berry curvature.

!!! example "Project 7.3 — A checkpoint-compatibility test suite"
    Train a model, save its `state_dict`, then make ten realistic code changes (rename attributes, add a buffer, change a buffer to non-persistent, add a parametrization, wrap in `torch.compile`, add a layer). For each change, write the minimal upgrade path: a `_load_from_state_dict` override with `_version`, a remapping rule, or `strict=False` with explicit checks. Turn this into a pytest suite that fails if a future code change breaks loading old checkpoints.

!!! example "Project 7.4 — Activation statistics across training"
    Using the hook-based inspector of Worked example 2, record per-layer activation mean, standard deviation, fraction of dead units and gradient norm every 50 steps while training a 20-layer MLP on a synthetic regression task, for four initialization schemes and with and without LayerNorm. Produce heat maps (layer by step) and write a one-page analysis connecting what you see to the theory of [Chapter 11](11-init-norm-regularization.md).

---

## 7.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Constraining weights to manifolds (orthogonal, Stiefel, symplectic, Lie groups) efficiently at scale | Parametrizations via exponential maps, Cayley transforms and Householder products; Riemannian optimizers; trade-offs between exactness and cost | NeurIPS, ICML, ICLR |
| Equivariant layers whose weights are constrained by symmetry (crystals, molecules) | Weight sharing derived from group representations; parametrizations that project onto equivariant subspaces; automatic generation of tied parameters | NeurIPS, ICLR, Nature Machine Intelligence, Physical Review B |
| Mechanistic interpretability of trained networks | Forward hooks for activation patching and steering, sparse autoencoders on hooked activations, causal tracing through submodules | ICLR, NeurIPS, ACL |
| Stateless and composable model representations for meta-learning and ensembles | `functional_call` with `vmap`, model merging and weight averaging, hypernetworks that output `state_dict`s | ICML, NeurIPS, TMLR |
| Robust long-lived checkpoints across code and library versions | Versioned `state_dict`s, distributed checkpoint formats with resharding, schema checks in CI | MLSys, SysML workshops |

---

## 7.15 Summary

* A module owns parameters, buffers and child modules, registered automatically by `__setattr__` according to the type of the assigned value; anything else is an ordinary attribute that is not trained, moved or saved.
* Always call `super().__init__()` first and always call `model(x)`, never `model.forward(x)`.
* Parameters are trainable leaves; buffers are non-trainable state (running statistics, constants, masks), persistent or not; plain tensor attributes are a bug.
* Use `ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict` for variable collections; plain Python containers do not register.
* The `state_dict` holds detached views of parameters and persistent buffers; loading copies values in place (or adopts tensors with `assign=True`); `strict`, key remapping, extra state and the meta device handle real-world checkpoints.
* `train()`/`eval()` only flip the `training` flag, which dropout, BatchNorm and your own code read; `no_grad` is an independent switch, and inference needs both.
* Hooks observe and modify inputs, outputs and gradients without touching model code; detach what you store and remove handles.
* `nn.init` + `apply` + `reset_parameters` control initialization; parametrizations keep weights on a constraint set (symmetric, SPD, orthogonal, spectrally normalized).
* `torch.func.functional_call` turns a module into a pure function of its parameters, enabling per-sample gradients, meta-learning and vectorized ensembles.

**Quiz:** [100 questions on this chapter](../quizzes/07-nn-module-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.Module`, "Modules" tutorial and notes (pytorch.org/docs/stable/notes/modules.html), `torch.nn.utils.parametrize` tutorial, "Saving and loading models" tutorial, `torch.func.functional_call` and "Model ensembling" tutorial.
* A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library", NeurIPS (2019).
* T. Salimans and D. P. Kingma, "Weight Normalization: A Simple Reparameterization to Accelerate Training of Deep Neural Networks", NeurIPS (2016).
* T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, "Spectral Normalization for Generative Adversarial Networks", ICLR (2018).
* M. Lezcano-Casado and D. Martínez-Rubio, "Cheap Orthogonal Constraints in Neural Networks", ICML (2019).
* O. Press and L. Wolf, "Using the Output Embedding to Improve Language Models", EACL (2017) (weight tying).
