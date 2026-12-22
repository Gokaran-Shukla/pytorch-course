# Chapter 7 quiz — nn.Module in depth

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 7](../chapters/07-nn-module.md), grouped by the sections of the chapter. **Single** questions have exactly one correct option; **multiple** questions ("select all that apply") have one or more. Answer each question before opening its explanation; every explanation goes through every option, so read them even when you were right. Code in the questions is not meant to be run first: predict, then check. All outputs quoted were produced with PyTorch 2.x on CPU.

---

## Part A — What a Module is (Q1–Q10)

**Q1 (single).** Where does `nn.Module` store a submodule assigned with `self.encoder = nn.Linear(4, 4)` inside `__init__`?

- (A) In the instance `__dict__`, like any attribute
- (B) In `self._parameters["encoder"]`
- (C) In `self._modules["encoder"]`
- (D) In a global registry of modules keyed by `id(self)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `Module.__setattr__` intercepts the assignment and removes the name from `__dict__`; the module is then found through `Module.__getattr__`.
- (B) Wrong: `_parameters` only holds `nn.Parameter` objects (the parameters *of* the child live in the child's own `_parameters`).
- (C) Right: values that are `nn.Module` instances are routed to the ordered dictionary `_modules`.
- (D) Wrong: there is no global registry; ownership is purely the tree of `_modules` dictionaries.

</details>

**Q2 (single).** What happens when this class is instantiated?

```python
# no-check
class Net(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(2, 2)
        super().__init__()
```

- (A) It works; the order of the two lines does not matter
- (B) `AttributeError: cannot assign module before Module.__init__() call`
- (C) It works, but `fc` is not registered as a submodule
- (D) `TypeError: __init__() missing 1 required positional argument`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `__setattr__` needs `self._modules`, which `Module.__init__` creates.
- (B) Right: this is the exact error PyTorch raises (we ran it in Section 7.1).
- (C) Wrong: PyTorch does not fall back silently; it raises.
- (D) Wrong: there is no argument problem; the failure is the missing internal dictionaries.

</details>

**Q3 (multiple — select all that apply).** Which statements about calling `model(x)` versus `model.forward(x)` are true?

- (A) `model(x)` runs `Module.__call__`, which runs forward pre-hooks, `forward`, then forward hooks
- (B) `model.forward(x)` runs the same hooks, only slightly faster
- (C) Calling `forward` directly silently skips all registered hooks
- (D) Inside a custom `forward`, children should be called as `self.child(x)`, not `self.child.forward(x)`
- (E) `model(x)` additionally switches the model to eval mode

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: that is the structure of `_call_impl`.
- (B) Wrong: `forward` is the bare method; no hooks run.
- (C) Right: and nothing warns you, which breaks hook-based tools (feature extraction, pruning, profilers).
- (D) Right: the same reasoning applies to children.
- (E) Wrong: calling a module never changes `training`; only `train()`/`eval()` do.

</details>

**Q4 (single).** After the code below, which names are in `m._parameters`?

```python
# no-check
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(2))
        self.b = torch.zeros(2, requires_grad=True)
        self.c = nn.Linear(2, 2)
m = M()
```

- (A) `a`, `b`
- (B) `a`, `c.weight`, `c.bias`
- (C) `a`, `b`, `c`
- (D) `a`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: `b` is a plain tensor; `requires_grad=True` does not make it a parameter. It lands in `__dict__`.
- (B) Wrong: `c.weight` and `c.bias` live in `m.c._parameters`; they show up in `m.named_parameters()` (which recurses), not in `m._parameters`.
- (C) Wrong: `c` is a module and lives in `_modules`.
- (D) Right: `_parameters` holds only the module's *own* `Parameter` objects.

</details>

**Q5 (multiple — select all that apply).** Which are consequences of a tensor being stored as a plain attribute (not a parameter or buffer) of a module?

- (A) It is not returned by `model.parameters()`
- (B) `model.to("cuda")` does not move it
- (C) It is not included in `model.state_dict()`
- (D) It cannot be used inside `forward`
- (E) `model.double()` does not change its dtype

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: `parameters()` only walks `_parameters`.
- (B) Right: `Module._apply` only visits parameters and buffers.
- (C) Right: `state_dict` saves parameters and persistent buffers only.
- (D) Wrong: it can be used; that is precisely what makes the bug silent on a single device.
- (E) Right: dtype casts are also implemented through `_apply`. Section 7.3 showed `bad` staying `float32`.

</details>

**Q6 (single).** What does this print?

```python
# no-check
import copy
net = nn.Linear(3, 3)
twin = copy.deepcopy(net)
print(twin.weight is net.weight, torch.equal(twin.weight, net.weight))
```

- (A) `False True`
- (B) `True True`
- (C) `False False`
- (D) `True False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: new objects with identical values.
- (B) Wrong: `deepcopy` allocates new tensors, so identity fails.
- (C) Wrong: the values are copied exactly.
- (D) Wrong: impossible: the same object always equals itself.

</details>

**Q7 (multiple — select all that apply).** Which of these are legitimate reasons to use `copy.deepcopy(model)`?

- (A) Creating a target network for DQN
- (B) Keeping an exponential-moving-average copy of the weights
- (C) Making a frozen teacher for knowledge distillation
- (D) Making a second name for the same model so both names see updates
- (E) Saving a snapshot of the best weights in memory during training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the target network must hold independent, lagging weights.
- (B) Right: Exercise 7.14 builds an EMA from a deep copy.
- (C) Right: the teacher must not change when the student trains.
- (D) Wrong: for an alias you simply write `alias = model`; a deep copy is the opposite.
- (E) Right: deep-copying the model (or its `state_dict`) gives an independent snapshot; a bare `state_dict()` would be a live view.

</details>

**Q8 (single).** Why is a "define-by-run" module with a Python `if` on tensor values legal in PyTorch?

- (A) Because `forward` is ordinary Python executed eagerly, and autograd records only the operations actually run
- (B) Because PyTorch compiles `forward` ahead of time and evaluates both branches
- (C) It is not legal; it raises an error at `backward`
- (D) Because `nn.Module` converts the `if` into `torch.where`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the graph is built as the code runs, so each call can take a different path.
- (B) Wrong: eager PyTorch does not compile ahead of time (`torch.compile` is opt-in and handles data-dependent branches with graph breaks or guards).
- (C) Wrong: backward differentiates the path that was taken.
- (D) Wrong: no such transformation happens.

</details>

**Q9 (multiple — select all that apply).** In the anatomy of `Module.__call__`, which statements are correct?

- (A) A forward pre-hook that returns a non-`None` value replaces the positional inputs
- (B) A forward hook that returns a non-`None` value replaces the output
- (C) Forward hooks run before `forward`
- (D) When a module has no hooks at all, PyTorch takes a fast path with little overhead
- (E) Global hooks run in addition to the module's own hooks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: returned value becomes the new `args` (a single value is wrapped in a tuple).
- (B) Right.
- (C) Wrong: forward *pre*-hooks run before; forward hooks run after.
- (D) Right: the overhead without hooks is a few microseconds per call.
- (E) Right: global (module-registration-wide) hooks are run together with per-module hooks.

</details>

**Q10 (single).** You subclass `nn.Module` and define `__init__` but forget to define `forward`. What happens when you call `model(x)`?

- (A) `NotImplementedError` mentioning that the module is missing the required `forward` function
- (B) The input is returned unchanged
- (C) It calls the `forward` of the first child
- (D) Nothing happens until `backward`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the base class `forward` raises `NotImplementedError` ("Module [Name] is missing the required \"forward\" function").
- (B) Wrong: only `nn.Identity` or an empty `nn.Sequential` behave like identity.
- (C) Wrong: there is no such delegation (except in `Sequential`, which defines its own `forward`).
- (D) Wrong: the error is raised immediately at the call.

</details>

---

## Part B — Parameters (Q11–Q22)

**Q11 (single).** What is `nn.Linear(3, 4).weight.shape`?

- (A) `(3, 4)`
- (B) `(4,)`
- (C) `(4, 3)`
- (D) `(3,)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: PyTorch stores `(out_features, in_features)` so that `y = x @ W.T + b`.
- (B) Wrong: that is the bias shape.
- (C) Right: 4 outputs, 3 inputs.
- (D) Wrong: no tensor of the layer has that shape.

</details>

**Q12 (single).** How many parameters does `nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))` have?

- (A) 1474
- (B) 1408
- (C) 1442
- (D) 1538

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: $10\cdot32+32=352$; $32\cdot32+32=1056$; $32\cdot2+2=66$; total $352+1056+66=1474$ (verified in Section 7.2).

- (A) Right.
- (B) Wrong: $320+1024+64=1408$ counts the weight matrices only and forgets all three biases.
- (C) Wrong: $1474-32$: one hidden layer's bias was forgotten.
- (D) Wrong: $1474+64$: this treats each `ReLU` as if it had 32 parameters; activation modules own no parameters.

</details>

**Q13 (multiple — select all that apply).** Which statements about `nn.Parameter` are true?

- (A) It is a subclass of `torch.Tensor`
- (B) It has `requires_grad=True` by default
- (C) `nn.Parameter(torch.tensor([1, 2]))` works and creates an integer parameter that receives gradients
- (D) `p * 2` for a parameter `p` returns a `Parameter`
- (E) `nn.Parameter(t)` shares storage with `t` rather than copying it

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: `isinstance(p, torch.Tensor)` is `True`.
- (B) Right: you can pass `requires_grad=False` explicitly.
- (C) Wrong: it raises `RuntimeError: Only Tensors of floating point and complex dtype can require gradients`. (With `requires_grad=False` an integer parameter is allowed.)
- (D) Wrong: the result of an operation is a plain `Tensor` (a non-leaf).
- (E) Right: the parameter wraps the same data.

</details>

**Q14 (single).** A colleague writes `self.scale = nn.Parameter(torch.ones(3)) * 0.1` in `__init__`. What is the effect?

- (A) A parameter initialized to 0.1
- (B) A plain non-leaf tensor attribute that is never trained or saved
- (C) An error, because parameters cannot be multiplied in `__init__`
- (D) A buffer with value 0.1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the multiplication happens *after* the parameter is created, so what is assigned is the product, a plain tensor. The intended code is `nn.Parameter(torch.ones(3) * 0.1)`.
- (B) Right: `__setattr__` sees a plain tensor and stores it in `__dict__`.
- (C) Wrong: the multiplication is legal.
- (D) Wrong: buffers need `register_buffer`.

</details>

**Q15 (multiple — select all that apply).** You call `model.backbone.requires_grad_(False)`. Which of the following are then true?

- (A) The backbone's parameters get `.grad = None` after `backward`
- (B) The backbone's BatchNorm running statistics stop updating
- (C) The backbone's BatchNorm layers switch to eval mode
- (D) Backward is cheaper because no gradient is computed for those parameters
- (E) An optimizer that was given all parameters will skip the frozen ones because their `.grad` is `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D, E.**

- (A) Right: autograd never computes their gradient (assuming they started as `None`).
- (B) Wrong: running statistics are buffers updated in `forward` in train mode; `requires_grad` has nothing to do with them.
- (C) Wrong: `requires_grad_` does not touch the `training` flag; call `.eval()` separately.
- (D) Right: operations involving only frozen tensors are not recorded.
- (E) Right: `torch.optim` optimizers skip parameters whose `grad` is `None`.

</details>

**Q16 (single).** In a tied language model, `self.out.weight = self.emb.weight` with `nn.Embedding(50, 16)`. What does `sum(p.numel() for p in model.parameters())` return (the output layer has no bias)?

- (A) 800
- (B) 1600
- (C) 816
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: $50\times16=800$, counted once (Section 7.2 printed `unique params: 800`).
- (B) Wrong: this double counts; `parameters()` deduplicates shared tensors by identity.
- (C) Wrong: there is no bias in this model.
- (D) Wrong: the parameter is registered (twice, but returned once).

</details>

**Q17 (multiple — select all that apply).** For the same tied model, which statements hold?

- (A) `state_dict()` contains both `emb.weight` and `out.weight`
- (B) `named_parameters()` returns only `emb.weight` by default
- (C) After a backward pass, `emb.weight.grad` is the sum of the gradient contributions from the embedding lookup and from the output projection
- (D) Replacing `model.out` by a new `nn.Linear` later keeps the tie
- (E) `named_parameters(remove_duplicate=False)` lists both names

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the state_dict keeps every registered name (both point to the same storage).
- (B) Right: the first occurrence wins in deduplication.
- (C) Right: this is the multivariate chain rule, and autograd accumulates into the single `.grad`.
- (D) Wrong: the new layer has its own weight; the tie is silently broken.
- (E) Right: the flag disables deduplication.

</details>

**Q18 (single).** What does `type(nn.LazyLinear(4).weight).__name__` print before the first forward call?

- (A) `UninitializedParameter`
- (B) `Parameter`
- (C) `Tensor`
- (D) `NoneType`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: an `UninitializedParameter` has no shape yet.
- (B) Wrong: it becomes a regular `Parameter` only after the first forward infers `in_features`.
- (C) Wrong: it is a parameter subclass, not a plain tensor.
- (D) Wrong: the attribute exists.

</details>

**Q19 (multiple — select all that apply).** Which are true of lazy modules?

- (A) You must run a dummy forward before creating the optimizer
- (B) After the first forward the module's class changes to the non-lazy class (e.g. `Linear`)
- (C) They infer the output size from the target
- (D) Loading a checkpoint into a lazy module before any forward is a common source of errors
- (E) They save memory permanently by never allocating weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the optimizer needs real tensors with shapes.
- (B) Right: Section 7.2 printed `Linear` after materialization.
- (C) Wrong: they infer the *input* size from the first input; the output size is the constructor argument.
- (D) Right: the uninitialized parameter has no shape to load into (load after a dummy forward).
- (E) Wrong: the weights are allocated at the first call; laziness only defers it.

</details>

**Q20 (single).** What does this print?

```python
# no-check
gen = nn.Linear(2, 2).parameters()
print(len(list(gen)), len(list(gen)))
```

- (A) `2 2`
- (B) `4 4`
- (C) `1 1`
- (D) `2 0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: `parameters()` returns a generator, which is exhausted after the first pass.
- (B) Wrong: it counts tensors, not elements.
- (C) Wrong: a `Linear` with bias has two parameter tensors.
- (D) Right: two tensors (weight and bias), then nothing. This bites people who store `params = model.parameters()` and pass it to two consumers (an optimizer and a gradient clipper).

</details>

**Q21 (multiple — select all that apply).** You build an optimizer, then do `model.fc.weight = nn.Parameter(torch.zeros_like(model.fc.weight))`. Which statements are true?

- (A) The optimizer keeps updating the *old* parameter object, which the model no longer uses
- (B) The new weight receives gradients but is never updated by that optimizer
- (C) The optimizer automatically discovers the new parameter
- (D) The fix is to rebuild the optimizer (or copy values into the existing parameter with `torch.no_grad()`)
- (E) This raises an error at the next `opt.step()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the optimizer stores references to parameter objects from construction time.
- (B) Right: autograd fills its `.grad`, but it is not in any param group.
- (C) Wrong: optimizers never rescan the model.
- (D) Right: either make the optimizer see the new object or keep the old object and change its values.
- (E) Wrong: nothing errors; the bug is silent.

</details>

**Q22 (single).** What is the output of `[n for n, _ in nn.Sequential(nn.Linear(1, 1)).named_parameters(prefix="model")]`?

- (A) `['0.weight', '0.bias']`
- (B) `['model.weight', 'model.bias']`
- (C) `['model0.weight', 'model0.bias']`
- (D) `['model.0.weight', 'model.0.bias']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the prefix is prepended.
- (B) Wrong: the child index `0` is part of the path.
- (C) Wrong: a dot separates the prefix.
- (D) Right: prefix, a dot, then the usual dotted path (verified).

</details>

---

## Part C — Buffers (Q23–Q32)

**Q23 (single).** Which is the best way to store a fixed causal attention mask of shape `(T, T)` that can be recomputed from the constructor arguments?

- (A) `self.register_buffer("mask", torch.tril(torch.ones(T, T)), persistent=False)`
- (B) `self.mask = torch.tril(torch.ones(T, T))`
- (C) `self.mask = nn.Parameter(torch.tril(torch.ones(T, T)), requires_grad=False)`
- (D) `self.register_buffer("mask", torch.tril(torch.ones(T, T)))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: moved with the model, not saved (so checkpoints stay small and valid if `T` changes).
- (B) Wrong: a plain attribute is not moved to the GPU with the model.
- (C) Wrong: it works but abuses parameters: the mask appears in `parameters()` (handed to optimizers, counted in parameter totals) and in checkpoints.
- (D) Wrong (not the best): it works, but saves a recomputable tensor into every checkpoint and makes loading fail with a shape mismatch if the maximum length changes.

</details>

**Q24 (multiple — select all that apply).** For a buffer registered with `persistent=False`, which hold?

- (A) It appears in `named_buffers()`
- (B) It appears in `state_dict()`
- (C) It is moved by `model.to(device)`
- (D) It is returned by `model.parameters()`
- (E) It is cast by `model.double()` if it is floating point

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Right: it is still a buffer (Exercise 7.3 printed `['mask', 'steps']`).
- (B) Wrong: that is exactly what non-persistent means.
- (C) Right: `_apply` visits all buffers.
- (D) Wrong: buffers are never parameters.
- (E) Right: floating-point buffers are cast like parameters.

</details>

**Q25 (single).** After `bn = nn.BatchNorm1d(3).half()`, what is the dtype of `bn.num_batches_tracked`?

- (A) `torch.float16`
- (B) `torch.int64`
- (C) `torch.int16`
- (D) `torch.float32`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: floating-point casts only apply to floating-point tensors.
- (B) Right: Section 7.3 printed `num_batches_tracked: torch.int64` while the running statistics became `float16`.
- (C) Wrong: integer buffers are not narrowed.
- (D) Wrong: it was never a float tensor.

</details>

**Q26 (multiple — select all that apply).** Which calls raise an error?

- (A) `m.register_buffer("a.b", torch.zeros(1))`
- (B) `m.register_buffer("x", torch.zeros(1))` when `m.x = 3` was set before
- (C) `m.register_buffer("y", None)`
- (D) After `m.register_buffer("b", torch.zeros(1))`, the assignment `m.b = 3`
- (E) After `m.register_buffer("b", torch.zeros(1))`, the assignment `m.b = torch.ones(1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: `KeyError: buffer name can't contain "."` (dots are reserved for paths).
- (B) Right: `KeyError: attribute 'x' already exists`.
- (C) Wrong: a `None` buffer is legal; it reserves the name and is skipped by `state_dict` and `.to()`.
- (D) Right: `TypeError: cannot assign 'int' as buffer 'b' (torch.nn.Buffer, torch.Tensor or None expected)`.
- (E) Wrong: assigning a tensor to an existing buffer name replaces the buffer (it stays a buffer and stays in the `state_dict`).

</details>

**Q27 (single).** A module uses `self.offset = torch.zeros(8)` in `forward`. On a CPU-only machine the model trains fine. What happens after `model.to("cuda")` on a GPU machine?

- (A) `forward` raises an error about tensors on different devices
- (B) It still works; PyTorch moves the tensor on demand
- (C) The offset is silently ignored
- (D) The model runs on the CPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: "Expected all tensors to be on the same device". Register it as a buffer to fix it.
- (B) Wrong: PyTorch never moves tensors implicitly between devices (except 0-dim CPU scalars in some ops; an 8-element tensor is not one).
- (C) Wrong: it is used, so the operation fails.
- (D) Wrong: the model's parameters are on the GPU.

</details>

**Q28 (multiple — select all that apply).** Which are good candidates for buffers (rather than parameters or plain attributes)?

- (A) Running mean of a normalization layer
- (B) Per-feature mean and standard deviation of the training data, used to normalize inputs
- (C) A learnable temperature in a contrastive loss
- (D) A table of sinusoidal positional encodings
- (E) The number of training steps seen, used for a warm-up inside `forward`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: state updated in `forward`, not by gradients.
- (B) Right: constants that must travel and be saved with the model (Worked example 1).
- (C) Wrong: "learnable" means it must be an `nn.Parameter`.
- (D) Right: typically a non-persistent buffer.
- (E) Right: an integer counter buffer, saved so that resuming keeps the schedule.

</details>

**Q29 (single).** Inside `forward`, a module updates a running average with `self.running.mul_(0.9).add_(0.1 * x.mean(0))` *without* `torch.no_grad()`, where `x` requires grad. What is the most likely problem?

- (A) None; buffers never take part in autograd
- (B) The update is ignored
- (C) The buffer becomes a parameter
- (D) The buffer gets an autograd history connecting it to past batches, which leaks memory and can break backward

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: in-place ops on a buffer with an operand that requires grad are recorded; the buffer then has `requires_grad=True` and a `grad_fn`.
- (B) Wrong: the values change.
- (C) Wrong: registration does not change.
- (D) Right: the graph grows across iterations (each update references the previous one) and backward may error ("Trying to backward through the graph a second time"). Wrap such updates in `torch.no_grad()` and use detached statistics.

</details>

**Q30 (multiple — select all that apply).** About `module.to(dtype)` and parameters (default settings), which statements are correct?

- (A) It keeps the same `Parameter` objects and replaces their `.data`
- (B) It therefore keeps optimizer references and weight ties valid
- (C) It returns a new module, leaving the original unchanged
- (D) For buffers it replaces the tensor stored in `_buffers`
- (E) It casts integer buffers to the target floating dtype

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: Section 7.3 showed `id(bn.weight)` unchanged after `.half()`.
- (B) Right: a consequence of (A).
- (C) Wrong: `Module.to` modifies the module in place and returns `self` (unlike `Tensor.to`, which returns a new tensor when a conversion happens).
- (D) Right.
- (E) Wrong: floating casts skip integer tensors.

</details>

**Q31 (single).** What does `[n for n, _ in nn.BatchNorm1d(4, affine=False, track_running_stats=False).named_buffers()]` return?

- (A) `[]`
- (B) `['running_mean', 'running_var', 'num_batches_tracked']`
- (C) `['running_mean', 'running_var']`
- (D) `['weight', 'bias']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: verified; its `state_dict` is empty too, and the layer always normalizes with batch statistics.
- (B) Wrong: without tracking, the running buffers are registered as `None` and are skipped.
- (C) Wrong: without tracking, `running_mean` and `running_var` are registered as `None` and skipped.
- (D) Wrong: those would be parameters, and `affine=False` removes them anyway.

</details>

**Q32 (multiple — select all that apply).** Which are true about `register_buffer(name, None)`?

- (A) It is legal
- (B) It reserves the name, so a tensor assigned later becomes a buffer
- (C) It appears in `state_dict()` as `None`
- (D) It is skipped by `.to()`
- (E) It raises `TypeError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: used by layers with optional state (e.g. BatchNorm without tracking).
- (B) Right: `__setattr__` routes tensors assigned to an existing buffer name into `_buffers`.
- (C) Wrong: `None` buffers are skipped (Exercise 7.3: `unused` did not appear).
- (D) Right: there is nothing to move.
- (E) Wrong: no error is raised.

</details>

---

## Part D — Submodules and containers (Q33–Q43)

**Q33 (single).** What does `sum(p.numel() for p in Wrong().parameters())` give, where `Wrong` stores three `nn.Linear(4, 4)` in a plain Python list and nothing else?

- (A) 0
- (B) 60
- (C) 20
- (D) It raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: a Python list is an ordinary attribute; nothing is registered.
- (B) Wrong: 60 is what `nn.ModuleList` gives ($3\times(16+4)$).
- (C) Wrong: none of the layers is registered, not even one.
- (D) Wrong: summing an empty generator returns 0 (the error appears only when an optimizer receives the empty list).

</details>

**Q34 (multiple — select all that apply).** Which containers register their contents with the parent module?

- (A) `nn.ModuleList`
- (B) Python `list`
- (C) `nn.ModuleDict`
- (D) `nn.ParameterDict`
- (E) Python `dict` of `nn.Parameter`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right.
- (B) Wrong: the classic bug.
- (C) Right.
- (D) Right: it registers parameters under `name.key`.
- (E) Wrong: a dict of parameters is an ordinary attribute; the parameters are not registered.

</details>

**Q35 (single).** What does `nn.Sequential()(torch.ones(2))` return?

- (A) An error: empty Sequential
- (B) `tensor([1., 1.])`
- (C) `None`
- (D) `tensor([])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: an empty `Sequential` is legal.
- (B) Right: with no children the loop does nothing and the input is returned (verified).
- (C) Wrong: `forward` returns its running value.
- (D) Wrong: the input is untouched.

</details>

**Q36 (multiple — select all that apply).** Which statements about `nn.Sequential` are true?

- (A) Slicing (`seq[:2]`) returns a new `Sequential` whose children are the *same* module objects
- (B) It accepts an `OrderedDict` to give children names
- (C) It can pass two tensors between layers if a layer returns a tuple
- (D) It supports `append`, `insert`, `extend` and `pop`
- (E) Negative indices like `seq[-1]` work

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: Section 7.4 printed `True` for shared weights.
- (B) Right.
- (C) Wrong: a returned tuple is passed as a *single* argument to the next module, which usually fails; that is why `nn.LSTM` does not fit in a `Sequential` directly.
- (D) Right.
- (E) Right: `nn.Sequential(nn.ReLU(), nn.Tanh())[-1]` is `Tanh()`.

</details>

**Q37 (single).** A model is `nn.Sequential(shared, nn.ReLU(), shared)` where `shared = nn.Linear(2, 2)`. What does `[n for n, _ in model.named_modules()]` return?

- (A) `['', '0', '1']`
- (B) `['', '0', '1', '2']`
- (C) `['0', '1', '2']`
- (D) `['0', '1']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right (verified): the root `''`, the shared linear `'0'`, the ReLU `'1'`.
- (B) Wrong: `named_modules` deduplicates by identity, so the second occurrence of `shared` is skipped.
- (C) Wrong: the root (empty name) is included and the duplicate is not.
- (D) Wrong: the root is missing.

</details>

**Q38 (multiple — select all that apply).** For that same model, which are true?

- (A) `named_parameters()` returns `0.weight` and `0.bias` only
- (B) `state_dict()` contains `0.weight`, `0.bias`, `2.weight`, `2.bias`
- (C) The layer is applied twice in forward with the same weights
- (D) The gradient of `shared.weight` sums the contributions from both applications
- (E) `len(model)` is 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: deduplicated.
- (B) Right: `state_dict` keeps every path (verified).
- (C) Right: `Sequential` calls its three children in order.
- (D) Right: shared weights accumulate gradients.
- (E) Wrong: `len` counts the three slots of the `Sequential`.

</details>

**Q39 (single).** Which call returns the module at path `"blocks.1.lin"`?

- (A) `model.modules()["blocks.1.lin"]`
- (B) `model.state_dict()["blocks.1.lin"]`
- (C) `model._modules["blocks.1.lin"]`
- (D) `model.get_submodule("blocks.1.lin")`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: `modules()` returns a generator, not a mapping.
- (B) Wrong: the state_dict maps names to tensors, and `blocks.1.lin` is not a tensor key.
- (C) Wrong: `_modules` holds only direct children (`blocks`), not nested paths.
- (D) Right: it walks the dotted path.

</details>

**Q40 (multiple — select all that apply).** Which statements about `ModuleDict` and `ModuleList` are true?

- (A) Neither defines a `forward` method that you can call directly
- (B) `ModuleDict` keys may contain dots
- (C) `nn.ModuleList([a]) + nn.ModuleList([b])` returns a `ModuleList`
- (D) `nn.ModuleList([layer] * 3)` creates three independent layers
- (E) Iterating over a `ModuleList` yields its modules in insertion order

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Right: you decide how the children are used in your own `forward`.
- (B) Wrong: `KeyError: module name can't contain ".", got: a.b`.
- (C) Right (verified).
- (D) Wrong: `[layer] * 3` repeats the same object three times, so the weights are shared.
- (E) Right.

</details>

**Q41 (single).** `m = nn.Sequential(nn.Linear(1, 1), nn.Sequential(nn.ReLU(), nn.Linear(1, 1)))`. What is `len(list(m.modules()))`?

- (A) 5
- (B) 3
- (C) 4
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: the root `Sequential`, the first `Linear`, the inner `Sequential`, its `ReLU` and its `Linear`: five (verified).

- (A) Right.
- (B) Wrong: counts only the leaves.
- (C) Wrong: forgets the root (which `modules()` includes).
- (D) Wrong: that is `len(list(m.children()))`.

</details>

**Q42 (multiple — select all that apply).** You need per-element learnable reference energies for H, C, N and O. Which designs register them correctly?

- (A) `self.e0 = nn.ParameterDict({el: nn.Parameter(torch.zeros(())) for el in elements})`
- (B) `self.e0 = {el: nn.Parameter(torch.zeros(())) for el in elements}`
- (C) `self.e0 = nn.Parameter(torch.zeros(len(elements)))` plus a mapping `self.index = {el: i ...}`
- (D) `self.e0 = nn.Embedding(len(elements), 1)` plus a mapping from element to index
- (E) `self.e0 = [nn.Parameter(torch.zeros(())) for el in elements]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: registers `e0.H`, `e0.C`, ...
- (B) Wrong: a plain dict does not register anything.
- (C) Right: one vector parameter, indexed by a plain Python mapping (the mapping itself need not be a tensor).
- (D) Right: an embedding table is exactly a learnable lookup; this vectorizes best for many atoms.
- (E) Wrong: a plain list does not register.

</details>

**Q43 (single).** What does `nn.ParameterList([torch.zeros(2)])[0]` return?

- (A) A plain tensor with `requires_grad=False`
- (B) A `Parameter` with `requires_grad=True`
- (C) An error: elements must be `nn.Parameter`
- (D) A `Parameter` with `requires_grad=False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `ParameterList` wraps tensors it receives into parameters.
- (B) Right (verified): plain tensors are converted to `Parameter`, which defaults to `requires_grad=True`.
- (C) Wrong: plain tensors are accepted.
- (D) Wrong: the default of `Parameter` applies.

</details>

---

## Part E — state_dict, saving and loading (Q44–Q56)

**Q44 (single).** Which keys does `nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4)).state_dict()` contain?

- (A) `0.weight, 0.bias, 1.weight, 1.bias, 1.running_mean, 1.running_var, 1.num_batches_tracked`
- (B) `0.weight, 0.bias, 1.weight, 1.bias`
- (C) `0.weight, 0.bias, 1.running_mean, 1.running_var`
- (D) `weight, bias, running_mean, running_var, num_batches_tracked`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right (Section 7.5 printed these keys).
- (B) Wrong: it misses the three persistent BatchNorm buffers.
- (C) Wrong: BatchNorm's affine weight and bias are parameters and are included, as is `num_batches_tracked`.
- (D) Wrong: children's keys carry the child name as a prefix.

</details>

**Q45 (multiple — select all that apply).** Which statements about the tensors returned by `model.state_dict()` are true?

- (A) They share storage with the live parameters and buffers
- (B) They have `requires_grad=False` (they are detached)
- (C) They are independent copies, safe to keep as a "best model" snapshot
- (D) `state_dict(keep_vars=True)` returns the `Parameter` objects themselves
- (E) They change when the model trains

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: Section 7.5 printed "view follows the model: True".
- (B) Right: every entry printed `requires_grad=False`.
- (C) Wrong: they are views; use `copy.deepcopy` or clone each tensor.
- (D) Right (verified: type `Parameter`).
- (E) Right: a consequence of (A).

</details>

**Q46 (single).** What does `nn.Linear(2, 3).load_state_dict(nn.Linear(2, 4).state_dict(), strict=False)` do?

- (A) Loads the first 3 rows and ignores the rest
- (B) Raises `RuntimeError` reporting a size mismatch
- (C) Silently skips the mismatched tensors
- (D) Resizes the layer to 4 outputs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: PyTorch never truncates.
- (B) Right (verified: "Error(s) in loading state_dict for Linear: size mismatch ...").
- (C) Wrong: `strict=False` only tolerates missing or unexpected *keys*, not shape mismatches.
- (D) Wrong: loading never changes the architecture.

</details>

**Q47 (multiple — select all that apply).** `res = model.load_state_dict(sd, strict=False)`. Which are true?

- (A) `res.missing_keys` lists model keys absent from `sd`
- (B) `res.unexpected_keys` lists keys of `sd` that the model does not have
- (C) `res` is always `None`
- (D) Printing `res` when nothing is missing shows `<All keys matched successfully>`
- (E) With `strict=True`, a missing key raises `RuntimeError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right.
- (B) Right.
- (C) Wrong: it returns a named tuple (`_IncompatibleKeys`).
- (D) Right: we printed it in Section 7.5.
- (E) Right: strict mode treats any key mismatch as an error.

</details>

**Q48 (single).** A checkpoint saved from an `nn.DataParallel` model has keys like `module.0.weight`. What is the most direct fix when loading into the plain model?

- (A) `strict=False`
- (B) Wrap the plain model in `torch.compile`
- (C) Strip the `module.` prefix from every key before loading
- (D) Load with `assign=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `strict=False` would load *nothing* (every key is unexpected and every model key missing) and give you a randomly initialized model.
- (B) Wrong: compiled models use the prefix `_orig_mod.` in their own state_dict, which does not help.
- (C) Right: `{k.removeprefix("module."): v ...}` or `consume_prefix_in_state_dict_if_present`.
- (D) Wrong: `assign` changes *how* values are loaded, not key matching.

</details>

**Q49 (multiple — select all that apply).** Why is `torch.save(model.state_dict(), path)` preferred over `torch.save(model, path)`?

- (A) The pickled module stores a reference to the class by import path, so refactoring breaks loading
- (B) Loading a pickled module requires `weights_only=False`, which executes pickled code
- (C) The state_dict file is always much smaller
- (D) The state_dict is independent of the Python class definition and can be inspected and remapped as a dictionary
- (E) Saving the whole module is impossible in PyTorch 2.x

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: recent releases default to `weights_only=True`, which refuses arbitrary objects.
- (C) Wrong: the tensor data dominate; sizes are similar.
- (D) Right: that is what makes key surgery possible.
- (E) Wrong: it is possible, just fragile and unsafe for untrusted files.

</details>

**Q50 (single).** A model was saved on a GPU. You load it on a CPU-only laptop. Which call works?

- (A) `torch.load(path)`
- (B) `torch.load(path).cpu()`
- (C) `model.load_state_dict(path)`
- (D) `torch.load(path, map_location="cpu")`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: by default tensors are restored onto the device they were saved from, which fails without CUDA.
- (B) Wrong: the error occurs inside `torch.load`, before `.cpu()` runs (and a dict has no `.cpu()`).
- (C) Wrong: `load_state_dict` takes a dictionary, not a path.
- (D) Right: `map_location` remaps storages during unpickling.

</details>

**Q51 (multiple — select all that apply).** Which statements about `get_extra_state`/`set_extra_state` are true?

- (A) The returned object is stored in the state_dict under the key `_extra_state` (with the module's prefix)
- (B) They are meant for non-tensor state such as configuration or vocabularies
- (C) With `weights_only=True`, the extra state must be loadable by the restricted unpickler (plain containers, strings, numbers)
- (D) They replace the need to save parameters
- (E) `set_extra_state` is called during `load_state_dict`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: Section 7.5 printed `['scale', '_extra_state']`.
- (B) Right.
- (C) Right: arbitrary classes would be refused.
- (D) Wrong: parameters and buffers are still saved normally.
- (E) Right: that is how `b.units` became `"Hartree"`.

</details>

**Q52 (single).** What is the main purpose of constructing a model under `with torch.device("meta"):`?

- (A) To run it faster on the CPU
- (B) To create parameters with shapes and dtypes but no data, avoiding allocation and random initialization
- (C) To make all parameters non-trainable
- (D) To move it to the GPU lazily

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: meta tensors cannot be computed on at all (no data).
- (B) Right: it is how huge models are instantiated before loading weights.
- (C) Wrong: `requires_grad` is unaffected.
- (D) Wrong: meta is a device of its own; you must still load or allocate real data.

</details>

**Q53 (multiple — select all that apply).** A model was built on the meta device. Which of these produce a usable model?

- (A) `model.load_state_dict(sd)`
- (B) `model.load_state_dict(sd, assign=True)`
- (C) `model.to_empty(device="cpu")` followed by initialization (e.g. `reset_parameters`) or loading
- (D) `model.to("cpu")`
- (E) `model.cpu()` followed by training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: the default load copies values *into* the existing tensors, and you cannot copy into a meta tensor; PyTorch warns that the copy is a no-op and the parameters stay on meta.
- (B) Right: the checkpoint tensors are adopted as the parameters.
- (C) Right: allocates uninitialized storage that you then fill.
- (D) Wrong: there is no data to copy from meta to CPU; this raises "Cannot copy out of meta tensor".
- (E) Wrong: same problem as (D).

</details>

**Q54 (single).** After `best = model.state_dict()` at epoch 5, training continues to epoch 20 and then you call `model.load_state_dict(best)`. What weights does the model have?

- (A) The epoch-20 weights
- (B) The epoch-5 weights
- (C) Random weights
- (D) An error is raised

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: you loaded the current weights into themselves. Use `copy.deepcopy(model.state_dict())`.
- (B) Wrong: `best` holds live views, which followed the training to epoch 20.
- (C) Wrong: nothing re-initializes the model.
- (D) Wrong: keys and shapes match perfectly.

</details>

**Q55 (multiple — select all that apply).** Which components does a checkpoint need for *exact* resumption of training (Chapter 10 goes further)?

- (A) The model's `state_dict`
- (B) The optimizer's `state_dict` (e.g. Adam's moment estimates)
- (C) The LR scheduler's `state_dict`
- (D) The epoch/step counter and RNG states
- (E) The model's hooks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: without moments, Adam restarts with a cold estimate.
- (C) Right: otherwise the learning rate schedule restarts.
- (D) Right: needed to continue data order, dropout masks and logging.
- (E) Wrong: hooks are code, not state; they are re-registered by your script.

</details>

**Q56 (single).** A class has `_version = 2` and an override of `_load_from_state_dict`. What is that combination for?

- (A) To encrypt checkpoints
- (B) To select the PyTorch version used to load
- (C) To upgrade checkpoints written by older versions of the class (e.g. rename or add keys based on the stored version)
- (D) To keep two copies of the weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: there is no encryption involved.
- (B) Wrong: it versions *your* class, not PyTorch.
- (C) Right: the version stored in the state_dict metadata is passed to `_load_from_state_dict`, which can then fix old keys (as BatchNorm did for `num_batches_tracked`).
- (D) Wrong.

</details>

---

## Part F — Training and evaluation modes (Q57–Q66)

**Q57 (single).** What does `model.eval()` do?

- (A) Disables gradient computation for all parameters
- (B) Sets `training=False` on the module and all its descendants, and returns the module
- (C) Freezes BatchNorm running statistics *and* parameters
- (D) Switches all modules to float64 for accurate evaluation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is `torch.no_grad()` or `requires_grad_(False)`; `eval()` does not touch autograd.
- (B) Right: `eval()` is `train(False)`, which flips the flag recursively and returns `self`.
- (C) Wrong: running statistics stop updating because BN reads the flag, but parameters are not frozen.
- (D) Wrong: dtypes are unaffected.

</details>

**Q58 (multiple — select all that apply).** Which layers behave differently in train and eval mode?

- (A) `nn.Dropout`
- (B) `nn.BatchNorm1d`
- (C) `nn.LayerNorm`
- (D) `nn.Linear`
- (E) `nn.LSTM(..., num_layers=2, dropout=0.2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: masks and rescales in training, identity in eval.
- (B) Right: batch statistics versus running statistics.
- (C) Wrong: LayerNorm normalizes each example over its own features in both modes.
- (D) Wrong: no mode dependence.
- (E) Right: the inter-layer dropout is active only in training.

</details>

**Q59 (single).** With `torch.manual_seed(0)`, `nn.Dropout(0.5)(torch.ones(10))` in train mode printed `tensor([0., 0., 2., 0., 0., 0., 2., 2., 0., 2.])`. Why are the kept entries equal to 2?

- (A) Inverted dropout scales kept activations by $1/(1-p)=2$ so the expectation stays equal to the input
- (B) Dropout doubles the input by design to increase gradient magnitude
- (C) Because the seed was 0
- (D) Because two layers of dropout are applied

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: $\mathbb{E}[m x/(1-p)]=x$ for $m\sim\mathrm{Bernoulli}(1-p)$, so no rescaling is needed at evaluation.
- (B) Wrong: the purpose is to preserve the mean, not to boost gradients.
- (C) Wrong: the seed decides *which* entries are kept, not the scale.
- (D) Wrong: there is a single dropout.

</details>

**Q60 (single).** A `BatchNorm1d(1)` in train mode (momentum 0.1, initial running mean 0) sees one batch `[1, 2, 3, 4]`. What is `running_mean` afterwards?

- (A) 2.5
- (B) 0.25
- (C) 0.1
- (D) 2.25

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: $\hat\mu\leftarrow(1-0.1)\cdot0+0.1\cdot2.5=0.25$ (Section 7.6 printed `running_mean 0.25`).

- (A) Wrong: that is the batch mean, which BN uses for *this* batch's normalization, not the running estimate.
- (B) Right.
- (C) Wrong: that would be the momentum times 1.
- (D) Wrong: $0.9\cdot2.5$ inverts the role of the momentum.

</details>

**Q61 (multiple — select all that apply).** In the same experiment, which statements are correct?

- (A) The train-mode outputs are about $\pm1.342$ and $\pm0.447$ because the biased batch variance is $1.25$
- (B) The running variance becomes $0.9\cdot1+0.1\cdot\tfrac53\approx1.0667$, because the running estimate uses the unbiased batch variance
- (C) In eval mode the outputs are $(x-0.25)/\sqrt{1.0667+10^{-5}}$
- (D) In eval mode BN still updates `running_mean`
- (E) `num_batches_tracked` becomes 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: $(x-2.5)/\sqrt{1.25}$ gives $-1.342,-0.447,0.447,1.342$.
- (B) Right: the unbiased variance of $1,2,3,4$ is $5/3$.
- (C) Right: Section 7.6 printed `[0.726 1.694 2.663 3.631]`, e.g. $(1-0.25)/1.0328=0.726$.
- (D) Wrong: no statistics update in eval mode.
- (E) Right: one training-mode forward pass was tracked.

</details>

**Q62 (single).** You evaluate with `with torch.no_grad(): preds = model(x_val)` but forget `model.eval()`. The model has BatchNorm and Dropout. What is true?

- (A) Predictions are correct; only memory is wasted
- (B) PyTorch raises an error because `no_grad` requires eval mode
- (C) Predictions are random and batch-dependent, and BN's running statistics are updated with validation data
- (D) Predictions are correct because `no_grad` disables dropout

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that describes the *opposite* mistake (eval without `no_grad`).
- (B) Wrong: the two switches are independent; nothing checks them.
- (C) Right: Section 7.6 showed different predictions on two identical calls and changed running statistics.
- (D) Wrong: `no_grad` has no effect on what layers compute.

</details>

**Q63 (multiple — select all that apply).** Which statements about `model.train()` / `model.eval()` and `torch.no_grad()` are correct?

- (A) For inference you usually want both `eval()` and `no_grad()` (or `inference_mode()`)
- (B) `eval()` reduces memory because it stops autograd from recording
- (C) `no_grad()` changes the numerical output of Dropout layers
- (D) Calling `model.train()` at the start of each training epoch protects against a forgotten `eval()` from validation
- (E) `train(mode)` is recursive, so a submodule can be set to a different mode afterwards

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D, E.**

- (A) Right: eval fixes *what* is computed, no_grad saves memory and time.
- (B) Wrong: the memory saving comes from `no_grad`, not `eval`.
- (C) Wrong: Dropout reads `self.training`, not the grad mode.
- (D) Right: a standard defensive habit.
- (E) Right: e.g. `model.train(); model.backbone.eval()`.

</details>

**Q64 (single).** In train mode, `nn.BatchNorm1d(2)(torch.ones(1, 2))` raises an error. Why?

- (A) The batch has a single value per channel, so the batch variance is undefined for normalization in training
- (B) BatchNorm requires float64 input
- (C) BatchNorm1d needs 3-D input
- (D) The input must not be constant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 2])`. In eval mode the running statistics are used and a batch of one works.
- (B) Wrong: float32 is the normal dtype.
- (C) Wrong: `BatchNorm1d` accepts `(N, C)` or `(N, C, L)`.
- (D) Wrong: constant inputs with batch size >1 are allowed (they normalize to zero).

</details>

**Q65 (multiple — select all that apply).** You fine-tune with a frozen backbone that contains BatchNorm. Which steps keep the backbone *completely* unchanged (parameters and buffers)?

- (A) `model.backbone.requires_grad_(False)`
- (B) Calling `model.backbone.eval()` after every `model.train()`
- (C) Overriding `train()` in the backbone class so BN layers always stay in eval mode
- (D) Passing only trainable parameters to the optimizer
- (E) Wrapping only the backbone call in `torch.no_grad()` while leaving BN in train mode

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: needed so that parameters receive no gradient.
- (B) Right: freezes BN buffers (Worked example 3).
- (C) Right: an equivalent, more robust way (Section 7.6).
- (D) Right: good practice; combined with (A) the parameters cannot change.
- (E) Wrong: `no_grad` stops gradients but BN in train mode still updates its running statistics in `forward`.

</details>

**Q66 (single).** Which code correctly applies dropout inside a custom `forward` using the functional API?

- (A) `F.dropout(x, p=0.1, training=self.training)`
- (B) `F.dropout(x, p=0.1)`
- (C) `F.dropout(x, p=0.1, training=torch.is_grad_enabled())`
- (D) `F.dropout(x, p=0.1) if self.training else x * 0.9`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: ties the functional call to the module's mode.
- (B) Wrong: `F.dropout` defaults to `training=True`, so dropout would also be applied at evaluation.
- (C) Wrong: grad mode is not the same thing as train mode (you may evaluate with gradients enabled, or train-mode-forward under `no_grad`).
- (D) Wrong: with inverted dropout no rescaling is needed at evaluation; multiplying by 0.9 biases the output.

</details>

---

## Part G — Hooks (Q67–Q78)

**Q67 (single).** What is the signature of a function passed to `register_forward_hook` (without `with_kwargs`)?

- (A) `hook(module, args, output)`
- (B) `hook(module, args)`
- (C) `hook(output)`
- (D) `hook(module, grad_input, grad_output)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: `args` is the tuple of positional inputs.
- (B) Wrong: that is a forward *pre*-hook.
- (C) Wrong: tensor hooks receive a gradient; module forward hooks receive the module and inputs too.
- (D) Wrong: that is a full backward hook.

</details>

**Q68 (multiple — select all that apply).** Which statements about storing activations in a forward hook are true?

- (A) Storing `output` without `detach()` keeps the autograd graph alive and can leak memory
- (B) `output.detach()` shares memory with the activation but drops the graph
- (C) Handles should be removed when extraction is finished
- (D) A hook that appends to a list on every batch for the entire run is a memory leak
- (E) Hooks are saved inside `state_dict()` and restored on load

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: each stored output references its `grad_fn` chain.
- (B) Right: `detach` is a view without history (add `.clone()` if the activation is later modified in place, `.cpu()` to free GPU memory).
- (C) Right: `handle.remove()`.
- (D) Right.
- (E) Wrong: hooks are code, not state.

</details>

**Q69 (single).** What does this print?

```python
# no-check
lin = nn.Linear(3, 3, bias=False)
with torch.no_grad():
    lin.weight.copy_(torch.eye(3))
lin.register_forward_pre_hook(lambda m, args: (args[0] * 10,))
lin.register_forward_hook(lambda m, args, out: out + 1)
print(lin(torch.ones(1, 3)))
```

- (A) `tensor([[1., 1., 1.]])`
- (B) `tensor([[11., 11., 11.]], grad_fn=<AddBackward0>)`
- (C) `tensor([[10., 10., 10.]], grad_fn=<MmBackward0>)`
- (D) `tensor([[20., 20., 20.]], grad_fn=<AddBackward0>)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: the pre-hook makes the input 10, the identity weight gives 10, the forward hook adds 1. Section 7.7 printed exactly this.

- (A) Wrong: ignores both hooks.
- (B) Right.
- (C) Wrong: ignores the forward hook.
- (D) Wrong: there is no doubling anywhere.

</details>

**Q70 (multiple — select all that apply).** About `register_full_backward_hook(hook)` with signature `hook(module, grad_input, grad_output)`, which are true?

- (A) `grad_output` holds gradients of the loss with respect to the module's outputs
- (B) `grad_input` holds gradients with respect to the module's *inputs*, not its parameters
- (C) If no input requires grad, `grad_input` contains `None` (PyTorch warns that the hook fires with respect to outputs)
- (D) Returning a value from the hook replaces `grad_input`
- (E) It is deprecated in favor of `register_backward_hook`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: for parameter gradients use tensor hooks or read `.grad` after backward.
- (C) Right (verified: `grad_input` was `(None,)` with a `UserWarning`).
- (D) Right.
- (E) Wrong: it is the other way round; the non-full `register_backward_hook` is deprecated because it was only correct for single-operation modules.

</details>

**Q71 (single).** A full backward hook is registered on `nn.ReLU(inplace=True)`. What happens at forward/backward time?

- (A) Everything works, the hook just sees the in-place result
- (B) The hook is silently skipped
- (C) The ReLU becomes out-of-place automatically
- (D) A `RuntimeError` because the output of the hook's wrapper (a view created inside a custom Function) is modified in place

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: full backward hooks wrap inputs in a `BackwardHookFunction`; modifying them in place is not allowed.
- (B) Wrong: PyTorch raises.
- (C) Wrong: PyTorch does not rewrite modules.
- (D) Right (verified: "Output 0 of BackwardHookFunction is a view and is being modified inplace ..."). Use `inplace=False` on hooked modules.

</details>

**Q72 (multiple — select all that apply).** Which are valid uses of module hooks?

- (A) Extracting intermediate features from a model you cannot edit
- (B) Logging per-layer activation statistics
- (C) Steering a model by adding a vector to an intermediate output
- (D) Changing the learning rate of the optimizer
- (E) Recording input/output shapes of every leaf module (a shape tracer)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the main use case.
- (B) Right: Worked example 2.
- (C) Right: a forward hook that returns `output + v`.
- (D) Wrong: learning rates live in the optimizer's param groups; module hooks are not the tool (use a scheduler, Chapter 8).
- (E) Right: the global hook in Section 7.7.

</details>

**Q73 (single).** A module is used twice in one forward pass (`nn.Sequential(sh, sh)`). How many times does its forward hook run per call of the model?

- (A) Once
- (B) Zero, because duplicated modules are skipped
- (C) It depends on whether the hook returns a value
- (D) Twice

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: deduplication happens in `named_modules`, not in calls.
- (B) Wrong.
- (C) Wrong: the return value only decides whether the output is replaced.
- (D) Right (verified): hooks fire on every call; key your storage by call when this matters.

</details>

**Q74 (multiple — select all that apply).** Which statements about hook registration options are true?

- (A) `prepend=True` runs the new hook before previously registered ones
- (B) `with_kwargs=True` on a forward pre-hook gives the hook access to keyword arguments and lets it return `(args, kwargs)`
- (C) `always_call=True` makes a forward hook run even if `forward` raises
- (D) A `RemovableHandle` can be removed only once; a second `remove()` raises
- (E) `handle.remove()` must be called before the module can be garbage collected

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right.
- (B) Right: Section 7.7 changed `scale` this way.
- (C) Right (verified with a module whose `forward` raises).
- (D) Wrong: removing twice is harmless (verified).
- (E) Wrong: hooks live in the module's own dictionaries; they do not keep the module alive (though a hook's closure may keep *other* objects alive).

</details>

**Q75 (single).** A global hook registered with `register_module_forward_hook` traces `nn.Sequential(nn.Linear(1, 1), nn.ReLU())`. In which order are module types recorded?

- (A) `Sequential, Linear, ReLU`
- (B) `Linear, ReLU`
- (C) `Linear, ReLU, Sequential`
- (D) `ReLU, Linear, Sequential`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: forward hooks run *after* each module's `forward` completes, and the container completes last.
- (B) Wrong: global hooks also fire for the container (filter to leaves if needed, as in Section 7.7).
- (C) Right (verified).
- (D) Wrong: children run in order.

</details>

**Q76 (multiple — select all that apply).** A backward pre-hook on a `Linear` returns `(grad_output[0] * 0,)`. What follows?

- (A) The gradient with respect to the layer's input becomes zero
- (B) The weight and bias gradients become zero
- (C) Layers *after* this one (closer to the loss) still receive their normal gradients
- (D) The forward output is zeroed
- (E) This is a form of gradient surgery that leaves the forward pass untouched

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: Section 7.7 printed `input grad after zeroing: 0.0`.
- (B) Right: parameter gradients are computed from `grad_output` too (`weight grad: 0.0`).
- (C) Right: the hook only affects what flows backward *through* this module.
- (D) Wrong: backward hooks do not change forward values.
- (E) Right.

</details>

**Q77 (single).** Which tool records every parameter's gradient norm right after its `.grad` has been accumulated during backward?

- (A) `module.register_forward_hook`
- (B) `torch.nn.utils.clip_grad_norm_`
- (C) `module.register_load_state_dict_post_hook`
- (D) `param.register_post_accumulate_grad_hook`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: forward hooks run during the forward pass.
- (B) Wrong: it clips after backward; it is not a hook.
- (C) Wrong: that hook is about checkpoint loading.
- (D) Right: the hook receives the parameter after accumulation (Exercise 7.13).

</details>

**Q78 (multiple — select all that apply).** Why is it better to package hooks in a context manager with `try/finally`?

- (A) Hooks are always removed, even if the body raises
- (B) It prevents hooks from accumulating across repeated analyses
- (C) It makes hooks faster
- (D) It keeps the model's normal behavior intact outside the analysis
- (E) It is required by PyTorch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the `finally` clause runs on exceptions.
- (B) Right: forgotten hooks pile up and slow down or corrupt later runs.
- (C) Wrong: performance is unaffected.
- (D) Right: e.g. a forward hook that modifies outputs must not stay active during training.
- (E) Wrong: it is good practice, not a requirement.

</details>

---

## Part H — Initialization, apply and reset_parameters (Q79–Q86)

**Q79 (single).** `nn.Linear(fan_in, out)` initializes its weight with `kaiming_uniform_(w, a=math.sqrt(5))`. What distribution does that amount to?

- (A) $\mathcal{N}(0, 2/\text{fan\_in})$
- (B) $U(-\sqrt{6/(\text{fan\_in}+\text{fan\_out})},\,\sqrt{6/(\text{fan\_in}+\text{fan\_out})})$
- (C) $U(-1, 1)$
- (D) $U(-1/\sqrt{\text{fan\_in}},\,1/\sqrt{\text{fan\_in}})$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Working: gain $=\sqrt{2/(1+a^2)}=\sqrt{1/3}$; std $=\text{gain}/\sqrt{\text{fan\_in}}$; for $U(-b,b)$ the std is $b/\sqrt3$, so $b=1/\sqrt{\text{fan\_in}}$. Section 7.8 measured min/max $\pm0.0500$ for fan_in 400.

- (A) Wrong: that is Kaiming *normal* for ReLU.
- (B) Wrong: that is Xavier (Glorot) uniform.
- (C) Wrong: far too large for wide layers.
- (D) Right.

</details>

**Q80 (multiple — select all that apply).** What does `nn.init.calculate_gain` return?

- (A) `calculate_gain("relu")` is $\sqrt2\approx1.414$
- (B) `calculate_gain("tanh")` is $5/3$
- (C) `calculate_gain("sigmoid")` is 1
- (D) `calculate_gain("linear")` is 0
- (E) `calculate_gain("selu")` is $3/4$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right (verified: 1.4142).
- (B) Right (1.6667).
- (C) Right.
- (D) Wrong: the linear (identity) gain is 1.
- (E) Right: 0.75 (verified).

</details>

**Q81 (single).** In which order does `model.apply(fn)` visit modules for `nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(), nn.Linear(512, 512))`?

- (A) `Sequential, Linear, LayerNorm, ReLU, Linear`
- (B) Only the leaves: `Linear, LayerNorm, ReLU, Linear`
- (C) `Linear, LayerNorm, ReLU, Linear, Sequential`
- (D) Random order

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `apply` recurses into children first, then calls `fn(self)`.
- (B) Wrong: the container itself is visited too; dispatch with `isinstance`.
- (C) Right (Section 7.8 printed this order).
- (D) Wrong: the order follows registration.

</details>

**Q82 (multiple — select all that apply).** Which ways of setting a layer's weight to the identity are correct?

- (A) `nn.init.eye_(lin.weight)`
- (B) `with torch.no_grad(): lin.weight.copy_(torch.eye(n))`
- (C) `lin.weight = torch.eye(n)`
- (D) `lin.weight.copy_(torch.eye(n))` outside `no_grad`
- (E) `lin.weight = nn.Parameter(torch.eye(n))` before the optimizer is created

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: `nn.init` functions work in place under `no_grad`.
- (B) Right.
- (C) Wrong: `TypeError: cannot assign 'torch.FloatTensor' as parameter 'weight' (torch.nn.Parameter or None expected)`.
- (D) Wrong: `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`.
- (E) Right: replacing the parameter is fine as long as no optimizer holds the old one.

</details>

**Q83 (single).** After `nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")` for `w` of shape `(256, 512)`, the sample standard deviation is close to:

- (A) $\sqrt{2/256}\approx0.0884$
- (B) $\sqrt{1/512}\approx0.0442$
- (C) $\sqrt{2/512}=0.0625$
- (D) $1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

For a `Linear`-shaped weight `(out, in)`, fan_in is the second dimension, 512; std $=\sqrt2/\sqrt{512}$ (verified: 0.0626).

- (A) Wrong: that is `mode="fan_out"` (verified 0.0883).
- (B) Wrong: misses the ReLU gain $\sqrt2$.
- (C) Right.
- (D) Wrong: unit variance would explode activations.

</details>

**Q84 (multiple — select all that apply).** Which statements about `reset_parameters()` are true?

- (A) Built-in layers call it from their constructor
- (B) For BatchNorm it also resets the running statistics
- (C) It exists on every `nn.Module`, including your custom ones, automatically
- (D) Putting your own initialization in a `reset_parameters` method makes `apply`-based re-initialization work for your module
- (E) It re-seeds the random number generator

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: Section 7.8 printed running mean sum 0 and variance 1 after reset.
- (C) Wrong: it is a convention; the base class does not define it (hence `hasattr` checks).
- (D) Right: that is the recommended pattern.
- (E) Wrong: it draws from the current RNG state.

</details>

**Q85 (single).** You insert a new layer at the *start* of a model's constructor and keep `torch.manual_seed(0)`. What happens to the initial weights of the other layers?

- (A) Unchanged, because the seed is the same
- (B) They change, because construction consumes random numbers in order and the new layer shifts the stream
- (C) They become zeros
- (D) They change only if the new layer has a bias

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the seed fixes the stream, not which layer gets which numbers.
- (B) Right: a reason why "same seed" comparisons across architectures are not comparisons of "same initialization".
- (C) Wrong.
- (D) Wrong: any random initialization of the new layer shifts the stream.

</details>

**Q86 (multiple — select all that apply).** Which are correct about `nn.init` functions?

- (A) Their names end with an underscore because they modify the tensor in place
- (B) They run under `torch.no_grad()` internally, so they can be applied to parameters
- (C) `xavier_uniform_` on a `(256, 512)` tensor uses bound $\sqrt{6/(256+512)}\approx0.0884$
- (D) For a `Conv2d(3, 16, 3)` weight, fan_in is $3\cdot3\cdot3=27$
- (E) `orthogonal_` on a $4\times16$ matrix makes $W^\top W=I_{16}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right (verified: max entry 0.08839).
- (D) Right: in-channels times kernel area (fan_out is $16\cdot9=144$).
- (E) Wrong: a $4\times16$ matrix has rank 4; only $WW^\top=I_4$ holds (Exercise 7.10).

</details>

---

## Part I — Parametrizations (Q87–Q93)

**Q87 (single).** After `P.register_parametrization(layer, "weight", Symmetric())` on an `nn.Linear`, what is the `state_dict` key for the trainable tensor behind `weight`?

- (A) `weight`
- (B) `parametrizations.weight.original`
- (C) `weight_orig`
- (D) `parametrizations.weight`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `weight` is now computed on access; it is not stored.
- (B) Right (Section 7.9 printed this key).
- (C) Wrong: `weight_orig` is the naming of the *old hook-based* `spectral_norm`.
- (D) Wrong: that is the `ModuleList` of parametrizations, not a tensor.

</details>

**Q88 (multiple — select all that apply).** After registering a parametrization on `layer.weight`, which are true?

- (A) `type(layer).__name__` becomes `ParametrizedLinear`
- (B) `layer.weight` is a plain tensor computed from the original, not an `nn.Parameter`
- (C) Gradient descent on the original keeps the weight on the constraint set without any projection step
- (D) Assigning `layer.weight = W` works only if the parametrization implements `right_inverse`
- (E) The parametrization function must be non-differentiable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right (verified).
- (B) Right: `isinstance(layer.weight, nn.Parameter)` is `False`.
- (C) Right: that is the point of reparametrization.
- (D) Right: otherwise `RuntimeError: parametrization ... does not implement right_inverse` (verified).
- (E) Wrong: it is part of the graph and must be differentiable.

</details>

**Q89 (single).** Why does the eigenvalue-fitting example in Section 7.9 use a symmetric parametrization before calling `torch.linalg.eigvalsh`?

- (A) `eigvalsh` is faster on non-symmetric matrices
- (B) `eigvalsh` assumes a symmetric (Hermitian) input and reads only one triangle; the parametrization guarantees that assumption at every step
- (C) Symmetric matrices have complex eigenvalues
- (D) To make the gradient zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `eigvalsh` is only *defined* for Hermitian matrices.
- (B) Right: a non-symmetric input would silently be treated as symmetric using one triangle.
- (C) Wrong: real symmetric matrices have real eigenvalues.
- (D) Wrong: the gradient is what drives the fit.

</details>

**Q90 (multiple — select all that apply).** About `torch.nn.utils.parametrizations.spectral_norm`, which are true?

- (A) It divides the weight by an estimate of its largest singular value
- (B) The estimate comes from power iteration with vectors stored as buffers `_u`, `_v`
- (C) The power-iteration vectors update only in training mode
- (D) It makes the weight orthogonal
- (E) After enough training-mode forwards, the spectral norm of the effective weight is close to 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: Section 7.9 printed `parametrizations.weight.0._u` and `._v`.
- (C) Right (verified: in eval mode `_u` did not change).
- (D) Wrong: only the largest singular value is normalized; the others are scaled but not set to 1.
- (E) Right: Section 7.9 printed 1.0000 after 20 forwards.

</details>

**Q91 (single).** `weight_norm` writes $W=g\,V/\|V\|$. Which parameter names does `named_parameters()` report for a parametrized `nn.Linear(3, 2)`?

- (A) `bias`, `parametrizations.weight.original0`, `parametrizations.weight.original1`
- (B) `weight_g`, `weight_v`, `bias`
- (C) `g`, `v`, `bias`
- (D) `weight`, `bias`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right (Section 7.9): `original0` is the magnitude $g$ and `original1` the direction $V$; `bias` comes first because it stays in the module's own `_parameters`.
- (B) Wrong: those are the names of the deprecated hook-based `torch.nn.utils.weight_norm`.
- (C) Wrong.
- (D) Wrong: `weight` is computed, not a parameter.

</details>

**Q92 (multiple — select all that apply).** When is `with P.cached():` useful, and what does it do?

- (A) It evaluates each parametrization once and reuses the result for every access inside the block
- (B) It is useful when the same weight is used many times in one forward, e.g. an RNN cell over many time steps
- (C) It permanently removes the parametrization
- (D) In Section 7.9 it reduced 50 evaluations to 1
- (E) It disables gradient computation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right.
- (C) Wrong: that is `remove_parametrizations`.
- (D) Right: `calls without cache: 50`, `calls with cache: 1`.
- (E) Wrong: the cached value is still part of the graph.

</details>

**Q93 (single).** What does `P.remove_parametrizations(layer, "weight", leave_parametrized=True)` do?

- (A) Restores the weight to its value before the parametrization was registered
- (B) Deletes the weight
- (C) Replaces the parametrization by a plain parameter holding the current $f(\text{original})$, so the `state_dict` key is `weight` again
- (D) Leaves the parametrization in place but stops its gradient

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `leave_parametrized=True` keeps the *constrained* current value.
- (B) Wrong.
- (C) Right: Section 7.9 printed `after removal keys: ['weight'] True` (still symmetric).
- (D) Wrong: the parametrization is removed.

</details>

---

## Part J — Functional calls and custom modules (Q94–Q100)

**Q94 (single).** What does `torch.func.functional_call(model, params, (x,))` do to `model`'s own parameters?

- (A) Overwrites them with `params` permanently
- (B) Deletes them
- (C) Detaches them from autograd
- (D) Nothing: the given tensors are substituted only for the duration of the call

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the substitution is temporary.
- (B) Wrong.
- (C) Wrong: the module is restored as it was.
- (D) Right: this statelessness is what makes `grad`, `vmap` and meta-learning compose with modules.

</details>

**Q95 (multiple — select all that apply).** Which tasks are natural applications of `functional_call` combined with `torch.func`?

- (A) Per-sample gradients with `vmap(grad(...))`
- (B) A MAML-style inner loop using updated "fast weights" without in-place updates
- (C) Evaluating an ensemble of models in one vectorized call with `stack_module_state`
- (D) Saving a model to ONNX
- (E) Computing a Hessian of the loss with respect to the parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: Section 7.10.
- (B) Right: Section 7.10.
- (C) Right: Worked example 4.
- (D) Wrong: export is a different tool chain (Chapter 26).
- (E) Right: `torch.func.hessian` of a function of the parameter dictionary.

</details>

**Q96 (single).** `functional_call(m, {"weight": torch.zeros(1, 2), "bias": torch.ones(1)}, (torch.ones(1, 2),))` for `m = nn.Linear(2, 1)` returns:

- (A) `tensor([[0.]])`
- (B) `tensor([[2.]])`
- (C) `tensor([[1.]])`
- (D) The output with the module's own weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: $0\cdot1+0\cdot1+1=1$ (verified).

- (A) Wrong: ignores the substituted bias.
- (B) Wrong: the weight is zero.
- (C) Right.
- (D) Wrong: the provided tensors take precedence.

</details>

**Q97 (multiple — select all that apply).** Which practices make a custom module device- and dtype-agnostic?

- (A) Creating new tensors in `forward` with `x.new_zeros(...)` or with `device=x.device, dtype=x.dtype`
- (B) Registering constants as buffers
- (C) Calling `torch.zeros(n)` inside `forward`
- (D) Using `torch.rand_like(x)` for random masks
- (E) Hard-coding `.cuda()` calls in `forward`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: buffers follow `.to()`.
- (C) Wrong: always CPU float32 by default.
- (D) Right: `*_like` inherits device and dtype.
- (E) Wrong: breaks CPU and MPS runs and multi-GPU placement.

</details>

**Q98 (single).** What is `extra_repr` for?

- (A) It defines how the module is serialized in the `state_dict`
- (B) It registers extra parameters
- (C) It is called by `torch.save`
- (D) It returns a string shown inside the parentheses when the module is printed, e.g. `GaussianRBF(n=8, r_cut=4.0, trainable_centers=False)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: serialization uses `state_dict` and `get_extra_state`.
- (B) Wrong.
- (C) Wrong.
- (D) Right: Section 7.10 printed exactly that line.

</details>

**Q99 (multiple — select all that apply).** Which statements about `model.zero_grad()` in PyTorch 2.x are correct?

- (A) By default it sets every `.grad` to `None`
- (B) Code that reads `p.grad.norm()` right after `zero_grad()` must handle `None`
- (C) `set_to_none=False` fills existing gradients with zeros instead
- (D) It also resets the optimizer's momentum buffers
- (E) Setting gradients to `None` saves memory and a kernel launch per parameter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: Section 7.10 printed `None`.
- (B) Right.
- (C) Right.
- (D) Wrong: optimizer state is untouched (Chapter 8).
- (E) Right.

</details>

**Q100 (single).** A custom `forward` contains `if x.sum().item() > 0:`. Which consequence is most important for performance work?

- (A) It makes the module non-differentiable
- (B) It changes the dtype of `x`
- (C) `.item()` forces a device-to-host synchronization and causes a graph break under `torch.compile`
- (D) It is forbidden by `nn.Module`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: autograd differentiates the branch that was taken.
- (B) Wrong.
- (C) Right: on a GPU the host must wait for the result; compiled graphs must break at data-dependent Python control flow (Chapter 23).
- (D) Wrong: it is legal eager PyTorch.

</details>

---

## Score guide

| Score | Level | What to do next |
|---|---|---|
| 90–100 | Mastery | Move on to [Chapter 8](../chapters/08-losses-optimizers.md); try Project 7.2 or 7.3. |
| 75–89 | Solid | Re-read the sections of the parts where you lost points, then redo Exercises 7.11–7.15. |
| 60–74 | Developing | Re-run every code block of Sections 7.2–7.7 and change one thing in each; retake the quiz in a week. |
| below 60 | Foundations missing | Revisit [Chapter 4](../chapters/04-autograd-basics.md), then work through Chapter 7 again from Section 7.1. |
