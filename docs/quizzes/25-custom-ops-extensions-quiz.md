# Chapter 25 quiz — Custom operators and extensions

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 25](../chapters/25-custom-ops-extensions.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options, and you must select all of them. Try each question before opening the answer: every answer explains why the correct options are correct and why each wrong option is wrong. Outputs quoted in questions were produced with PyTorch 2.x on CPU.

## Part A — When to write a custom operator (Q1–Q8)

**Q1 (single).** A profile shows that `y = torch.relu(x * w + b) * scale` (all elementwise, large tensors) dominates a training step on GPU. What should you try *first*?

- (A) A CUDA kernel that fuses the four operations
- (B) `torch.compile` on the function that contains the chain
- (C) A `torch.library.custom_op` wrapping the chain
- (D) A C++ extension with `at::parallel_for`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chain is memory-bound and elementwise, exactly what inductor fuses automatically into one generated kernel.

- (A) Possibly useful later, but it is the most expensive rung (days of work plus maintenance) for a problem the compiler usually solves.
- (B) Correct: rung 1 of the ladder costs minutes and generates a fused Triton kernel on GPU.
- (C) A Python custom op makes the chain *opaque*; it would prevent fusion rather than create it.
- (D) A CPU C++ loop does not help a GPU workload, and scalar loops are rarely faster than ATen anyway.

</details>

**Q2 (multiple — select all that apply).** Which are good reasons to write a custom operator?

- (A) Wrapping a SciPy routine so that `torch.compile` no longer breaks the graph at the call
- (B) Fusing a memory-bound chain of operations that the compiler does not fuse well
- (C) Getting gradients for a function written entirely in differentiable PyTorch operators
- (D) Calling a vendor or legacy native library (for example a Fortran solver) from a PyTorch model
- (E) Making `torch.sin` faster on large CPU tensors with a scalar C++ loop

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the "compiler gap"; a registered op becomes one node instead of a graph break.
- (B) Correct: the "performance gap"; fusion saves memory traffic.
- (C) Wrong: autograd already differentiates PyTorch operators; no custom op is needed.
- (D) Correct: the "capability gap"; such code is invisible to PyTorch otherwise.
- (E) Wrong: ATen's `sin` is SIMD-vectorised and multithreaded; a scalar loop is typically slower (the chapter measured roughly 10× slower for softplus).

</details>

**Q3 (single).** You wrote a fused kernel for `gelu(x + b)` and want to report its speed-up. What is the fairest baseline?

- (A) Eager PyTorch with `torch.set_num_threads(1)`
- (B) The same code in NumPy
- (C) `torch.compile` applied to the unfused PyTorch code
- (D) The first, cold call of the eager code

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The alternative a user actually has is the compiled version of the simple code; a hand kernel must beat that to be worth maintaining.

- (A) Restricting threads only for one side distorts the comparison.
- (B) NumPy is not the alternative in a PyTorch program and does not run on GPU.
- (C) Correct.
- (D) Cold calls include one-time costs (allocation, lazy initialisation, compilation) and overstate the speed-up.

</details>

**Q4 (single).** What is `torch.ops.aten.add.Tensor`?

- (A) An `OpOverloadPacket` grouping all overloads of `add`
- (B) An `OpOverload`: one specific schema of `aten::add`
- (C) A Python function defined in `torch/functional.py`
- (D) A dispatch key

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `type(torch.ops.aten.add.Tensor).__name__` is `OpOverload`, with schema `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`.

- (A) That is `torch.ops.aten.add` (without `.Tensor`).
- (B) Correct.
- (C) Operators are registered in C++ and exposed through `torch.ops`; they are not plain Python functions.
- (D) Dispatch keys (CPU, AutogradCPU, ...) select kernels; they are not operators.

</details>

**Q5 (multiple — select all that apply).** Compared with a Python `custom_op`, a compiled C++/CUDA extension adds which maintenance costs?

- (A) It must be rebuilt for each PyTorch version it supports
- (B) It must be built for each CUDA version and GPU architecture it supports
- (C) It can never be used with autograd
- (D) It must be built per Python version unless you use the limited API
- (E) An ahead-of-time wheel needs a C++ compiler on the user's machine at import time

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the PyTorch C++ ABI is not stable between releases.
- (B) Correct: CUDA runtimes and compute capabilities (`TORCH_CUDA_ARCH_LIST`) must match.
- (C) Wrong: you register autograd from Python (`register_autograd`) or C++ (`Autograd` key).
- (D) Correct: CPython's ABI changes per minor version; `py_limited_api=True` avoids it.
- (E) Wrong: an ahead-of-time wheel ships the compiled library; only JIT (`load_inline`) needs a compiler at run time.

</details>

**Q6 (single).** What does `torch.ops.aten.add(torch.ones(2), 5)` print?

- (A) `tensor([6., 6.])`
- (B) A `RuntimeError`, because the packet needs an explicit overload
- (C) `tensor([1., 1.])`
- (D) `tensor([5., 5.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Calling an `OpOverloadPacket` selects a matching overload from the argument types, and $1+5=6$.

- (A) Correct.
- (B) Wrong: packets resolve overloads automatically; you need `.Tensor` etc. only to pin one.
- (C) Wrong: the scalar is added.
- (D) Wrong: it is added to ones, not broadcast as a replacement.

</details>

**Q7 (multiple — select all that apply).** Which statements about `torch.autograd.Function` versus `torch.library.custom_op` are true?

- (A) `torch.compile` can trace *through* an `autograd.Function` whose forward and backward use PyTorch ops
- (B) The body of a `custom_op` is opaque to the compiler: it appears as one node
- (C) `custom_op` derives its schema from the function's type hints
- (D) `autograd.Function` requires a fake kernel before it can be used in eager mode
- (E) `custom_op` is the better choice when the forward calls NumPy or a C library

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: Dynamo inlines it, so its ops can still be fused.
- (B) Correct: that is the point of an operator; the compiler schedules around it.
- (C) Correct: `infer_schema` maps annotations to schema types.
- (D) Wrong: neither requires a fake kernel in eager mode; fake kernels matter for tracing custom ops.
- (E) Correct: opaque code inside an `autograd.Function` would still break the graph; a custom op with a fake kernel does not.

</details>

**Q8 (single).** Order these from cheapest to most expensive to build and maintain: (1) C++ extension, (2) `torch.compile` on plain code, (3) Triton/CUDA kernel, (4) Python `custom_op`.

- (A) 2, 4, 1, 3
- (B) 4, 2, 1, 3
- (C) 2, 1, 4, 3
- (D) 4, 1, 2, 3

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The chapter's ladder: compile (rung 1) < Python custom op (rung 3) < C++ (rung 4) < device kernels (rung 5).

- (A) Correct.
- (B) Wrong: compiling existing code is cheaper than writing a new op.
- (C) Wrong: a C++ extension costs more than a Python custom op (build toolchain, ABI).
- (D) Wrong on both of the first two positions.

</details>

## Part B — The dispatcher, dispatch keys and fake tensors (Q9–Q18)

**Q9 (single).** Why does a backend (CPU/CUDA) kernel of a custom op never record anything for autograd?

- (A) Backend kernels run in a separate process
- (B) The Autograd dispatch key runs first, records the graph node (if a formula is registered) and redispatches with autograd turned off
- (C) Autograd only works on Python functions
- (D) Backend kernels always receive detached copies of the inputs made with `.clone()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dispatch keys are processed in priority order; the Autograd kernel handles graph recording and then calls below itself.

- (A) Wrong: everything runs in the same process.
- (B) Correct.
- (C) Wrong: autograd is implemented in C++ and covers C++ kernels.
- (D) Wrong: no copies are made; the kernel sees the same storage, simply with autograd below it in the stack.

</details>

**Q10 (multiple — select all that apply).** Which statements about fake tensors are true?

- (A) They carry shape, dtype, device and strides but no data storage
- (B) `torch.compile` and `torch.export` run your program on them while tracing
- (C) Under `FakeTensorMode`, `torch.empty(1000, 1000, 64)` allocates 256 MB but never initialises it
- (D) Every operator used during tracing needs a rule computing output metadata from input metadata
- (E) Fake tensors can be converted to NumPy arrays to inspect their values

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: that is the definition.
- (B) Correct: tracing propagates fake tensors through every op.
- (C) Wrong: no allocation happens at all; the chapter created this tensor and a matmul on it with no memory cost.
- (D) Correct: meta kernels for built-ins, fake kernels for custom ops.
- (E) Wrong: there are no values to inspect.

</details>

**Q11 (multiple — select all that apply).** `torch._C._dispatch_keys(torch.randn(3))` on a CPU build printed a key set. Which keys are in it?

- (A) `CPU`
- (B) `AutogradCPU`
- (C) `ADInplaceOrView`
- (D) `AutocastCPU`
- (E) `CUDA`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** The output was `DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)`.

- (A) Correct: the backend key.
- (B) Correct: present for floating-point tensors whether or not they require grad.
- (C) Correct: handles version counters and view metadata.
- (D) Correct: the autocast key is part of the set; whether casting happens depends on autocast state.
- (E) Wrong: the tensor lives on the CPU.

</details>

**Q12 (single).** A `TorchDispatchMode` logs ATen calls while running `F.softplus(x, beta=2.0).sum().backward()` with `x` a leaf requiring grad. Which op appears that you would *not* see in the forward pass alone?

- (A) `aten.softplus.default`
- (B) `aten.sum.default`
- (C) `aten.softplus_backward.default`
- (D) `aten.sigmoid.default`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The logged list was `softplus, sum, ones_like, expand, softplus_backward, detach`: the backward of softplus is a dedicated ATen kernel.

- (A) Forward op.
- (B) Forward op.
- (C) Correct: called by autograd during backward.
- (D) Wrong: ATen does not decompose `softplus_backward` into a visible `sigmoid` call at this level.

</details>

**Q13 (single).** A `Conv2d(3, 16, kernel_size=7, stride=2, padding=3)` on the `meta` device receives an input of shape `(8, 3, 224, 224)`. What is the output shape?

- (A) `(8, 16, 109, 109)`
- (B) `(8, 16, 112, 112)`
- (C) `(8, 16, 111, 111)`
- (D) The meta device cannot run convolutions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\lfloor (224 + 2\cdot3 - 7)/2\rfloor + 1 = \lfloor 223/2\rfloor + 1 = 111 + 1 = 112$.

- (A) Forgets the padding: $\lfloor (224-7)/2\rfloor+1 = 109$.
- (B) Correct.
- (C) Forgets the $+1$.
- (D) Wrong: meta kernels exist for convolutions; that is how shape inference works.

</details>

**Q14 (multiple — select all that apply).** An operator registered under `CompositeImplicitAutograd`:

- (A) is implemented as a sequence of other operators
- (B) gets its gradient automatically from the constituent operators
- (C) remains a single node after `ExportedProgram.run_decompositions()`
- (D) works on any backend on which its constituent operators work
- (E) needs a separate `Meta` kernel to be traceable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: that is what "composite" means.
- (B) Correct: autograd differentiates the pieces (the chapter's `cube` got $3x^2 = 12$ at $x=2$ with no backward registered).
- (C) Wrong: Exercise 25.8's `ex8.huber` appeared in the default exported graph but was expanded into `abs`, `le`, `mul`, `sub`, `where` by `run_decompositions()`.
- (D) Correct: there is no backend-specific kernel to provide.
- (E) Wrong: shape propagation also comes from the constituent ops.

</details>

**Q15 (single).** Inside `with FakeTensorMode():`, what is `type(torch.nn.functional.gelu(torch.empty(1000, 1000, 64) @ torch.empty(64, 32)).sum(dim=1)).__name__` and the shape?

- (A) `Tensor`, `(1000, 32)`
- (B) `FakeTensor`, `(1000, 32)`
- (C) `FakeTensor`, `(1000, 1000, 32)`
- (D) An error, because `gelu` reads values

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `(1000, 1000, 64) @ (64, 32)` gives `(1000, 1000, 32)`; summing over dim 1 gives `(1000, 32)`. Results under the mode are `FakeTensor`s.

- (A) Wrong type.
- (B) Correct.
- (C) Forgets the reduction.
- (D) Wrong: elementwise ops have meta rules that never read values.

</details>

**Q16 (multiple — select all that apply).** Which statements about the Autocast dispatch key are correct?

- (A) Its kernel may cast inputs to a lower-precision dtype before redispatching
- (B) It only acts when an autocast region is active
- (C) Custom ops can opt in with `torch.library.register_autocast`
- (D) It converts the model's parameters to bfloat16 permanently
- (E) It sits *above* the Autograd key, so casts are recorded by autograd

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: e.g. matmul runs in bf16 under CPU autocast.
- (B) Correct: outside autocast the key is a pass-through.
- (C) Correct: the chapter registered `demo25::mm_fp32` to run in float32.
- (D) Wrong: autocast casts per call; parameters stay in their dtype.
- (E) Correct: casts happen before autograd records, so gradients flow back through the casts to the original dtype.

</details>

**Q17 (multiple — select all that apply).** Functionalization (the `Functionalize` key) during compile/export:

- (A) rewrites in-place and view operations into functional equivalents
- (B) needs to know exactly which operators mutate which inputs
- (C) is the reason a custom op must honestly declare `mutates_args`
- (D) executes kernels on the GPU in parallel
- (E) is why custom-op outputs may not alias inputs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: that is its job.
- (B) Correct: from schemas' alias annotations.
- (C) Correct: an undeclared mutation breaks its analysis.
- (D) Wrong: it is a graph transformation, not an execution engine.
- (E) Correct: aliasing an input secretly would invalidate the memory analysis.

</details>

**Q18 (single).** Compare `torch._C._dispatch_keys(torch.randn(2))` with `torch._C._dispatch_keys(torch.randn(2, requires_grad=True))`.

- (A) Only the second contains `AutogradCPU`
- (B) The sets are identical
- (C) Only the first contains `ADInplaceOrView`
- (D) The second contains `Python`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both printed `DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)`. Whether a node is recorded is decided *inside* the autograd kernel from `requires_grad` and grad mode, not by adding or removing the key.

- (A) Wrong: the Autograd key is always there for floating tensors.
- (B) Correct.
- (C) Wrong: both have it.
- (D) Wrong: the Python key appears for tensor subclasses / active Python modes, not for `requires_grad`.

</details>

## Part C — `torch.library.custom_op`: schemas, mutation, aliasing (Q19–Q32)

**Q19 (single).** What does `mutates_args=()` promise?

- (A) The function has no arguments
- (B) The function does not modify any of its inputs in place
- (C) The function returns no outputs
- (D) The function is not differentiable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** An empty tuple declares a functional operator.

- (A) Unrelated to argument count.
- (B) Correct.
- (C) Return types come from the annotation.
- (D) Differentiability comes from `register_autograd`.

</details>

**Q20 (single).** What schema does `custom_op` infer for `def f(x: Tensor, n: int) -> Tensor`?

- (A) `(Tensor x, int n) -> Tensor`
- (B) `(Tensor x, SymInt n) -> Tensor`
- (C) `(Tensor x, Scalar n) -> Tensor`
- (D) `(Tensor x, int64_t n) -> Tensor`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Python `int` maps to `SymInt` so that the value can be symbolic under dynamic shapes.

- (A) Close, but not what `infer_schema` prints.
- (B) Correct.
- (C) `Scalar` is for int-or-float values; `int` maps to `SymInt`.
- (D) `int64_t` is the C++ type, not schema syntax.

</details>

**Q21 (multiple — select all that apply).** Which parameter annotations are accepted by `custom_op`?

- (A) `Tensor`
- (B) `Optional[Tensor]`
- (C) `list[Tensor]`
- (D) `dict`
- (E) `numpy.ndarray`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: `Tensor`.
- (B) Correct: becomes `Tensor?`.
- (C) Correct: becomes `Tensor[]`.
- (D) Wrong: `infer_schema` raises `ValueError: ... Parameter cfg has unsupported type <class 'dict'>`.
- (E) Wrong: arrays are not schema types; pass tensors and convert inside.

</details>

**Q22 (single).** A custom op ends with `return x` (its own input). What happens when it is called?

- (A) It works; PyTorch clones the output automatically
- (B) `RuntimeError`: outputs may not alias inputs; return `x.clone()` instead
- (C) It works in eager mode but breaks only under `torch.compile`
- (D) A warning is printed and the input is detached

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The message says the output "must not also be an input to this custom operator and ... may not alias any inputs ... Please instead return a clone".

- (A) Wrong: nothing is cloned silently.
- (B) Correct: checked at call time, even in eager mode.
- (C) Wrong: it fails immediately.
- (D) Wrong: it is an error, not a warning.

</details>

**Q23 (single).** A custom op returns `x[:1]` (a view of its input). Result?

- (A) Allowed, because views have their own `Tensor` object
- (B) `RuntimeError`, because the output aliases the input's storage
- (C) Allowed only if `mutates_args={"x"}`
- (D) Allowed, but autograd treats it as a leaf

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Aliasing is about storage, not object identity; a view shares storage.

- (A) A separate Python object does not matter.
- (B) Correct (verified: `RuntimeError`).
- (C) Declaring mutation does not permit returning aliases.
- (D) Not applicable; the call fails.

</details>

**Q24 (multiple — select all that apply).** After `@torch.library.custom_op("phys::bessel_j0", mutates_args=())` on `def bessel_j0(x)`, which calls invoke the operator?

- (A) `bessel_j0(x)`
- (B) `torch.ops.phys.bessel_j0(x)`
- (C) `torch.ops.phys.bessel_j0.default(x)`
- (D) `torch.phys.bessel_j0(x)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: the decorator returns a `CustomOpDef` that is callable.
- (B) Correct: the `OpOverloadPacket`.
- (C) Correct: the `default` overload.
- (D) Wrong: custom namespaces live under `torch.ops`, not `torch`.

</details>

**Q25 (single).** What schema corresponds to `def clamp_(x: Tensor, lo: float, hi: float) -> None` with `mutates_args={"x"}`?

- (A) `(Tensor x, float lo, float hi) -> Tensor`
- (B) `(Tensor(a0!) x, float lo, float hi) -> ()`
- (C) `(Tensor! x, float lo, float hi) -> None`
- (D) `(Tensor(a) x, float lo, float hi) -> Tensor(a)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter printed `demo25::clamp_(Tensor(a0!) x, float lo, float hi) -> ()`.

- (A) Missing the mutation annotation and the wrong return.
- (B) Correct.
- (C) Not valid schema syntax.
- (D) That is a view schema (output aliases `x` without writing).

</details>

**Q26 (multiple — select all that apply).** Which of these raise an error *at decoration time* (when `@custom_op` is applied)?

- (A) A parameter without a type annotation
- (B) A parameter annotated `dict`
- (C) A function that returns its own input
- (D) A function whose body calls NumPy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Correct: `ValueError: infer_schema(func): Parameter x must have a type annotation`.
- (B) Correct: `ValueError ... unsupported type <class 'dict'>`.
- (C) Wrong: aliasing is detected when the op is *called*, since the body is not executed at decoration.
- (D) Wrong: any Python body is allowed.

</details>

**Q27 (single).** `rep(x: Tensor, n: int)` is a custom op. What happens with `rep(torch.ones(2), 2.5)`?

- (A) `n` is truncated to 2
- (B) `RuntimeError: ... Expected a value of type 'int' for argument 'n' but instead found type 'float'`
- (C) `n` is rounded to 3
- (D) It works because `SymInt` accepts floats

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The dispatcher type-checks arguments against the schema.

- (A) No silent conversion.
- (B) Correct.
- (C) No rounding.
- (D) `SymInt` holds integers only.

</details>

**Q28 (multiple — select all that apply).** Which are genuine pitfalls of NumPy-backed custom ops?

- (A) `x.numpy()` fails for CUDA tensors
- (B) SciPy may return float64 for float32 input, so the result should be cast back
- (C) Returning a NumPy array or Python float violates the declared `Tensor` return type
- (D) Forgetting to declare an in-place write lets the compiler reorder or drop the call
- (E) Custom ops cannot be called inside `nn.Module.forward`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: move to CPU or register a CUDA kernel.
- (B) Correct: hence `.to(x.dtype)` in the chapter's code.
- (C) Correct: wrap results with `torch.from_numpy`/`torch.tensor`.
- (D) Correct: the compiler trusts `mutates_args`.
- (E) Wrong: the chapter exported a module calling `demo25::gauss_rbf` in `forward`.

</details>

**Q29 (single).** In current PyTorch 2.x, a notebook cell defining `@torch.library.custom_op("q::two", ...)` is executed twice with different bodies. What happens?

- (A) The second execution raises `RuntimeError: duplicate registration`
- (B) The second definition replaces the first; calls use the new body
- (C) Both bodies run and their results are summed
- (D) The first definition wins silently

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified: after redefining `q::two` from `x * y` to `x + y`, `torch.ops.q.two(2, 3)` returned 5. This is convenient in notebooks but means two libraries using the same name override each other silently.

- (A) That happens with the low-level `Library.define` of an existing schema, not with `custom_op`.
- (B) Correct.
- (C) Nonsense.
- (D) The opposite of what happens.

</details>

**Q30 (single).** What does `mutates_args="unknown"` do?

- (A) Lets PyTorch detect mutations at run time automatically
- (B) Conservatively marks every tensor argument as possibly mutated in the schema
- (C) Marks the op as non-differentiable
- (D) Is not a valid value

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** For `def unk(x: Tensor) -> Tensor` the schema became `(Tensor(a0!) x) -> Tensor`: the pessimistic choice, which prevents optimisations.

- (A) Nothing is detected automatically.
- (B) Correct.
- (C) Unrelated to autograd.
- (D) It is valid.

</details>

**Q31 (multiple — select all that apply).** For an op annotated `-> tuple[Tensor, Tensor]`:

- (A) the schema return is `(Tensor, Tensor)`
- (B) both outputs must be fresh tensors not aliasing any input
- (C) the two outputs must not alias each other
- (D) returning the same tensor object twice is fine
- (E) the fake kernel must return a tuple with two tensors of the right metadata

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: as printed for `demo25::minmax`.
- (B) Correct: the no-alias rule.
- (C) Correct: "or other returns" is part of the error message.
- (D) Wrong: two returns sharing storage alias each other.
- (E) Correct: as in Exercise 25.3.

</details>

**Q32 (single).** Why does `custom_op` restrict arguments to schema types (no arbitrary Python objects)?

- (A) Python objects are slower to pass
- (B) An operator's interface must be expressible in a schema so that calls can be type-checked, traced, serialised in exported programs and called from C++
- (C) Python objects cannot be pickled
- (D) To prevent the use of NumPy inside the body

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Speed is not the reason.
- (B) Correct: exported graphs store op calls with their arguments.
- (C) Many Python objects can be pickled; pickling is not how exported graphs store calls anyway.
- (D) The body can use anything.

</details>

## Part D — Fake kernels (Q33–Q42)

**Q33 (multiple — select all that apply).** A fake kernel for a custom op:

- (A) has the same signature as the operator
- (B) returns tensors with the correct shape, dtype and device
- (C) must not read tensor data
- (D) is executed in eager mode before each real kernel call to validate shapes
- (E) is required for `torch.compile` and `torch.export` to trace the op

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct: plus strides if they matter.
- (C) Correct: there is no data under fake mode.
- (D) Wrong: eager mode never runs it; that is why a buggy fake kernel goes unnoticed without `opcheck`.
- (E) Correct.

</details>

**Q34 (single).** The real kernel returns `np.argmax(x, axis=-1)` as int64 for `x` of shape `(4, 5)`. Which fake kernel is correct?

- (A) `return x.new_empty(x.shape[:-1])`
- (B) `return x.new_empty(x.shape[:-1], dtype=torch.int64)`
- (C) `return torch.empty_like(x, dtype=torch.int64)`
- (D) `return torch.from_numpy(np.argmax(x.numpy(), -1))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Shape `(4,)`, dtype int64.

- (A) Wrong dtype (float32); this exact bug made `opcheck` fail with "Dtypes torch.int64 and torch.float32 are not equal".
- (B) Correct.
- (C) Wrong shape `(4, 5)`.
- (D) Wrong: it reads data (`x.numpy()`), which is impossible for a fake tensor; fake kernels describe outputs, they do not compute them.

</details>

**Q35 (multiple — select all that apply).** What may a fake kernel do?

- (A) Allocate outputs with `x.new_empty(...)`
- (B) Assert assumptions with `torch._check(...)`
- (C) Compute `n = int(x.sum().item())` to size the output
- (D) Do arithmetic on (possibly symbolic) sizes, e.g. `x.shape[1] * degree`
- (E) Call `x.numpy()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: becomes a guard or runtime assertion.
- (C) Wrong: reads data; use `new_dynamic_size()` for data-dependent sizes.
- (D) Correct.
- (E) Wrong: no data to convert.

</details>

**Q36 (single).** How should the fake kernel of a `nonzero`-like op size its output?

- (A) `x.new_empty(x.numel(), dtype=torch.int64)`
- (B) `x.new_empty(torch.library.get_ctx().new_dynamic_size(), dtype=torch.int64)`
- (C) `x.new_empty(0, dtype=torch.int64)`
- (D) It is impossible; such ops cannot be compiled

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** An unbacked symbolic size represents "unknown until run time".

- (A) Claims the wrong size; `opcheck` would flag it.
- (B) Correct: the chapter compiled `x[nonzero_np(x)] * 2` with `fullgraph=True`.
- (C) Claims size zero: wrong.
- (D) Wrong, as shown in the chapter.

</details>

**Q37 (single).** A custom op without a fake kernel is called inside `FakeTensorMode`. What happens?

- (A) The real kernel runs on fake tensors
- (B) `RuntimeError: There was no fake impl registered for <CustomOpDef(...)>. This is necessary for torch.compile/export/fx tracing to work.`
- (C) PyTorch infers the output shape from the input shape
- (D) It returns `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified message.

- (A) Running NumPy code on fake tensors is impossible.
- (B) Correct.
- (C) No inference: output shapes are arbitrary in general.
- (D) No.

</details>

**Q38 (single).** Does eager-mode execution of a custom op call its fake kernel?

- (A) Yes, every time, to validate the output
- (B) Yes, only on the first call
- (C) No; fake kernels run only under fake-tensor tracing (and in tests such as `opcheck`)
- (D) Only if `torch.set_grad_enabled(True)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) No.
- (B) No.
- (C) Correct: hence the value of `opcheck`'s `test_faketensor`.
- (D) Grad mode is unrelated.

</details>

**Q39 (multiple — select all that apply).** A fake kernel returns float32 where the real kernel returns int64. Which consequences follow?

- (A) Eager results are unaffected
- (B) `opcheck` fails in `test_faketensor`
- (C) Code compiled with this op may receive wrong dtype metadata downstream
- (D) `gradcheck` will detect the mismatch
- (E) `opcheck` raises an exception of type `OpCheckError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: eager never runs the fake kernel.
- (B) Correct.
- (C) Correct: the compiler plans with the fake metadata.
- (D) Wrong: `gradcheck` runs eager real kernels and checks numbers, not fake metadata.
- (E) Correct: as in the chapter's demonstration.

</details>

**Q40 (single).** `poly_features(x, degree)` maps `(n, d)` to `(n, d * degree)`. Under `FakeTensorMode`, what is `poly_features(torch.empty(100_000, 16), 4).shape`?

- (A) `(100000, 16)`
- (B) `(100000, 64)`
- (C) `(100000, 20)`
- (D) `(400000, 16)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $16 \times 4 = 64$ columns, computed by the fake kernel without materialising anything.

- (A) Ignores `degree`.
- (B) Correct.
- (C) Adds instead of multiplying.
- (D) Wrong axis.

</details>

**Q41 (multiple — select all that apply).** Under dynamic shapes, which fake-kernel code is problematic?

- (A) `if x.shape[0] > 1000: return x.new_empty(2 * x.shape[0])`
- (B) `return x.new_empty(x.shape[0], 3)`
- (C) `torch._check(x.shape[1] == 3, lambda: "need xyz coordinates")`
- (D) `n = x.shape[0]; return x.new_empty(n * (n - 1) // 2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Problematic: Python control flow on a symbolic size forces a guard/specialisation (or fails for unbacked sizes); different behaviour across the branch is also a sign the shape rule is ill-defined.
- (B) Fine: symbolic arithmetic.
- (C) Fine: the recommended way to state assumptions.
- (D) Fine: symbolic arithmetic on `SymInt` works (pairs of $n$ items).

</details>

**Q42 (multiple — select all that apply).** Which correctly register a fake/meta implementation?

- (A) `@my_op.register_fake` on a function with the op's signature
- (B) `torch.library.register_fake("ns::op")(fn)` for an op defined in C++
- (C) `lib.impl("op", fn, "Meta")` for an op defined with `torch.library.Library`
- (D) `my_op.register_autograd(fn)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: the `CustomOpDef` method.
- (B) Correct: used for `ext25::softplus` and `lj25::energy_forces`.
- (C) Correct: the chapter registered a `Meta` kernel for `lowlvl25::scale_add` and called it on meta tensors.
- (D) Wrong: that registers a gradient formula.

</details>

## Part E — Autograd for custom operators (Q43–Q54)

**Q43 (single).** A custom op has signature `(x: Tensor, w: Tensor, beta: float) -> Tensor`. How many values must its registered `backward` return?

- (A) 1
- (B) 2
- (C) 3
- (D) As many as there are tensors requiring grad

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** One per input, with `None` for `beta` (and for tensors not needing grad).

- (A) Too few.
- (B) Forgets the float.
- (C) Correct.
- (D) The count is fixed by the signature, not by `requires_grad`.

</details>

**Q44 (single).** A custom op has a kernel and a fake kernel but no autograd registration. `y = op(x)` with `x.requires_grad=True`, then `y.sum().backward()`. What happens?

- (A) The gradient is silently zero
- (B) `RuntimeError: Trying to backward through ... but no autograd formula was registered. Please use register_autograd to add one.`
- (C) PyTorch differentiates the NumPy code numerically
- (D) `y.requires_grad` is `False`, so `backward` raises "does not require grad"

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified: `y.requires_grad` was `True` (so the failure is clear) and `backward` raised this message.

- (A) No silent zeros for `custom_op`.
- (B) Correct.
- (C) PyTorch never does finite differences automatically.
- (D) The output is marked as requiring grad precisely so the error can be informative.

</details>

**Q45 (single).** `two(x, y)` (two tensor inputs) registers `lambda ctx, g: g` as backward. Calling backward gives:

- (A) Gradient `g` for both inputs
- (B) `RuntimeError: The backward formula for q.two.default returned an incorrect number of gradients (expected 2, got 1)`
- (C) Gradient for `x` only, `None` for `y`
- (D) A warning only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified message.

- (A) No broadcasting of gradients across inputs.
- (B) Correct.
- (C) Missing gradients are not padded with `None`.
- (D) It is an error.

</details>

**Q46 (multiple — select all that apply).** In `setup_context(ctx, inputs, output)`:

- (A) tensors needed in backward should be saved with `ctx.save_for_backward`
- (B) non-tensor values (floats, ints) can be stored as attributes on `ctx`
- (C) `output` gives access to the forward result, e.g. to save it
- (D) storing tensors as `ctx.x = x` is the recommended way
- (E) `inputs` is the tuple of the operator's arguments

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: enables version-counter checks and avoids leaks.
- (B) Correct: like `ctx.beta = beta`.
- (C) Correct: Worked example 25.1 saved the forces output; Exercise 25.11 saved the solution `E`.
- (D) Wrong: bypasses in-place checks and can create reference cycles.
- (E) Correct.

</details>

**Q47 (multiple — select all that apply).** `j0` and `j1` are custom ops; `j0`'s backward returns `-g * j1(x)` and `j1`'s backward returns `g * (j0(x) - j1(x) / x)`. Which statements are true?

- (A) Second derivatives of `j0` work via `create_graph=True`
- (B) If `j0`'s backward called `scipy.special.j1` on NumPy arrays instead, first derivatives would still be correct
- (C) With that NumPy-based backward, `gradgradcheck` would still pass
- (D) The computed $J_0''$ satisfies $x^2y''+xy'+x^2y=0$ to machine precision
- (E) `j1`'s backward is correct at $x = 0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the backward is made of differentiable ops, so autograd records it.
- (B) Correct: the first derivative's value would be the same.
- (C) Wrong: the backward would be opaque to autograd, so double backward fails.
- (D) Correct: the chapter's ODE residual check printed `True`.
- (E) Wrong: division by zero gives `nan` although $J_1'(0)=1/2$; noted as a pitfall.

</details>

**Q48 (single).** With $J_1(1) \approx 0.4401$, what does `torch.autograd.grad(j0(x).sum(), x)` return at $x = 1$?

- (A) $0.4401$
- (B) $-0.4401$
- (C) $0.7652$
- (D) $-0.7652$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $J_0'(x) = -J_1(x)$, and the chapter printed `J0'` = `-0.4401` at $x=1$.

- (A) Sign error.
- (B) Correct.
- (C) That is $J_0(1)$ itself.
- (D) Negative of $J_0(1)$; not the derivative.

</details>

**Q49 (multiple — select all that apply).** In the `scaled_softplus(x, w, beta)` backward, `w` of shape `(4,)` was broadcast against `x` of shape `(3, 4)`. Which are correct?

- (A) The gradient for `w` must be reduced to shape `(4,)`, e.g. with `sum_to_size(w.shape)`
- (B) `ctx.needs_input_grad[1]` tells whether `w`'s gradient is wanted
- (C) Returning a `(3, 4)` gradient for `w` is fine; autograd reduces it automatically
- (D) `beta` gets `None`
- (E) `gradcheck` must be run in float64 for a reliable result

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: sum over the broadcast dimension.
- (B) Correct.
- (C) Wrong: the custom-op backward must return gradients matching input shapes (shape mismatches raise errors).
- (D) Correct.
- (E) Correct: finite differences need double precision.

</details>

**Q50 (single).** You call `register_autograd` on an op declared with `mutates_args={"x"}`. What happens?

- (A) It works; the mutation is ignored by autograd
- (B) `RuntimeError: Cannot register autograd formula for non-functional operator ... Please create a functional operator and register an autograd formula on that`
- (C) The gradient is computed for the mutated tensor only
- (D) A warning is printed and the registration is ignored

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified: autograd formulas are only supported for functional custom ops.

- (A) No.
- (B) Correct.
- (C) No.
- (D) It is an error.

</details>

**Q51 (single).** In the Bessel example, why is checking $x^2 J_0'' + x J_0' + x^2 J_0 \approx 0$ a useful test?

- (A) It is faster than `gradcheck`
- (B) It validates the first *and* second derivatives produced by the registered autograd formulas against an independent physical law
- (C) It checks the fake kernel
- (D) It replaces the need for `opcheck`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The ODE couples $y$, $y'$ and $y''$, so a wrong backward or double backward would leave a residual.

- (A) Speed is not the point.
- (B) Correct.
- (C) The fake kernel is not exercised by eager autograd.
- (D) `opcheck` tests different things (schema, registrations, fake kernel).

</details>

**Q52 (single).** `sort_np(x)` returns `(values, indices)`. What does `ctx.mark_non_differentiable(idx)` in `setup_context` accomplish?

- (A) It makes `values` non-differentiable
- (B) It tells autograd that the integer indices output has no gradient, so downstream code cannot backpropagate into it
- (C) It frees the indices after the forward
- (D) It is required for `opcheck` to pass

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It applies to the tensor passed (`idx`), not to `values`.
- (B) Correct: integer outputs are not differentiable.
- (C) Memory is unaffected; `idx` is also saved for backward.
- (D) Not a requirement; it is a correctness/clarity measure.

</details>

**Q53 (multiple — select all that apply).** Kepler's equation $E - e\sin E = M$ is solved by Newton iterations inside a custom op. Which statements are true?

- (A) The backward never differentiates through the Newton iterations
- (B) $\partial E/\partial M = 1/(1 - e\cos E)$
- (C) $\partial E/\partial e = \sin E/(1 - e\cos E)$
- (D) The gradient for a scalar `e` broadcast over a vector `M` must be summed to `e`'s shape
- (E) The number of Newton iterations affects the gradient formula

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: implicit differentiation needs only the converged solution.
- (B) Correct: from $g_E\,dE + g_M\,dM = 0$ with $g_E = 1-e\cos E$, $g_M=-1$.
- (C) Correct: $g_e = -\sin E$.
- (D) Correct: `sum_to_size` gives the total derivative.
- (E) Wrong: once converged, the formula is independent of how the root was found.

</details>

**Q54 (multiple — select all that apply).** For the sparse-solve op $x = A^{-1}b$ with loss $L$, let $\lambda = A^{-\top}\partial L/\partial x$. Which are correct?

- (A) $\partial L/\partial b = \lambda$
- (B) $\partial L/\partial A_{kl} = -\lambda_k x_l$
- (C) The backward costs one extra sparse solve regardless of the number of parameters
- (D) The transposed solve can reuse the same op with rows and columns of the index array swapped
- (E) The integer index tensor receives the gradient $\lambda$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: differentiate $Ax=b$: $A\,dx = db - dA\,x$.
- (B) Correct: from the same identity, $dL = \lambda^\top(db - dA\,x)$.
- (C) Correct: the adjoint method's key advantage.
- (D) Correct: `indices.flip(0)`.
- (E) Wrong: integer tensors get `None`.

</details>

## Part F — Testing custom operators (Q55–Q62)

**Q55 (multiple — select all that apply).** Which tests does `torch.library.opcheck` run?

- (A) `test_schema`
- (B) `test_autograd_registration`
- (C) `test_faketensor`
- (D) `test_aot_dispatch_dynamic`
- (E) `test_numerical_gradients`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** The returned dictionary had exactly these four keys, each `'SUCCESS'`.

- (A)–(D) Correct.
- (E) Wrong: numerical gradient checking is `gradcheck`'s job.

</details>

**Q56 (multiple — select all that apply).** Your op passes `opcheck`. What can you still *not* be sure of?

- (A) That the backward formula gives numerically correct gradients
- (B) That the fake kernel is correct for shapes you did not test
- (C) That the op works on devices you did not test
- (D) That the fake kernel matches the real kernel for the sample inputs you gave

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: use `gradcheck`/`gradgradcheck`.
- (B) Correct: `opcheck` only checks the inputs you provide.
- (C) Correct: same reason.
- (D) Wrong: that is exactly what `test_faketensor` verified.

</details>

**Q57 (single).** `gradcheck` on a correct custom op fails with float32 inputs. The most likely reason?

- (A) The backward is wrong
- (B) Finite-difference derivatives in float32 are too inaccurate for gradcheck's tolerances; use float64
- (C) `gradcheck` does not support custom ops
- (D) The fake kernel is missing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not necessarily: the formula may be fine.
- (B) Correct.
- (C) It does; the chapter used it many times.
- (D) Eager `gradcheck` does not use fake kernels.

</details>

**Q58 (single).** What does `opcheck` raise when a test fails?

- (A) `AssertionError`
- (B) `OpCheckError`
- (C) `ValueError`
- (D) Nothing; it returns `'FAILURE'` entries

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter printed `OpCheckError` with a message beginning `opcheck(op, ...): test_faketensor failed with ...`.

- (A), (C) Not the type raised.
- (B) Correct.
- (D) It raises rather than returning failures.

</details>

**Q59 (multiple — select all that apply).** Which belong in a thorough test grid for a C++ custom op?

- (A) Non-contiguous inputs such as `x.t()` or `x[:, ::2]`
- (B) Empty and zero-dimensional tensors
- (C) float64 inputs for `gradcheck`
- (D) Extreme values (e.g. $\pm1000$ for exponentials)
- (E) Only the one shape the model currently uses

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: raw-pointer kernels often assume contiguity.
- (B) Correct: common edge cases.
- (C) Correct.
- (D) Correct: stability bugs (as with naive logsumexp) show up there.
- (E) Wrong: a single shape leaves most bugs undetected.

</details>

**Q60 (single).** An op declared with `mutates_args=()` secretly divides its input in place. Which `opcheck` test fails?

- (A) `test_faketensor`
- (B) `test_schema`
- (C) `test_autograd_registration`
- (D) None; mutations are invisible to `opcheck`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `test_schema` checks that inputs declared read-only are unchanged (Exercise 25.5 and Worked example 25.3).

- (A) Shapes/dtypes were fine.
- (B) Correct.
- (C) Unrelated to mutation.
- (D) Wrong.

</details>

**Q61 (single).** Exercise 25.10's `row_lse` op has a CPU kernel and a fake kernel but no autograd. `opcheck(op, (x[:5],))` with `x` not requiring grad returns:

- (A) All four tests `SUCCESS`
- (B) `test_autograd_registration` fails
- (C) `test_aot_dispatch_dynamic` fails because there is no backward
- (D) An error because ops without autograd cannot be checked

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The autograd test only complains if an input *requires grad* and no formula is registered; with plain inputs everything passed.

- (A) Correct.
- (B) Only with `requires_grad=True` inputs.
- (C) AOT dispatch only needs a backward when gradients are required.
- (D) Wrong.

</details>

**Q62 (single).** A test loop iterates over shapes `[(), (5,), (2, 3)]`, `requires_grad` in `[False, True]` and `a` in `[0.0, -1.5]`, running `gradcheck` only when `requires_grad` is true. How many `gradcheck` calls run?

- (A) 3
- (B) 6
- (C) 12
- (D) 24

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $3 \times 2 \times 2 = 12$ inputs, half with `requires_grad=True`: 6. The chapter printed "12 sample inputs passed opcheck; gradients verified for 6".

- (A) Forgets the two values of `a`.
- (B) Correct.
- (C) Counts all inputs.
- (D) Double counts.

</details>

## Part G — `torch.compile`, `torch.export`, vmap, autocast and device kernels (Q63–Q72)

**Q63 (single).** `torch._dynamo.explain(plain)(torch.ones(4))`, where `plain` calls `scipy.special.j0(x.numpy())` and then does `y * 2 + 1`, reports:

- (A) `graphs=1 graph_breaks=0`
- (B) `graphs=2 graph_breaks=1`
- (C) `graphs=3 graph_breaks=2`
- (D) `graphs=0 graph_breaks=1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dynamo cannot trace the SciPy ufunc, so it splits into a graph before and after the call.

- (A) That is the result for the custom-op version.
- (B) Correct.
- (C) There is only one untraceable call.
- (D) There are graphs around the break.

</details>

**Q64 (multiple — select all that apply).** About `torch.compile(fn, fullgraph=True)`:

- (A) It raises an error if Dynamo would need a graph break
- (B) It succeeds for a function whose only opaque call is a registered custom op with a fake kernel
- (C) It succeeds for a function calling a custom op that has no fake kernel
- (D) It is a useful assertion that your custom ops removed all graph breaks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: `wrapped` compiled with `fullgraph=True`.
- (C) Wrong: tracing fails ("RuntimeError when making fake tensor call" wrapped in a `TorchRuntimeError`).
- (D) Correct.

</details>

**Q65 (multiple — select all that apply).** A module calls `demo25::gauss_rbf` then a `Linear`. After `torch.export.export`:

- (A) the graph contains `demo25.gauss_rbf.default` as a single node
- (B) the graph contains `aten.linear.default`
- (C) the graph contains the `exp` and `pow` calls from inside the custom op's body
- (D) `ep.module()(x)` matches the eager module

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** The call-function targets printed were `['demo25.gauss_rbf.default', 'aten.linear.default']`.

- (A) Correct.
- (B) Correct.
- (C) Wrong: the custom op's body is opaque; that is the purpose of wrapping it.
- (D) Correct: `allclose` printed `True`.

</details>

**Q66 (single).** A colleague loads your saved `.pt2` file with `torch.export.load` in a fresh process and gets an unknown-operator error for `demo25::gauss_rbf`. Fix?

- (A) Re-export with `strict=True`
- (B) Import the Python module that registers the custom op (and its fake kernel) before loading
- (C) Save with `torch.save` instead
- (D) Convert the file to ONNX

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The program stores the operator's name, not its implementation.

- (A) Strictness of tracing is unrelated.
- (B) Correct.
- (C) Pickling an `ExportedProgram` does not include op implementations either, and is unsafe to load.
- (D) The ONNX runtime would also need a custom-op implementation.

</details>

**Q67 (multiple — select all that apply).** A `register_vmap` rule `rule(info, in_dims, *args)`:

- (A) receives `info.batch_size`
- (B) receives the batch dimension of each input, `None` for unbatched inputs
- (C) must return the outputs and their batch dimensions
- (D) must call the op once per batch element in a Python loop
- (E) can move batch dimensions with `movedim` and expand unbatched inputs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct: e.g. `return rowsum(x), 0`.
- (D) Wrong: the point is to avoid such a loop.
- (E) Correct: Exercise 25.7's rule.

</details>

**Q68 (single).** `demo25::mm_fp32` is registered with `register_autocast("demo25::mm_fp32", "cpu", torch.float32)`. Inside `torch.autocast("cpu", dtype=torch.bfloat16)`, what are the output dtypes of `a @ b` (float32 inputs) and `mm_fp32(a.bfloat16(), b.bfloat16())`?

- (A) `float32`, `bfloat16`
- (B) `bfloat16`, `float32`
- (C) `bfloat16`, `bfloat16`
- (D) `float32`, `float32`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter printed `torch.bfloat16 torch.float32`: autocast lowers the built-in matmul to bf16 and raises our op's inputs to fp32.

- (A) Reversed.
- (B) Correct.
- (C) Ignores the registration.
- (D) Ignores autocast for the built-in matmul.

</details>

**Q69 (multiple — select all that apply).** Which statements about custom ops under `torch.compile` are true?

- (A) The compiler cannot fuse neighbouring elementwise ops *into* an opaque custom op's kernel
- (B) `torch.library.triton_op` + `wrap_triton` lets the compiler see the Triton kernel inside the op
- (C) A Python custom op's body is compiled by inductor into C++
- (D) Ops before and after the custom op can still be fused among themselves

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the body is a black box.
- (B) Correct: the purpose of `triton_op`.
- (C) Wrong: the body is called as Python at run time.
- (D) Correct: the rest of the graph is optimised normally.

</details>

**Q70 (multiple — select all that apply).** `register_kernel("cuda")` on a `custom_op`:

- (A) provides a CUDA-specific implementation of the op
- (B) lets a CPU NumPy implementation and a GPU implementation coexist under one operator
- (C) is needed because NumPy cannot operate on CUDA tensors
- (D) replaces the fake kernel

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: dispatch picks by device.
- (C) Correct: a typical motivation.
- (D) Wrong: the fake kernel is still needed for tracing.

</details>

**Q71 (single).** A custom op has no `register_vmap` rule. What does `torch.vmap(op)(x)` do in current PyTorch 2.x?

- (A) Raises an error asking for a vmap rule
- (B) Falls back to calling the op once per batch element, with a "performance drop because we have not yet implemented the batching rule" warning
- (C) Silently returns wrong results
- (D) Calls the op once on the full batch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified: the result was correct and the warning mentioned the missing batching rule.

- (A) Not in current versions.
- (B) Correct.
- (C) The fallback is correct, just slow.
- (D) That is what a good vmap rule achieves.

</details>

**Q72 (multiple — select all that apply).** About the in-place EMA op `demo25::ema_(avg, new, decay) -> ()` used inside a compiled training step:

- (A) Declaring `mutates_args={"avg"}` prevents the compiler from dropping the call although nothing uses its return value
- (B) It needs no fake kernel because it returns nothing
- (C) Its schema contains `Tensor(a0!) avg`
- (D) The compiled training run produced the same EMA as eager mode
- (E) `register_autograd` should be added so gradients flow into `avg`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: a declared side effect is kept and ordered.
- (B) Correct: `opcheck` passed without one.
- (C) Correct.
- (D) Correct: "compiled == eager: True".
- (E) Wrong: autograd formulas cannot be registered on mutating ops, and an EMA buffer does not need gradients.

</details>

## Part H — `torch.library.Library` and the schema language (Q73–Q79)

**Q73 (single).** In a schema, what does `Tensor(a!) out` mean?

- (A) `out` is optional
- (B) `out` belongs to alias set `a` and is written to in place
- (C) `out` is a view of another argument but never written
- (D) `out` is an output-only argument that is freshly allocated

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The `!` marks mutation; `(a)` names the alias set.

- (A) Optional is `Tensor?`.
- (B) Correct.
- (C) That would be `Tensor(a)` without `!`.
- (D) Fresh outputs appear only in the return type.

</details>

**Q74 (single).** What does `Tensor? w` mean?

- (A) `w` may be `None`
- (B) `w` is a list of tensors
- (C) `w` is mutated
- (D) `w` is a scalar

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** It corresponds to `Optional[Tensor]`.

- (A) Correct.
- (B) That is `Tensor[]`.
- (C) That is `Tensor(a!)`.
- (D) That is `Scalar`.

</details>

**Q75 (multiple — select all that apply).** Which are valid `torch.library.Library` kinds, with the correct meaning?

- (A) `"DEF"`: create a namespace and define operators in it
- (B) `"IMPL"`: add kernels to operators of an existing namespace
- (C) `"FRAGMENT"`: define more operators in a namespace that already exists
- (D) `"AUTOGRAD"`: register only backward formulas

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct.
- (D) Wrong: there is no such kind; autograd kernels are registered with `impl(..., "Autograd")` or `register_autograd`.

</details>

**Q76 (single).** A helper function creates `lib = torch.library.Library("gcns", "DEF")`, defines and implements `f`, and returns without storing `lib`. After garbage collection, `torch.ops.gcns.f(x)` raises:

- (A) Nothing; registrations are permanent
- (B) `AttributeError`: the namespace no longer has `f`, because the `Library` object unregistered it when it was collected
- (C) `RuntimeError: kernel not found for CPU`
- (D) A segmentation fault

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified: `'_OpNamespace' 'gcns' object has no attribute 'f'`. Keep `Library` objects at module level.

- (A) Wrong for `Library` objects.
- (B) Correct.
- (C) The op itself is gone, not just a kernel.
- (D) No.

</details>

**Q77 (multiple — select all that apply).** `lowlvl25::scale_add` has only a `CPU` kernel (written with torch ops) and no autograd registration. Backpropagating through it:

- (A) emits a warning that "an autograd kernel was not registered to the Autograd key(s)"
- (B) happened to give correct gradients in the chapter because the Python kernel used differentiable torch operators
- (C) would give missing or wrong gradients if the kernel were NumPy or C++
- (D) is the recommended way to get gradients for low-level ops

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: a deprecation warning.
- (B) Correct: the inner `torch.add` was recorded.
- (C) Correct: opaque kernels leave autograd nothing to record.
- (D) Wrong: register an autograd formula explicitly (or a `CompositeImplicitAutograd` kernel).

</details>

**Q78 (single).** `cube` is registered as `CompositeImplicitAutograd` with `lambda x: x * x * x`. For `a = torch.tensor([2.0], requires_grad=True)`, what is `a.grad` after `torch.ops.lowlvl25.cube(a).backward()`?

- (A) `tensor([8.])`
- (B) `tensor([12.])`
- (C) `tensor([6.])`
- (D) `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $d(x^3)/dx = 3x^2 = 12$ at $x=2$.

- (A) That is $x^3$.
- (B) Correct.
- (C) That is $3x$.
- (D) The composite is differentiable automatically.

</details>

**Q79 (multiple — select all that apply).** About the overload `scale_add.out(Tensor x, Tensor y, *, float alpha=1.0, Tensor(a!) out) -> Tensor(a!)`:

- (A) It writes the result into a caller-provided buffer
- (B) It returns the same tensor it wrote into
- (C) `alpha` and `out` are keyword-only arguments
- (D) It is called as `torch.ops.lowlvl25.scale_add.out(...)`
- (E) Its overload name is `default`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: the `out=` convention.
- (B) Correct: the return aliases `out` (`Tensor(a!)`).
- (C) Correct: they follow `*`.
- (D) Correct.
- (E) Wrong: its overload name is `out`; `overloads()` printed `['default', 'out']`.

</details>

## Part I — C++ extensions (Q80–Q89)

**Q80 (single).** What optimisation flag does `torch.utils.cpp_extension.load_inline` pass to the C++ compiler by default (no `extra_cflags`)?

- (A) `-O3`
- (B) `-O2`
- (C) None, so GCC/Clang compile at `-O0`
- (D) `-Ofast -march=native`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The verbose build line contained `-std=c++20` but no `-O` flag. Always pass `extra_cflags=["-O3"]`.

- (A), (B), (D) Not added by default.
- (C) Correct.

</details>

**Q81 (single).** A C++ kernel executes `TORCH_CHECK(x.dim() == 2, "expected a 2-D (n, d) tensor, got ", x.dim(), " dims")` with a 1-D input. In Python you get:

- (A) A segmentation fault
- (B) `RuntimeError` with the message `... expected a 2-D (n, d) tensor, got 1 dims`
- (C) `AssertionError`
- (D) A wrong result

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `TORCH_CHECK` throws a C++ exception translated to `RuntimeError`, concatenating its message arguments.

- (A) That is what *unchecked* bad input may cause.
- (B) Correct.
- (C) Not the Python type.
- (D) The check stops execution.

</details>

**Q82 (single).** A kernel uses `AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "pairwise_sq_dist", ...)` and is called with an `int64` tensor. What happens?

- (A) The input is converted to float automatically
- (B) `RuntimeError: "pairwise_sq_dist" not implemented for 'Long'`
- (C) The kernel runs with `scalar_t = int64_t`
- (D) It returns an empty tensor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The macro only instantiates `float` and `double`.

- (A) No conversion.
- (B) Correct.
- (C) Integer types need `AT_DISPATCH_ALL_TYPES` or similar.
- (D) No.

</details>

**Q83 (multiple — select all that apply).** Accessors versus raw pointers in C++ kernels:

- (A) `x.accessor<scalar_t, 2>()` indexes with strides, so non-contiguous inputs are handled correctly
- (B) `x.data_ptr<scalar_t>()` with manual `i * cols + j` indexing requires a contiguous tensor
- (C) The template argument of `accessor` must match the tensor's dtype and number of dimensions
- (D) Raw pointers automatically follow strides
- (E) Calling `.contiguous()` on an already contiguous tensor returns it without copying

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: the chapter's transposed input worked.
- (B) Correct: hence `auto xc = x.contiguous()`.
- (C) Correct: mismatches raise errors.
- (D) Wrong: a pointer is just an address.
- (E) Correct: it is a no-op in that case.

</details>

**Q84 (single).** Which way of exposing a C++ kernel works with `torch.compile` (no graph break) and `torch.export`?

- (A) A pybind11 function from `load_inline(..., functions=[...])`
- (B) A `TORCH_LIBRARY` operator plus a Python `register_fake`
- (C) A `ctypes` call without registration
- (D) A Python wrapper calling the pybind11 function inside `torch.no_grad()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dispatcher-registered ops with fake kernels are traceable nodes.

- (A) Opaque Python function: graph break, not exportable.
- (B) Correct: `ext25::softplus` exported as one node and compiled with `fullgraph=True`.
- (C) Same problem as (A), unless wrapped in a `custom_op`.
- (D) `no_grad` does not change traceability.

</details>

**Q85 (multiple — select all that apply).** `load_inline(name=..., cpp_sources=src, is_python_module=False)`:

- (A) loads the shared library so that its `TORCH_LIBRARY` static registrations run
- (B) returns no Python module with bound functions
- (C) makes the op available as `torch.ops.<ns>.<name>`
- (D) requires a `PYBIND11_MODULE` block in the source

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: there are no pybind functions to return.
- (C) Correct.
- (D) Wrong: no pybind module is needed (or generated).

</details>

**Q86 (multiple — select all that apply).** A schema `softplus(Tensor x, float beta) -> Tensor` is implemented by a C++ function. Which C++ parameter types match?

- (A) `const at::Tensor& x`
- (B) `double beta`
- (C) `float beta`
- (D) Return type `at::Tensor`
- (E) `int64_t` for a schema `int`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct.
- (B) Correct: schema `float` is a C++ `double`.
- (C) Wrong: `float` (32-bit) does not match; registration fails at compile or load time.
- (D) Correct.
- (E) Correct: schema `int` is `int64_t`.

</details>

**Q87 (multiple — select all that apply).** Which are real pitfalls of C++ extensions?

- (A) An extension compiled for one PyTorch version may fail to import under another with `undefined symbol` errors
- (B) `torch::empty` leaves memory uninitialised, so every output element must be written
- (C) Two `load_inline` extensions with the same `name` overwrite each other's cached build
- (D) `at::parallel_for` ignores `torch.set_num_threads`
- (E) `at::parallel_for` inside many DataLoader workers can oversubscribe cores

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: ABI instability.
- (B) Correct.
- (C) Correct: the cache is keyed by name.
- (D) Wrong: it uses PyTorch's intra-op thread pool, which respects `set_num_threads`.
- (E) Correct.

</details>

**Q88 (single).** Why install an extension package with `pip install --no-build-isolation -e .`?

- (A) It makes the build faster by skipping tests
- (B) It builds against the PyTorch already installed in your environment instead of a possibly different one downloaded into an isolated build environment
- (C) It disables compiler optimisations for debugging
- (D) It allows installing without a compiler

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A binary built against a different torch fails to load.

- (A) Unrelated to tests.
- (B) Correct.
- (C) Unrelated to optimisation flags.
- (D) A compiler is still needed.

</details>

**Q89 (single).** The chapter's scalar C++ softplus loop (`-O3`) was several times slower than `torch.nn.functional.softplus` on one thread. Why?

- (A) The C++ extension ran in debug mode despite `-O3`
- (B) ATen's kernel uses SIMD vector math (many floats per instruction), while the loop calls scalar `exp`/`log1p` per element
- (C) The extension copies data to Python and back
- (D) `at::parallel_for` adds a large overhead per element

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Vectorised transcendental functions dominate the difference.

- (A) `-O3` was passed.
- (B) Correct.
- (C) No copies: the kernel works on tensor memory directly.
- (D) Chunks of 2048 elements make scheduling overhead negligible.

</details>

## Part J — CUDA kernels (Q90–Q95)

**Q90 (single).** A 1-D kernel uses 256 threads per block for $n = 257$ elements with the ceil-division launch rule. How many blocks are launched and how many threads are idle?

- (A) 1 block, 1 idle thread
- (B) 2 blocks, 255 idle threads
- (C) 2 blocks, 1 idle thread
- (D) 257 blocks, 0 idle threads

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\lceil 257/256\rceil = 2$ blocks = 512 threads; $512 - 257 = 255$ idle (masked by `i < n`).

- (A) One block covers only 256 elements.
- (B) Correct (the chapter's simulation printed exactly this).
- (C) Miscounts idle threads.
- (D) Confuses blocks with elements.

</details>

**Q91 (single).** A warp of 32 threads reads float32 values from a row-major $1024\times1024$ matrix. Thread $t$ reads `A[t, 7]`. How many distinct 128-byte segments are touched?

- (A) 1
- (B) 4
- (C) 32
- (D) 1024

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Consecutive threads are 4096 bytes apart, so each hits its own segment. Reading `A[5, t]` instead touches exactly 1 segment (128 contiguous bytes).

- (A) That is the coalesced row access.
- (B) Would need 32 bytes per segment; wrong.
- (C) Correct.
- (D) Only 32 addresses are read.

</details>

**Q92 (multiple — select all that apply).** Which are necessary for a correct CUDA extension kernel in PyTorch?

- (A) Launching on `at::cuda::getCurrentCUDAStream()`
- (B) Checking launch errors (e.g. `C10_CUDA_KERNEL_LAUNCH_CHECK()`)
- (C) `__syncthreads()` between steps of a shared-memory reduction
- (D) 64-bit index arithmetic for tensors with more than $2^{31}$ elements
- (E) `cudaDeviceSynchronize()` after every launch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: otherwise it races with PyTorch work on other streams.
- (B) Correct: launch failures would otherwise surface later.
- (C) Correct: threads read values written by other threads.
- (D) Correct: 32-bit `int` overflows.
- (E) Wrong: unnecessary and slow; stream ordering already guarantees correctness.

</details>

**Q93 (multiple — select all that apply).** A grid-stride loop `for (i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x)`:

- (A) covers all $n$ elements for any grid size
- (B) lets you cap the number of blocks (e.g. 65535) for very large $n$
- (C) visits some elements twice when $n$ is not a multiple of the block size
- (D) keeps accesses coalesced when consecutive threads handle consecutive `i`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: verified by simulation, including a deliberately tiny 4-block grid.
- (B) Correct.
- (C) Wrong: every element is visited exactly once.
- (D) Correct.

</details>

**Q94 (single).** Users report "no kernel image is available for execution on the device" when importing your CUDA wheel. The most likely cause?

- (A) The tensor is on the CPU
- (B) The wheel was not compiled for the user's GPU architecture (`TORCH_CUDA_ARCH_LIST` missed it)
- (C) The kernel has a race condition
- (D) The user's PyTorch is a CPU build

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That would trigger your `TORCH_CHECK` instead.
- (B) Correct.
- (C) Races give wrong results, not this message.
- (D) A CPU build would fail differently (no CUDA at all).

</details>

**Q95 (single).** An out-of-bounds write in your CUDA kernel is reported at an unrelated later line. Best first step?

- (A) Add `print` statements in Python
- (B) Rerun with `CUDA_LAUNCH_BLOCKING=1` (and/or `compute-sanitizer`) to make errors surface at the faulting launch
- (C) Increase the block size
- (D) Switch to float64

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Kernel launches are asynchronous; blocking mode synchronises after every launch.

- (A) Python prints do not change the asynchrony.
- (B) Correct.
- (C) Changes geometry, not error reporting.
- (D) Irrelevant.

</details>

## Part K — Triton, fusion and performance (Q96–Q100)

**Q96 (single).** In the fused-softmax Triton kernel, why is the masked load written with `other=-float("inf")`?

- (A) To make padded columns contribute $e^{-\infty} = 0$ to the row sum and never be the maximum
- (B) To trigger an error for padded columns
- (C) Because Triton requires `other` to be negative
- (D) To initialise the output buffer

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** With a 1024-wide block for 781 columns, padded slots must not affect max or sum.

- (A) Correct.
- (B) No error is raised.
- (C) `other` can be any value; in the matmul emulator it is 0.
- (D) The output is written by `tl.store`.

</details>

**Q97 (multiple — select all that apply).** Which belong to Triton's programming model?

- (A) `tl.program_id(axis)` identifies the program instance (block) being executed
- (B) `tl.arange(0, BLOCK)` creates a vector of offsets; `BLOCK` must be a `tl.constexpr` power of two
- (C) Masks on `tl.load`/`tl.store` replace per-thread `if (i < n)` checks
- (D) You index individual threads with `threadIdx.x`
- (E) `@triton.autotune` can search over block sizes and `num_warps`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: that is CUDA; Triton programs operate on blocks, threads are implicit.
- (E) Correct.

</details>

**Q98 (single).** A Triton-style tiled matmul computes $C = AB$ with $A$ of shape $37\times29$, $B$ of shape $29\times45$, tiles `BM = BN = 16`, `BK = 8`. What is the grid, and how many K-steps does each program take?

- (A) Grid $(3, 3)$, 4 K-steps
- (B) Grid $(2, 3)$, 3 K-steps
- (C) Grid $(3, 3)$, 3 K-steps
- (D) Grid $(37, 45)$, 29 K-steps

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\lceil 37/16\rceil = 3$, $\lceil 45/16\rceil = 3$, $\lceil 29/8\rceil = 4$ (the last K-tile is partially masked with zeros).

- (A) Correct.
- (B) Floors instead of ceilings.
- (C) Floors the K dimension.
- (D) That is one program per output element.

</details>

**Q99 (multiple — select all that apply).** For `y = torch.relu(x * 2.0 + 1.0)` on $10^6$ float32 elements, a dispatch-mode traffic counter reported 24 MB moved in eager mode. Which statements are correct?

- (A) An ideal fused kernel moves 8 MB (read `x` once, write `y` once)
- (B) For memory-bound kernels, run time scales roughly with bytes moved, so fusion promises up to about 3× here
- (C) `torch.compile` performs this fusion automatically
- (D) The scalars `2.0` and `1.0` account for most of the traffic
- (E) Each of the three eager ops reads 4 MB and writes 4 MB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: $2 \times 4$ MB.
- (B) Correct: $24/8 = 3$.
- (C) Correct: inductor fuses elementwise chains.
- (D) Wrong: they are Python numbers, a few bytes.
- (E) Correct: as printed per op.

</details>

**Q100 (single).** For tensors of 8 elements, a plain function and a Python custom op both took about 15 µs per call, while the arithmetic itself takes nanoseconds. What is the main lesson?

- (A) Custom ops are as fast as C++ for everything
- (B) For tiny tensors the fixed per-call overhead dominates; batch work into larger tensors, compile, or use CUDA graphs rather than optimising the kernel
- (C) The measurement must be wrong because arithmetic is faster
- (D) Use float64 to reduce overhead

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Overhead-bound workloads need fewer, larger calls, not faster kernels.

- (A) The measurement says nothing about large or compute-heavy kernels.
- (B) Correct.
- (C) The measurement is right: per-call costs are microseconds.
- (D) Dtype does not change per-call overhead.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can design, register, test and ship custom operators and kernels. |
| 75–89 | Strong: revisit the parts where you missed questions, especially fake kernels and testing. |
| 60–74 | Working knowledge: redo the chapter's code tutorials and Exercises 25.3–25.9. |
| below 60 | Re-read Sections 25.2–25.7 and run every example yourself before moving on. |

Back to [Chapter 25](../chapters/25-custom-ops-extensions.md).
