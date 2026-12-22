# Chapter 5 quiz — Autograd II: higher-order derivatives, torch.func and custom gradients

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 5](../chapters/05-autograd-advanced.md), grouped by concept. "Single" questions have exactly one correct option; "multiple — select all that apply" questions have one or more. Answer before opening the explanation; each explanation discusses every option. All outputs quoted in the answers were produced by running the code with PyTorch 2.x on CPU.

---

## Part A — Higher-order derivatives (Q1–Q10)

**Q1 (single).** What does `create_graph=True` do in `torch.autograd.grad`?

- (A) It rebuilds the forward graph after it was freed.
- (B) It records the operations of the backward pass, so the returned gradients have a `grad_fn` and can be differentiated again.
- (C) It creates a graph visualization.
- (D) It is required for any gradient of a non-scalar output.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The forward graph is kept (retained), not rebuilt.
* (B) Correct: the gradient becomes an ordinary differentiable tensor.
* (C) No visualization is involved.
* (D) Non-scalar outputs need `grad_outputs`, not `create_graph`.

</details>

**Q2 (single).** For $f(x)=x^3$ at $x=2$, three nested `autograd.grad` calls (the first two with `create_graph=True`) print:

- (A) `12.0 12.0 6.0`
- (B) `8.0 12.0 12.0`
- (C) `12.0 6.0 0.0`
- (D) `6.0 12.0 12.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) $f'=3x^2=12$, $f''=6x=12$, $f'''=6$.
* (B) $8$ is $f(2)$, not a derivative.
* (C) Wrong second derivative.
* (D) Order reversed.

</details>

**Q3 (multiple — select all that apply).** Which statements about Hessian–vector products via double backward are true?

- (A) $H\mathbf v=\nabla(\nabla f\cdot\mathbf v)$.
- (B) They cost about two gradient evaluations.
- (C) They require forming the full Hessian first.
- (D) The first gradient must be computed with `create_graph=True`.
- (E) They are only valid for convex functions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True: differentiate the scalar $\mathbf g\cdot\mathbf v$ with $\mathbf v$ held constant.
* (B) True: one backward with graph recording, one more backward.
* (C) False: that is the point — no $n\times n$ matrix.
* (D) True: otherwise $\mathbf g$ is a constant.
* (E) False: valid for any twice-differentiable function.

</details>

**Q4 (single).** A WGAN-GP critic computes `gx = torch.autograd.grad(D(x).sum(), x)[0]` **without** `create_graph=True`, then adds `((gx.norm(dim=1) - 1) ** 2).mean()` to the loss. What happens?

- (A) Works as intended.
- (B) The penalty is a constant to autograd: it contributes nothing to the critic's parameter gradients.
- (C) It raises immediately at the `grad` call.
- (D) The penalty doubles the gradient.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The penalty depends on the critic's parameters only through `gx`, which was computed without recording.
* (B) Correct: `gx.requires_grad` is `False` (the chapter printed it). If the penalty were the only loss term, `backward` would raise "element 0 of tensors does not require grad".
* (C) The `grad` call itself is valid.
* (D) It has no effect at all on parameters.

</details>

**Q5 (multiple — select all that apply).** Which of these require `create_graph=True` somewhere?

- (A) Force-matching loss for an interatomic potential ($\mathbf F=-\nabla_{\mathbf r}E_\theta$ inside the loss).
- (B) A physics-informed loss containing $\partial u/\partial x$.
- (C) Logging the gradient norm after `backward()`.
- (D) MAML-style meta-learning through an inner gradient step.
- (E) A Hessian–vector product by double backward.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

* (A), (B), (D) A gradient appears inside something that is differentiated again with respect to the parameters.
* (C) Logging reads numbers; no second differentiation.
* (E) The inner gradient must be differentiable.

</details>

**Q6 (single).** Why does PyTorch warn when you call `loss.backward(create_graph=True)` on parameters?

- (A) It is not supported for parameters.
- (B) It creates a reference cycle between parameters and their `.grad` (which now has a `grad_fn`), which can leak memory.
- (C) It doubles the learning rate.
- (D) It disables `retain_graph`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It is supported; it just has side effects.
* (B) Correct (verified: the warning mentions a reference cycle, and `p.grad.grad_fn` is a `CopyBackwards` node). Prefer `autograd.grad(..., create_graph=True)` for inner derivatives.
* (C) Learning rates are unaffected.
* (D) `create_graph=True` implies retaining the graph.

</details>

**Q7 (single).** `(g,) = autograd.grad(f(x), x, create_graph=True)`. What is the default `retain_graph` for this call?

- (A) `False`
- (B) `True` (it defaults to the value of `create_graph`)
- (C) `None`, which raises
- (D) Depends on the device

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is the default only when `create_graph=False`.
* (B) Correct: the backward graph references forward tensors, so the forward graph must stay.
* (C), (D) Neither.

</details>

**Q8 (multiple — select all that apply).** Which conditions are needed to take a second derivative through an operation?

- (A) Its backward formula must be implemented with differentiable operations.
- (B) The tensor must be float64.
- (C) The operation's backward must not be marked `once_differentiable`.
- (D) The first derivative must be computed with `create_graph=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) True for every built-in operation with double-backward support.
* (B) Precision is irrelevant to support (it matters for `gradcheck` only).
* (C) `once_differentiable` deliberately blocks it.
* (D) Otherwise the gradient has no graph.

</details>

**Q9 (single).** Hessian of $f(\mathbf x)=\tfrac12\mathbf x^\top A\mathbf x-\mathbf b^\top\mathbf x+\sum_i\cos x_i$ with symmetric $A$ is:

- (A) $A$
- (B) $A-\operatorname{diag}(\cos\mathbf x)$
- (C) $A+\operatorname{diag}(\sin\mathbf x)$
- (D) $A-\operatorname{diag}(\sin\mathbf x)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Ignores the cosine term.
* (B) $\frac{d^2}{dx^2}\cos x=-\cos x$ on the diagonal; the chapter's double-backward HVP matched it.
* (C), (D) Wrong second derivative of $\cos$.

</details>

**Q10 (multiple — select all that apply).** In the gradient-penalty example, why must `x` itself have `requires_grad=True`?

- (A) We differentiate the output with respect to `x`.
- (B) Otherwise `autograd.grad(out, x)` raises because `x` is not part of the graph.
- (C) To make `W` a leaf.
- (D) Because `create_graph=True` requires all inputs to require grad.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

* (A), (B) True: inputs to differentiate with respect to must be in the graph.
* (C) `W` is a leaf regardless.
* (D) Only the tensors you differentiate with respect to (and the parameters you later train) matter.

</details>

---

## Part B — `torch.autograd.functional` (Q11–Q18)

**Q11 (single).** For `f` mapping shape `(2, 3)` to shape `(4,)`, `torch.autograd.functional.jacobian(f, x)` has shape:

- (A) `(2, 3, 4)`
- (B) `(4, 2, 3)`
- (C) `(4, 6)`
- (D) `(6, 4)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Input dimensions do not come first.
* (B) Output dims, then input dims (Exercise 5.2 printed `torch.Size([4, 2, 3])`).
* (C), (D) The input is not flattened for you.

</details>

**Q12 (multiple — select all that apply).** Which are true for `torch.autograd.functional.jacobian`?

- (A) With a tuple of inputs it returns a tuple of Jacobians.
- (B) `vectorize=True` batches the backward passes with `vmap`.
- (C) `strategy="forward-mode"` requires `vectorize=True`.
- (D) It needs the inputs to have `requires_grad=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) True (verified: two inputs → tuple of length 2).
* (B) True.
* (C) True: the forward-mode strategy is implemented through vectorization.
* (D) False: it takes care of that internally.

</details>

**Q13 (single).** `torch.autograd.functional.hvp(f, x, v)` returns:

- (A) $H\mathbf v$ only
- (B) a tuple $(f(\mathbf x), H\mathbf v)$
- (C) the full Hessian
- (D) $(\nabla f, H\mathbf v)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The function value comes first.
* (B) Like `vjp` and `jvp`, it returns `(output, product)`.
* (C) That is `hessian`.
* (D) The gradient is not returned.

</details>

**Q14 (single).** With $f(\mathbf x)=(x_0x_1x_2,\ \sin x_0+x_2^2)$ at $(1,2,3)$, `vjp(f, x, torch.tensor([1., 0.]))[1]` is:

- (A) `tensor([6., 3., 2.])`
- (B) `tensor([0.5403, 0., 6.])`
- (C) `tensor([2., 6.])`
- (D) `tensor([6., 0.5403])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) $\mathbf e_0^\top J$ is the first row: $(x_1x_2,x_0x_2,x_0x_1)=(6,3,2)$.
* (B) That is the second row.
* (C) That is $J\mathbf e_2$, the third column.
* (D) That is the first column $J\mathbf e_0$.

</details>

**Q15 (multiple — select all that apply).** How does `torch.autograd.functional.jvp` compute $J\mathbf v$ (with default settings)?

- (A) With the "double-vjp" trick, using two reverse passes.
- (B) With finite differences.
- (C) It costs more than one VJP.
- (D) It needs a custom function to work.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

* (A) True: the map $\mathbf u\mapsto J^\top\mathbf u$ (one VJP) is linear in $\mathbf u$, and its own VJP with cotangent $\mathbf v$ is $(J^\top)^\top\mathbf v=J\mathbf v$. So two reverse passes give a forward-mode product.
* (B) No finite differences.
* (C) True: two backward passes. True forward mode (`torch.func.jvp`) is cheaper.
* (D) It works on any differentiable function.

</details>

**Q16 (single).** Hessian of $\sum_i x_i^3+x_0x_1$ at $(1,2,3)$:

- (A) `diag(6, 12, 18)`
- (B) `diag(6, 12, 18)` plus 1 in the (0,1) and (1,0) entries
- (C) `diag(3, 12, 27)` plus 1 off-diagonal
- (D) `diag(1, 2, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Misses the mixed term $x_0x_1$.
* (B) $\partial^2 x_i^3=6x_i$; $\partial^2(x_0x_1)/\partial x_0\partial x_1=1$ (printed in the chapter).
* (C) Those are $3x_i^2$, first derivatives.
* (D) Unrelated.

</details>

**Q17 (multiple — select all that apply).** When is `torch.autograd.functional` a reasonable choice over `torch.func`?

- (A) When you need Jacobians of functions that use operators lacking batching rules.
- (B) For quick, small computations in existing autograd-based code.
- (C) When you need to compose with `vmap` many times efficiently.
- (D) When the function calls `.backward()` internally.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

* (A), (B) It runs on the ordinary autograd engine with plain loops (or optional vectorization).
* (C) That is `torch.func`'s strength.
* (D) Neither API supports a function that calls `.backward()` itself.

</details>

**Q18 (single).** `jacobian(f, x, create_graph=True)` is useful when:

- (A) the Jacobian will itself be differentiated (e.g. a Jacobian penalty in the loss);
- (B) you want a faster Jacobian;
- (C) `f` is not differentiable;
- (D) `x` is an integer tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Same logic as gradient penalties: the result must carry a graph.
* (B) It is slower and uses more memory.
* (C) Nothing helps a non-differentiable function.
* (D) Integers cannot be differentiated.

</details>

---

## Part C — Forward-mode AD (Q19–Q26)

**Q19 (single).** Forward-mode AD is based on arithmetic with:

- (A) complex numbers $a+bi$, $i^2=-1$
- (B) dual numbers $a+b\varepsilon$, $\varepsilon^2=0$
- (C) quaternions
- (D) interval arithmetic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The complex-step method is related but uses $i^2=-1$ and is not what PyTorch uses.
* (B) $f(a+b\varepsilon)=f(a)+f'(a)b\varepsilon$ exactly.
* (C), (D) Unrelated.

</details>

**Q20 (multiple — select all that apply).** Which are true of forward mode?

- (A) One pass gives one column $J\mathbf v$ of the Jacobian.
- (B) It must store all intermediate activations for a later pass.
- (C) It is efficient when there are few inputs and many outputs.
- (D) It can be combined with reverse mode to compute Hessian–vector products ("forward-over-reverse").

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) True.
* (B) False: tangents are consumed as they are produced; there is no backward pass.
* (C) True.
* (D) True: `jvp(grad(f))`.

</details>

**Q21 (single).** What happens if you call `fwAD.make_dual(x, t)` outside a `with fwAD.dual_level():` block?

- (A) It works and creates a dual tensor.
- (B) RuntimeError: no forward AD level exists.
- (C) It returns `x` unchanged.
- (D) It silently computes a VJP.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) A dual level must be active (verified: "Trying to create a dual Tensor for forward AD but no level exists").
* (C), (D) It raises.

</details>

**Q22 (single).** With `dual_x = make_dual(x, e0)` for `x = (1, 2, 3)` and $f$ from Q14, `unpack_dual(f(dual_x))` gives tangent:

- (A) `tensor([6.0000, 0.5403])`
- (B) `tensor([6., 3., 2.])`
- (C) `tensor([2., 6.])`
- (D) `tensor([1., 0.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) The first column $J\mathbf e_0=(x_1x_2,\cos x_0)=(6,0.5403)$.
* (B) First row (reverse mode with $\mathbf e_0$).
* (C) Third column.
* (D) Unrelated.

</details>

**Q23 (multiple — select all that apply).** Which problems are naturally suited to forward mode?

- (A) Sensitivity of a 10⁶-point temperature field to one conductivity parameter.
- (B) Gradient of a scalar loss with respect to 10⁸ network weights.
- (C) Jacobian–vector products in a Newton–Krylov solver.
- (D) Directional derivative of a function along a given direction.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) One input, many outputs: one forward pass.
* (B) Many inputs, one output: reverse mode.
* (C), (D) Each needs exactly one $J\mathbf v$.

</details>

**Q24 (single).** An operator without a forward-mode formula, used inside a dual level, will:

- (A) silently return zero tangents;
- (B) raise an error mentioning forward AD not being implemented;
- (C) fall back to finite differences;
- (D) switch to reverse mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) PyTorch does not silently produce wrong derivatives.
* (B) Correct; custom functions add support with a `jvp` method.
* (C), (D) No automatic fallback.

</details>

**Q25 (multiple — select all that apply).** A non-dual tensor `c` is used together with a dual tensor inside a dual level. Which are true?

- (A) It is allowed.
- (B) Its tangent is treated as zero.
- (C) It raises a type error.
- (D) The result is a dual tensor if any input was dual.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Constants mix freely; like `requires_grad=False` tensors in reverse mode.
* (C) No error.

</details>

**Q26 (single).** Why is forward-over-reverse the default construction of `torch.func.hessian`?

- (A) It is the only one that works.
- (B) The Hessian of a scalar has as many rows as columns, and forward-over-reverse avoids storing a second backward graph, typically making it fastest.
- (C) Reverse-over-reverse gives wrong answers.
- (D) It avoids computing gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `jacrev(jacrev(f))` also works.
* (B) Correct: `hessian = jacfwd(jacrev(f))`.
* (C) It gives the same answer.
* (D) The inner `jacrev` computes the gradient.

</details>

---

## Part D — `torch.func.grad` and friends (Q27–Q35)

**Q27 (single).** `torch.func.grad(f)(x)` where `f(x)` returns a tensor of shape `(1,)` (not 0-d). What happens?

- (A) It works like `backward()` on a one-element tensor.
- (B) RuntimeError: Expected f(*args) to return a scalar Tensor, got tensor with 1 dims.
- (C) It returns a Jacobian of shape `(1, n)`.
- (D) It squeezes automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `grad` is stricter than `backward()` (verified).
* (B) Correct; the message suggests `vjp` or `jacrev`.
* (C) That would be `jacrev`.
* (D) No automatic squeeze.

</details>

**Q28 (multiple — select all that apply).** Which statements about `torch.func.grad` are true?

- (A) Inputs do not need `requires_grad=True`.
- (B) It does not read or write `.grad` attributes.
- (C) `argnums=(0, 1)` returns a tuple of two gradients.
- (D) `has_aux=True` expects the function to return `(output, aux)` and differentiates both.
- (E) `grad(grad(f))` gives the second derivative of a scalar function of a scalar.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

* (A), (B) It is purely functional.
* (C) True.
* (D) False: `aux` is passed through undifferentiated.
* (E) True (the chapter computed $f''(1)=3.00268$ this way).

</details>

**Q29 (single).** What does `grad_and_value(f, has_aux=True)(x)` return?

- (A) `(grad, value)`
- (B) `(grad, (value, aux))`
- (C) `((grad, aux), value)`
- (D) `(value, grad, aux)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Without `has_aux`, yes; with it, the second element becomes `(value, aux)`.
* (B) Correct, as unpacked in the chapter: `(gw, gb), (val, aux) = ...`.
* (C), (D) Wrong structure.

</details>

**Q30 (multiple — select all that apply).** Which should **not** be done inside a function passed to `torch.func.grad`?

- (A) Call `.backward()`.
- (B) Read `p.grad` of some parameter.
- (C) Use `torch.where`.
- (D) Print intermediate values.
- (E) Mutate a global list of tensors that is used later as if it were differentiable.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

* (A), (B) Mixing the stateful API with transforms raises or computes nonsense.
* (C) Ordinary operators are fine.
* (D) Printing is harmless (prints wrapped tensors).
* (E) Side effects leak wrapped tensors out of the transform.

</details>

**Q31 (single).** For $f(x)=\sin(x)\,x^2$, what does `grad(f)(torch.tensor(2.0))` return (to 4 decimals)?

- (A) $\cos 2+2\sin 2\approx1.4024$
- (B) $4\cos 2+4\sin 2\approx1.9726$
- (C) $2\cos 2\approx-0.8323$
- (D) $4\sin 2\approx3.6372$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Forgets the factors $x^2=4$ and $2x=4$ of the product rule.
* (B) Product rule: $f'(x)=x^2\cos x+2x\sin x=4\cos2+4\sin2=-1.6646+3.6372=1.9726$ (verified).
* (C) Only part of the derivative of $\sin x$ with a wrong factor.
* (D) Only the second term of the product rule.

</details>

**Q32 (single).** What is the purpose of `argnums`?

- (A) To select which outputs to differentiate.
- (B) To select which positional arguments to differentiate with respect to.
- (C) To set the number of derivative orders.
- (D) To set batch dimensions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Outputs are selected by `has_aux` (or by the function itself).
* (C) Use nested `grad` for higher orders.
* (D) That is `in_dims` in `vmap`.

</details>

**Q33 (multiple — select all that apply).** Which compositions are valid and meaningful?

- (A) `vmap(grad(f))` — per-example gradients.
- (B) `jacfwd(jacrev(f))` — Hessian.
- (C) `grad(vmap(f))` with `f` per-example and a scalar reduction inside — gradient of a batched computation.
- (D) `vmap(jacrev(f))` — batched Jacobians.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Standard compositions shown in the chapter.
* (C) `vmap(f)` returns a batch of outputs, not a scalar, so `grad` would raise unless you wrap a reduction around it (e.g. `grad(lambda x: vmap(f)(x).sum())`), which is valid but a different function.

</details>

**Q34 (single).** `torch.func` was previously distributed as:

- (A) TorchScript
- (B) functorch
- (C) torch.fx
- (D) Captum

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) TorchScript is a (legacy) compiler/serializer.
* (B) Correct: functorch was merged into PyTorch as `torch.func`.
* (C) `torch.fx` is a graph-capture toolkit.
* (D) Captum is an interpretability library.

</details>

**Q35 (multiple — select all that apply).** Advantages of returning metrics through `has_aux` rather than computing them separately:

- (A) They come from the same forward pass, so no recomputation.
- (B) They are not differentiated, so no extra cost or interference.
- (C) They automatically get logged.
- (D) They can be any pytree (dict, tuple) of tensors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) True.
* (C) Logging is your job.

</details>

---

## Part E — `vmap` (Q36–Q46)

**Q36 (single).** Inside `vmap(f)(A)` with `A` of shape `(5, 3)` and default `in_dims=0`, the argument seen by `f` has shape:

- (A) `(5, 3)`
- (B) `(3,)`
- (C) `(5,)`
- (D) `(1, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The batch dimension is hidden.
* (B) Correct: you write per-example code.
* (C) That would be mapping over dim 1.
* (D) There is no kept singleton dimension.

</details>

**Q37 (multiple — select all that apply).** Which are true about `in_dims`?

- (A) `None` for an argument means "the same value for every example".
- (B) It can differ per argument, e.g. `(0, None)`.
- (C) It can be a negative integer.
- (D) All mapped arguments must have the same size along their mapped dimensions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A), (B) True (used for parameters shared across examples).
* (C) True: negative dims count from the end.
* (D) True (verified: sizes 3 and 4 raise "Expected all tensors to have the same size in the mapped dimension").

</details>

**Q38 (single).** `vmap(lambda c: c.sum(), in_dims=1)(torch.ones(2, 5))` has shape:

- (A) `(2,)`
- (B) `(5,)`
- (C) `(2, 5)`
- (D) `()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is mapping over dim 0.
* (B) Mapping over the 5 columns, each column of length 2 summed (verified).
* (C), (D) Wrong.

</details>

**Q39 (single).** What happens with data-dependent Python control flow, e.g. `if v.sum() > 0:` inside `vmap`?

- (A) Each example takes its own branch.
- (B) RuntimeError: vmap cannot use a tensor in data-dependent control flow; rewrite with `torch.where`.
- (C) The first example's branch is used for all.
- (D) It is silently ignored.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That would need a loop, which `vmap` does not do.
* (B) Correct (the chapter shows the error and the `torch.where` rewrite).
* (C), (D) PyTorch refuses rather than guessing.

</details>

**Q40 (multiple — select all that apply).** Which are true about randomness in `vmap`?

- (A) Default `randomness="error"` raises on random ops.
- (B) `"different"` gives each example independent random numbers.
- (C) `"same"` gives every example the same random numbers.
- (D) Random ops are always allowed and give identical numbers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Verified.
* (B) Verified: 4 distinct noise values.
* (C) Verified: all rows equal.
* (D) False.

</details>

**Q41 (single).** What is `chunk_size` in `vmap` for?

- (A) To split the batch into chunks processed sequentially, lowering peak memory.
- (B) To set the number of threads.
- (C) To set the batch dimension.
- (D) To enable randomness.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Correct; results are identical (verified: shape `(5, 2)` with `chunk_size=2`).
* (B), (C), (D) No.

</details>

**Q42 (multiple — select all that apply).** Which operations inside `vmap` raise errors?

- (A) `.item()` on a batched tensor
- (B) `torch.zeros(2).add_(v)` with batched `v` (in-place write of a batched value into an unbatched tensor)
- (C) `torch.where(v > 0, v, -v)`
- (D) `v @ W` with an unbatched `W`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

* (A) Verified: "We don't support vmap over calling .item()".
* (B) Verified: the in-place op cannot hold the batch dimension.
* (C), (D) Ordinary batched operations.

</details>

**Q43 (single).** How does `vmap` achieve speed without a Python loop?

- (A) It launches one thread per example.
- (B) It wraps tensors as batched tensors and dispatches each operator to a batching rule acting on the whole physical tensor.
- (C) It compiles the function with TorchScript.
- (D) It uses NumPy vectorization.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No threads per example.
* (B) Correct; operators without rules fall back to a slow loop with a warning.
* (C), (D) Neither.

</details>

**Q44 (single).** `vmap(vmap(lambda a: a * 2))(torch.ones(2, 3))` returns shape:

- (A) `(2, 3)`
- (B) `(6,)`
- (C) `(3, 2)`
- (D) an error: nested vmap is not allowed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) The outer map strips dim 0, the inner strips dim 1; each call sees a 0-d tensor; outputs are restacked (verified).
* (B), (C) Wrong order or flattening.
* (D) Nesting is supported.

</details>

**Q45 (multiple — select all that apply).** `out_dims` controls:

- (A) where the batch dimension appears in each output;
- (B) which outputs are differentiated;
- (C) can be `None` for an output that is not batched;
- (D) the number of outputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

* (A) True (the chapter put it last with `out_dims=1`).
* (B) Differentiation is not `vmap`'s business.
* (C) True: for outputs that do not depend on the mapped inputs.
* (D) The function decides that.

</details>

**Q46 (single).** You `vmap` a model containing `BatchNorm1d` in training mode over examples. What happens?

- (A) It works and normalizes each example by itself.
- (B) It raises, because batch norm in training mode mixes examples (and updates running stats in place).
- (C) It works and uses the running statistics.
- (D) It silently skips the normalization.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Per-example batch statistics would be meaningless, and the in-place buffer update fails.
* (B) Correct; use eval mode, another normalization, or `replace_all_batch_norm_modules_`.
* (C) Only in eval mode.
* (D) No.

</details>

---

## Part F — `jacrev`, `jacfwd`, `hessian`, `jvp`, `vjp`, `linearize` (Q47–Q55)

**Q47 (single).** For $f:\mathbb R^2\to\mathbb R^{2000}$, which is cheaper in principle?

- (A) `jacrev`
- (B) `jacfwd`
- (C) Both equal
- (D) Neither works

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) 2000 cotangents.
* (B) 2 tangents (Exercise 5.10).
* (C) Not for such a tall Jacobian.
* (D) Both work and agree.

</details>

**Q48 (multiple — select all that apply).** Which are true of `torch.func.jvp`?

- (A) Signature `jvp(f, primals, tangents)` with tuples.
- (B) Passing a bare tensor instead of a tuple raises.
- (C) It returns `(f(primals), J @ tangent)`.
- (D) It uses two reverse passes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) Verified: "Expected primals to be a tuple".
* (C) True.
* (D) False: it is true forward mode.

</details>

**Q49 (single).** `out, vjp_fn = torch.func.vjp(f, x)`. What is `vjp_fn(v)`?

- (A) A tensor $\mathbf v^\top J$.
- (B) A tuple with one entry per primal, here `(v^T J,)`.
- (C) The Jacobian.
- (D) `f(v)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It is wrapped in a tuple (hence `(vj,) = vjp_fn(v)` in the chapter).
* (B) Correct.
* (C), (D) No.

</details>

**Q50 (single).** What does `linearize(f, x)` provide over repeated `jvp` calls?

- (A) Second derivatives.
- (B) A function computing $J\mathbf v$ at the fixed point $\mathbf x$ for many $\mathbf v$, reusing the linearization.
- (C) A VJP function.
- (D) A linear regression of $f$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A), (C), (D) No.
* (B) Correct: useful in iterative solvers that apply $J$ many times at the same point.

</details>

**Q51 (multiple — select all that apply).** For a scalar function $f:\mathbb R^n\to\mathbb R$, which are true?

- (A) `jacrev(f)(x)` has shape `(n,)` — the gradient.
- (B) `hessian(f)(x)` has shape `(n, n)`.
- (C) `hessian(f)` equals `jacfwd(jacrev(f))`.
- (D) `jacrev(f)(x)` has shape `(1, n)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) Verified: `(3,)` and `(3, 3)`.
* (C) By definition in `torch.func`.
* (D) A 0-d output contributes no dimensions.

</details>

**Q52 (single).** `jacrev(lambda a, b: a * b.sum(), argnums=1)(a, b)` with `a=(1,2)`, `b=(3,4,5)` is:

- (A) `[[1,1,1],[2,2,2]]`
- (B) `[[12],[12]]`
- (C) `[[3,4,5],[6,8,10]]`
- (D) `[1, 2]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) $\partial(a_i\sum b)/\partial b_k=a_i$ (printed in the chapter).
* (B) That is $\sum b$, the derivative with respect to `a`, wrongly shaped.
* (C) Products, not derivatives.
* (D) Wrong shape.

</details>

**Q53 (multiple — select all that apply).** `vmap(jacrev(u))(pts)` for a field $u:\mathbb R^2\to\mathbb R$ and `pts` of shape `(100, 2)`:

- (A) returns shape `(100, 2)`;
- (B) computes the gradient of $u$ at each point;
- (C) is useful for physics-informed losses;
- (D) needs `pts.requires_grad=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) Verified in the chapter.
* (C) True ([Chapter 27](../chapters/27-physics-informed-operators.md)).
* (D) Transforms do not need `requires_grad`.

</details>

**Q54 (single).** The Laplacian of $u$ at each of many points is most directly computed by:

- (A) `vmap(lambda p: torch.trace(hessian(u)(p)))(pts)`
- (B) `grad(u)(pts).sum()`
- (C) `jacrev(u)(pts).trace()`
- (D) `hessian(u)(pts)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Hessian per point, trace = Laplacian (chapter example).
* (B) `grad` needs a scalar output; and a gradient sum is not a Laplacian.
* (C) Without `vmap`, `jacrev(u)(pts)` treats the whole batch as one input.
* (D) Same problem, and no trace.

</details>

**Q55 (multiple — select all that apply).** Gauss–Newton for least squares $\min\|\mathbf r(\boldsymbol\theta)\|^2$ updates $\boldsymbol\theta\leftarrow\boldsymbol\theta-(J^\top J)^{-1}J^\top\mathbf r$. Which are true?

- (A) $J$ is the Jacobian of the residuals, conveniently obtained with `jacfwd` when there are few parameters.
- (B) $J^\top J$ approximates the Hessian of $\tfrac12\|\mathbf r\|^2$ by dropping second-derivative terms of $\mathbf r$.
- (C) It requires the exact Hessian.
- (D) In Exercise 5.10 it recovered $(2,0.3)$ to within the noise.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B) True.
* (C) False: that is the point of Gauss–Newton.
* (D) True: `fitted: [2.     0.2998]`.

</details>

---

## Part G — `functional_call`, per-example gradients, ensembles (Q56–Q64)

**Q56 (single).** What does `torch.func.functional_call(model, params, (x,))` do?

- (A) Replaces the model's parameters permanently with `params`.
- (B) Runs `model.forward(x)` with the given tensors substituted for its parameters/buffers, without modifying the module.
- (C) Compiles the model.
- (D) Returns the model's parameters as a dictionary.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The module is unchanged afterwards (verified: running with zero parameters gave output 0 while `model.weight` kept its values).
* (B) Correct.
* (C), (D) No.

</details>

**Q57 (multiple — select all that apply).** With `per_ex = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, X, Y)` for a model with a `Linear(4, 8)` first layer and batch size 32:

- (A) `per_ex["0.weight"].shape == (32, 8, 4)`;
- (B) the mean over dim 0 equals the gradient of the batch-mean loss;
- (C) `in_dims=None` for `params` means every example uses the same parameters;
- (D) `loss_one` must return a 0-d tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A) Verified.
* (B) Verified (`True`): averaging per-example gradients reproduces the batch gradient of a mean loss.
* (C) True.
* (D) True: `grad` requires a 0-d output (Q27).

</details>

**Q58 (single).** Why can't one ordinary `backward()` on a batch loss give per-example gradients?

- (A) Because of floating-point error.
- (B) Because reverse mode returns one VJP of the scalar loss, in which per-example contributions are already summed.
- (C) Because `.grad` is overwritten per example.
- (D) It can, with `retain_graph=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Precision is not the issue.
* (B) Correct; you would need one backward per example, or `vmap(grad(...))`.
* (C) `.grad` accumulates, but contributions are mixed before that anyway.
* (D) `retain_graph` lets you do $N$ backward passes, which is the slow loop, not one pass.

</details>

**Q59 (multiple — select all that apply).** Which applications need per-example gradients?

- (A) DP-SGD per-example clipping.
- (B) Detecting mislabeled examples from gradient norms.
- (C) Ordinary SGD.
- (D) Empirical Fisher information estimates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) All operate on individual gradients.
* (C) Ordinary SGD needs only the averaged gradient.

</details>

**Q60 (single).** In the DP-SGD example, what was the role of `scale = (C / (norms + 1e-12)).clamp(max=1.0)`?

- (A) It normalizes every gradient to norm exactly $C$.
- (B) It shrinks gradients with norm above $C$ down to norm $C$ and leaves smaller ones unchanged.
- (C) It adds noise.
- (D) It computes the learning rate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The clamp at 1 prevents up-scaling of small gradients.
* (B) Correct: $\min(1, C/\|g\|)$.
* (C) Noise is added separately.
* (D) Unrelated.

</details>

**Q61 (multiple — select all that apply).** About `stack_module_state(models)`:

- (A) It returns `(params, buffers)` dictionaries whose tensors have a leading dimension $K$.
- (B) The stacked parameters are new leaf tensors that require grad.
- (C) It modifies the original models to share memory with the stacked tensors.
- (D) All models must have the same architecture.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True (`(5, 16, 3)` in the chapter).
* (B) True (verified `requires_grad: True`).
* (C) False: it copies.
* (D) True: the keys and shapes must match to stack.

</details>

**Q62 (single).** Why was a copy of the model moved to the `"meta"` device in the ensemble example?

- (A) To make it run faster.
- (B) To have an object carrying the architecture without allocating parameter memory, since `functional_call` supplies all the real tensors.
- (C) Because `vmap` only works on meta tensors.
- (D) To freeze its parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Meta tensors cannot even compute.
* (B) Correct.
* (C) `vmap` works on real tensors.
* (D) Freezing is unrelated.

</details>

**Q63 (multiple — select all that apply).** In Exercise 5.13, four ensemble members were trained with different learning rates in one loop. Which made this possible?

- (A) `vmap(grad(loss_fn), in_dims=(0, 0))` over stacked parameters and buffers.
- (B) Broadcasting a `(K,)` learning-rate tensor against each stacked parameter.
- (C) Four separate optimizers.
- (D) `functional_call` with a meta-device base model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) As in the solution.
* (C) No optimizer was used; updates were manual and vectorized.

</details>

**Q64 (single).** `functional_call` accepts the arguments as:

- (A) only a tuple
- (B) a tuple, or a single tensor for a one-argument forward
- (C) only keyword arguments
- (D) a list of dictionaries

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) A single tensor also works (verified).
* (B) Correct; keyword arguments can be passed via `kwargs`.
* (C), (D) No.

</details>

---

## Part H — Custom `autograd.Function` (Q65–Q80)

**Q65 (single).** How must a custom Function be invoked?

- (A) `MyFn()(x)`
- (B) `MyFn.forward(x)`
- (C) `MyFn.apply(x)`
- (D) `MyFn.backward(x)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) Instantiating Functions is the deprecated legacy style.
* (B) Bypasses your backward: the body runs as ordinary code (verified: the output had a built-in `MulBackward0`).
* (C) Correct: `apply` creates the node.
* (D) Never call backward yourself.

</details>

**Q66 (multiple — select all that apply).** Which statements about the new-style Function (`forward` without `ctx` + `setup_context`) are true?

- (A) It is required to use the Function with `torch.func` transforms.
- (B) `setup_context(ctx, inputs, output)` receives the inputs tuple and the output.
- (C) `forward` runs with grad mode disabled when called through `apply`.
- (D) Old-style (`forward(ctx, ...)`) functions work with `vmap` if `generate_vmap_rule=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Verified: an old-style Function under `vmap` raises "must override the setup_context staticmethod".
* (B), (C) True.
* (D) False: verified, the same error appears even with `generate_vmap_rule=True`.

</details>

**Q67 (single).** `forward(x, a, b)` where `a`, `b` are Python floats. How many values must `backward` return?

- (A) 1
- (B) 2
- (C) 3, with `None` for the two floats
- (D) As many as the outputs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A), (B) Verified: returning 2 raises "returned an incorrect number of gradients (expected 3, got 2)".
* (C) Correct.
* (D) The count matches **inputs**, not outputs.

</details>

**Q68 (multiple — select all that apply).** About `ctx.save_for_backward`:

- (A) It only accepts tensors (or `None`).
- (B) Saved tensors get version checks, like built-in saved tensors.
- (C) Non-tensor values should be stored as attributes on `ctx`.
- (D) Saving inputs as `ctx.x = x` is equivalent in all respects.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Verified: a float raises "save_for_backward can only save variables".
* (B) True.
* (C) True (`ctx.beta = beta`).
* (D) False: you lose in-place checks and can create reference cycles.

</details>

**Q69 (single).** What does `ctx.needs_input_grad` contain?

- (A) The gradients of the inputs.
- (B) A tuple of booleans saying which inputs need a gradient, so `backward` can skip unnecessary work.
- (C) The shapes of the inputs.
- (D) Whether `create_graph` is on.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A), (C), (D) No (verified: `(True,)` for one input that requires grad).
* (B) Correct.

</details>

**Q70 (single).** In the `ShiftedSoftplus` example, why was the gradient for `s` reduced with `.sum().reshape(s.shape)`?

- (A) To make it smaller.
- (B) Because `s` (a scalar) was broadcast against `x` in the forward pass, so its VJP sums over the broadcast elements.
- (C) Because gradients must be 0-d.
- (D) To avoid NaN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Not about magnitude.
* (B) Correct (the engine would also `sum_to` a broadcast-compatible gradient, but explicit reduction is clearer).
* (C) Gradients have the input's shape, which here is `()`.
* (D) Unrelated.

</details>

**Q71 (multiple — select all that apply).** A custom `backward` returns a gradient of shape `(5,)` for an input of shape `()`. What does the autograd engine do?

- (A) Raises a shape error.
- (B) Reduces it with `sum_to` to the input's shape, because the shapes are broadcast-compatible.
- (C) Would raise for an input of shape `(3,)`.
- (D) Silently keeps the `(5,)` gradient in `.grad`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

* (A) Not for compatible shapes (verified: `b.grad` became `tensor(5.)`).
* (B) True.
* (C) True (verified: "expected shape compatible with [3]").
* (D) `.grad` always has the input's shape.

</details>

**Q72 (single).** What does `ctx.mark_non_differentiable(idx)` achieve for an integer output `idx`?

- (A) It converts `idx` to float.
- (B) It declares that `idx` does not require grad; its incoming gradient in `backward` is ignored (zeros/`None`).
- (C) It frees `idx`.
- (D) It makes `idx` a leaf that requires grad.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No conversion.
* (B) Correct (`idx.requires_grad` printed `False`).
* (C), (D) No.

</details>

**Q73 (multiple — select all that apply).** Gradient-reversal layer `GradReverse.apply(x, 0.5)` multiplied by 4 and summed. Which are true?

- (A) The forward value is unchanged ($4\mathbf x$ after the multiplication).
- (B) `x.grad == [-2., -2., -2.]`.
- (C) It is used in domain-adversarial training.
- (D) `backward` must return two values.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A) Identity forward.
* (B) $4\times(-0.5)=-2$ (verified).
* (C) True.
* (D) One for `x`, `None` for `lam`.

</details>

**Q74 (single).** What does `@once_differentiable` on `backward` do?

- (A) Makes backward run only once per training run.
- (B) Runs backward without recording, and makes any attempt at a second derivative through it raise an error instead of returning a wrong result.
- (C) Caches the backward result.
- (D) Enables forward-mode AD.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A), (C), (D) No.
* (B) Correct: verified "trying to differentiate twice a function that was marked with @once_differentiable".

</details>

**Q75 (multiple — select all that apply).** A custom Function's `backward` is implemented entirely with differentiable PyTorch ops. Then:

- (A) second derivatives through it work automatically when `create_graph=True`;
- (B) `gradgradcheck` can verify them;
- (C) it also works with forward-mode AD without a `jvp` method;
- (D) it is safe to use NumPy inside as long as results are converted back.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

* (A), (B) True (the `Cube` example: `f'' = 12.0`, `gradgradcheck: True`).
* (C) False: forward mode needs `jvp`.
* (D) False: NumPy breaks the graph of the backward pass, so second derivatives would be wrong — mark it `once_differentiable`.

</details>

**Q76 (single).** Which attribute lets `vmap` batch a new-style Function automatically?

- (A) `supports_vmap = True`
- (B) `generate_vmap_rule = True`
- (C) `batched = True`
- (D) `vectorize = True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Not a PyTorch attribute.
* (B) Correct; alternatively implement a `vmap` static method.
* (C) Not a PyTorch attribute.
* (D) `vectorize` is an argument of `torch.autograd.functional.jacobian`, not of Functions.

</details>

**Q77 (multiple — select all that apply).** To support `jacfwd` on a custom Function you need:

- (A) a `jvp` static method;
- (B) `setup_context` separate from `forward`;
- (C) a vmap rule (`generate_vmap_rule = True` or a `vmap` method), since `jacfwd` vectorizes over tangents;
- (D) `@once_differentiable`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B), (C) As in Exercise 5.14 (without vmap support, `jacfwd` raises "does not have vmap support", verified).
* (D) Irrelevant (and would block double backward).

</details>

**Q78 (single).** With the default `set_materialize_grads(True)`, a two-output Function whose second output was unused receives in `backward`:

- (A) `None` for the second gradient
- (B) a zero tensor for the second gradient
- (C) an error
- (D) the first gradient twice

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Only with `ctx.set_materialize_grads(False)`.
* (B) Verified: `tensor([0., 0.])`.
* (C), (D) No.

</details>

**Q79 (multiple — select all that apply).** Good reasons to write a custom `autograd.Function`:

- (A) Wrapping a computation done in an external library that autograd cannot see.
- (B) Providing a more stable or cheaper backward than the automatic one.
- (C) Implementing straight-through or gradient-reversal behavior.
- (D) Making any PyTorch function faster in the forward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) As listed in the chapter.
* (D) A custom Function does not speed up the forward computation itself.

</details>

**Q80 (single).** A custom Function modifies its input in place in `forward`. What should it do?

- (A) Nothing special.
- (B) Call `ctx.mark_dirty(x)` and return the modified tensor, so autograd updates its history and version.
- (C) Call `ctx.mark_non_differentiable(x)`.
- (D) Save it with `save_for_backward` before modifying.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Without it, autograd's bookkeeping is wrong (simple cases may still give the right numbers, which hides the bug).
* (B) Correct (verified: with `mark_dirty`, the version counter advanced and gradients were correct).
* (C) Unrelated.
* (D) Saving before modification would trip version checks.

</details>

---

## Part I — `gradcheck` and `gradgradcheck` (Q81–Q87)

**Q81 (single).** Why does `gradcheck` need float64 inputs?

- (A) Autograd does not support float32.
- (B) With its default `eps=1e-6`, finite differences in float32 have round-off errors far larger than the tolerances.
- (C) float64 is faster.
- (D) `gradcheck` converts to float64 anyway.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Autograd supports float32.
* (B) Correct: $\varepsilon_{32}/h\approx10^{-7}/10^{-6}=0.1$; the chapter showed `sigmoid float32: False`.
* (C) Not the reason (and usually false).
* (D) It does not convert.

</details>

**Q82 (multiple — select all that apply).** Default tolerances of `torch.autograd.gradcheck` are:

- (A) `eps=1e-6`
- (B) `atol=1e-5`
- (C) `rtol=1e-3`
- (D) `atol=1e-8`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) From the signature (verified).
* (D) That is `torch.allclose`'s default, not `gradcheck`'s.

</details>

**Q83 (single).** `gradcheck(torch.relu, (torch.zeros(2, dtype=torch.float64, requires_grad=True),))` returns (with `raise_exception=False`):

- (A) `True`
- (B) `False`, because finite differences straddle the kink and give 0.5, while the analytic subgradient is 0
- (C) an error about dtype
- (D) `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Verified `False`.
* (B) Central difference $(\operatorname{relu}(h)-\operatorname{relu}(-h))/2h=0.5$.
* (C), (D) No.

</details>

**Q84 (multiple — select all that apply).** Good practice for `gradcheck`:

- (A) Small inputs (a few elements).
- (B) Random points away from non-differentiable kinks.
- (C) `fast_mode=True` for larger inputs.
- (D) Large float32 tensors to mimic training.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Cost is one forward per input element.
* (B) Avoid kinks (Q83).
* (C) Checks a random projection of the Jacobian.
* (D) Wrong dtype and too expensive.

</details>

**Q85 (single).** What does `gradgradcheck` check?

- (A) The forward against NumPy.
- (B) Second derivatives: that the backward pass itself is correctly differentiable.
- (C) Gradients twice for determinism.
- (D) Only shapes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It never compares with NumPy.
* (B) Correct: it compares second derivatives with finite differences of the first derivatives.
* (C) Determinism is checked (loosely) by `nondet_tol`, not by repeating.
* (D) It compares values, not just shapes.

</details>

**Q86 (multiple — select all that apply).** In Exercise 5.9, the swapped gradients for `x` and `a` in `AffineBug`:

- (A) had correct shapes, so no error occurred during normal training;
- (B) were detected by `gradcheck` as a "Jacobian mismatch for output 0 with respect to input 0";
- (C) would also have been detected by the engine's shape validation;
- (D) illustrate why custom backward code needs numerical tests.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) True.
* (C) False: shapes were fine, only values were wrong.

</details>

**Q87 (single).** Which `gradcheck` flag also tests a custom Function's `jvp` (forward mode)?

- (A) `check_forward_ad=True`
- (B) `fast_mode=True`
- (C) `check_batched_grad=True`
- (D) `check_undefined_grad=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Used in Exercise 5.14.
* (B) Projection-based check.
* (C) Checks gradients under `vmap`.
* (D) Checks handling of undefined (None) output gradients.

</details>

---

## Part J — Checkpointing and saved-tensor hooks (Q88–Q95)

**Q88 (single).** Activation checkpointing trades:

- (A) accuracy for speed
- (B) extra compute (recomputing the forward of segments during backward) for lower activation memory
- (C) memory for accuracy
- (D) parameters for activations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A), (C) The gradients are identical (the chapter verified `same gradient: True`).
* (D) Parameters are unaffected.

</details>

**Q89 (multiple — select all that apply).** About `torch.utils.checkpoint.checkpoint`:

- (A) Passing `use_reentrant` explicitly is expected; omitting it triggers a warning.
- (B) `use_reentrant=False` is the recommended implementation.
- (C) `preserve_rng_state=True` is the default, so dropout masks match on recomputation.
- (D) The segment's forward runs twice in total.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A) Verified warning: "the use_reentrant parameter should be passed explicitly".
* (B) True.
* (C) True (verified: identical gradients with dropout; with `preserve_rng_state=False` they differed).
* (D) True: once in forward, once during backward (verified: a counter in the segment read 2).

</details>

**Q90 (single).** In the chapter's 8-layer example, saved bytes dropped from 10.0 MiB to 0.5 MiB. What remained saved?

- (A) The weights.
- (B) The input of the checkpointed segment.
- (C) The final output.
- (D) Nothing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Weights are saved by the inner (recomputed) graph, not the outer one.
* (B) The $512\times256$ float32 input, 0.5 MiB.
* (C), (D) No.

</details>

**Q91 (multiple — select all that apply).** With `use_reentrant=True` and an input that does not require grad (and parameters inside the segment), which is true?

- (A) The output does not require grad and the parameters get no gradient (with a warning).
- (B) `use_reentrant=False` handles this case correctly.
- (C) Both variants behave identically.
- (D) This is one reason the non-reentrant version is recommended.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) Verified: `requires_grad: False` and warning "None of the inputs have requires_grad=True".
* (B) Verified: `True`.
* (C) False.
* (D) True.

</details>

**Q92 (single).** `checkpoint_sequential(model, 3, x, use_reentrant=False)` on 24 modules:

- (A) checkpoints all three segments;
- (B) checkpoints the first two segments and runs the last normally;
- (C) runs 3 copies of the model;
- (D) splits the batch into 3.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The last segment's activations are needed immediately for backward, so it is not checkpointed (hence 1.50 MiB, not 0.375, in Exercise 5.11).
* (C), (D) No.

</details>

**Q93 (multiple — select all that apply).** What can `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` be used for?

- (A) Measuring how much memory autograd saves.
- (B) Offloading saved tensors to CPU.
- (C) Compressing saved activations (e.g. to bfloat16).
- (D) Changing the forward output.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) As done in the chapter.
* (B) `torch.autograd.graph.save_on_cpu` is built on this.
* (C) As in the bf16 example (relative gradient error `1.1e-02`).
* (D) The hooks only affect saved copies.

</details>

**Q94 (single).** A segment inside `checkpoint` increments a Python counter and updates batch-norm running statistics. During one forward+backward:

- (A) both happen once;
- (B) both happen twice, because the segment is re-executed during backward;
- (C) the counter increments once, running stats twice;
- (D) the recomputation skips side effects automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The segment is executed again during backward.
* (B) Correct: recomputation re-runs the Python code, so every side effect repeats (the chapter's counter read 2).
* (C) Both are side effects of the same re-executed code.
* (D) PyTorch cannot know which statements are side effects.

</details>

**Q95 (multiple — select all that apply).** Compressing saved activations to bfloat16 with saved-tensor hooks:

- (A) roughly halves activation memory for float32 models;
- (B) changes the gradient by an amount related to bfloat16's 8-bit significand;
- (C) is suitable inside `gradcheck`;
- (D) leaves the forward pass values unchanged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) True: only the saved copies are compressed.
* (C) `gradcheck` needs exact float64 gradients.

</details>

---

## Part K — Implicit differentiation (Q96–Q100)

**Q96 (single).** For a fixed point $\mathbf z^\*=f(\mathbf z^\*,\boldsymbol\theta)$, the VJP $\nabla_{\boldsymbol\theta}\mathcal L$ is $J_\theta^\top\mathbf w$ where $\mathbf w$ solves:

- (A) $\mathbf w=J_\theta^\top\mathbf w+\mathbf g$
- (B) $\mathbf w=J_z^\top\mathbf w+\mathbf g$, with $\mathbf g=\nabla_{\mathbf z^\*}\mathcal L$
- (C) $\mathbf w=J_z\mathbf w$
- (D) $\mathbf w=\mathbf g$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Wrong Jacobian.
* (B) From $(I-J_z)^\top\mathbf w=\mathbf g$.
* (C) Missing the source term.
* (D) Ignores the feedback through $\mathbf z$.

</details>

**Q97 (multiple — select all that apply).** Advantages of implicit differentiation over unrolling a solver:

- (A) Memory does not grow with the number of solver iterations.
- (B) The gradient does not depend on the solver used, only on the solution.
- (C) It is always cheaper in compute.
- (D) It gives the exact derivative of the solution when the solver has converged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) True (the chapter's fixed-point example matched unrolled gradients).
* (C) Not always: the adjoint solve has its own cost.

</details>

**Q98 (single).** For ridge regression $\mathbf w(\lambda)=(X^\top X+\lambda I)^{-1}X^\top\mathbf y$, $d\mathbf w/d\lambda$ is:

- (A) $(X^\top X+\lambda I)^{-1}\mathbf w$
- (B) $-(X^\top X+\lambda I)^{-1}\mathbf w$
- (C) $-\mathbf w/\lambda$
- (D) $X^\top\mathbf y$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Sign error.
* (B) From $A\,d\mathbf w+\mathbf w\,d\lambda=0$ (Exercise 5.12, both methods gave `-1.946553` for the hypergradient).
* (C), (D) Wrong.

</details>

**Q99 (multiple — select all that apply).** In Exercise 5.15 (Newton square root with implicit backward):

- (A) the backward used $dy/da=1/(2y)$ from $y^2-a=0$;
- (B) the result matched `torch.sqrt`'s gradient;
- (C) unrolled differentiation through 30 Newton steps also matched;
- (D) the implicit version stores all 30 iterates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Printed `True True` with gradients `[1. 0.35355339 0.16666667]`.
* (D) It stores only the final $y$.

</details>

**Q100 (single).** Which built-in PyTorch operation already implements the implicit-differentiation rule $\bar{\mathbf b}=A^{-\top}\bar{\mathbf x}$, $\bar A=-\bar{\mathbf b}\mathbf x^\top$?

- (A) `torch.linalg.solve`
- (B) `torch.matmul`
- (C) `torch.inverse` followed by `matmul` only
- (D) `torch.linalg.norm`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Its backward solves the adjoint system with the same factorization.
* (B) Matmul's backward is the plain product rule.
* (C) Differentiating through an explicit inverse works but is less stable and more expensive; it is not the solve rule.
* (D) Unrelated.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can design custom gradients, vectorize derivative computations and reason about their cost. |
| 75–89 | Solid: revisit the parts you missed, especially custom Functions (Part H) and `vmap` (Part E). |
| 55–74 | Working knowledge: rerun the chapter's examples and do Exercises 5.5–5.11. |
| below 55 | Re-read [Chapter 5](../chapters/05-autograd-advanced.md) after reviewing [Chapter 4](../chapters/04-autograd-basics.md), then retake the quiz. |
