# Chapter 4 quiz — Autograd I: computational graphs and gradients

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 4](../chapters/04-autograd-basics.md), grouped by concept. "Single" questions have exactly one correct option; "multiple — select all that apply" questions have one or more. Try each question before opening the answer: the explanations go through every option, line by line, so reading them is part of the learning. Code shown in questions is meant to be reasoned about; every output quoted in an answer was obtained by running it with PyTorch 2.x on CPU.

---

## Part A — Why automatic differentiation (Q1–Q9)

**Q1 (single).** For a scalar loss of $P$ parameters, how many backward passes does reverse-mode AD need to obtain the full gradient?

- (A) $P$
- (B) $2P$
- (C) 1
- (D) $\log_2 P$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) is the cost of **forward** mode, which yields one column of the Jacobian (one directional derivative) per pass.
* (B) is the cost of central finite differences (two evaluations per parameter).
* (C) A scalar output means the Jacobian has a single row; reverse mode computes one row per pass, so one backward pass suffices.
* (D) No AD mode has logarithmic cost in the number of inputs.

</details>

**Q2 (single).** Reverse mode computes which product, for a function with Jacobian $J$?

- (A) $J\mathbf v$ (Jacobian–vector product)
- (B) $\mathbf v^\top J$ (vector–Jacobian product)
- (C) $J^\top J$
- (D) $\det J$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) is forward mode (a tangent pushed from inputs to outputs).
* (B) Reverse mode pulls a cotangent $\mathbf v$ from outputs to inputs, giving $\mathbf v^\top J$ (stored in `.grad` as $J^\top\mathbf v$, with the input's shape).
* (C) The Gauss–Newton matrix needs extra work (one VJP or JVP per column); it is not what a backward pass returns.
* (D) Determinants are unrelated to a single AD pass.

</details>

**Q3 (multiple — select all that apply).** Which statements about finite differences are true?

- (A) Central differences have truncation error $O(h^2)$.
- (B) Making $h$ smaller always makes the estimate more accurate.
- (C) Round-off error grows like $\varepsilon/h$.
- (D) They remain useful for testing gradients produced by autograd.
- (E) Their cost for a full gradient is independent of the number of parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) True: the Taylor expansion's odd terms cancel, leaving an $h^2 f'''/6$ error.
* (B) False: below an optimal $h$ the round-off error $\varepsilon|f|/h$ dominates and accuracy gets **worse**.
* (C) True: subtracting two nearly equal numbers loses about $\varepsilon|f|$ absolute accuracy, divided by $2h$.
* (D) True: `gradcheck` ([Chapter 5](../chapters/05-autograd-advanced.md)) compares autograd with finite differences.
* (E) False: they need two evaluations **per parameter**.

</details>

**Q4 (single).** Why is reverse mode memory-hungry compared with forward mode?

- (A) It stores the full Jacobian matrix.
- (B) It must store intermediate values from the forward pass for use in the backward pass.
- (C) It duplicates every parameter tensor.
- (D) It runs in float64 internally.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No AD mode stores a full Jacobian; only VJPs are computed.
* (B) Correct: local Jacobians are evaluated at the forward values, which the backward pass needs, so they are saved (the "saved tensors").
* (C) Parameters are not duplicated; gradients are separate tensors of the same size, but that is not what makes reverse mode special.
* (D) Autograd uses the dtype of the forward computation.

</details>

**Q5 (multiple — select all that apply).** What does "define-by-run" mean for PyTorch autograd?

- (A) The graph is recorded while the Python code executes.
- (B) Python `if` statements and `for` loops can change the graph from one call to the next.
- (C) The graph must be compiled before the first forward pass.
- (D) Each forward pass creates a fresh graph.
- (E) Recursion is not supported.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True: each operation records its backward node as it runs.
* (B) True: the graph reflects the path actually taken.
* (C) False: that describes static-graph frameworks (and, optionally, `torch.compile`, which is not required).
* (D) True: graphs are per forward pass and are freed by backward.
* (E) False: recursion is ordinary Python and is recorded like any other call sequence.

</details>

**Q6 (single).** You need the full Jacobian of $f:\mathbb R^{3}\to\mathbb R^{10^6}$. Which mode is cheaper in principle?

- (A) Reverse mode, because it is always cheaper.
- (B) Forward mode: 3 passes instead of $10^6$.
- (C) Both cost the same.
- (D) Neither; only finite differences can do it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Reverse mode costs one pass per **output** row: $10^6$ passes here.
* (B) Forward mode costs one pass per **input** column: 3 passes. Few inputs, many outputs favors forward mode.
* (C) The costs differ by a factor of $10^6/3$.
* (D) Both AD modes can compute any Jacobian.

</details>

**Q7 (multiple — select all that apply).** In the chapter's timing example, autograd's gradient and the finite-difference gradient differed by about $10^{-7}$ in float64. Which explanations are correct?

- (A) Autograd made a truncation error of $10^{-7}$.
- (B) The difference is dominated by the round-off error of the finite differences.
- (C) With $h=10^{-6}$ and $|f|\approx 770$, $\varepsilon|f|/h\approx 10^{-7}$.
- (D) Using float32 for the finite differences would make the discrepancy smaller.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

* (A) False: AD has no truncation error.
* (B) True: the FD estimate is the less accurate of the two.
* (C) True: $2.2\times10^{-16}\times770/10^{-6}\approx1.7\times10^{-7}$, matching the printed `1.4e-07`.
* (D) False: float32 has $\varepsilon\approx1.2\times10^{-7}$, making the FD error about $10^{9}$ times larger at the same $h$.

</details>

**Q8 (single).** Which statement best describes the relation between backpropagation and the adjoint method of physics and optimal control?

- (A) They are unrelated algorithms.
- (B) Backpropagation is reverse-mode AD, which is the discrete adjoint method.
- (C) The adjoint method is forward-mode AD.
- (D) Backpropagation only applies to neural networks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) They compute the same thing: sensitivities of a scalar objective by propagating adjoints backwards.
* (B) Correct: reverse-mode AD applied to a discretized simulation is the discrete adjoint; both store the forward trajectory.
* (C) The adjoint method runs **backwards** in time, like reverse mode.
* (D) Backpropagation applies to any differentiable program (Worked example 4.3 differentiates a projectile simulation).

</details>

**Q9 (multiple — select all that apply).** Which are disadvantages of symbolic differentiation for deep-learning programs?

- (A) Expression swell: derivative expressions can grow much faster than the original.
- (B) Difficulty with loops and data-dependent branches.
- (C) It is inexact.
- (D) It needs $2P$ function evaluations.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

* (A) True: e.g. the derivative of a product of $n$ factors has $n$ terms of $n-1$ factors each, unless common subexpressions are shared.
* (B) True: code must first be turned into a closed-form expression.
* (C) False: symbolic derivatives are exact.
* (D) False: that is finite differences.

</details>

---

## Part B — The computational graph (Q10–Q19)

**Q10 (single).** After `x = torch.tensor(2.0, requires_grad=True); y = (x * 3).exp()`, what is `type(y.grad_fn).__name__`?

- (A) `MulBackward0`
- (B) `ExpBackward0`
- (C) `AccumulateGrad`
- (D) `NoneType`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `MulBackward0` is the node of the intermediate `x * 3`, reachable through `y.grad_fn.next_functions`.
* (B) `grad_fn` is the node of the **last** operation that produced `y`, which is `exp`.
* (C) `AccumulateGrad` sits at the leaf `x`, at the far end of the graph.
* (D) `y` was produced by an op on a tensor that requires grad, so it has a `grad_fn`.

</details>

**Q11 (single).** What does each entry of `node.next_functions` contain?

- (A) The input tensors of the operation.
- (B) A pair `(next_node, input_nr)` pointing to the node that produced each input.
- (C) The saved tensors.
- (D) The gradient values from the last backward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Nodes do not hold their inputs in `next_functions` (inputs needed for backward are saved tensors, a separate thing).
* (B) Correct: each pair says which node to send the gradient to and which of that node's outputs it corresponds to; the node is `None` for inputs that do not require grad.
* (C) Saved tensors are in `_saved_*` attributes.
* (D) Gradients are not stored on nodes.

</details>

**Q12 (multiple — select all that apply).** Which nodes **save a tensor** for the backward pass (inspect `_saved_*` attributes)?

- (A) `y = torch.exp(x)`
- (B) `y = x + 1`
- (C) `y = torch.sin(x)`
- (D) `y = torch.sigmoid(x)`
- (E) `y = x * w` (both require grad)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

* (A) `ExpBackward0` saves its result ($e^x$ is its own derivative).
* (B) `AddBackward0` saves only the scalar `alpha` (no tensor): the VJP of addition is the identity.
* (C) `SinBackward0` saves its input $x$ to compute $\cos x$.
* (D) `SigmoidBackward0` saves its result $s$, since $s'=s(1-s)$.
* (E) `MulBackward0` saves both operands: $\bar x=\bar y w$, $\bar w=\bar y x$.

</details>

**Q13 (single).** In the graph printed for `torch.relu(W @ x + b).sum()` with only `W` and `b` requiring grad, why does `x` not appear?

- (A) Because `x` is a vector.
- (B) Because autograd records only the parts of the computation that lead to tensors requiring gradients; the slot for `x` is `None`.
- (C) Because `matmul` cannot differentiate with respect to its second argument.
- (D) Because `x` was created after `W`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Shape is irrelevant.
* (B) Correct: `MvBackward0`'s `next_functions` contains `(None, 0)` for `x`, and no `AccumulateGrad` is created for it.
* (C) `matmul` differentiates with respect to both arguments when both require grad.
* (D) Creation order does not matter.

</details>

**Q14 (multiple — select all that apply).** Which statements about `AccumulateGrad` are true?

- (A) There is one per leaf tensor that requires grad (and takes part in the graph).
- (B) It adds the incoming gradient into `leaf.grad`.
- (C) It is the `grad_fn` of the leaf.
- (D) It is reachable from an output's `grad_fn` through `next_functions`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True.
* (B) True: it accumulates (creates `.grad` if `None`, otherwise adds).
* (C) False: a leaf's `grad_fn` is `None`; `AccumulateGrad` is reached from the consumers' `next_functions`.
* (D) True: that is how the chapter's graph printer finds it.

</details>

**Q15 (single).** Why does training need more memory than inference with the same model?

- (A) Optimizers copy the model.
- (B) The forward pass keeps activations alive as saved tensors until the backward pass uses them.
- (C) Gradients are stored in float64.
- (D) Autograd duplicates each input batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Optimizers keep state (e.g. Adam moments), but that is not the main activation-memory effect.
* (B) Correct: saved activations scale with batch size and depth and usually dominate training memory.
* (C) Gradients have the parameters' dtype.
* (D) Inputs are referenced, not duplicated.

</details>

**Q16 (multiple — select all that apply).** Which are true about the `0` in names like `MulBackward0`?

- (A) It distinguishes different backward formulas/overloads of the same operator.
- (B) It counts how many times backward has been called.
- (C) It is part of the class name of the node.
- (D) It is the index of the output.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

* (A) True: e.g. `MulBackward0` for tensor × tensor/scalar overloads; other suffixes appear for other overloads.
* (B) False: it is fixed.
* (C) True: `type(y.grad_fn).__name__` includes it.
* (D) False: the output index is the second element of a `next_functions` pair.

</details>

**Q17 (single).** For `y = x ** 2` with `x` requiring grad, which attributes does `y.grad_fn` expose?

- (A) `_saved_result` only
- (B) `_saved_self` and `_saved_exponent`
- (C) `_saved_other` only
- (D) none

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `pow` needs $n x^{n-1}$, which requires the input, not the output.
* (B) `PowBackward0` saves the base (`self`) and the exponent.
* (C) `_saved_other` belongs to binary ops like `mul`.
* (D) It needs the input to compute the derivative.

</details>

**Q18 (multiple — select all that apply).** A graph is built in a loop whose number of iterations depends on the data. Which are true?

- (A) Autograd differentiates correctly through the iterations actually executed.
- (B) The loop count itself (an integer) receives a gradient.
- (C) Different inputs may produce graphs of different depth.
- (D) You must declare the maximum loop count in advance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

* (A) True: each iteration's ops are recorded.
* (B) False: integers and control-flow decisions are not differentiated.
* (C) True: that is define-by-run.
* (D) False: no declaration is needed in eager mode.

</details>

**Q19 (single).** What is the gradient flowing into a node whose output was used by **two** later operations?

- (A) The gradient from the first consumer only.
- (B) The average of the two.
- (C) The sum of the two.
- (D) The engine raises an error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) Both paths contribute.
* (B) The multivariate chain rule sums, it does not average.
* (C) The engine waits until all consumers have sent their gradients and sums them before running the node.
* (D) Reuse is completely normal (residual connections, weight tying).

</details>

---

## Part C — `requires_grad` and leaf tensors (Q20–Q31)

**Q20 (single).** What happens?

```python
# no-check
import torch
t = torch.tensor([1, 2, 3], requires_grad=True)
```

- (A) `t` is created with dtype float32.
- (B) `RuntimeError: Only Tensors of floating point and complex dtype can require gradients`
- (C) `t` is created, but `t.grad` will always be `None`.
- (D) A warning, and `requires_grad` is silently set to `False`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Integer literals produce `int64`; no automatic cast happens.
* (B) Integers are not differentiable, so asking for gradients raises.
* (C) Creation fails before that.
* (D) PyTorch raises rather than silently ignoring.

</details>

**Q21 (multiple — select all that apply).** Which of these tensors are leaves?

- (A) `torch.randn(3)`
- (B) `torch.randn(3, requires_grad=True)`
- (C) `torch.randn(3, requires_grad=True) * 2`
- (D) `torch.randn(3) * 2`
- (E) `torch.randn(3, requires_grad=True).detach()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

* (A) User-created: leaf.
* (B) User-created with grad: leaf.
* (C) Output of an op on a grad tensor: non-leaf (`MulBackward0`).
* (D) Output of an op whose inputs do not require grad has no `grad_fn`: a leaf.
* (E) `detach()` returns a leaf.

</details>

**Q22 (single).** `w = torch.randn(3, requires_grad=True).double()`. After a backward pass through a loss using `w`, what is `w.grad`?

- (A) The gradient, in float64.
- (B) `None`, with a warning that a non-leaf's `.grad` is being accessed.
- (C) The gradient, in float32.
- (D) A RuntimeError at `.double()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `w` is the **output** of `.double()`, a non-leaf, so its gradient is not stored.
* (B) Correct: the gradient flowed to the discarded float32 leaf.
* (C) That would be the anonymous float32 leaf's gradient, which we cannot access.
* (D) Casting a grad tensor is allowed and recorded (`ToCopyBackward0`).

</details>

**Q23 (single).** `z = torch.zeros(3, requires_grad=True); z2 = z.to(torch.float32)`. Which is true?

- (A) `z2` is a non-leaf with `ToCopyBackward0`.
- (B) `z2 is z` is `True`: `.to` returns the same tensor when nothing changes, so `z2` is a leaf.
- (C) `z2` does not require grad.
- (D) It raises because `z` already is float32.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Only a real conversion creates a new tensor and a node.
* (B) Verified: `z.to(torch.float32) is z` prints `True` (also `.float()` and `.to("cpu")` on a CPU float32 tensor). The leaf bug of Q22 appears only when a conversion actually happens — which is why it can hide on a CPU test and appear on a GPU run.
* (C) It is the same object, so it requires grad.
* (D) No-op conversions are allowed.

</details>

**Q24 (multiple — select all that apply).** Which correctly create a float64 leaf on device `dev` that requires gradients?

- (A) `torch.randn(3, dtype=torch.float64, device=dev, requires_grad=True)`
- (B) `torch.randn(3, requires_grad=True).to(dev, torch.float64)`
- (C) `torch.randn(3).to(dev, torch.float64).requires_grad_()`
- (D) `torch.nn.Parameter(torch.randn(3, dtype=torch.float64, device=dev))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) Created directly with all properties: a leaf.
* (B) The cast happens after `requires_grad=True`, producing a non-leaf (the Q22 bug).
* (C) The conversion happens first on a non-grad tensor (result is a leaf), then `requires_grad_()` flips the flag in place.
* (D) `Parameter` wraps the tensor as a leaf with `requires_grad=True`.

</details>

**Q25 (single).** What does this raise?

```python
# no-check
import torch
x = torch.randn(4, requires_grad=True)
h = x * 2
h.requires_grad = False
```

- (A) Nothing; `h` stops requiring grad.
- (B) `RuntimeError: you can only change requires_grad flags of leaf variables. ...`
- (C) `TypeError`
- (D) A warning only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Turning off grad on a non-leaf would make it inconsistent with its `grad_fn`.
* (B) Correct; the full message suggests using `h.detach()` instead.
* (C) The attribute exists; the error is a RuntimeError.
* (D) It is an error, not a warning.

</details>

**Q26 (multiple — select all that apply).** Which dtypes can require gradients?

- (A) `torch.float16`
- (B) `torch.bfloat16`
- (C) `torch.complex64`
- (D) `torch.int32`
- (E) `torch.bool`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) Low-precision floats are differentiable (used in mixed precision, [Chapter 23](../chapters/23-performance.md)).
* (C) Complex tensors are differentiable with PyTorch's conjugate (Wirtinger) convention ([Chapter 6](../chapters/06-numerics-linalg.md)).
* (D), (E) Integer and boolean tensors cannot require gradients.

</details>

**Q27 (single).** A tensor is created **inside** `torch.no_grad()` as `w = torch.zeros(3, requires_grad=True)`. What is `w.requires_grad` after the block?

- (A) `False`, because grad mode was off.
- (B) `True`: factory functions honour an explicit `requires_grad=True`; `no_grad` only affects the outputs of operations.
- (C) It raises inside the block.
- (D) `True`, but `w` is not a leaf.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `no_grad` controls recording of operations, not the flag you set explicitly on a new leaf. Verified: prints `True`.
* (B) Correct, and `w.is_leaf` is `True`.
* (C) No error.
* (D) It has no `grad_fn`, so it is a leaf.

</details>

**Q28 (multiple — select all that apply).** Freezing parameters with `requires_grad_(False)`:

- (A) prevents the creation of their `AccumulateGrad` nodes, saving computation;
- (B) still computes their gradients but discards them;
- (C) is how one typically freezes a backbone for fine-tuning;
- (D) leaves `.grad` as it was (e.g. `None`) after backward.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) True: no path to them is recorded (and if nothing upstream requires grad, intermediate VJPs are skipped too).
* (B) False: nothing is computed for them.
* (C) True ([Chapter 21](../chapters/21-self-supervised-finetuning.md)).
* (D) True: in the chapter's example `W1.grad` stayed `None`.

</details>

**Q29 (single).** `a = torch.randn(2); b = torch.randn(2, requires_grad=True); c = torch.cat([a, b])`. Is `c.requires_grad`?

- (A) `False`, because `a` does not require grad.
- (B) `True`, because at least one input requires grad.
- (C) Only `c[2:]` requires grad.
- (D) It raises: inputs must agree.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The rule is "any input", not "all inputs".
* (B) Correct (verified). In backward, `CatBackward0` sends gradients only to `b`.
* (C) `requires_grad` is a per-tensor flag, not per element.
* (D) Mixing is allowed.

</details>

**Q30 (multiple — select all that apply).** When should **input data** `x` have `requires_grad=True`?

- (A) Always, so the model can learn.
- (B) To compute saliency maps $\partial y/\partial x$.
- (C) To compute forces $-\partial E/\partial\mathbf r$ from atomic positions.
- (D) To build physics-informed residuals involving $\partial u/\partial x$.
- (E) To craft adversarial examples.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

* (A) False: the model learns through its parameters; gradients for data are wasted work by default.
* (B)–(E) True: these all need derivatives with respect to inputs ([Chapter 27](../chapters/27-physics-informed-operators.md), [Chapter 28](../chapters/28-ml-interatomic-potentials.md)).

</details>

**Q31 (single).** `b = a.view(2)` where `a` is a leaf that requires grad. What is `b.is_leaf`?

- (A) `True`, because a view shares storage with `a`.
- (B) `False`: a view of a grad tensor is the output of an op (`ViewBackward0`).
- (C) `True`, but `b.requires_grad` is `False`.
- (D) It raises.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Sharing storage does not make it a leaf; leaves are tensors without `grad_fn`.
* (B) Verified: `b.grad_fn` is `ViewBackward0`.
* (C) It requires grad because its input does.
* (D) Views are fine.

</details>

---

## Part D — `backward()`, `autograd.grad` and VJPs (Q32–Q44)

**Q32 (single).** What is printed?

```python
# no-check
import torch
x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
L = (w * x + b) ** 2
L.backward()
print(w.grad.item(), x.grad.item(), b.grad.item())
```

- (A) `28.0 42.0 14.0`
- (B) `14.0 14.0 14.0`
- (C) `2.0 3.0 1.0`
- (D) `42.0 28.0 14.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

$y=wx+b=7$, $\partial L/\partial y=2y=14$.
* (A) $\partial L/\partial w=14x=28$, $\partial L/\partial x=14w=42$, $\partial L/\partial b=14$. Correct.
* (B) Forgets the inner derivatives with respect to $w$ and $x$.
* (C) `2.0 3.0 1.0` are just the values of `x`, `w`, `b`; they are also the inner derivatives $\partial y/\partial w=x$, $\partial y/\partial x=w$, $\partial y/\partial b=1$ **without** the outer factor $2y=14$.
* (D) Swaps $w$ and $x$.

</details>

**Q33 (single).** `x = torch.tensor([1., 2., 3.], requires_grad=True); y = x ** 2; y.backward()`. What happens?

- (A) `x.grad == [2, 4, 6]`
- (B) `RuntimeError: grad can be implicitly created only for scalar outputs`
- (C) `x.grad == [1, 4, 9]`
- (D) `x.grad == 12`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That would require an implicit `gradient=torch.ones(3)`; PyTorch refuses to guess.
* (B) Correct: a non-scalar output needs an explicit cotangent.
* (C) Those are the values of `y`.
* (D) Gradients have the input's shape.

</details>

**Q34 (multiple — select all that apply).** With `y = x ** 2` as in Q33, which calls set `x.grad` to `[2., 4., 6.]` (starting from `x.grad = None`, fresh graph each time)?

- (A) `y.backward(torch.ones(3))`
- (B) `y.sum().backward()`
- (C) `y.backward(gradient=torch.ones_like(y))`
- (D) `y.mean().backward()`
- (E) `(y * torch.ones(3)).sum().backward()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

* (A), (C) Seeding with ones gives $J^\top\mathbf 1=2\mathbf x$.
* (B) The gradient of $\sum_i x_i^2$ is $2\mathbf x$.
* (D) The mean divides by 3: `[0.6667, 1.3333, 2.0]`.
* (E) Same scalar as (B).

</details>

**Q35 (single).** `x = torch.tensor([2.], requires_grad=True); (x ** 2).backward()`. What happens?

- (A) Error: output is not a scalar.
- (B) `x.grad == tensor([4.])`: a one-element tensor is accepted as a scalar output.
- (C) `x.grad == tensor(4.)` (0-d).
- (D) `x.grad == tensor([2.])`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Implicit seeding works for any tensor with exactly one element (verified).
* (B) Correct, and the gradient has `x`'s shape `(1,)`.
* (C) The gradient's shape matches `x`, which is `(1,)`, not `()`.
* (D) $d(x^2)/dx=2x=4$.

</details>

**Q36 (single).** What does `torch.autograd.grad(y, x)` return?

- (A) A tensor.
- (B) A tuple of tensors, one per input.
- (C) `None`; it fills `x.grad`.
- (D) A dict mapping inputs to gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Even with a single input you get a 1-tuple — hence the idiom `(g,) = torch.autograd.grad(y, x)`.
* (B) Correct.
* (C) `autograd.grad` does **not** touch `.grad` (verified: `x.grad` stays `None`).
* (D) It is a tuple in the order of `inputs`.

</details>

**Q37 (multiple — select all that apply).** Which are advantages of `torch.autograd.grad` over `backward()`?

- (A) It can differentiate with respect to non-leaf tensors directly.
- (B) It does not accumulate into `.grad`, so it has no side effects on parameters.
- (C) It is the only way to compute higher-order derivatives.
- (D) It returns the gradients as values usable in further computation (e.g. forces, penalties).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True: `inputs` may be any tensors in the graph.
* (B) True.
* (C) False: `backward(create_graph=True)` also allows higher-order derivatives, though `autograd.grad` is usually cleaner ([Chapter 5](../chapters/05-autograd-advanced.md)).
* (D) True.

</details>

**Q38 (single).** `x` and `u` require grad; `y` depends only on `x`. What does `torch.autograd.grad(y, (x, u))` do?

- (A) Returns `(dy/dx, 0)`.
- (B) Returns `(dy/dx, None)`.
- (C) Raises a RuntimeError saying the differentiated tensor at index 1 appears not to have been used in the graph.
- (D) Returns `(dy/dx,)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) That needs `materialize_grads=True`.
* (B) That needs `allow_unused=True`.
* (C) Default behavior: unused inputs are treated as a likely bug and raise.
* (D) The tuple always has one entry per input.

</details>

**Q39 (multiple — select all that apply).** For $\mathbf y = A\mathbf x$ with `x` requiring grad, `y.backward(v)` produces:

- (A) `x.grad == A.T @ v`
- (B) `x.grad == A @ v`
- (C) the gradient of the scalar $\mathbf v^\top A\mathbf x$
- (D) the $i$-th row of $A$ if $\mathbf v=\mathbf e_i$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) True: $J^\top\mathbf v$ with $J=A$.
* (B) Wrong orientation (and shape mismatch unless $A$ is square).
* (C) True: seeding with $\mathbf v$ equals backpropagating $\mathbf v\cdot\mathbf y$.
* (D) True: $A^\top\mathbf e_i$ is row $i$ of $A$ (as a vector) — one row of the Jacobian per backward pass.

</details>

**Q40 (single).** Computing the full Jacobian of $f:\mathbb R^n\to\mathbb R^m$ by looping `autograd.grad(y[i], x, retain_graph=True)` costs:

- (A) one backward pass
- (B) $m$ backward passes
- (C) $n$ backward passes
- (D) $mn$ backward passes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) One pass gives one row.
* (B) One pass per output component (row).
* (C) That is the forward-mode count (columns).
* (D) Each pass yields $n$ entries at once.

</details>

**Q41 (single).** `x` has shape `(8, 3)` and `b` shape `(3,)`, both requiring grad; `L = (x + b).sum()`. What is `b.grad`?

- (A) `tensor([1., 1., 1.])`
- (B) `tensor([8., 8., 8.])`
- (C) A `(8, 3)` tensor of ones.
- (D) `tensor(24.)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Ignores that `b` was broadcast to 8 rows.
* (B) Broadcasting copies `b` 8 times; the VJP of broadcasting **sums** over the broadcast dimension: $8$ per entry.
* (C) The gradient always has the shape of the tensor: `(3,)`.
* (D) Not a scalar.

</details>

**Q42 (multiple — select all that apply).** Which describe the autograd engine's execution of `L.backward()`?

- (A) It seeds the root with 1 (or the given `gradient`).
- (B) A node runs only after all gradients flowing into it have arrived.
- (C) Nodes run in the order in which the forward operations were executed.
- (D) Saved tensors are freed after each node runs unless `retain_graph=True`.
- (E) On CPU, the backward pass runs on the calling thread.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

* (A) True.
* (B) True: dependency counting ensures complete, summed gradients.
* (C) False: roughly the **reverse** topological order.
* (D) True.
* (E) True; CUDA devices get their own worker threads.

</details>

**Q43 (single).** Which `autograd.grad` flag returns zeros (instead of `None`) for unused inputs?

- (A) `allow_unused=True`
- (B) `materialize_grads=True`
- (C) `create_graph=True`
- (D) `retain_graph=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Returns `None` for unused inputs.
* (B) Correct (verified: `(tensor(24.), tensor(0.))`).
* (C) Records the backward graph for higher derivatives.
* (D) Keeps saved tensors for another pass.

</details>

**Q44 (multiple — select all that apply).** True statements about gradient shapes:

- (A) `p.grad.shape == p.shape` for every leaf `p` that received a gradient.
- (B) A broadcast in the forward pass becomes a sum in the backward pass.
- (C) The gradient of a scalar loss with respect to a `(B, D)` activation has shape `(D,)`.
- (D) Each node receives a cotangent with the shape of its output and returns cotangents with the shapes of its inputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True, a powerful debugging invariant.
* (B) True.
* (C) False: it has the activation's shape `(B, D)`.
* (D) True.

</details>

---

## Part E — Accumulation, zeroing and non-leaf gradients (Q45–Q54)

**Q45 (single).** What does this print?

```python
# no-check
import torch
w = torch.tensor(1.0, requires_grad=True)
for _ in range(3):
    (3 * w).backward()
print(w.grad.item())
```

- (A) `3.0`
- (B) `9.0`
- (C) `27.0`
- (D) RuntimeError on the second backward

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Would be the case if `.grad` were overwritten.
* (B) Each new graph adds 3 into `w.grad`: $3+3+3=9$.
* (C) Gradients add, they do not multiply.
* (D) Each iteration builds a new graph, so there is no "second backward through the same graph".

</details>

**Q46 (multiple — select all that apply).** Why does PyTorch accumulate gradients rather than overwrite them?

- (A) To support gradient accumulation over micro-batches.
- (B) So that a tensor used in several places gets the sum of its gradients.
- (C) Because overwriting is impossible on GPUs.
- (D) To allow several losses to be backpropagated separately and summed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (D) True: summing gradients of several backward calls equals the gradient of the sum of losses.
* (B) Within one backward pass, the engine sums contributions; across passes, `AccumulateGrad` sums — both follow the same linearity.
* (C) False: overwriting is trivial on any device; it is a design choice.

</details>

**Q47 (single).** What does `optimizer.zero_grad()` do by default in PyTorch 2.x?

- (A) Fills every `.grad` with zeros.
- (B) Sets every `.grad` to `None`.
- (C) Deletes the parameters' graphs.
- (D) Resets the optimizer's momentum buffers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is `zero_grad(set_to_none=False)`.
* (B) Default `set_to_none=True` since 2.0 (verified: `p.grad` is `None` afterwards).
* (C) Parameters (leaves) have no graphs to delete.
* (D) Optimizer state is untouched.

</details>

**Q48 (multiple — select all that apply).** Differences between `.grad = None` and `.grad.zero_()`:

- (A) Setting to `None` frees memory until the next backward pass.
- (B) With `None`, the next backward writes rather than adds, saving a memory pass.
- (C) Optimizers skip parameters whose `.grad is None`, whereas a zero gradient still triggers momentum/weight-decay updates.
- (D) They give different gradients for the next step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) True: the performance reasons for the new default.
* (C) True: a subtle behavioral difference for stateful optimizers ([Chapter 8](../chapters/08-losses-optimizers.md)).
* (D) False: the next backward produces the same gradient values.

</details>

**Q49 (single).** `w = torch.tensor(2.0, requires_grad=True); x = torch.tensor(5.0); y = w * x + w ** 3; y.backward()`. What is `w.grad`?

- (A) `5.0`
- (B) `12.0`
- (C) `17.0`
- (D) `60.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) Only the first path ($x$).
* (B) Only the second path ($3w^2$).
* (C) Both paths add: $5+12=17$.
* (D) Multiplies the two contributions, which the chain rule never does for parallel paths.

</details>

**Q50 (single).** After `backward()`, you access `h.grad` for an intermediate `h` on which you did **not** call `retain_grad()`. What happens?

- (A) You get the gradient.
- (B) You get `None` and a UserWarning about accessing `.grad` of a non-leaf tensor.
- (C) RuntimeError.
- (D) You get zeros.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Non-leaf gradients are discarded after use unless retained.
* (B) Correct; the warning suggests `retain_grad()`.
* (C) It is only a warning.
* (D) `None`, not zeros.

</details>

**Q51 (multiple — select all that apply).** In the chapter's example `h = x * 2; y = relu(h); loss = (y**2).sum()` with `x = [1, -2, 3]` and `retain_grad()` on `h` and `y`, which are correct?

- (A) `y.grad == [4, 0, 12]`
- (B) `h.grad == [4, 0, 12]`
- (C) `x.grad == [8, 0, 24]`
- (D) `x.retains_grad` is `True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

$h=(2,-4,6)$, $y=(2,0,6)$.
* (A) $\partial L/\partial y=2y=(4,0,12)$.
* (B) The ReLU passes the gradient where $h>0$ and blocks it at $h=-4$ (where it is already 0): $(4,0,12)$.
* (C) Multiply by $\partial h/\partial x=2$: $(8,0,24)$.
* (D) Leaves keep gradients via `AccumulateGrad`; `retains_grad` is `False` for them (verified: calling `retain_grad()` on a leaf is a no-op and `retains_grad` stays `False`).

</details>

**Q52 (single).** When must `retain_grad()` be called to have effect?

- (A) After `backward()`.
- (B) Before `backward()`, on the intermediate tensor.
- (C) Before the forward pass, on the leaf.
- (D) At any time.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Too late: the gradient has already passed through and been discarded.
* (B) It registers a hook that stores the gradient as it passes.
* (C) The intermediate does not exist before the forward pass, and leaves do not need it.
* (D) Timing matters, as (A) shows.

</details>

**Q53 (multiple — select all that apply).** You split a batch of 64 into 4 micro-batches of 16 and call `backward()` on each micro-batch's **mean** MSE, without zeroing in between. Which are true?

- (A) The accumulated gradient equals the full-batch mean-loss gradient if each micro-batch loss is divided by 4.
- (B) Without dividing by 4, the accumulated gradient is 4 times the full-batch gradient.
- (C) The equivalence also holds exactly for networks with batch normalization in training mode.
- (D) With unequal micro-batch sizes, each loss should be weighted by its size over the total size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True (Exercise 4.13 verified `equal: True`).
* (B) True: the sum of four means is four times their average.
* (C) False: batch norm statistics differ per micro-batch.
* (D) True: the full mean is the size-weighted average of the micro-batch means.

</details>

**Q54 (single).** A parameter took no part in the forward pass of this step. After `backward()` (with gradients previously set to `None`), its `.grad` is:

- (A) a zero tensor
- (B) `None`
- (C) its previous gradient
- (D) NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No `AccumulateGrad` node fired, so nothing was created.
* (B) Correct; code that iterates over parameters must handle `None` (e.g. unused branches, conditional computation).
* (C) It was reset to `None` before.
* (D) No computation took place.

</details>

---

## Part F — The life of a graph and `retain_graph` (Q55–Q62)

**Q55 (single).** What happens on the second `backward()`?

```python
# no-check
import torch
x = torch.tensor(2.0, requires_grad=True)
y = torch.exp(x) * x
y.backward()
y.backward()
```

- (A) `x.grad` doubles.
- (B) `RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)...`
- (C) Nothing: the second call is ignored.
- (D) `x.grad` is reset.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That would require `retain_graph=True` on the first call.
* (B) The saved tensors of `ExpBackward0` and `MulBackward0` were freed by the first backward.
* (C) PyTorch does not silently ignore it.
* (D) Gradients are never reset by backward.

</details>

**Q56 (single).** Surprisingly, this runs without error. Why?

```python
# no-check
import torch
x = torch.randn(3, requires_grad=True)
y = x.sum()
y.backward()
y.backward()
print(x.grad)     # tensor([2., 2., 2.])
```

- (A) `sum` keeps its graph forever.
- (B) `SumBackward0` saves no tensors (only the input's size), so there is nothing to free; the second pass succeeds and accumulates.
- (C) PyTorch caches the first result.
- (D) 0-d outputs are special-cased.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Graph lifetime does not depend on the operation.
* (B) Verified: the error is raised only when a freed **saved tensor** is accessed. Do not rely on this — `(x * 2).sum()` twice does raise, because `mul` saves a (wrapped scalar) tensor.
* (C) No caching: the gradient is computed again and added (hence 2s).
* (D) The output shape is irrelevant.

</details>

**Q57 (multiple — select all that apply).** Which are legitimate reasons to use `retain_graph=True`?

- (A) Computing several rows of a Jacobian from one forward pass.
- (B) Backpropagating two different losses separately through a shared forward pass.
- (C) Silencing the "backward a second time" error caused by a hidden state carried across training iterations.
- (D) Logging the gradient of each of several outputs of the same forward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) True: several VJPs through the same graph.
* (C) False: that is the classic misuse; the right fix is `detach()` on the carried state, otherwise every step backpropagates through all previous steps and memory grows without bound.

</details>

**Q58 (single).** In a training loop, `total_loss += loss` (with `total_loss` starting at 0.0 and `loss` a tensor that requires grad). What is the consequence?

- (A) None; Python floats absorb tensors.
- (B) `total_loss` becomes a tensor whose graph chains every iteration's graph, keeping them all alive: a memory leak.
- (C) A RuntimeError at the second iteration.
- (D) The gradients of the model are doubled.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `0.0 + tensor` is a tensor with `AddBackward0` (verified: `tot.requires_grad` is `True`).
* (B) Correct: each addition links to the previous one and to the iteration's whole graph.
* (C) No backward is called on `total_loss`, so no error appears — which is why the leak is silent.
* (D) The model's gradients come from `loss.backward()` and are unaffected.

</details>

**Q59 (multiple — select all that apply).** Which fixes avoid keeping graphs alive when logging a loss?

- (A) `total_loss += loss.item()`
- (B) `total_loss += loss.detach()`
- (C) `total_loss += float(loss)`
- (D) `total_loss = total_loss + loss`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (C) Convert to a Python float (a device synchronization on GPU, but graph-free).
* (B) Keeps a tensor (useful to avoid synchronization on GPU) but cuts the graph.
* (D) Same as the leaking `+=`.

</details>

**Q60 (single).** A recurrent loop calls `loss.backward()` every step and carries `h` across steps. Step 1 raises "backward through the graph a second time". The best fix is:

- (A) `loss.backward(retain_graph=True)`
- (B) `h = h.detach()` after each backward
- (C) `torch.no_grad()` around the update of `h`
- (D) Recreate the parameters each step

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Silences the error but backpropagates through all history: quadratic cost and growing memory.
* (B) Keeps the value of the state, cuts the graph (truncated BPTT).
* (C) Would stop gradients flowing through the recurrence **within** a step too, so the parameters get no gradient from it.
* (D) Destroys learning.

</details>

**Q61 (multiple — select all that apply).** After `loss.backward()` (default arguments), which are true?

- (A) `loss.grad_fn` still exists as an object.
- (B) The nodes' saved tensors have been freed.
- (C) The parameters' `.grad` are filled.
- (D) Calling `torch.autograd.grad(loss, params)` now works.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) True: `loss` holds a reference to its node; it is an empty shell.
* (B) True.
* (C) True.
* (D) False in general: it needs the freed saved tensors and raises the same "second time" error.

</details>

**Q62 (single).** What is the default value of `retain_graph` in `torch.autograd.grad`?

- (A) Always `False`
- (B) Always `True`
- (C) Equal to `create_graph`
- (D) `None`, meaning "keep if memory allows"

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A), (B) It is tied to `create_graph`.
* (C) When you build a graph of the backward pass for higher derivatives, you will need the original graph again, so it is retained by default.
* (D) There is no memory-dependent behavior.

</details>

---

## Part G — `no_grad`, `enable_grad`, `set_grad_enabled`, `inference_mode` (Q63–Q72)

**Q63 (single).** `x` requires grad. Inside `with torch.no_grad(): y = x * 2`. What are `y.requires_grad` and `y.is_leaf`?

- (A) `True`, `False`
- (B) `False`, `True`
- (C) `False`, `False`
- (D) `True`, `True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Nothing is recorded in `no_grad`.
* (B) Verified: no `grad_fn`, so it is a leaf that does not require grad.
* (C) Without `grad_fn`, it is a leaf.
* (D) It does not require grad.

</details>

**Q64 (multiple — select all that apply).** Which are typical uses of `torch.no_grad()`?

- (A) Evaluation loops.
- (B) Manual parameter updates `p -= lr * p.grad`.
- (C) Initializing weights in place.
- (D) Turning dropout off.
- (E) Computing metrics on predictions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

* (A), (E) Saves memory and time.
* (B), (C) In-place changes of leaves that require grad are only allowed outside grad mode; and they must not be recorded.
* (D) False: dropout is controlled by `model.eval()`, not by grad mode.

</details>

**Q65 (single).** What is printed?

```python
# no-check
import torch
w = torch.randn(3, requires_grad=True)
with torch.no_grad():
    with torch.enable_grad():
        z = (w * 2).sum()
print(z.requires_grad)
```

- (A) `False`
- (B) `True`
- (C) RuntimeError: nested grad contexts
- (D) `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The innermost context wins; `enable_grad` re-enables recording.
* (B) Correct.
* (C) Nesting is allowed.
* (D) `requires_grad` is a bool.

</details>

**Q66 (single).** `torch.set_grad_enabled(False)` is called as a plain function (not in a `with`). What is its effect?

- (A) None, it only works as a context manager.
- (B) It turns grad mode off for the current thread until turned back on.
- (C) It turns grad mode off for all threads.
- (D) It raises.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It works both ways (verified: `torch.is_grad_enabled()` becomes `False`).
* (B) Correct; grad mode is thread-local. Forgetting to switch it back is a nasty bug, so prefer the `with` form.
* (C) Grad mode is per thread.
* (D) It is valid.

</details>

**Q67 (multiple — select all that apply).** Which are true about `torch.inference_mode()`?

- (A) It disables graph recording, like `no_grad`.
- (B) It also skips version-counter and view tracking for new tensors.
- (C) Tensors created inside can later be saved for backward without problems.
- (D) Outside inference mode, an in-place update of an inference tensor raises.
- (E) Cloning an inference tensor outside inference mode gives a normal tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

* (A), (B) True: that is what makes it faster.
* (C) False: "Inference tensors cannot be saved for backward."
* (D) True (verified: "Inplace update to inference tensor outside InferenceMode is not allowed").
* (E) True: the documented escape hatch.

</details>

**Q68 (single).** `w` requires grad. Inside `with torch.inference_mode(): y = w * 2`. Then `y.requires_grad`, `y.is_inference()` are:

- (A) `True`, `True`
- (B) `False`, `True`
- (C) `False`, `False`
- (D) `True`, `False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No recording happens.
* (B) Verified.
* (C) Any tensor created in inference mode is an inference tensor.
* (D) Both wrong.

</details>

**Q69 (single).** Which statement about `model.eval()` is correct?

- (A) It disables gradient tracking.
- (B) It switches layers such as dropout and batch norm to evaluation behavior, but does not affect autograd.
- (C) It is equivalent to `torch.inference_mode()`.
- (D) It frees the model's gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Gradients are still recorded after `eval()`.
* (B) Correct; for evaluation you typically want both `model.eval()` and `torch.no_grad()`/`inference_mode()`.
* (C) Different mechanisms.
* (D) It does not touch `.grad`.

</details>

**Q70 (multiple — select all that apply).** You want one loop that serves both training and validation. Which constructs fit?

- (A) `with torch.set_grad_enabled(is_train):`
- (B) `with torch.no_grad() if not is_train else contextlib.nullcontext():`
- (C) `torch.inference_mode(mode=not is_train)` as a context manager
- (D) `with torch.enable_grad():` always

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) The canonical way.
* (B) Works, if more verbose.
* (C) `inference_mode` accepts a `mode` flag; with `mode=False` it is a no-op.
* (D) Would record graphs during validation too.

</details>

**Q71 (single).** Is grad mode shared between threads?

- (A) Yes, it is a global flag.
- (B) No, it is thread-local.
- (C) Only on GPU.
- (D) Only for `inference_mode`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It is per thread, so `no_grad` in a data-loading thread does not affect the training thread.
* (B) Correct.
* (C), (D) The rule is device- and mode-independent.

</details>

**Q72 (multiple — select all that apply).** When should you prefer `no_grad` over `inference_mode`?

- (A) When outputs may later be used in computations that require gradients.
- (B) When you update parameters inside an optimizer step.
- (C) For a production inference server that never trains.
- (D) When computing targets in a teacher network whose outputs enter a student's loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (D) Inference tensors cannot be saved for backward; a teacher's outputs often are (e.g. as targets multiplied by student outputs).
* (B) Parameters must remain normal tensors; `torch.optim` uses `no_grad`.
* (C) There `inference_mode` is the better, faster choice.

</details>

---

## Part H — `detach`, `.data`, in-place operations and version counters (Q73–Q82)

**Q73 (multiple — select all that apply).** Which are true for `d = y.detach()`?

- (A) `d` shares storage with `y`.
- (B) `d` shares the version counter with `y`.
- (C) `d.requires_grad` is `False` and `d.is_leaf` is `True`.
- (D) Modifying `d` in place leaves `y` unchanged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) True (the chapter checked `data_ptr()` equality).
* (B) True: which is what lets autograd detect in-place corruption through `d`.
* (C) True.
* (D) False: shared storage means `y` changes too.

</details>

**Q74 (single).** Why is `y.data` dangerous compared with `y.detach()`?

- (A) It copies the data, wasting memory.
- (B) It does not share the version counter, so in-place changes through it can silently corrupt gradients.
- (C) It requires grad.
- (D) It is slower.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It shares storage like `detach()`.
* (B) Correct: the chapter's example produced gradient `[0., 0.]` instead of $e^x$ with no error.
* (C) It does not require grad.
* (D) Speed is not the issue.

</details>

**Q75 (single).** What happens?

```python
# no-check
import torch
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = torch.sigmoid(x)
y.mul_(2)
y.sum().backward()
```

- (A) It works; `x.grad` is `2 * s * (1 - s)`.
- (B) RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation (... is at version 1; expected version 0 ...).
- (C) It works, but `x.grad` is wrong.
- (D) RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `SigmoidBackward0` saved `y` (its output) at version 0; `mul_` bumped it to 1.
* (B) Correct: the version check catches it.
* (C) The version counter prevents silent errors here (unlike `.data`).
* (D) `y` is not a leaf.

</details>

**Q76 (multiple — select all that apply).** Which in-place ops on `y` (a non-leaf, followed by backward through `y`) are safe, i.e. do not raise?

- (A) `y = x + 1; y.mul_(2)`
- (B) `y = torch.exp(x); y.add_(1)`
- (C) `y = x * 3; y.relu_()` (x requires grad, the 3 is a constant)
- (D) `y = torch.tanh(x); y.zero_()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

* (A) `AddBackward0` saves nothing; the subsequent `mul_` saves its scalar. Safe (chapter output `tensor([2., 2., 2.])`).
* (B) `ExpBackward0` saved its output `y`, which is modified: raises.
* (C) `MulBackward0` for `x * 3` saves the scalar and `x`, not its output `y`; `relu_` then saves its own result for its backward. Safe.
* (D) `TanhBackward0` saved its output: raises.

</details>

**Q77 (single).** `w = torch.ones(3, requires_grad=True); w.add_(1)` outside `no_grad` raises:

- (A) `a leaf Variable that requires grad is being used in an in-place operation.`
- (B) `one of the variables needed for gradient computation has been modified`
- (C) Nothing.
- (D) `Inference tensors cannot be saved for backward`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Verified in the chapter.
* (B) That error appears at backward time for saved tensors, not at the in-place call on a leaf.
* (C) It is forbidden in grad mode.
* (D) Unrelated.

</details>

**Q78 (single).** `w = torch.ones(3, requires_grad=True); w[0] = 5` raises:

- (A) Nothing; indexing assignment is allowed.
- (B) `a view of a leaf Variable that requires grad is being used in an in-place operation.`
- (C) `IndexError`
- (D) `TypeError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Index assignment is an in-place `copy_` into a view of `w`.
* (B) Verified.
* (C), (D) The index and value are valid.

</details>

**Q79 (multiple — select all that apply).** About version counters:

- (A) Each in-place op increments the tensor's `_version`.
- (B) A view and its base share one version counter.
- (C) Out-of-place ops increment the version of their inputs.
- (D) Saved tensors record the version at save time and are checked at backward time.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) True (verified: `add_` then index assignment → version 2).
* (B) True (verified: after `v = x[1:]; v.mul_(2)` both report version 3).
* (C) False: inputs are not modified.
* (D) True.

</details>

**Q80 (single).** What do these lines produce?

```python
# no-check
import torch
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 3
y_st = y + (torch.round(y / 4) * 4 - y).detach()
y_st.sum().backward()
print(y_st.detach(), x.grad)
```

- (A) `tensor([4., 8.]) tensor([3., 3.])`
- (B) `tensor([3., 6.]) tensor([3., 3.])`
- (C) `tensor([4., 8.]) tensor([0., 0.])`
- (D) `tensor([4., 8.]) tensor([1., 1.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Forward: $y=(3,6)$, rounded to multiples of 4: $(4,8)$. Backward: the detached correction is a constant, so the gradient is that of $3x$: $(3,3)$. Straight-through estimator.
* (B) The forward value includes the correction.
* (C) Would be the gradient of `round`, which the STE bypasses.
* (D) Forgets the factor 3 from $y=3x$.

</details>

**Q81 (multiple — select all that apply).** Which correctly convert a tensor that requires grad to a NumPy array?

- (A) `t.numpy()`
- (B) `t.detach().numpy()` (CPU tensor)
- (C) `t.detach().cpu().numpy()`
- (D) `t.numpy(force=True)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

* (A) Raises "Can't call numpy() on Tensor that requires grad".
* (B) Works on CPU.
* (C) The portable idiom (works on GPU too).
* (D) `force=True` performs the detach (and device copy) for you.

</details>

**Q82 (single).** `y = x * 2; y.detach_()` where `x` requires grad. Afterwards:

- (A) `y.requires_grad` is `True`.
- (B) `y` is a leaf with `grad_fn = None` and `requires_grad = False`.
- (C) `x` is detached too.
- (D) It raises.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `detach_` detaches `y` itself, in place.
* (B) Verified.
* (C) Only `y` is affected.
* (D) It is allowed on non-leaf (non-view) tensors.

</details>

---

## Part I — Tensor hooks (Q83–Q90)

**Q83 (single).** What is `x.grad`?

```python
# no-check
import torch
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
h = x * 2
h.register_hook(lambda g: g * 10)
(h ** 2).sum().backward()
print(x.grad)
```

- (A) `tensor([ 8., 16., 24.])`
- (B) `tensor([ 80., 160., 240.])`
- (C) `tensor([ 40., 80., 120.])`
- (D) `tensor([20., 40., 60.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is the gradient without the hook: $2h\cdot2=8x$.
* (B) The hook multiplies $\partial L/\partial h=2h=4x$ by 10 before it continues to `x`, then $\times2$: $80x$.
* (C) Forgets the final $\partial h/\partial x=2$.
* (D) Wrong factors.

</details>

**Q84 (multiple — select all that apply).** Which are true about `register_hook`?

- (A) It returns a handle with `.remove()`.
- (B) The hook may return a new gradient or `None` (unchanged).
- (C) The hook may safely modify its argument in place.
- (D) It cannot be registered on a tensor that does not require grad.
- (E) Several hooks on one tensor run in registration order, each receiving the previous one's output.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

* (A), (B) True.
* (C) False: return a new tensor instead; in-place changes can corrupt gradients shared elsewhere.
* (D) True (verified: "cannot register a hook on a tensor that doesn't require gradient").
* (E) True (verified: hooks `g+1` then `g*10` on gradient 1 give 20).

</details>

**Q85 (single).** A hook registered on a **leaf** returns `g * 0 + 7`. After `(x * 3).sum().backward()` with `x = [1., 2.]`, `x.grad` is:

- (A) `[3., 3.]`
- (B) `[7., 7.]`
- (C) `[21., 21.]`
- (D) `[10., 10.]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The hook replaces the gradient before accumulation.
* (B) Verified.
* (C), (D) The hook's return value replaces, it does not combine with, the incoming gradient.

</details>

**Q86 (single).** What does `register_post_accumulate_grad_hook` do?

- (A) Runs before the gradient is accumulated, receiving the gradient.
- (B) Runs after `.grad` of a leaf has been updated, receiving the tensor itself; useful for optimizer-in-backward.
- (C) Runs after the whole backward pass, once per graph.
- (D) Works on non-leaf tensors only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That describes an ordinary leaf hook.
* (B) Correct.
* (C) It fires per tensor, as soon as its gradient is accumulated.
* (D) It works on leaves only (verified: non-leaf raises "post accumulate grad hooks cannot be registered on non-leaf tensors").

</details>

**Q87 (multiple — select all that apply).** Which are good uses of tensor hooks?

- (A) Logging per-layer gradient norms.
- (B) Masking gradients to freeze part of a tensor.
- (C) Per-tensor gradient clipping.
- (D) Changing the forward output of a layer.
- (E) Updating parameters during the backward pass to save memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

* (A)–(C) All modify or observe gradients.
* (D) Tensor hooks only see gradients; forward changes need forward hooks on modules ([Chapter 7](../chapters/07-nn-module.md)) or code changes.
* (E) Via post-accumulate-grad hooks.

</details>

**Q88 (single).** What is stored in `out`?

```python
# no-check
import torch
x = torch.tensor(1.0, requires_grad=True)
out, hs = {}, []
for i in range(3):
    t = x * (i + 1)
    t.register_hook(lambda g: out.__setitem__(i, g.item()))
    hs.append(t)
sum(hs).backward()
print(out)
```

- (A) `{0: 1.0, 1: 1.0, 2: 1.0}`
- (B) `{2: 1.0}`
- (C) `{0: 1.0, 1: 2.0, 2: 3.0}`
- (D) `{}`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Would need `lambda g, i=i: ...` to bind `i` at definition time.
* (B) Verified: Python closures capture the **variable** `i`, which is 2 when the hooks run, so all three write key 2.
* (C) The gradient reaching each `t` is 1 (from the sum); and keys collapse as in (B).
* (D) The hooks do run.

</details>

**Q89 (single).** A hook is registered on a persistent parameter inside the training loop, every iteration, without removing it. After 1000 iterations:

- (A) Only the latest hook runs.
- (B) 1000 hooks run on every backward pass (growing time and, for closures, memory).
- (C) PyTorch deduplicates identical hooks.
- (D) It raises after the first duplicate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Hooks are not replaced.
* (B) Correct: keep the handle and call `.remove()`, or register once outside the loop.
* (C) No deduplication: each lambda is a new object.
* (D) No error.

</details>

**Q90 (multiple — select all that apply).** Hooks on intermediate (non-leaf) tensors:

- (A) fire once the gradient with respect to that tensor is complete (all paths summed);
- (B) can change the gradient that flows further upstream;
- (C) belong to the tensor object, so a new forward pass needs new hooks on the new tensors;
- (D) are run after `.grad` of the leaves has been filled.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) True.
* (C) True: the chapter registered a new hook on the new `h`.
* (D) False: they run before the gradient continues upstream, i.e. before the leaves are reached.

</details>

---

## Part J — Differentiating through tricky operations (Q91–Q97)

**Q91 (single).** `x = torch.tensor(0.0, requires_grad=True)`. Which gradient does PyTorch return for `torch.relu(x)` and `torch.abs(x)` respectively?

- (A) `0.5`, `0.0`
- (B) `0.0`, `0.0`
- (C) `1.0`, `1.0`
- (D) NaN, NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No half-subgradient for ReLU.
* (B) Verified: `relu'(0) = 0`, `sign(0) = 0` for `abs`.
* (C) Neither uses 1.
* (D) Kinks give subgradients, not NaN.

</details>

**Q92 (multiple — select all that apply).** `x = torch.tensor([1., 1., 0.5], requires_grad=True)`. Which are correct?

- (A) `torch.amax(x).backward()` gives `[0.5, 0.5, 0.]`.
- (B) `x.max(0).values.backward()` gives `[1., 0., 0.]`.
- (C) `torch.max(x).backward()` gives `[1., 1., 0.]`.
- (D) `torch.argmax(x)` has `requires_grad=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

* (A) Verified: ties in full reductions split the gradient evenly.
* (B) Verified: the indexed form sends everything to the returned index.
* (C) The gradient is split, so the entries sum to 1, not 2.
* (D) `argmax` returns `int64`, which cannot require grad.

</details>

**Q93 (single).** Why does this give NaN gradients at `x = 0`?

```python
# no-check
y = torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))
```

- (A) `where` has no backward.
- (B) Both branches are differentiated; the unselected branch's derivative $1/(2\sqrt0)=\infty$ is multiplied by 0, and $0\cdot\infty=$ NaN.
- (C) `zeros_like` has an undefined gradient.
- (D) `x > 0` is differentiated.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `WhereBackward0` exists: it masks gradients.
* (B) Correct; fix with the double-`where` trick (feed `sqrt` a safe value where it will be discarded).
* (C) `zeros_like` has zero gradient.
* (D) Boolean conditions are never differentiated.

</details>

**Q94 (single).** `x = torch.tensor(-1.0, requires_grad=True); y = torch.where(x > 0, torch.log(x), x); y.backward()`. What is `x.grad`?

- (A) NaN, because `log(-1)` is NaN.
- (B) `1.0`
- (C) `-1.0`
- (D) `0.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Tempting, but the NaN *value* of the unselected branch is not used in backward; what matters is its **derivative** $1/x=-1$, finite, multiplied by 0 → 0 (verified `x.grad = 1.0`). At $x=0$ the derivative $1/0=\infty$ *would* give NaN.
* (B) The selected branch `x` contributes 1.
* (C) That would be the derivative of the unselected `log` branch.
* (D) The selected branch has derivative 1.

</details>

**Q95 (multiple — select all that apply).** Which expressions give a NaN or infinite gradient at the zero vector/zero scalar input?

- (A) `torch.sqrt((r ** 2).sum())`
- (B) `torch.linalg.vector_norm(r)`
- (C) `torch.sqrt(x)` for scalar `x = 0`
- (D) `torch.sqrt((r ** 2).sum() + 1e-12)`
- (E) `x * torch.log(x)` for `x = 0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

* (A) NaN (verified: `[nan, nan, nan]`).
* (B) Defined as 0 at the origin (verified).
* (C) `inf` (verified).
* (D) Finite: zeros (verified).
* (E) NaN: $\log 0=-\infty$, $0\cdot(-\infty)=$ NaN in the product rule.

</details>

**Q96 (single).** Which way of assembling a tensor from scalars that require grad **keeps** the graph?

- (A) `torch.tensor([x, 2 * x])`
- (B) `torch.stack([x, 2 * x])`
- (C) `torch.tensor([x.item(), 2 * x.item()])`
- (D) `torch.from_numpy(np.array([x.item(), 2 * x.item()]))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) `torch.tensor` copies values into a new leaf (with a warning) — the graph is lost.
* (B) `stack` is a differentiable op (`StackBackward0`).
* (C), (D) Go through Python floats or NumPy: constants.

</details>

**Q97 (multiple — select all that apply).** `x = torch.tensor([3., 1., 2.], requires_grad=True)`. Which are true?

- (A) For `vals, idx = torch.sort(x, descending=True)`, the loss `10 * vals[0] + vals[1]` gives `x.grad == [10., 0., 1.]`.
- (B) `x[torch.tensor([0, 0, 2])].sum()` gives `x.grad == [2., 0., 1.]`.
- (C) `torch.floor_divide(x, 2).sum().backward()` gives zeros.
- (D) `(x.floor() + x).sum().backward()` gives `[1., 1., 1.]`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) Verified: gradients route back through the permutation `[0, 2, 1]`.
* (B) Verified: repeated indices accumulate.
* (C) False: it raises "derivative for aten::floor_divide is not implemented" (verified). `torch.div(x, 2, rounding_mode="floor")` does have a backward, and it returns zeros (verified) — as for every piecewise-constant function.
* (D) `floor` has zero gradient, `x` has 1 (verified with a scalar: 1.0).

</details>

---

## Part K — Training and science applications (Q98–Q100)

**Q98 (single).** In a raw-autograd training step, which order is correct?

- (A) update → zero → backward → forward
- (B) forward → zero grads → backward → update under `no_grad`
- (C) forward → backward → update with grad mode on → zero
- (D) zero → update → forward → backward

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Updates before any gradient exists.
* (B) Correct (zeroing may also happen right before forward; what matters is that it precedes backward and that updates are not recorded).
* (C) Updating a leaf in place in grad mode raises; out-of-place updates would turn parameters into non-leaves.
* (D) Updates with stale gradients from the previous step... which were just zeroed.

</details>

**Q99 (multiple — select all that apply).** Computing interatomic forces as `F = -torch.autograd.grad(E, pos)[0]`:

- (A) gives forces exactly consistent with the energy (up to round-off), important for energy conservation in MD;
- (B) automatically satisfies $\sum_i\mathbf F_i=0$ when $E$ depends only on relative positions;
- (C) requires `pos.requires_grad=True`;
- (D) requires hand-coding $\phi'(r)$;
- (E) should avoid self-distances (zero vectors) inside a hand-written norm to prevent NaN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

* (A), (B) True: the chapter found agreement to `3.55e-15` and a total force of `2.89e-15`.
* (C) True: we differentiate with respect to positions.
* (D) False: that is the point of autograd.
* (E) True: use $i<j$ pairs, mask the diagonal or use `vector_norm`.

</details>

**Q100 (single).** In the differentiable projectile example, the `if pos[1] >= 0 and new_pos[1] < 0:` test is evaluated on tensors. What does autograd do with it?

- (A) Differentiates the condition with a smooth approximation.
- (B) Records only the branch actually taken; the condition itself is not differentiated, but the interpolation formula inside is.
- (C) Raises because `if` on a tensor is not allowed.
- (D) Disables gradients for the rest of the loop.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) PyTorch never smooths control flow.
* (B) Correct: define-by-run records what executed; the landing point still depends differentiably on the trajectory through the interpolation.
* (C) A one-element boolean tensor converts to a Python bool.
* (D) Grad mode is unaffected.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can reason about autograd's internals and debug gradient problems confidently. |
| 75–89 | Solid: revisit the parts where you missed questions, especially Parts F and H. |
| 55–74 | Working knowledge: rerun the chapter's code blocks and redo the ★★ exercises. |
| below 55 | Re-read [Chapter 4](../chapters/04-autograd-basics.md) section by section and retake the quiz after a day. |
