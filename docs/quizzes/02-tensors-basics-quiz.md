# Chapter 2 quiz — Tensors I: creation, dtypes, devices, shapes and indexing

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 2](../chapters/02-tensors-basics.md), grouped by concept. **(single)** questions have exactly one correct option; **(multiple — select all that apply)** questions have one or more. Predict-the-output questions are the heart of this chapter: write your prediction down *before* opening the explanation. Every printed output quoted in an explanation was produced by PyTorch 2.x on the CPU.

---

## Part A — Anatomy of a tensor (Q1–Q8)

**Q1 (single).** What is `torch.zeros(2, 3, 5).nbytes`?

- (A) 120
- (B) 240
- (C) 960
- (D) 30

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- $2\cdot3\cdot5 = 30$ elements of float32 (4 bytes each): $30\times4 = 120$ (verified).
- (B) assumes 8-byte elements (float64).
- (C) multiplies by 32, confusing bits with bytes.
- (D) is `numel()`, not bytes.

</details>

**Q2 (multiple — select all that apply).** Which expressions are `True` for `x = torch.zeros(2, 3)`?

- (A) `x.shape == (2, 3)`
- (B) `x.ndim == 6`
- (C) `x.dim() == 2`
- (D) `isinstance(x.shape, tuple)`
- (E) `x.size(1) == 3`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Right: `torch.Size` compares equal to a tuple with the same entries.
- (B) Wrong: `ndim` is the number of dimensions (2); 6 is `numel()`.
- (C) Right: `dim()` is the same as `ndim`.
- (D) Right: `torch.Size` subclasses `tuple`.
- (E) Right: `size(d)` returns the length of dimension `d`.

</details>

**Q3 (single).** What is the *rank* (`ndim`) of `torch.tensor(7.0)`?

- (A) 7
- (B) 1
- (C) 0
- (D) undefined; it is not a tensor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- A Python number gives a 0-dimensional tensor with shape `()` and one element.
- (A) confuses value with rank.
- (B) would be `torch.tensor([7.0])`, shape `(1,)`.
- (D) Wrong: 0-dim tensors are full tensors (losses are 0-dim tensors).

</details>

**Q4 (multiple — select all that apply).** Which statements about tensor *layout* are correct?

- (A) Layout and dtype are two names for the same attribute.
- (B) Ordinary dense tensors have layout `torch.strided`.
- (C) COO sparse tensors have layout `torch.sparse_coo`.
- (D) `torch.contiguous_format` is a memory format (an argument of `contiguous()`), not a layout.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: dtype is the element type; layout is how elements are organized.
- (B) Right: dense tensors map indices to memory through strides.
- (C) Right: sparse layouts are covered in Chapter 6.
- (D) Right: memory formats (`contiguous_format`, `channels_last`) describe stride orderings *within* the strided layout (Chapter 3).

</details>

**Q5 (multiple — select all that apply).** Which are correct statements about `torch.Tensor` versus `torch.tensor`?

- (A) `torch.Tensor` is the class; `torch.tensor` is a factory function.
- (B) `torch.Tensor([1, 2])` produces a `float32` tensor even though the inputs are ints.
- (C) `torch.Tensor(3)` creates a tensor containing the number 3.
- (D) `torch.tensor([1, 2])` produces an `int64` tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: the legacy constructor always uses the default float dtype (verified `torch.float32`).
- (C) Wrong: an integer argument is interpreted as a *size*: `torch.Tensor(3)` is an uninitialized tensor of shape `(3,)` (verified). This ambiguity is why the legacy constructor should be avoided.
- (D) Right: Python ints infer `int64`.

</details>

**Q6 (single).** A float32 batch of shape `(64, 3, 128, 128)` occupies approximately:

- (A) 3 MB
- (B) 50 MB
- (C) 201 MB
- (D) 12.6 MB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- $64\cdot3\cdot128\cdot128 = 3{,}145{,}728$ elements $\times 4$ bytes $= 12{,}582{,}912$ bytes $\approx 12.6$ MB.
- (A) is the element count in millions, forgetting the 4 bytes.
- (B) and (C) are off by factors of 4 and 16.

</details>

**Q7 (multiple — select all that apply).** Which methods return information about the memory used by a tensor's elements?

- (A) `nbytes`
- (B) `element_size()`
- (C) `numel()`
- (D) `itemsize`
- (E) `requires_grad`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (B), (D) Right: bytes per element (the method and the NumPy-style attribute).
- (A) Right: total bytes, `numel() * element_size()`.
- (C) Wrong: number of elements, not bytes (needed to compute bytes, but not itself a memory size).
- (E) Wrong: an autograd flag.

</details>

**Q8 (single).** `torch.zeros(3).type()` returns:

- (A) `torch.float32`
- (B) `'torch.FloatTensor'`
- (C) `'float'`
- (D) `<class 'torch.Tensor'>`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `Tensor.type()` with no argument returns the legacy type string (`'torch.FloatTensor'` on the CPU, `'torch.cuda.FloatTensor'` on CUDA).
- (A) is `x.dtype`; (D) is `type(x)`; (C) is nothing PyTorch returns. Prefer `dtype` and `device` in new code.

</details>

---

## Part B — Creating tensors from data (Q9–Q17)

**Q9 (single).** What is `torch.tensor([True, 2]).dtype`?

- (A) An error because types are mixed.
- (B) `torch.bool`
- (C) `torch.float32`
- (D) `torch.int64`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Mixed inputs take the highest category present: bool < int, so `int64` (verified).
- (A) Wrong: mixing Python bool/int/float/complex is allowed.
- (B) would require all elements to be bool.
- (C) would require a float element.

</details>

**Q10 (single).** What is `torch.tensor([1, 2.0, 3j]).dtype`?

- (A) `torch.float32`
- (B) `torch.int64`
- (C) `torch.complex64`
- (D) `torch.complex128`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- The complex element raises the category to complex; the default complex dtype corresponds to the default float32, i.e. `complex64` (verified).
- (A) and (B) ignore the complex element.
- (D) would be the result if the default dtype were float64.

</details>

**Q11 (multiple — select all that apply).** `a = np.arange(4, dtype=np.float32)`. Which of the following tensors change when you later execute `a[0] = 100`?

- (A) `torch.as_tensor(a)`
- (B) `torch.as_tensor(a, dtype=torch.float64)`
- (C) `torch.from_numpy(a)`
- (D) `torch.tensor(a)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Right: `as_tensor` shares when no dtype/device conversion is needed.
- (B) Wrong: converting to float64 forces a copy.
- (C) Right: `from_numpy` always shares memory.
- (D) Wrong: `torch.tensor` always copies.

</details>

**Q12 (single).** You load data with `np.loadtxt`, convert with `torch.tensor(arr)`, and multiply by a model's `float32` weight matrix with `@`. What happens?

- (A) It works and returns float64 for the whole model.
- (B) A dtype error: the data are `float64` (NumPy's default), and `matmul` requires both operands to have the same dtype.
- (C) PyTorch converts the weights to float64 permanently.
- (D) It works and returns float32.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `torch.tensor` keeps NumPy's `float64`. Elementwise ops would promote, but `matmul`/`nn.Linear` raise "expected m1 and m2 to have the same dtype" (or similar). Convert at the boundary with `.float()` or `dtype=torch.float32`.
- (C) Wrong: weights never change dtype implicitly.
- (D) and (A) Wrong: no automatic promotion for matmul.

</details>

**Q13 (single).** What does `torch.tensor([[1, 2], [3]])` do?

- (A) Raises `ValueError` because the nested list is ragged.
- (B) Creates a tensor of shape `(2,)` holding Python lists.
- (C) Pads the second row with 0.
- (D) Creates a nested tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Tensors are rectangular; ragged input raises `ValueError` (verified in the chapter).
- (B) Wrong: tensors cannot hold Python objects.
- (C) Wrong: no implicit padding (use `torch.nn.utils.rnn.pad_sequence` or your own padding).
- (D) Wrong: nested tensors must be created explicitly with `torch.nested`.

</details>

**Q14 (multiple — select all that apply).** You have a tensor `t` and want an independent copy that is not attached to any autograd graph. Which are appropriate?

- (A) `t.detach().clone()`
- (B) `torch.tensor(t)` (works, but warns and recommends one of the above)
- (C) `t.clone().detach()`
- (D) `t.view_as(t)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (C) Right: `clone` copies the data; `detach` cuts the graph. `detach().clone()` avoids recording the clone in the graph.
- (B) Right in effect: it copies and detaches, but emits a `UserWarning` ("To copy construct from a tensor, it is recommended to use sourceTensor.detach().clone()...").
- (D) Wrong: `view_as` returns a *view* sharing memory, still attached to the graph.

</details>

**Q15 (single).** Which function interprets a Python `bytes` or `bytearray` object as a 1-D tensor without copying?

- (A) `torch.tensor`
- (B) `torch.load`
- (C) `torch.frombuffer`
- (D) `torch.from_numpy`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- `torch.frombuffer(buf, dtype=...)` shares the buffer's memory.
- (A) copies (and does not accept raw bytes as numeric data in that way).
- (B) reads serialized files.
- (D) requires a NumPy array.

</details>

**Q16 (single).** What is the shape of `torch.tensor([3])` compared with `torch.tensor(3)`?

- (A) `(1,)` and `()`
- (B) both `()`
- (C) `(1,)` and `(1,)`
- (D) `(3,)` and `()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- A one-element list gives a 1-D tensor of length 1; a bare number gives a 0-dim tensor. Both have `numel() == 1`, so `.item()` works on both (verified).
- (D) confuses the value 3 with a length.

</details>

**Q17 (multiple — select all that apply).** Which statements about `torch.as_tensor` are correct?

- (A) It accepts lists, NumPy arrays and tensors.
- (B) Passing `device="cuda"` for a NumPy input necessarily copies.
- (C) It avoids a copy when the input is already a tensor or array with the requested dtype and device.
- (D) It always returns a tensor that shares memory with its input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right.
- (B) Right: NumPy arrays live in host memory; a CUDA tensor needs a transfer.
- (C) Right.
- (D) Wrong: lists are always copied, and dtype/device changes force copies.

</details>

---

## Part C — Factory functions and random sampling (Q18–Q28)

**Q18 (single).** What does `torch.arange(0, 5, 2)` return?

- (A) `tensor([0, 2, 4, 6])`
- (B) `tensor([0., 2.5, 5.])`
- (C) `tensor([2, 4])`
- (D) `tensor([0, 2, 4])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Start 0, step 2, strictly below 5: 0, 2, 4; integer arguments give `int64` (verified).
- (A) goes past the end. (B) is `linspace(0, 5, 3)`. (C) skips the start.

</details>

**Q19 (single).** What does `torch.linspace(0, 10, 3)` return?

- (A) `tensor([0., 3.3333, 6.6667])`
- (B) `tensor([ 0.,  5., 10.])`
- (C) `tensor([0., 3., 6., 9.])`
- (D) `tensor([0, 5, 10])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Exactly 3 points including both ends, in the default float dtype (verified).
- (A) excludes the end point (that would be `arange(0, 10, 10/3)`).
- (C) is `arange(0, 10, 3).float()`.
- (D) has an integer dtype, but `linspace` returns floats by default.

</details>

**Q20 (multiple — select all that apply).** Which statements about `torch.arange` with floating-point steps are true?

- (A) `torch.arange(1, 1.3, 0.1)` has 4 elements in PyTorch 2.x.
- (B) `torch.linspace` is preferable when you want a fixed number of points between two float end points.
- (C) The number of elements is computed in floating point and may be one more or one fewer than expected.
- (D) `torch.arange(5.0)` has dtype `int64`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: verified, including a value just below 1.3.
- (B) Right.
- (C) Right: $\lceil(\text{end}-\text{start})/\text{step}\rceil$ in floating point.
- (D) Wrong: any float argument makes the result the default float dtype (`float32`, verified).

</details>

**Q21 (multiple — select all that apply).** Which statements about `torch.empty(3)` are correct?

- (A) It is the cheapest allocation because it skips initialization.
- (B) Its values are arbitrary leftovers in memory, so they must not be used before being overwritten.
- (C) Its values are guaranteed to be zeros.
- (D) It is appropriate as an output buffer or before an in-place fill such as `uniform_()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: they may look like zeros, garbage or NaN.
- (C) Wrong: use `torch.zeros` for that.
- (D) Right: that is its intended use.

</details>

**Q22 (multiple — select all that apply).** `x = torch.randn(2, 3, dtype=torch.float64)`. Which tensors are `float64`?

- (A) `torch.zeros_like(x)`
- (B) `x.new_tensor([1, 2])`
- (C) `torch.zeros(5)`
- (D) `x.new_zeros(5)`
- (E) `torch.ones_like(x, dtype=torch.int32)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: `*_like` copies dtype and device.
- (B) Right: `new_tensor` converts the data to `x`'s dtype (verified).
- (C) Wrong: plain factories use the default dtype, float32.
- (D) Right: `new_*` uses `x`'s dtype with a new shape.
- (E) Wrong: an explicit `dtype` overrides.

</details>

**Q23 (single).** What does `torch.full((2,), 7).dtype` return?

- (A) `torch.float32`
- (B) `torch.int32`
- (C) `torch.int64`
- (D) `torch.float64`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- In PyTorch 2.x, `full` infers the dtype from the fill value: an int gives `int64`, a float gives the default float, a bool gives `bool` (verified).
- (A) was the behaviour of old versions (before 1.8) with a deprecation warning.

</details>

**Q24 (single).** How do you draw samples from a uniform distribution on $[-2, 3)$?

- (A) `torch.randn(n) * 5 - 2`
- (B) `torch.rand(n) * 5 - 2`
- (C) `torch.rand(n) * 3 - 2`
- (D) `torch.randint(-2, 3, (n,))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- $a + (b-a)U$ with $U\sim\mathcal{U}[0,1)$: $-2 + 5U$. Equivalent: `torch.empty(n).uniform_(-2, 3)`.
- (C) gives $[-2, 1)$. (A) is a Gaussian. (D) gives integers $-2..2$.

</details>

**Q25 (multiple — select all that apply).** Which statements about random number generation are correct?

- (A) `torch.manual_seed(s)` seeds the global CPU generator and all CUDA generators.
- (B) The same seed gives the same CPU values on CPU and CUDA.
- (C) Passing `generator=g` uses a private generator and leaves the global stream untouched.
- (D) `torch.multinomial(w, k, replacement=True)` never returns an index whose weight is 0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right.
- (B) Wrong: CUDA uses a different generator algorithm (Philox), so values differ from the CPU's.
- (C) Right.
- (D) Right: probability proportional to weight; zero weight means never sampled (as the chapter's example showed).

</details>

**Q26 (single).** With `xs, ys = torch.meshgrid(torch.arange(3), torch.arange(2), indexing="ij")`, what is `xs.shape` and `xs[2, 1]`?

- (A) `(3, 2)`, 2
- (B) `(6,)`, 2
- (C) `(2, 3)`, 1
- (D) `(3, 2)`, 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- With `"ij"` indexing the output has shape `(len(first), len(second)) = (3, 2)` and `xs[i, j] = first[i]`, so `xs[2, 1] = 2`.
- (C) is the `"xy"` shape. (D) gives `ys[2, 1]`. (B) flattens.

</details>

**Q27 (single).** What does `torch.diag(M)` return when `M` is a 3×3 matrix, and when `M` is a 1-D tensor of length 3?

- (A) The trace for a matrix; the norm for a vector.
- (B) A 3×3 matrix in both cases.
- (C) An error for vectors.
- (D) The diagonal (length 3) for a matrix; a 3×3 diagonal matrix for a vector.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `torch.diag` is dual-purpose like NumPy's `diag`. For an unambiguous API use `torch.diagonal` (matrix → diagonal, supports batches) and `torch.diag_embed` (vectors → diagonal matrices, supports batches).
- (A), (B), (C) are wrong.

</details>

**Q28 (multiple — select all that apply).** Which calls produce a tensor whose values are *deterministic* (independent of any seed)?

- (A) `torch.empty(4)`
- (B) `torch.linspace(0, 1, 4)`
- (C) `torch.eye(4)`
- (D) `torch.randperm(4)`
- (E) `torch.triu(torch.ones(4, 4))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, E.**

- (B), (C), (E) Right: pure functions of their arguments.
- (A) Wrong: uninitialized memory; not random in a statistical sense but not deterministic either.
- (D) Wrong: random.

</details>

---

## Part D — Dtypes and casting (Q29–Q40)

**Q29 (single).** What is the largest finite `float16` value?

- (A) 65504
- (B) $3.4\times10^{38}$
- (C) 32767
- (D) 65535

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `torch.finfo(torch.float16).max` is 65504 (5 exponent bits).
- (C) is the int16 maximum. (B) is the float32 (and bfloat16) maximum. (D) is the uint16 maximum.

</details>

**Q30 (multiple — select all that apply).** Which statements about bfloat16 compared with float16 are correct?

- (A) bfloat16's machine epsilon ($7.8\times10^{-3}$) is larger than float16's ($9.8\times10^{-4}$).
- (B) Both use 16 bits per element.
- (C) Training in bfloat16 usually does not need loss scaling.
- (D) bfloat16 has the same exponent range as float32.
- (E) bfloat16 has more mantissa bits than float16.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: fewer mantissa bits means coarser precision.
- (B) Right.
- (C) Right: its wide range prevents gradient underflow, the problem loss scaling solves for float16.
- (D) Right: 8 exponent bits, like float32.
- (E) Wrong: bfloat16 has 7 mantissa bits, float16 has 10.

</details>

**Q31 (single).** What does `torch.tensor([-0.7, 2.5]).int()` contain?

- (A) `[-1, 2]`
- (B) `[-1, 3]`
- (C) `[0, 2]`
- (D) `[0, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Float-to-integer casts truncate toward zero: $-0.7\to0$, $2.5\to2$ (verified).
- (B) is rounding away from zero / ceiling of magnitude. (A) is `floor`. (D) is round-half-up.

</details>

**Q32 (single).** What does this print?

```python
# no-check
a = torch.tensor(200, dtype=torch.uint8)
b = torch.tensor(100, dtype=torch.uint8)
print(a + b)
```

- (A) `tensor(300, dtype=torch.uint8)`
- (B) `tensor(44, dtype=torch.uint8)`
- (C) A `RuntimeError` for overflow.
- (D) `tensor(255, dtype=torch.uint8)` (saturation)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Integer arithmetic wraps modulo $2^8$: $300 - 256 = 44$ (verified). No error, no warning.
- (A) is not representable in uint8. (D) would be saturating arithmetic, which PyTorch does not use. (C) Wrong: overflow is silent.

</details>

**Q33 (multiple — select all that apply).** Which of these are integer-overflow or precision traps that happen *silently* (no error)?

- (A) `torch.tensor(65520.).half()`
- (B) `torch.tensor([2]) ** -1`
- (C) `torch.tensor(16777217.0)` (stored as float32)
- (D) `torch.tensor([1, 2], dtype=torch.int8) * 1000`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: overflows to `inf` (values above 65504 that round up).
- (B) Wrong: this one *does* raise: "Integers to negative integer powers are not allowed." (verified).
- (C) Right: becomes 16777216.0.
- (D) Right: the Python int keeps the int8 dtype, and $1000\cdot1 \bmod 256$ wraps to `[-24, -48]` (verified).

</details>

**Q34 (single).** Why should class labels for `nn.CrossEntropyLoss` and indices for `gather`/`index_select` be `int64`?

- (A) Because int64 is faster than int32.
- (B) Because float labels are converted to int64 automatically.
- (C) Because int32 cannot hold class numbers.
- (D) Because these operations are implemented for `int64` (long) indices; other integer types raise errors or are unsupported in many kernels.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: it uses more memory, not less.
- (B) Wrong: float targets mean "class probabilities" for `CrossEntropyLoss`, a different mode, not an automatic conversion.
- (C) Wrong: int32 is wide enough in principle.
- (D) Right: the long-index convention is pervasive in PyTorch's API (some kernels now accept int32 too, but int64 is the safe default).

</details>

**Q35 (multiple — select all that apply).** Which values reported by `torch.finfo` are correct?

- (A) `torch.finfo(torch.float16).eps` $\approx 1.19\times10^{-7}$
- (B) `torch.finfo(torch.float32).eps` $\approx 1.19\times10^{-7}$
- (C) `torch.finfo(torch.float64).eps` $\approx 2.22\times10^{-16}$
- (D) `torch.finfo(torch.float32).tiny` $\approx 1.18\times10^{-38}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: float16's eps is $2^{-10}\approx9.77\times10^{-4}$.
- (B) Right: $2^{-23}$ for 23 mantissa bits.
- (C) Right: $2^{-52}$.
- (D) Right: the smallest positive normal float32.

</details>

**Q36 (multiple — select all that apply).** Which expressions evaluate to `True`?

- (A) `torch.tensor([0.1, 0.2]).sum() == 0.3`
- (B) `torch.tensor(0.1, dtype=torch.float64) + 0.2 == 0.3`
- (C) `torch.tensor(16777217.0).item() == 16777216.0`
- (D) `(torch.tensor(1.0) + 1e-8).item() == 1.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right (verified `tensor(True)`): in float32, `0.1 + 0.2` rounds to the same float32 number as `0.3` (the comparison converts 0.3 to float32). A lucky coincidence; never rely on exact float equality.
- (B) Wrong (verified `tensor(False)`): in float64, $0.1 + 0.2 = 0.30000000000000004 \neq 0.3$, exactly as in plain Python.
- (C) Right: $2^{24}+1$ is not representable in float32.
- (D) Right: $10^{-8}$ is below half of float32's epsilon, so the sum rounds back to 1.

</details>

**Q37 (single).** What does `torch.tensor([-0.5, 0.5, 1.5, 2.5]).round()` return?

- (A) `[0., 1., 2., 3.]`
- (B) `[-0., 0., 2., 2.]`
- (C) `[-1., 1., 2., 3.]`
- (D) `[-1., 0., 1., 2.]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `round` rounds half to even ("banker's rounding"): $-0.5\to-0$, $0.5\to0$, $1.5\to2$, $2.5\to2$.
- (C) is round half away from zero. (A) is round half up. (D) is floor/truncation-like.

</details>

**Q38 (multiple — select all that apply).** Which are valid ways to convert `x` (float32) to float64?

- (A) `x.float64()`
- (B) `x.type(torch.float64)`
- (C) `x.double()`
- (D) `x.to(torch.float64)`
- (E) `x.to(dtype=torch.double)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (C), (D), (E) Right: `torch.double` is an alias of `torch.float64`.
- (A) Wrong: there is no `float64()` method.
- (B) Right: `type(dtype)` converts (legacy but works).

</details>

**Q39 (single).** What does `torch.set_default_dtype(torch.float64)` change?

- (A) The dtype used by floating-point factory functions and by `torch.tensor` for Python floats created afterwards.
- (B) The dtype of integer tensors.
- (C) Only the dtype of model parameters created on the GPU.
- (D) The dtype of every existing tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: including `nn.Linear` parameters created afterwards. Use it only at the top of scripts you own.
- (B) Wrong: integer defaults stay `int64`.
- (C) Wrong: it applies on every device.
- (D) Wrong: existing tensors are untouched.

</details>

**Q40 (single).** Which statement about integer tensors and `mean` is true?

- (A) It returns a Python float.
- (B) `torch.tensor([1, 2]).mean()` returns `tensor(1)` by integer division.
- (C) It raises an error; convert with `.float()` first (or pass `dtype=torch.float32`).
- (D) It returns `tensor(1.5000)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- `mean` refuses integer inputs: "mean(): could not infer output dtype. Input dtype must be either a floating point or complex dtype." (verified).
- (A), (B), (D) describe behaviours PyTorch does not have (NumPy would return 1.5).

</details>

---

## Part E — Type promotion (Q41–Q52)

**Q41 (single).** What is the dtype of `torch.tensor([1, 2], dtype=torch.int32) + 2.5`?

- (A) `torch.int32`
- (B) `torch.int64`
- (C) `torch.float64`
- (D) `torch.float32`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- The Python float raises the category to floating; a Python scalar contributes only the *default* dtype of its category: float32.
- (A) ignores the category change. (C) would be NumPy-like behaviour or a float64 default. (B) is unrelated.

</details>

**Q42 (single).** What is the dtype of `torch.tensor([1, 2], dtype=torch.int32) + torch.tensor(1.0, dtype=torch.float64)` (the second operand is 0-dim)?

- (A) `torch.float64`
- (B) `torch.int32`
- (C) `torch.int64`
- (D) `torch.float32`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- The 0-dim tensor has a higher category (floating) than the dimensioned integer tensor, so the promotion is decided by the 0-dim tensors of that category: their actual dtype, float64 (verified).
- (D) is what a Python float would give.

</details>

**Q43 (single).** What is the dtype of `torch.tensor([1.0, 2.0], dtype=torch.float16) + torch.tensor(1.0, dtype=torch.float64)`?

- (A) `torch.float64`
- (B) `torch.float32`
- (C) An error.
- (D) `torch.float16`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Same category (floating); the dimensioned tensor already has the highest category, so 0-dim tensors are ignored: float16. This protects half-precision code from accidental upcasting by scalar tensors.
- (A) would be the result if both were dimensioned.

</details>

**Q44 (multiple — select all that apply).** Which results are correct?

- (A) `float16` tensor + `bfloat16` tensor → `float32`
- (B) `uint8` tensor + `int8` tensor → `int16`
- (C) `float32` 0-dim + `float64` 0-dim → `float64`
- (D) `int32` tensor * `int64` tensor (both 1-D) → `int64`
- (E) `bool` tensor + `bool` tensor → `int64`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: neither 16-bit format contains the other.
- (B) Right: neither contains the other's range.
- (C) Right: both 0-dim, same kind, so ordinary lattice promotion (verified).
- (D) Right: same kind and category, the lattice picks the larger (verified).
- (E) Wrong: stays `bool` (acts as logical OR).

</details>

**Q45 (multiple — select all that apply).** With `a = torch.tensor([3])` and `b = torch.tensor([2])` (both int64), which results are correct?

- (A) `torch.div(a, b, rounding_mode="floor")` is `tensor([1])` (int64).
- (B) `a / b` is `tensor([1.5000])` (float32).
- (C) `a // b` is `tensor([1])` (int64).
- (D) `a / b` is `tensor([1])`, integer division.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: `torch.div` with a rounding mode keeps the integer dtype (`"trunc"` is the other mode).
- (B) Right: true division of integers gives the default float dtype, like Python 3's `/`.
- (C) Right: floor division keeps integers.
- (D) Wrong: that was C-style behaviour of very old PyTorch versions.

</details>

**Q46 (multiple — select all that apply).** Which results are correct for integer tensors?

- (A) `torch.fmod(torch.tensor([-7]), 3)` gives `tensor([-1])` (sign of the dividend).
- (B) `torch.tensor([-7]) // 2` gives `tensor([-4])` (floor division).
- (C) `torch.tensor([-7]) // 2` gives `tensor([-3])` (truncation).
- (D) `torch.tensor([-7]) % 3` gives `tensor([2])` (result has the sign of the divisor).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: C-style remainder, $-7 = 3\cdot(-2) - 1$ (verified).
- (B) Right: $\lfloor -3.5\rfloor = -4$, matching Python (verified).
- (C) Wrong: that is truncation (`torch.div(a, b, rounding_mode="trunc")`).
- (D) Right: Python-style modulo, $-7 = 3\cdot(-3) + 2$ (verified).

</details>

**Q47 (single).** Why does `x = torch.tensor([1, 2]); x += 0.5` fail?

- (A) Because `x` requires grad.
- (B) 0.5 must be a tensor.
- (C) In-place ops write into `x`'s existing int64 storage, and the float result cannot be cast back under the same-kind rule.
- (D) Python does not allow `+=` on tensors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Error: "result type Float can't be cast to the desired output type Long" (verified). Use `x = x + 0.5` to get a new float tensor.
- (A), (B), (D) Wrong.

</details>

**Q48 (single).** `torch.can_cast(torch.float64, torch.float16)` returns:

- (A) `False`, because precision would be lost.
- (B) `True`, because both are floating types (same kind), even though precision is lost.
- (C) An error.
- (D) `True` only on GPUs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `can_cast` checks the *kind* (category) rule used by in-place ops, not value preservation (verified `True`). Downcasting within a category is allowed; `can_cast(complex64, float32)` and `can_cast(float32, int32)` are `False`.
- (A) confuses the rule with lossless casting.

</details>

**Q49 (single).** What does `torch.tensor([1], dtype=torch.int8) + 300` return?

- (A) `tensor([301], dtype=torch.int16)`
- (B) `tensor([45], dtype=torch.int8)`
- (C) An overflow error.
- (D) `tensor([301])` (int64)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- The Python int has the lowest priority and the same category, so the result dtype is int8 (verified `torch.result_type` is int8), and $301 \bmod 256 = 45$ (verified). Promotion rules look at types, not values.
- (A), (D) assume value-based promotion. (C) Wrong: silent wrap-around.

</details>

**Q50 (multiple — select all that apply).** Which tools compute or check promotion without running an arithmetic operation?

- (A) `torch.result_type(a, b)`
- (B) `torch.promote_types(dt1, dt2)`
- (C) `torch.get_default_dtype()`
- (D) `torch.can_cast(from_dt, to_dt)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: takes tensors or scalars and applies all rules including dimension priority.
- (B) Right: applies the lattice to two dtypes.
- (C) Wrong: reports the default float dtype, which is one input to the rules but does not compute a promotion.
- (D) Right: the same-kind cast check.

</details>

**Q51 (single).** What is `(torch.tensor([True]) * 2.0).dtype`?

- (A) `torch.int64`
- (B) `torch.float64`
- (C) `torch.bool`
- (D) `torch.float32`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- The Python float raises the category from bool to floating, so the default float (verified).
- (C) ignores the scalar's category. (A) would be the result with a Python int (verified `torch.tensor([1]) + True` stays int64; `bool tensor + int` gives int64). (B) would require float64 default.

</details>

**Q52 (single).** NumPy and PyTorch differ on `x / 2` where `x` is an integer array/tensor. Which is correct?

- (A) NumPy gives float64; PyTorch gives float32 (its default float dtype).
- (B) NumPy gives float32; PyTorch gives float64.
- (C) Both give float64.
- (D) Both give int64.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- NumPy's default float is float64; PyTorch's is float32 (verified `(np.array([1, 2]) / 2).dtype` is float64).
- (B), (C), (D) Wrong.

</details>

---

## Part F — Devices and the meta device (Q53–Q60)

**Q53 (multiple — select all that apply).** Which statements about `torch.device` objects are correct?

- (A) `torch.device("cpu").index` is `None`.
- (B) `torch.device("cuda")` raises an error on a CPU-only machine.
- (C) `torch.device("cuda:1").index` is `1`.
- (D) `torch.device("cuda") == torch.device("cuda:0")` is `False`, because the first has no index.
- (E) For a tensor on GPU 0, `x.device.type == "cuda"` is `True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (D) Right (verified): device objects compare type *and* index; compare `.type` if you only care about the kind of device.
- (A), (C) Right (verified).
- (B) Wrong: creating a device object does not touch the hardware; only allocating on it does.
- (E) Right.

</details>

**Q54 (multiple — select all that apply).** What can you do with tensors on the `meta` device?

- (A) Instantiate very large modules without allocating memory.
- (B) Compute output shapes and dtypes of operations.
- (C) Read their values with `.tolist()`.
- (D) Materialize a module later with `module.to_empty(device=...)` followed by initialization.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Right.
- (C) Wrong: there is no data; `.tolist()` raises `NotImplementedError: Cannot copy out of meta tensor; no data!` (verified).

</details>

**Q55 (single).** Inside a function that receives `x`, which line creates an identity matrix that will work on any device and dtype?

- (A) `torch.eye(n).cuda()`
- (B) `torch.eye(n, dtype=torch.float64)`
- (C) `torch.eye(n, device=x.device, dtype=x.dtype)`
- (D) `torch.eye(n)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Take device and dtype from the input.
- (D) is float32 on the CPU. (A) breaks on CPU-only machines and ignores dtype. (B) ignores device and may mismatch dtype.

</details>

**Q56 (multiple — select all that apply).** Which statements about `x.to("cuda", non_blocking=True)` are correct?

- (A) `x.pin_memory()` or `DataLoader(pin_memory=True)` produce pinned host tensors.
- (B) It always makes the copy faster regardless of memory type.
- (C) It can overlap the host-to-device copy with computation when `x` is in pinned memory.
- (D) It modifies `x` in place.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Right.
- (B) Wrong: with pageable memory the copy is effectively synchronous.
- (C) Right.
- (D) Wrong: it returns a new tensor on the device.

</details>

**Q57 (single).** Why is `torch.tensor([0.5, 0.5]).to("cuda")` inside a training loop a bad idea?

- (A) It creates a CPU tensor and copies it to the GPU every iteration (an allocation, a transfer and potential synchronization); create the constant once on the device, or register it as a buffer.
- (B) It leaks GPU memory permanently.
- (C) It is a syntax error.
- (D) It changes the random seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) Wrong; the cost is per-iteration overhead.

</details>

**Q58 (single).** What does `with torch.device("meta"): layer = nn.Linear(100_000, 100_000)` allocate?

- (A) 40 GB of float32.
- (B) An error because the layer is too big.
- (C) 40 GB on disk.
- (D) No storage for parameters: the weight is a meta tensor with shape `(100000, 100000)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- The `torch.device` context manager makes factory functions default to meta; the chapter's example reports 10,000,100,000 parameters on device `meta` with no memory used.
- (A), (B), (C) Wrong.

</details>

**Q59 (multiple — select all that apply).** Which device strings are valid in PyTorch 2.x?

- (A) `"cuda:1"`
- (B) `"mps"`
- (C) `"gpu"`
- (D) `"meta"`
- (E) `"cpu"`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (E)–(D) Right.
- (C) Wrong: there is no generic `"gpu"` device type; use `"cuda"` (also used for ROCm builds) or `"mps"`.

</details>

**Q60 (single).** `torch.set_default_device("cuda")` is called at the top of a script. What happens to `torch.zeros(3)` afterwards?

- (A) It raises an error.
- (B) It is created on the current CUDA device (if one is available).
- (C) Nothing changes until `model.to("cuda")` is called.
- (D) It is created on the CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Factory functions without an explicit `device=` use the default device. Convenient in notebooks, risky in libraries (other code may not expect it) and on machines without a GPU.
- (A), (C), (D) Wrong.

</details>

---

## Part G — Shapes: reshaping, squeezing, permuting, combining (Q61–Q72)

**Q61 (single).** `x = torch.zeros(2, 3, 4)`. What is `x.permute(2, 0, 1).shape`?

- (A) `(2, 4, 3)`
- (B) `(4, 3, 2)`
- (C) `(4, 2, 3)`
- (D) `(3, 4, 2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Output dimension $k$ is input dimension `dims[k]`: sizes `(x.size(2), x.size(0), x.size(1)) = (4, 2, 3)` (verified).
- (D) applies the inverse permutation. (A) swaps the last two. (B) reverses all dims (`x.transpose(0, 2)` gives `(4, 3, 2)`).

</details>

**Q62 (multiple — select all that apply).** `a = torch.arange(6).reshape(2, 3)`. Which statements are true?

- (A) `a.T.reshape(-1)` shares memory with `a`.
- (B) `a.T.reshape(-1).tolist()` is `[0, 3, 1, 4, 2, 5]`.
- (C) `a.T.view(-1)` raises an error.
- (D) `a.flatten().tolist()` is `[0, 1, 2, 3, 4, 5]`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: since a view is impossible, `reshape` copies.
- (B) Right: reshape reads elements in the row-major order of the *transposed* tensor (verified).
- (C) Right: the transpose is not contiguous; "view size is not compatible with input tensor's size and stride..." (verified).
- (D) Right.

</details>

**Q63 (multiple — select all that apply).** Which shapes are correct?

- (A) `torch.zeros(1, 1).squeeze().shape == (1,)`
- (B) `torch.zeros(2, 3).squeeze(0).shape == (2, 3)`
- (C) `torch.zeros(1, 3).squeeze(0).shape == (3,)`
- (D) `torch.zeros(2, 1, 3).squeeze(1).shape == (2, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (B) Right: `squeeze(d)` on a dimension whose size is not 1 is a silent no-op (verified).
- (C), (D) Right: the size-1 dimension is removed.
- (A) Wrong: bare `squeeze()` removes *all* size-1 dimensions, giving shape `()`.

</details>

**Q64 (single).** A model ends with `return out.squeeze()` where `out` has shape `(B, 1)`. What happens when `B = 1`?

- (A) An error.
- (B) Shape `()` (a 0-dim tensor), which can break code expecting a batch dimension.
- (C) Shape `(1, 1)`.
- (D) Shape `(1,)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Bare `squeeze()` removes *all* size-1 dims, including the batch dimension when $B=1$. Use `out.squeeze(1)` or `out.squeeze(-1)`.
- (D) is what `squeeze(-1)` gives. (A) Wrong. (C) Unchanged shape.

</details>

**Q65 (multiple — select all that apply).** Which expressions produce shape `(3, 1)` from `v = torch.arange(3)`?

- (A) `v[None]`
- (B) `v[:, None]`
- (C) `v.unsqueeze(-1)`
- (D) `v.reshape(-1, 1)`
- (E) `v.unsqueeze(1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (E)–(D) Right: four spellings of the same column vector.
- (A) Wrong: `v[None]` has shape `(1, 3)`.

</details>

**Q66 (single).** What is `torch.stack([torch.zeros(3), torch.zeros(3)], dim=1).shape`?

- (A) `(6,)`
- (B) `(2, 3)`
- (C) An error.
- (D) `(3, 2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `stack` inserts a new dimension of size 2 at position 1: `(3, 2)` (verified).
- (A) is `cat`. (B) is `stack(..., dim=0)`. (C) Wrong.

</details>

**Q67 (single).** What does `torch.cat([torch.zeros(2, 3), torch.zeros(2, 4)])` do?

- (A) Raises an error: concatenating along dim 0 requires all other dimensions (here 3 vs 4) to match.
- (B) Returns shape `(2, 7)`.
- (C) Returns shape `(4, 7)`.
- (D) Pads the first tensor to width 4.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Default `dim=0`; "Sizes of tensors must match except in dimension 0. Expected size 3 but got size 4..." (verified). With `dim=1` the result would be `(2, 7)`, option (B).
- (C) Nonsense shape. (D) No implicit padding.

</details>

**Q68 (multiple — select all that apply).** `x = torch.arange(10)`. Which statements are true?

- (A) `[t.numel() for t in torch.chunk(x, 3)]` is `[4, 4, 2]`.
- (B) `torch.tensor_split(x, 3)` gives sizes `[4, 3, 3]`.
- (C) `[t.numel() for t in torch.split(x, 3)]` is `[3, 3, 3, 1]`.
- (D) `torch.chunk(x, 3)` always returns pieces of equal size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: `chunk` uses size $\lceil10/3\rceil = 4$ (verified).
- (B) Right: `tensor_split` distributes the remainder over the first pieces, like NumPy's `array_split`.
- (C) Right: pieces of size 3, the last smaller (verified).
- (D) Wrong: see (A).

</details>

**Q69 (single).** Which statement about `view` versus `reshape` is correct?

- (A) Both always return views.
- (B) `view` may copy; `reshape` never copies.
- (C) `view` never copies and errors if impossible; `reshape` returns a view when possible and otherwise copies.
- (D) Both always copy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- The exact conditions are about strides ([Chapter 3](../chapters/03-tensors-advanced.md)).
- (B) reverses them. (A), (D) Wrong.

</details>

**Q70 (multiple — select all that apply).** Which operations return a view (no data copied)?

- (A) `x.flip(0)`
- (B) `x.unsqueeze(0)`
- (C) `x.transpose(0, 1)`
- (D) `torch.cat([x, x])`
- (E) `x.permute(1, 0)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, E.**

- (C)–(B) Right: they only change shape/stride metadata.
- (A) Wrong: PyTorch tensors cannot have negative strides, so `flip` copies.
- (D) Wrong: `cat` allocates a new tensor.

</details>

**Q71 (single).** Images loaded as `(N, H, W, C)` must be fed to a convolution expecting `(N, C, H, W)`. Which call does it?

- (A) `x.permute(0, 3, 1, 2)`
- (B) `x.reshape(N, C, H, W)`
- (C) `x.transpose(1, 3)`
- (D) `x.view(N, C, H, W)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `permute` moves the channel axis while keeping each pixel's channels together.
- (B) and (D) keep the memory order and just reinterpret it, scrambling pixels and channels: shapes are right but contents are garbage, a silent bug.
- (C) swaps dims 1 and 3, giving `(N, C, W, H)`: the channel axis is in the right place, but height and width are exchanged, so every image is transposed (a silent bug for non-square images, and a mirrored-and-rotated image for square ones).

</details>

**Q72 (single).** Why is `x = torch.cat([x, row[None]])` inside a loop over $n$ rows slow?

- (A) `cat` is not vectorized.
- (B) `row[None]` copies the row.
- (C) Each call copies all existing rows, so total work is $O(n^2)$; collect rows in a list and call `torch.stack` once.
- (D) It is not slow.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Exercise 2.11 measures this.
- (A) Wrong: each `cat` is a fast kernel; the problem is the repeated copying. (B) Wrong: `row[None]` is a view. (D) Wrong.

</details>

---

## Part H — Indexing and slicing (Q73–Q86)

For Q73–Q80, `A = torch.arange(12).reshape(3, 4)`, i.e.

```text
[[ 0,  1,  2,  3],
 [ 4,  5,  6,  7],
 [ 8,  9, 10, 11]]
```

**Q73 (single).** What is `A[1:, -1].tolist()`?

- (A) `[11]`
- (B) `[3, 7, 11]`
- (C) `[4, 5, 6, 7]`
- (D) `[7, 11]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Rows 1 and 2, last column: 7 and 11 (verified).
- (C) is row 1. (B) is the whole last column. (A) is only the last row.

</details>

**Q74 (single).** What is `A[-2:, ::3].tolist()`?

- (A) `[[0, 3], [4, 7]]`
- (B) `[[4, 7], [8, 11]]`
- (C) `[[3], [7]]`
- (D) `[[4, 5, 6], [8, 9, 10]]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Last two rows; columns 0 and 3 (step 3) (verified).
- (D) takes the first three columns. (C) and (A) take the wrong rows or columns.

</details>

**Q75 (multiple — select all that apply).** Which shapes are correct?

- (A) `A[None].shape == (1, 3, 4)`
- (B) `A[..., 1].shape == (3, 1)`
- (C) `A[1].shape == (4,)`
- (D) `A[1:2].shape == (1, 4)`
- (E) `A[:, 1:2].shape == (3, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (C) Right: an integer index removes the dimension.
- (D), (E) Right: slices keep dimensions.
- (A) Right: `None` inserts an axis.
- (B) Wrong: `A[..., 1]` is `A[:, 1]`, shape `(3,)`; values `[1, 5, 9]` (verified).

</details>

**Q76 (single).** What is `A[[0, 2], [1, 3]].tolist()`?

- (A) `[[1, 3], [9, 11]]`
- (B) `[1, 3, 9, 11]`
- (C) An error.
- (D) `[1, 11]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Two index lists are paired element-wise: `(0, 1)` and `(2, 3)`, i.e. `A[0, 1] = 1`, `A[2, 3] = 11` (verified).
- (A) is the block you would get with `A[[[0], [2]], [1, 3]]` or `A[[0, 2]][:, [1, 3]]`. (B) flattens the block. (C) Wrong.

</details>

**Q77 (single).** What is `A[A > 9].tolist()`?

- (A) `[[10, 11]]`
- (B) `[10, 11]`
- (C) `[0, 0, ..., 10, 11]` with zeros elsewhere
- (D) `[[False, ...]]` a boolean matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- A full-shape boolean mask returns the selected elements as a 1-D tensor in row-major order (verified).
- (D) is `A > 9` itself. (A) has an extra dimension. (C) is `torch.where(A > 9, A, 0)`.

</details>

**Q78 (multiple — select all that apply).** Which of these raise an error?

- (A) `A[torch.tensor([True, False, True])]`
- (B) `A[5:]`
- (C) `A[:, ::-1]`
- (D) `A[5]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.**

- (A) Wrong: a 1-D mask over the first dimension selects rows 0 and 2, shape `(2, 4)` (verified).
- (B) Wrong: out-of-range *slices* are clipped, giving an empty `(0, 4)` tensor.
- (C) Right: negative steps are not supported ("step must be greater than zero"); use `A.flip(1)`.
- (D) Right: integer index 5 is out of range for size 3 (`IndexError`).

</details>

**Q79 (single).** After `b = A[0]; b += 100`, what is `A[0].tolist()`?

- (A) `[100, 1, 2, 3]`
- (B) `[0, 1, 2, 3]`
- (C) `[100, 101, 102, 103]`
- (D) An error because `b` is read-only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Integer indexing is basic indexing, so `b` is a view; the in-place `+=` writes into `A` (verified).
- (B) would hold if `b` were a copy. (A), (D) Wrong.

</details>

**Q80 (single).** Starting again from the original `A`, after `c = A[[0]]; c += 1000`, what is `A[0].tolist()`?

- (A) `[0, 1, 2, 3]`
- (B) An error.
- (C) `[1000, 1001, 1002, 1003]`
- (D) `[1000, 1, 2, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `A[[0]]` uses a list index: advanced indexing, which returns a *copy*; modifying `c` leaves `A` unchanged.
- (C) would be the view behaviour of Q79. (B), (D) Wrong.

</details>

**Q81 (multiple — select all that apply).** `x = torch.tensor([[1., -2., 3.], [-4., 5., -6.]])`. Which expressions set all negative entries of `x` to zero *in place*?

- (A) `x[x < 0] *= 0` does not work because masked reads copy
- (B) `x = torch.where(x < 0, 0.0, x)`
- (C) `x.masked_fill_(x < 0, 0)`
- (D) `x.clamp_(min=0)`
- (E) `x[x < 0] = 0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D, E.**

- (A) Wrong as a statement: `x[x < 0] *= 0` *does* work, because Python executes it as `x[mask] = x[mask] * 0` (a read, then an indexed assignment). One cosmetic difference: negative numbers times 0 give `-0.` (negative zero), which compares equal to `0.` but prints with a sign.
- (B) Wrong: produces the right values but in a *new* tensor bound to the name `x` (not in place; other references to the old tensor are unchanged).
- (C) Right.
- (D) Right: in-place clamp.
- (E) Right: masked assignment calls `index_put_`, which writes into `x`.

</details>

**Q82 (single).** Why does `if x > 0:` raise an error for a tensor with more than one element?

- (A) Comparisons are not defined for tensors.
- (B) Python needs a single truth value; a multi-element boolean tensor is ambiguous. Use `(x > 0).all()` or `.any()`.
- (C) Because comparisons return integers.
- (D) Because `x` is on the GPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- "Boolean value of Tensor with more than one value is ambiguous" (verified).
- (A) Wrong: comparisons return boolean tensors. (D) Irrelevant. (C) Wrong: they return `bool` tensors.

</details>

**Q83 (single).** What is the shape of `torch.zeros(2, 3, 4, 5)[:, None, ..., 0]`?

- (A) `(2, 1, 3, 4)`
- (B) `(2, 1, 3, 4, 5)`
- (C) `(2, 3, 4, 1)`
- (D) `(1, 2, 3, 4)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `:` keeps dim 0 (2), `None` inserts a size-1 axis, `...` covers dims 1–2 (3, 4), and `0` removes the last dim: `(2, 1, 3, 4)`.
- (C) puts the new axis at the end. (D) puts it first. (B) forgets that `0` removes the last dim.

</details>

**Q84 (multiple — select all that apply).** Which statements about `torch.nonzero` and `torch.where` are correct?

- (A) `torch.where` cannot be differentiated through.
- (B) `torch.nonzero(mask, as_tuple=True)` returns one index tensor per dimension (NumPy-style).
- (C) `torch.where(cond, a, b)` selects elementwise and preserves the shape.
- (D) `torch.nonzero(mask)` returns an `(n, ndim)` tensor of indices of `True` entries.
- (E) `torch.where(cond)` with one argument is equivalent to `torch.nonzero(cond, as_tuple=True)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (D)–(E) Right.
- (A) Wrong: gradients flow to `a` where `cond` is `True` and to `b` elsewhere. (Beware: if the *unselected* branch produces `inf`/`nan` in backward, e.g. `sqrt` of a negative, NaNs can still leak into gradients; a well-known pitfall.)

</details>

**Q85 (single).** What does `torch.tensor([10, 20, 30])[torch.tensor([[0, 1], [2, 0]])]` return?

- (A) An error: index must be 1-D.
- (B) `tensor([[0, 1], [2, 0]])`
- (C) `tensor([10, 20, 30, 10])`
- (D) `tensor([[10, 20], [30, 10]])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- An index tensor of shape `(2, 2)` gathers elements into a result of that shape (verified). This is how embedding lookups work.
- (C) flattens. (A) Wrong. (B) returns the indices themselves.

</details>

**Q86 (single).** You want rows 0 and 2 and columns 1 and 3 of `A` as a 2×2 block. Which expression is correct?

- (A) `A[[0, 2], [1, 3]]`
- (B) `A[0:2, 1:3]`
- (C) `A[[0, 2]][:, [1, 3]]`
- (D) `A[(0, 2), (1, 3)]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Indexing rows first then columns (two operations) gives the block `[[1, 3], [9, 11]]`. Equivalent: `A[torch.tensor([[0], [2]]), torch.tensor([1, 3])]` (broadcast index arrays) or `A[torch.meshgrid(..., indexing="ij")]`.
- (A) and (D) pair indices: `[1, 11]`. (B) is the contiguous block rows 0–1, columns 1–2.

</details>

---

## Part I — NumPy interoperability (Q87–Q92)

**Q87 (single).** Why does `torch.from_numpy(np.arange(4)[::-1])` raise an error?

- (A) The array has a negative stride, which PyTorch tensors cannot represent; copy it first with `.copy()`.
- (B) NumPy int arrays are unsupported.
- (C) The array is read-only.
- (D) `from_numpy` only accepts float arrays.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- "At least one stride in the given numpy array is negative..." (verified).
- (B), (D) Wrong: int64, int32, uint8, bool, float16/32/64, complex arrays are supported. (C) Wrong: read-only arrays only trigger a warning.

</details>

**Q88 (multiple — select all that apply).** Which calls succeed for `w = torch.ones(2, requires_grad=True)`?

- (A) `w.detach().numpy()`
- (B) `w.detach().cpu().numpy()`
- (C) `w.tolist()`
- (D) `w.numpy()`
- (E) `w.numpy(force=True)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) Wrong: "Can't call numpy() on Tensor that requires grad" (verified).
- (A), (B) Right: detached tensors can be viewed as NumPy arrays (`cpu()` is needed for GPU tensors).
- (C) Right: `tolist()` copies values into Python numbers.
- (E) Right: `force=True` detaches and moves as needed.

</details>

**Q89 (single).** What is the dtype of `torch.from_numpy(np.array([1, 2]))` on Linux?

- (A) `torch.int32`
- (B) `torch.float64`
- (C) `torch.int64`
- (D) `torch.float32`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- NumPy's default integer on 64-bit Linux (and since NumPy 2 on all 64-bit platforms) is int64, and `from_numpy` preserves it (verified).
- (A) was NumPy's default on Windows before NumPy 2. (B), (D) Wrong: integers stay integers.

</details>

**Q90 (single).** `t = torch.ones(3); a = t.numpy(); a[0] = 5`. What is `t[0]`?

- (A) `1.0`
- (B) An error: NumPy arrays from tensors are read-only.
- (C) `nan`
- (D) `5.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `.numpy()` returns an array sharing the tensor's memory (verified in the chapter).
- (A) would hold for a copy. (B), (C) Wrong.

</details>

**Q91 (multiple — select all that apply).** What is good practice at the NumPy → PyTorch boundary for training data?

- (A) Convert features to float32 (`.float()` or `dtype=torch.float32`).
- (B) Convert class labels to int64 (`.long()`).
- (C) Keep NumPy's float64 everywhere for accuracy.
- (D) Be aware that `from_numpy` shares memory, so later in-place changes to the array affect the tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Right.
- (C) Wrong: model weights are float32 by default, and float64 is slower and doubles memory; use float64 deliberately (e.g. for gradient checks), not by accident.

</details>

**Q92 (multiple — select all that apply).** Which statements about `item()` are correct?

- (A) `torch.tensor(5.0).item()` returns a Python `float`.
- (B) `torch.tensor([5, 6]).item()` raises `RuntimeError: a Tensor with 2 elements cannot be converted to Scalar`.
- (C) `torch.tensor([[5]]).item()` returns `5`.
- (D) `item()` returns a 0-dim tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: integer tensors give Python `int`, floating ones Python `float`.
- (B) Right (verified): use `tolist()` for several elements.
- (C) Right: any shape with exactly one element works.
- (D) Wrong: it returns a plain Python number (and on GPU forces a synchronization).

</details>

---

## Part J — Printing (Q93–Q95)

**Q93 (single).** Which `repr` is printed for `torch.tensor([1.0], dtype=torch.float64)`?

- (A) `tensor([1.])`
- (B) `tensor([1.], dtype=torch.float64)`
- (C) `tensor([1.0000000000000000])`
- (D) `DoubleTensor([1.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- The dtype is shown whenever it differs from the default for that kind of data (default float dtype for floats, int64 for integers).
- (A) is the float32 repr. (C), (D) are not PyTorch formats.

</details>

**Q94 (multiple — select all that apply).** Which `torch.set_printoptions` arguments exist and do what is described?

- (A) `sci_mode=False`: never use scientific notation.
- (B) `precision=2`: two digits after the decimal point.
- (C) `threshold=5, edgeitems=2`: summarize tensors with more than 5 elements, showing 2 items at each end.
- (D) `profile="default"`: restore default settings.
- (E) `dtype=False`: hide the dtype in reprs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (B)–(D) Right; the chapter shows `tensor([0, 1,  ..., 8, 9])` for `arange(10)` with threshold 5 and edgeitems 2.
- (E) Wrong: there is no such option.

</details>

**Q95 (multiple — select all that apply).** Which statements about `torch.set_printoptions` are correct?

- (A) It changes how tensor values are stored in memory.
- (B) `torch.set_printoptions(profile="default")` restores the defaults.
- (C) It changes global, process-wide state that persists until changed again.
- (D) The options are reset automatically after each `print`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: printing is presentation only; values and precision in memory are unchanged.
- (B) Right.
- (C) Right: changing them inside a helper affects all later printing.
- (D) Wrong.

</details>

---

## Part K — Elementwise operations and reductions (Q96–Q100)

**Q96 (single).** `X = torch.tensor([[1., 2.], [3., 4.]])`. What is `X.mean(dim=0).tolist()`?

- (A) `2.5`
- (B) `[2.0, 3.0]`
- (C) `[1.5, 3.5]`
- (D) `[4.0, 6.0]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Reducing over dim 0 removes the row dimension and averages each column: $(1+3)/2 = 2$, $(2+4)/2 = 3$ (verified).
- (C) averages rows (`dim=1`). (A) is the overall mean. (D) is the column sum.

</details>

**Q97 (multiple — select all that apply).** For `X` of shape `(N, D)`, which expressions correctly divide each *row* by its sum?

- (A) `X / X.sum(dim=1)`
- (B) `X / X.sum(dim=1, keepdim=True)`
- (C) `X / X.sum(dim=1)[:, None]`
- (D) `X / X.sum(dim=1).unsqueeze(1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (B), (C), (D) Right: all give a `(N, 1)` divisor that broadcasts along columns.
- (A) Wrong: a `(N,)` divisor aligns with the *last* dimension; it errors when `N != D` and silently divides column $j$ by row-sum $j$ when `N == D` (Exercise 2.6).

</details>

**Q98 (single).** `M = torch.tensor([[1., 5.], [3., 4.]])`. What is `M.argmax(dim=0).tolist()` and `M.argmax().item()`?

- (A) `[0, 1]` and `1`
- (B) `[1, 0]` and `3`
- (C) `[1, 1]` and `1`
- (D) `[1, 0]` and `1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Column 0: max 3 at row 1; column 1: max 5 at row 0, so `[1, 0]` (verified). Without `dim`, the index refers to the flattened tensor `[1, 5, 3, 4]`: the maximum 5 is at flat index 1.
- (B) gives the max *value* position wrongly. (A) swaps. (C) Wrong.

</details>

**Q99 (single).** What does `torch.tensor([1., 2., 3., 4.]).var().item()` return, and why?

- (A) about 1.6667, the unbiased sample variance with $N-1$ in the denominator
- (B) 1.25, the population variance
- (C) 5.0, the sum of squared deviations
- (D) 2.5, the mean

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Squared deviations from the mean 2.5 sum to 5; divided by $N-1 = 3$ gives $1.6667$ (verified `1.6666666269302368`). `var(correction=0)` gives 1.25, option (B).
- (C), (D) Wrong.

</details>

**Q100 (multiple — select all that apply).** Which statements about reductions are correct?

- (A) `x.max(dim=1)` returns a named tuple with `values` and `indices`.
- (B) Passing `dtype=torch.float32` to `sum` on a float16 tensor accumulates and returns in float32.
- (C) `torch.zeros(0).sum()` raises an error for an empty tensor.
- (D) `torch.tensor([True, True, False]).sum()` returns `tensor(2)` with dtype int64.
- (E) `torch.tensor([1.0, float("nan")]).max()` returns `tensor(nan)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right.
- (B) Right: the chapter shows 99.976 versus the float16 result 100.0.
- (C) Wrong: the sum of an empty tensor is the identity element, `tensor(0.)` (verified). (`max` of an empty tensor *does* raise, because it has no identity.)
- (D) Right: summing bools counts `True` values in int64 (verified).
- (E) Right: `max` propagates NaN (verified); use `torch.nan_to_num` or masks if you need otherwise.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery of tensor basics: you can predict shapes, dtypes and copy/view behaviour. Continue with [Chapter 3](../chapters/03-tensors-advanced.md). |
| 75–89 | Solid: revisit the parts where you lost points (promotion and indexing are the usual suspects) and rerun the corresponding chapter code. |
| 60–74 | Partial: redo Exercises 2.5, 2.6, 2.7 and 2.10, then retake Parts E, G and H. |
| below 60 | Work through the chapter again, predicting each printed output before running it. |
