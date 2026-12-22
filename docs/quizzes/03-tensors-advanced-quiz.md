# Chapter 3 quiz — Tensors II: broadcasting, memory layout, views, in-place operations, gather/scatter and einsum

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 3](../chapters/03-tensors-advanced.md). **(single)** questions have exactly one correct option; **(multiple — select all that apply)** questions have one or more. Many questions ask you to predict shapes, strides or whether memory is shared: work them out on paper first, using the rules of the chapter, and only then open the explanation. All outputs quoted in explanations were produced with PyTorch 2.x on the CPU.

---

## Part A — Broadcasting (Q1–Q12)

**Q1 (single).** What is `torch.broadcast_shapes((3, 1, 4), (2, 1))`?

- (A) `(2, 3, 4)`
- (B) `(3, 2, 4)`
- (C) `(3, 1, 4)`
- (D) An error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Pad `(2, 1)` to `(1, 2, 1)` and compare dim by dim: (3,1)→3, (1,2)→2, (4,1)→4 (verified).
- (C) ignores the second shape. (A) aligns from the left. (D) Wrong: every pair is equal or contains a 1.

</details>

**Q2 (multiple — select all that apply).** Which pairs of shapes are broadcastable?

- (A) `(5, 3)` and `(5,)`
- (B) `(5, 3)` and `(3,)`
- (C) `(2, 3, 4)` and `(3, 1)`
- (D) `(0,)` and `(1,)`
- (E) `(6, 1)` and `(1, 6)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) Wrong: trailing sizes 3 and 5 differ and neither is 1.
- (B) Right: `(5, 3)`.
- (C) Right: `(3, 1)` aligns with the last two dims `(3, 4)`: result `(2, 3, 4)`.
- (D) Right: a size-1 dimension broadcasts to size 0, giving `(0,)` (verified).
- (E) Right: `(6, 6)` (verified).

</details>

**Q3 (single).** How does broadcasting avoid copying data when a size-1 dimension is stretched?

- (A) It does copy; broadcasting is only syntactic sugar.
- (B) It uses a sparse representation.
- (C) It copies lazily on first write.
- (D) The stretched dimension gets stride 0, so every index along it reads the same memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `torch.broadcast_tensors` and `expand` return views with stride 0 along broadcast dimensions (the chapter shows `y stride: (0, 1)`).
- (C) PyTorch has no copy-on-write. (B) Wrong layout. (A) Wrong: no copy is made for the inputs (the *output* of an elementwise op is of course allocated).

</details>

**Q4 (single).** A regression model outputs `y_pred` of shape `(64, 1)`; the targets `y` have shape `(64,)`. What is the shape of `y_pred - y`?

- (A) `(64, 1)`
- (B) `(64,)`
- (C) `(64, 64)`
- (D) An error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- `(64, 1)` and `(64,)` → `(64, 1)` vs `(1, 64)` → `(64, 64)`: every prediction minus every target. A loss computed from this silently trains on nonsense (the chapter's example gives a "bad loss" of 3.7492 for nearly perfect predictions).
- (A), (B) would need matching shapes; (D) Wrong: the shapes are broadcastable, which is exactly why the bug is silent.

</details>

**Q5 (multiple — select all that apply).** Which fixes make the loss in Q4 correct?

- (A) `((y_pred.squeeze(1) - y) ** 2).mean()`
- (B) `((y_pred - y) ** 2).mean(dim=0).mean()`
- (C) `torch.nn.functional.mse_loss(y_pred.view(-1), y)`
- (D) `((y_pred - y.unsqueeze(1)) ** 2).mean()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C), (D) Right: they make the two shapes equal before subtracting.
- (B) Wrong: still subtracts a `(64, 64)` matrix; reducing it differently does not fix the meaning.

</details>

**Q6 (single).** What happens with `a = torch.ones(3); a += torch.ones(2, 3)`?

- (A) An error: the in-place output has shape `[3]` but the broadcast shape is `[2, 3]`.
- (B) The second operand is summed over its first dimension.
- (C) `a` becomes shape `(2, 3)`.
- (D) Only the first row is added.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- In-place operations cannot change the shape of their target: "output with shape [3] doesn't match the broadcast shape [2, 3]" (verified).
- (C) would require reallocation. (B), (D) are not PyTorch semantics.

</details>

**Q7 (multiple — select all that apply).** Which statements about `expand` and `repeat` are correct?

- (A) `expand` returns a view with stride 0 along expanded dimensions.
- (B) `torch.tensor([1, 2]).repeat_interleave(2)` gives `[1, 1, 2, 2]`.
- (C) `torch.ones(2, 3).expand(4, 3)` works because 2 can be expanded to 4.
- (D) `repeat` copies the data.
- (E) `x.expand(4, 2, 3)` on a `(2, 3)` tensor adds a new leading dimension with stride 0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right.
- (B) Right.
- (C) Wrong: only size-1 dimensions can be expanded: "The expanded size of the tensor (4) must match the existing size (2) at non-singleton dimension 0" (verified).
- (D) Right: `repeat` tiles into new memory.
- (E) Right: strides `(0, 3, 1)` (verified).

</details>

**Q8 (single).** For $N=10^4$ points in 3-D, why can `(X[:, None, :] - X[None, :, :]).norm(dim=-1)` be a poor choice?

- (A) It allocates an $N\times N\times 3$ temporary ($3\times10^8$ floats, 1.2 GB in float32); the identity $\lVert x\rVert^2 + \lVert y\rVert^2 - 2x\cdot y$, `torch.cdist` or chunking reduce memory.
- (B) Broadcasting is not allowed with `None`.
- (C) It gives wrong results.
- (D) `norm` cannot reduce over the last dimension.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: memory, not correctness, is the issue; Exercise 3.13 shows chunking.
- (C) Wrong: it is the most accurate formula. (B), (D) Wrong.

</details>

**Q9 (single).** Two float32 points $p = (1000, 1000, 1000)$ and $q = p + (10^{-3}, 0, 0)$. Which formula gives a distance close to $10^{-3}$?

- (A) Both are equally accurate.
- (B) $\lVert p - q\rVert$
- (C) $\sqrt{\lVert p\rVert^2 + \lVert q\rVert^2 - 2p\cdot q}$
- (D) Neither gives a non-zero result.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- The direct difference gives about `0.000977` (limited only by the representation of 1000.001 in float32), while the expanded identity cancels numbers of size $3\times10^6$ and returns `0.000000` (chapter output).
- (C) suffers catastrophic cancellation. (A), (D) Wrong.

</details>

**Q10 (multiple — select all that apply).** Which statements about `torch.broadcast_tensors(a, b)` are correct?

- (A) Writing in place into a returned tensor along a broadcast dimension is safe.
- (B) The returned tensors are views of the inputs (no copies).
- (C) The returned tensors may have zero strides.
- (D) It returns tensors of the common broadcast shape.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (B), (C), (D) Right.
- (A) Wrong: several indices map to the same memory; PyTorch raises "more than one element of the written-to tensor refers to a single memory location". Clone first.

</details>

**Q11 (single).** What is the shape of `torch.arange(3)[:, None] * torch.arange(4)`?

- (A) `(3,)`
- (B) `(4,)`
- (C) `(4, 3)`
- (D) `(3, 4)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `(3, 1)` times `(4,)` → `(3, 1)` vs `(1, 4)` → `(3, 4)`: the outer product (multiplication table).
- (A), (B) drop a dimension; (C) transposes.

</details>

**Q12 (single).** Which statement about broadcasting and size-0 dimensions is correct?

- (A) Size-0 dimensions cannot broadcast.
- (B) Size-0 tensors are converted to scalars.
- (C) A size-1 dimension broadcasts against size 0, giving size 0; size 0 against size 2 is an error.
- (D) Size 0 always broadcasts to the other size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Size 0 behaves like any other size: it matches itself or a 1 (verified `broadcast_shapes((1,), (0,))` is `(0,)`).
- (A), (B), (D) Wrong. Empty batches flowing through code without errors is usually what you want.

</details>

---

## Part B — Storage and strides (Q13–Q22)

For Q13–Q16, `y = torch.zeros(3, 4, 5)` (contiguous).

**Q13 (single).** What is `y.stride()`?

- (A) `(60, 20, 5)`
- (B) `(20, 5, 1)`
- (C) `(1, 3, 12)`
- (D) `(5, 4, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Suffix products of the sizes: $(4\cdot5, 5, 1)$.
- (C) is column-major (Fortran) order. (D) reverses the sizes. (A) multiplies by one size too many.

</details>

**Q14 (multiple — select all that apply).** Which storage offsets are correct?

- (A) `y[2].storage_offset() == 2`
- (B) `y[1:, 1:, 1:].storage_offset() == 26`
- (C) `y[1].storage_offset() == 20`
- (D) `y[:, :, 3].storage_offset() == 3`
- (E) `y[:, 2].storage_offset() == 10`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) Wrong: $2\cdot20 = 40$.
- (C) $1\cdot20$. (E) $2\cdot5$. (D) $3\cdot1$. (B) $20 + 5 + 1 = 26$ (all verified).

</details>

**Q15 (single).** What is `y.transpose(0, 2).stride()`?

- (A) `(20, 5, 1)`
- (B) `(5, 1, 20)`
- (C) `(1, 5, 20)`
- (D) `(1, 20, 5)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Transposing swaps the strides of dims 0 and 2 (verified).
- (A) is unchanged. (B) is `permute(1, 2, 0)`. (D) is not produced by any single transpose of these dims.

</details>

**Q16 (single).** What is `y.permute(1, 2, 0).stride()`?

- (A) `(20, 1, 5)`
- (B) `(5, 20, 1)`
- (C) `(1, 20, 5)`
- (D) `(5, 1, 20)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Output dim $k$ takes input stride `stride[perm[k]]`: $(s_1, s_2, s_0) = (5, 1, 20)$ (verified).
- The other options apply the permutation incorrectly or its inverse.

</details>

**Q17 (single).** For `z = torch.arange(10)`, what are the stride, offset and values of `z[2:8:3]`?

- (A) stride `(3,)`, offset 2, `[2, 5]`
- (B) stride `(1,)`, offset 2, `[2, 3, 4]`
- (C) stride `(3,)`, offset 0, `[0, 3, 6]`
- (D) stride `(3,)`, offset 2, `[2, 5, 8]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Start at 2, step 3, stop before 8: elements 2 and 5; stride $3\cdot1$; offset 2 (verified).
- (D) includes 8, but the stop is exclusive. (B) ignores the step. (C) ignores the start.

</details>

**Q18 (multiple — select all that apply).** Which statements about the strided memory model are correct?

- (A) Strides are measured in bytes.
- (B) `x.data_ptr()` is the address of the first element of `x`, which may differ from the storage's start.
- (C) The element at index $(i_0,\dots,i_{n-1})$ lives at storage position $o + \sum_k i_k s_k$.
- (D) Several tensors can share one storage with different sizes, strides and offsets.
- (E) A diagonal of an $n\times n$ row-major matrix has stride $n + 1$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) Wrong: strides count *elements*; multiply by `element_size()` for bytes.
- (B) Right: the chapter shows `row 5 data_ptr - storage ptr: 20000`.
- (C) Right.
- (D) Right: that is what views are.
- (E) Right: $s_0 + s_1 = n + 1$ (verified stride 6 for $5\times5$).

</details>

**Q19 (single).** `small = big[0, :10]` where `big` is a 4 MB tensor, and then `del big`. How much memory does the storage behind `small` occupy?

- (A) 0 bytes; `small` becomes invalid
- (B) 40 bytes
- (C) 4 MB, because the view keeps the whole storage alive
- (D) 4 MB until the next garbage collection, then 40 bytes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- A view references the entire storage (`untyped_storage().nbytes()` reports 4000000 in the chapter). Use `big[0, :10].clone()` to keep only 40 bytes.
- (B) is the clone's size. (A) Wrong: reference counting keeps the storage valid. (D) Wrong: no automatic compaction exists.

</details>

**Q20 (single).** Which API returns the raw byte storage of a tensor in PyTorch 2.x?

- (A) `x.memory()`
- (B) `x.storage()` (preferred)
- (C) `x.buffer()`
- (D) `x.untyped_storage()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `untyped_storage()` is the current API; typed `storage()` is deprecated (it warns). (A), (C) do not exist.

</details>

**Q21 (multiple — select all that apply).** What does `x.narrow(1, 1, 2)` on a contiguous `(4, 4)` tensor produce?

- (A) A view with shape `(4, 2)`.
- (B) A copy of columns 1 and 2.
- (C) The same strides as `x`.
- (D) Storage offset 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- `narrow(dim, start, length)` equals `x[:, 1:3]`: a view (shape `(4, 2)`, strides `(4, 1)`, offset 1; chapter output `[[1, 2], [5, 6], [9, 10], [13, 14]] | offset 1`).
- (B) Wrong: it is a view.

</details>

**Q22 (single).** What strides does `torch.zeros(3, 4, 5).unsqueeze(1)` have?

- (A) `(20, 1, 5, 1)`
- (B) `(20, 20, 5, 1)`
- (C) `(60, 20, 5, 1)`
- (D) `(20, 5, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- A new size-1 dimension needs a stride, and PyTorch chooses `stride[next] * size[next]` = $5\cdot4 = 20$ so the tensor stays contiguous (verified). Its value never matters for indexing because only index 0 exists.
- (D) has only 3 strides. (A), (C) are other arbitrary choices that PyTorch does not make.

</details>

---

## Part C — Views versus copies (Q23–Q32)

**Q23 (multiple — select all that apply).** Which operations always return a view?

- (A) `x.diagonal()`
- (B) `x[[0, 2]]`
- (C) `x.transpose(0, 1)`
- (D) `x.flip(0)`
- (E) `x.unbind(0)` (each element)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A), (C), (E) Right: metadata-only operations.
- (B) Wrong: list (advanced) indexing copies on read.
- (D) Wrong: negative strides are impossible, so `flip` copies.

</details>

**Q24 (multiple — select all that apply).** Which statements about `x.contiguous()` are correct?

- (A) `x.T.contiguous()` shares storage with `x`.
- (B) It always copies.
- (C) For an already contiguous `x`, it returns `x` itself (same object, no work).
- (D) For a non-contiguous `x`, it returns a contiguous copy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.**

- (A) Wrong: the transpose is not contiguous, so a new storage is allocated (chapter: `shares storage: False`).
- (B) Wrong: see (C).
- (C) Right: verified `x.contiguous() is x` is `True`.
- (D) Right.

</details>

**Q25 (single).** Which is true of `x.detach()`?

- (A) It shares storage with `x` (a view of the data) but is cut from the autograd graph.
- (B) It copies the data and removes gradient tracking.
- (C) It deletes `x.grad`.
- (D) It moves the tensor to the CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Detaching shares memory (chapter: `x.detach()` shares storage: `True`); in-place writes to it change `x` and bump the shared version counter.
- (B) is `detach().clone()`. (C), (D) Wrong.

</details>

**Q26 (multiple — select all that apply).** `x = torch.arange(12).reshape(3, 4)`. Which results share storage with `x`?

- (A) `x.view(4, 3)`
- (B) `x.reshape(2, 6)`
- (C) `x.T.reshape(12)`
- (D) `x.flatten()`
- (E) `x[x > 5]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Right: reshaping a contiguous tensor is a view.
- (C) Wrong: the transpose cannot be flattened as a view, so `reshape` copies.
- (D) Right: `flatten` of a contiguous tensor is a view (verified `data_ptr` equal); `x.T.flatten()` copies.
- (E) Wrong: masks copy.

</details>

**Q27 (single).** `v = torch.arange(12).reshape(3, 4)`. What does `v._base` refer to?

- (A) `None`, because `v` was created by `reshape`.
- (B) `v` itself.
- (C) A copy of `v`.
- (D) The 1-D tensor returned by `torch.arange(12)`, because `reshape` of a contiguous tensor is a view.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `reshape` returned a view, so `v._base` is the original `arange` tensor (verified it prints `tensor([0, 1, ..., 11])`). Bases are always the *root* tensor: `v.view(-1)._base is v` is `False`, because its base is also the `arange` tensor.
- (A), (B), (C) Wrong.

</details>

**Q28 (multiple — select all that apply).** Which statements about `reshape` are correct?

- (A) It returns a copy when a view is impossible.
- (B) It returns a view when the sizes and strides allow it.
- (C) The documentation advises not to rely on whether its result aliases the input.
- (D) It never copies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Right: e.g. `x.reshape(2, 6)` is a view, `x.T.reshape(12)` a copy.
- (C) Right: if you need aliasing use `view`; if you need independence use `clone`.
- (D) Wrong: that is `view`'s guarantee (which errors instead of copying).

</details>

**Q29 (multiple — select all that apply).** Which operations always copy?

- (A) `x.index_select(0, torch.tensor([0]))`
- (B) `torch.cat([x, x])`
- (C) `x.expand(2, -1, -1)` for a 2-D `x`
- (D) `x.repeat(2, 1)`
- (E) `x.clone()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) Right: all allocate new memory.
- (C) Wrong: `expand` is a stride-0 view.

</details>

**Q30 (single).** You compute `rows = batch[:, :128]` for each batch and append `rows` to a Python list for later analysis. Memory grows much faster than expected. Why?

- (A) Each slice is a view that keeps its entire batch storage alive; append `rows.clone()` instead.
- (B) Slicing leaks memory in PyTorch.
- (C) Python lists are inefficient.
- (D) The list stores gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Views pin the whole storage. (If `batch` requires grad, append `rows.detach().clone()` to avoid keeping graphs alive too.)
- (B), (C), (D) Wrong.

</details>

**Q31 (multiple — select all that apply).** Which statements about `split`, `chunk` and `unbind` are correct?

- (A) Their outputs are views of the input.
- (B) `unbind(0)` removes dimension 0 from each output.
- (C) Writing into one of the outputs changes the input.
- (D) They return a list of copies when the input is not contiguous.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right.
- (D) Wrong: they are always views (non-contiguous ones if the input is non-contiguous).

</details>

**Q32 (single).** Which pair of internal helpers tells you whether a tensor is a view and of what?

- (A) `x.view_of()` and `x.root`
- (B) `x.is_contiguous()` and `x.data`
- (C) `x._is_view()` and `x._base`
- (D) `x.is_view` and `x.parent`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- These underscore helpers exist (verified `v[0]._is_view()` is `True`); use them for exploration and tests.
- (A), (D) do not exist. (B) answers different questions.

</details>

---

## Part D — Contiguity and when `view` works (Q33–Q40)

**Q33 (multiple — select all that apply).** For `w = torch.zeros(3, 4)`, which tensors are contiguous?

- (A) `w[:, :2]`
- (B) `w[1:2]`
- (C) `torch.zeros(3, 1).T`
- (D) `w.T`
- (E) `w[:, 0:1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: rows are 4 apart but only 2 elements long, leaving gaps.
- (B) Right: one whole row with an offset.
- (C) Right: shape `(1, 3)` with strides `(1, 1)`; the size-1 dimension is ignored and the last stride is 1 (verified).
- (D) Wrong: strides `(1, 4)` are not row-major for shape `(4, 3)`.
- (E) Wrong: shape `(3, 1)` with strides `(4, 1)`; the size-3 dimension must have stride 1 (the size-1 dim is ignored) but has stride 4.

</details>

**Q34 (single).** Which condition must hold to merge adjacent dimensions $j$ and $j+1$ with `view`?

- (A) $s_j = s_{j+1}$
- (B) $s_j = s_{j+1}\, d_{j+1}$
- (C) $s_{j+1} = 1$
- (D) $d_j = d_{j+1}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Stepping off the end of the inner dimension ($d_{j+1}$ steps of $s_{j+1}$) must land exactly on the next element of the outer dimension.
- (A), (D) are unrelated. (C) is not required: `x[:, ::2].view(-1)` works with inner stride 2.

</details>

**Q35 (multiple — select all that apply).** `v = torch.arange(12).reshape(3, 4)`. Which calls succeed?

- (A) `v[:, :2].view(6)`
- (B) `v.permute(1, 0).view(12)`
- (C) `v.view(2, 2, 3)`
- (D) `v.T.view(2, 2, 3)`
- (E) `v[:, 1:3].view(3, 2, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D, E.**

- (A) Wrong: sizes `(3, 2)`, strides `(4, 1)`: $4 \ne 1\cdot2$.
- (B) Wrong: merging transposed dims.
- (C) Right: contiguous.
- (D) Right (verified): `v.T` has sizes `(4, 3)`, strides `(1, 4)`; `view(2, 2, 3)` only *splits* the first dimension (4 → 2×2) and keeps the second, so no merge is needed.
- (E) Right: adding a trailing size-1 dimension needs no merge.

</details>

**Q36 (multiple — select all that apply).** Why can traversing a non-contiguous view be slower on CPUs than traversing a contiguous tensor?

- (A) Walking a row-major tensor along its last dimension uses every byte of each cache line.
- (B) PyTorch converts non-contiguous tensors to float64 before computing.
- (C) The size of the effect varies, because some kernels reorder their loops to walk memory efficiently.
- (D) Memory is fetched in cache lines (typically 64 bytes), and a large stride uses only one element per line.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (D) Right: bandwidth is wasted when most of each fetched line is unused.
- (B) Wrong: dtypes never change implicitly.
- (C) Right: the chapter's cumulative-sum benchmark shows a slowdown, but for some operations TensorIterator hides it.

</details>

**Q37 (single).** `torch.zeros(2, 3, 4).permute(0, 2, 1).reshape(2, 12)` returns a tensor that is:

- (A) a non-contiguous view
- (B) a channels-last tensor
- (C) a contiguous copy
- (D) an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Merging the permuted dims is impossible as a view, so `reshape` copies into a fresh contiguous tensor (verified `is_contiguous()` is `True`).
- (A), (B), (D) Wrong.

</details>

**Q38 (multiple — select all that apply).** When is calling `.contiguous()` a good idea?

- (A) Before `view` on a tensor of unknown layout.
- (B) Before passing a tensor to a custom C++/CUDA kernel that assumes row-major layout.
- (C) On every tensor after every operation, to be safe.
- (D) After `permute`, if the result is read many times by operations that prefer contiguous input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A)–(D) Right: it is free when already contiguous.
- (C) Wrong: on non-contiguous tensors it copies, so doing it everywhere wastes time and memory, and it would undo channels-last layouts.

</details>

**Q39 (single).** What does `x[:, ::2].view(-1)` do for `x = torch.arange(12).reshape(3, 4)`?

- (A) Succeeds and returns `[0, 2, 4, 6, 8, 10]` as a view with stride 2.
- (B) Fails, because the slice has a stride of 2.
- (C) Returns `[0, 2, 4, 6]`.
- (D) Succeeds by copying.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Sizes `(3, 2)`, strides `(4, 2)`: $4 = 2\cdot2$, so the dims merge, and the selected elements are evenly spaced by 2 (chapter output `ok`).
- (B) is the intuitive but wrong answer. (D) `view` never copies. (C) Wrong values.

</details>

**Q40 (single).** Which statement about size-1 dimensions and contiguity is correct?

- (A) Tensors with size-1 dimensions cannot be viewed.
- (B) Strides of size-1 dimensions are ignored by the contiguity check, because they are never stepped along.
- (C) A size-1 dimension with a "wrong" stride makes the tensor non-contiguous.
- (D) Size-1 dimensions must have stride 0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- That is why `torch.zeros(3, 1).T` (strides `(1, 1)`, shape `(1, 3)`) is contiguous and why `torch.zeros(1, 3, 1, 1)` is contiguous in both default and channels-last formats (verified).
- (A), (C), (D) Wrong.

</details>

---

## Part E — In-place operations, aliasing and version counters (Q41–Q52)

**Q41 (single).** After

```python
# no-check
x = torch.zeros(2, 3)
x[0].add_(1)
x.T[2, 1] = 7
```

what is `x.tolist()`?

- (A) `[[1, 1, 7], [0, 0, 0]]`
- (B) `[[0, 0, 0], [0, 0, 0]]`
- (C) `[[1, 1, 1], [0, 7, 0]]`
- (D) `[[1, 1, 1], [0, 0, 7]]` (as floats)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `x[0]` is a view of row 0, so `add_(1)` fills it with ones. `x.T[2, 1]` is `x[1, 2]`, set to 7 (chapter output).
- (A) confuses `x.T[2, 1]` with `x[0, 2]`. (B) assumes copies. (C) swaps the indices incorrectly.

</details>

**Q42 (single).** What happens with `torch.zeros(3, 1).expand(3, 4).add_(1)`?

- (A) Each of the 3 stored values becomes 4.
- (B) Only the first column is updated.
- (C) It works and gives a `(3, 4)` tensor of ones.
- (D) An error: more than one element of the written-to tensor refers to a single memory location.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- In-place writes into overlapping (stride-0) views are rejected. Clone first.
- (A) is what a naive implementation would do (adding 4 times). (B), (C) Wrong.

</details>

**Q43 (single).** What does `q = torch.arange(5.); q[1:] = q[:-1]` do in PyTorch 2.x?

- (A) Shifts the values right: `[0, 0, 1, 2, 3]`.
- (B) Fills with zeros: `[0, 0, 0, 0, 0]`.
- (C) Raises an error about input and written-to tensors referring to the same memory (partial overlap).
- (D) Does nothing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location" (verified). Use `q[1:] = q[:-1].clone()` to get (A).
- (B) would be the result of a naive forward loop copy. (D) Wrong.

</details>

**Q44 (multiple — select all that apply).** Which statements about version counters are correct?

- (A) Out-of-place operations reset the counter to 0.
- (B) Each in-place operation increments `x._version`.
- (C) Autograd records the version of each saved tensor and checks it during backward.
- (D) A tensor obtained with `detach()` shares the version counter with the original.
- (E) All views of a storage share one version counter.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (B), (E) Right: verified `t._version` and `u._version` are both 1 after `u.add_(1)` on a view `u`.
- (A) Wrong: out-of-place ops create new tensors with their own counters and leave the input's unchanged.
- (C) Right: that is how "modified by an inplace operation" errors are raised.
- (D) Right: which is why modifying a detached alias still triggers the error, while `.data` does not.

</details>

**Q45 (single).** Which code raises "one of the variables needed for gradient computation has been modified by an inplace operation" when `.sum().backward()` is called on the last tensor?

- (A) `a = torch.randn(3, requires_grad=True); b = torch.tanh(a); b.add_(1)`
- (B) `a = torch.randn(3, requires_grad=True); b = a * 3; b.add_(1)`
- (C) `a = torch.randn(3, requires_grad=True); b = a.clone(); b[0] = 5`
- (D) `a = torch.randn(3, requires_grad=True); b = a + 1; b.mul_(2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `tanh` saves its *output* (since $\tanh' = 1 - \tanh^2$), and `add_` modifies it (verified error).
- (B) Works: multiplying by a constant needs nothing saved from `b` (verified gradient `[3, 3, 3]`).
- (C) Works: in-place on a non-leaf clone; the gradient is `[0, 1, 1]` (verified), because element 0 was overwritten.
- (D) Works: addition saves nothing; `mul_(2)` by a constant is fine.

</details>

**Q46 (single).** What does `w = torch.ones(3, requires_grad=True); w[0].mul_(2)` do?

- (A) Doubles `w[0]`.
- (B) Raises: "a view of a leaf Variable that requires grad is being used in an in-place operation."
- (C) Doubles all of `w`.
- (D) Silently detaches `w`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Views of leaves count as the leaf (verified). Wrap such updates in `torch.no_grad()`, as optimizers do.
- (A), (C), (D) Wrong.

</details>

**Q47 (multiple — select all that apply).** Why is `x.data` discouraged in modern PyTorch?

- (A) It always copies the data, wasting memory.
- (B) It raises an error in PyTorch 2.x.
- (C) In-place changes made through `.data` are not tracked by the version counter, so autograd can silently compute wrong gradients.
- (D) `x.detach()` provides the same aliasing with proper version tracking.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.**

- (A) Wrong: `.data` shares storage.
- (B) Wrong: it still works, which is what makes it dangerous.
- (C) Right: the chapter's example produced a zero gradient silently after `w2.data.zero_()`.
- (D) Right.

</details>

**Q48 (single).** In the chapter's sigmoid example, after `s = torch.sigmoid(a); s.mul_(2)`, what do `s._version` and the backward call give?

- (A) `0`, and a correct gradient.
- (B) `1`, and a silently wrong gradient.
- (C) `1`, and an error naming "output 0 of Sigmoid, is at version 1; expected version 0".
- (D) `2`, and a warning.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- One in-place op increments the version to 1; `SigmoidBackward0` saved `s` at version 0, so backward raises (verified message).
- (A), (B), (D) Wrong.

</details>

**Q49 (multiple — select all that apply).** Which are legitimate uses of in-place operations?

- (A) Weight initialization with `nn.init` functions.
- (B) Updating buffers such as running statistics.
- (C) Modifying the output of `torch.exp` before calling backward through it.
- (D) Parameter updates inside `torch.no_grad()` (what optimizers do).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (D)–(B) Right.
- (C) Wrong: `exp` saves its output; modifying it breaks backward (Exercise 3.10).

</details>

**Q50 (single).** `p = torch.zeros(4); p[1:] = p[:-1] + 1`. What is `p`?

- (A) `[0, 1, 1, 1]`
- (B) An overlap error.
- (C) `[0, 1, 2, 3]`
- (D) `[1, 1, 1, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `p[:-1] + 1` is computed first into a *new* tensor (`[1, 1, 1]`), then written into `p[1:]`. No overlap problem because the source is a fresh tensor (verified `[0., 1., 1., 1.]`).
- (C) would need a sequential scan (cumulative behaviour). (B) Wrong: overlap only matters when the *source* aliases the destination. (D) Wrong: `p[0]` is untouched.

</details>

**Q51 (single).** `relu` saves its output for backward. What happens with `c = torch.relu(a ** 2); c.add_(1); c.sum().backward()`?

- (A) It produces NaN gradients.
- (B) It works.
- (C) It warns and continues.
- (D) It raises the in-place modification error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- Verified: modifying a saved output triggers the version check. (This is why `nn.ReLU(inplace=True)` modifies its *input*, which the preceding layer must not need, and why in-place activations require care.)
- (A), (B), (C) Wrong.

</details>

**Q52 (multiple — select all that apply).** Which statements about `out=` arguments are correct?

- (A) They are generally unsupported for inputs that require grad in autograd-recorded computations.
- (B) They are an in-place-style write and bump the version counter of the output tensor.
- (C) They are required for good performance in modern PyTorch.
- (D) They write the result into a pre-allocated tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (D)–(A) Right.
- (C) Wrong: the caching allocator makes allocation cheap; `out=` is rarely needed.

</details>

---

## Part F — Advanced indexing (Q53–Q64)

For Q53–Q58, `x = torch.zeros(3, 4, 5, 6)` and `i = torch.tensor([0, 1])`.

**Q53 (single).** What is `x[i, :, i].shape`?

- (A) `(4, 2, 6)`
- (B) `(2, 4, 6)`
- (C) `(2, 2, 4, 6)`
- (D) `(2, 4, 5, 6)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Two advanced indices separated by a slice: their broadcast shape `(2,)` goes first, then the sliced dim (4), then the untouched last dim (6) (verified).
- (A) keeps the index dimension in place, which only happens for adjacent indices. (C) treats the two indices as an outer product. (D) forgets that dim 2 is indexed.

</details>

**Q54 (single).** What is `x[:, i, i].shape`?

- (A) `(3, 2, 6)`
- (B) `(3, 4, 5, 2)`
- (C) `(3, 2, 2, 6)`
- (D) `(2, 3, 6)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Adjacent advanced indices (dims 1 and 2) are replaced in place by their broadcast shape `(2,)` (verified).
- (D) moves it to the front (separated rule). (C) outer product. (B) wrong dims.

</details>

**Q55 (multiple — select all that apply).** Which shapes are correct?

- (A) `x[i][:, i].shape == (2, 2, 5, 6)`
- (B) `x[torch.tensor([[0, 1]]), :, :, torch.tensor([[0], [2]])].shape == (2, 2, 4, 5)`
- (C) `x[:, [0], :, [1]].shape == (3, 1, 5)`
- (D) `x[[0, 1], [0, 1]].shape == (2, 5, 6)`
- (E) `x[..., i].shape == (3, 4, 5, 2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: two separate indexing steps, each replacing its dimension in place.
- (B) Right: `(1, 2)` and `(2, 1)` broadcast to `(2, 2)`, separated, so first; then dims 1 and 2 (4, 5) (verified).
- (C) Wrong: the indices are separated, so `(1,)` goes first: `(1, 3, 5)` (verified).
- (D) Right: adjacent paired indices on dims 0, 1.
- (E) Right: the last dim is replaced by 2.

</details>

**Q56 (single).** For `x[0, :, i]`, PyTorch and NumPy give different shapes. Which pair is correct (PyTorch, NumPy)?

- (A) `(2, 4, 6)`, `(2, 4, 6)`
- (B) `(4, 2, 6)`, `(2, 4, 6)`
- (C) `(2, 4, 6)`, `(4, 2, 6)`
- (D) `(4, 2, 6)`, `(4, 2, 6)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- PyTorch applies the integer `0` as basic indexing first, leaving `i` alone (in place): `(4, 2, 6)`. NumPy treats `0` as an advanced index broadcast with `i`; separated by `:`, their shape goes first: `(2, 4, 6)` (verified in both libraries with the chapter's analogous example).
- The other options get one or both libraries wrong.

</details>

**Q57 (single).** `m` is a boolean tensor of shape `(3, 4)` with exactly two `True` entries. What is `torch.zeros(3, 4, 7)[m].shape`?

- (A) `(7, 2)`
- (B) `(2,)`
- (C) `(3, 4, 7)`
- (D) `(2, 7)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- A mask over the leading dims selects positions; each brings along the remaining dims (verified).
- (B) would be a full-shape mask. (C) ignores the mask. (A) wrong order.

</details>

**Q58 (multiple — select all that apply).** Which statements about boolean-mask indexing are correct?

- (A) A mask must have the same shape as the whole tensor.
- (B) `x[mask]` is equivalent to `x[mask.nonzero(as_tuple=True)]`.
- (C) Reading `x[mask]` returns a copy.
- (D) `x[mask] = v` writes into `x`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (B)–(D) Right.
- (A) Wrong: it can cover only the leading dimensions (Q57).

</details>

**Q59 (single).** `s = torch.zeros(3); s[torch.tensor([0, 0, 2])] = torch.tensor([1., 2., 3.])`. Which statement is correct?

- (A) An error for duplicate indices.
- (B) `s` is guaranteed to be `[3, 0, 3]`.
- (C) `s[0]` receives one of the duplicate values; which one is unspecified (on the CPU here it was the last, giving `[2, 0, 3]`).
- (D) `s[0]` receives the mean, 1.5.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Assignment with duplicate indices is not an accumulation and its winner is not guaranteed (verified `[2., 0., 3.]` on the CPU). Use `index_put_(..., accumulate=True)` for `[3, 0, 3]`, option (B)'s values.
- (A), (D) Wrong.

</details>

**Q60 (single).** `counts = torch.zeros(4, dtype=torch.long); counts[idx] += 1` with `idx = torch.tensor([1, 1, 1, 3])`. What is `counts`?

- (A) An error.
- (B) `[0, 3, 0, 1]`
- (C) `[0, 1, 0, 1]`
- (D) `[1, 3, 1, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- `counts[idx] += 1` executes `counts[idx] = counts[idx] + 1`; all three duplicates read 0 and write 1.
- (B) is the correct histogram (from `bincount`, `index_add_` or `accumulate=True`). (A), (D) Wrong.

</details>

**Q61 (multiple — select all that apply).** Which produce the correct histogram `[0, 3, 0, 1]` for `idx = torch.tensor([1, 1, 1, 3])`?

- (A) `torch.zeros(4, dtype=torch.long).index_add_(0, idx, torch.ones_like(idx))`
- (B) `torch.bincount(idx, minlength=4)`
- (C) `torch.zeros(4, dtype=torch.long).scatter_add_(0, idx, torch.ones_like(idx))`
- (D) `torch.zeros(4, dtype=torch.long).index_put_((idx,), torch.ones_like(idx), accumulate=True)`
- (E) `torch.zeros(4, dtype=torch.long).scatter_(0, idx, torch.ones_like(idx))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (B)–(C) Right: all accumulate over duplicates.
- (E) Wrong: `scatter_` assigns, so duplicates collide like plain indexing: `[0, 1, 0, 1]`.

</details>

**Q62 (single).** `A = torch.arange(6).reshape(2, 3)`. What is `A[torch.tensor([[0, 1], [1, 0]])].shape`?

- (A) `(2, 2)`
- (B) `(2, 2, 3)`
- (C) `(2, 3)`
- (D) `(4, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- An index tensor of shape `(2, 2)` on dim 0 replaces that dim with `(2, 2)`; each entry selects a whole row of length 3 (verified).
- (A) forgets the row length. (D) flattens the index. (C) is `A`'s own shape.

</details>

**Q63 (multiple — select all that apply).** Which index helpers are correctly described?

- (A) `torch.take(x, idx)` indexes the flattened `x`.
- (B) `torch.take_along_dim(x, x.argsort(1), 1)` sorts each row.
- (C) `x.masked_fill(mask, v)` returns a copy with `v` where `mask` is `True`.
- (D) `x.index_select(0, idx)` returns a view.
- (E) `torch.searchsorted(cdf, u)` returns insertion positions that can be used for inverse-CDF sampling.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Right (all shown in Section 3.6.5).
- (D) Wrong: `index_select` copies.

</details>

**Q64 (single).** What does `torch.searchsorted(torch.tensor([0.1, 0.5, 0.9, 1.0]), torch.tensor([0.5]))` return?

- (A) `tensor([2])`
- (B) `tensor([3])`
- (C) `tensor([0])`
- (D) `tensor([1])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- With the default `right=False` it returns the first index `i` with `sorted[i] >= value`; 0.5 equals `sorted[1]`, so 1 (chapter output).
- (A) is the result with `right=True`. (B), (C) Wrong.

</details>

---

## Part G — Gather and scatter (Q65–Q76)

**Q65 (single).** `x = torch.tensor([[1, 2], [3, 4]])`. What is `torch.gather(x, 1, torch.tensor([[0, 0], [1, 0]])).tolist()`?

- (A) `[[1, 1], [4, 3]]`
- (B) `[[1, 3], [2, 1]]`
- (C) `[[1, 2], [4, 3]]`
- (D) `[[1, 1], [3, 3]]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `out[i][j] = x[i][index[i][j]]`: row 0 takes columns 0, 0 → 1, 1; row 1 takes columns 1, 0 → 4, 3 (verified).
- (C) ignores the index for row 0. (D) reads row 1 wrongly. (B) gathers along dim 0.

</details>

**Q66 (single).** With the same `x`, what is `torch.gather(x, 0, torch.tensor([[1, 0]])).tolist()`?

- (A) `[[1, 4]]`
- (B) `[[3, 2]]`
- (C) `[[3, 1]]`
- (D) `[[2, 1]]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- `out[i][j] = x[index[i][j]][j]`: column 0 takes row 1 → 3; column 1 takes row 0 → 2 (verified).
- (D) gathers along dim 1. (A), (C) mix up rows and columns.

</details>

**Q67 (multiple — select all that apply).** Which statements about `torch.gather(x, dim, index)` are correct?

- (A) The output has the shape of `index`.
- (B) `index` must have the same number of dimensions as `x`.
- (C) `index` must be an integer (int64) tensor.
- (D) `gather` returns a view of `x`.
- (E) A 1-D index on a 2-D `x` is broadcast automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (B) Right: "Index tensor must have the same number of dimensions as input tensor" otherwise (verified).
- (A), (C) Right.
- (D) Wrong: it copies.
- (E) Wrong: no broadcasting; use `index.unsqueeze(1)` (or `take_along_dim`, which does broadcast).

</details>

**Q68 (single).** For log-probabilities `logp` of shape `(B, C)` and integer targets `t` of shape `(B,)`, which expression gives the log-probability of each target?

- (A) `logp.gather(1, t.unsqueeze(1)).squeeze(1)`
- (B) `logp.gather(1, t)`
- (C) `logp[:, t]`
- (D) `logp.gather(0, t.unsqueeze(0))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- The index must be 2-D with one column; squeeze afterwards. Equivalent: `logp[torch.arange(len(t)), t]`.
- (B) fails (dimension mismatch). (C) gives a `(B, B)` matrix (every target column for every row), a classic bug. (D) gathers along the batch dimension.

</details>

**Q69 (single).** What is `torch.zeros(2, 4).scatter_(1, torch.tensor([[1], [3]]), torch.tensor([[5.], [7.]])).tolist()`?

- (A) `[[5, 0, 0, 0], [7, 0, 0, 0]]`
- (B) `[[0, 0, 0, 0], [0, 5, 0, 7]]`
- (C) An error.
- (D) `[[0, 5, 0, 0], [0, 0, 0, 7]]` (as floats)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `x[i][index[i][j]] = src[i][j]`: row 0 column 1 gets 5; row 1 column 3 gets 7 (verified).
- (A) ignores the index. (B) scatters along dim 0. (C) Wrong.

</details>

**Q70 (single).** What is `torch.zeros(5).scatter_add_(0, torch.tensor([1, 1, 4]), torch.tensor([1., 2., 3.])).tolist()`?

- (A) `[0, 1, 0, 0, 3]`
- (B) `[1, 2, 3, 0, 0]`
- (C) `[0, 3, 0, 0, 3]`
- (D) `[0, 2, 0, 0, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Duplicates accumulate: position 1 gets $1 + 2 = 3$; position 4 gets 3 (verified).
- (A), (D) take one of the duplicates only (assignment semantics). (B) writes sequentially, ignoring the index.

</details>

**Q71 (multiple — select all that apply).** `torch.ones(3).scatter_reduce(0, torch.tensor([0, 0, 2]), torch.tensor([2., 3., 4.]), reduce=...)`. Which results are correct?

- (A) `reduce="sum"` → `[5, 0, 4]`
- (B) `reduce="prod"` → `[6, 1, 4]`
- (C) `reduce="mean"` (default `include_self=True`) → `[2, 1, 2.5]`
- (D) `reduce="mean", include_self=False` → `[2.5, 1, 4]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: with `include_self=True` the sums are $1+2+3 = 6$ and $1+4 = 5$, and position 1 keeps 1: `[6, 1, 5]`.
- (B) Right: $1\cdot2\cdot3 = 6$ at 0, untouched 1 at 1, $1\cdot4 = 4$ at 2 (verified).
- (C) Right: with the initial 1 included, $(1+2+3)/3 = 2$ and $(1+4)/2 = 2.5$ (verified).
- (D) Right: excluding the initial value, $(2+3)/2 = 2.5$ and $4$; position 1 keeps its original 1 (verified).

</details>

**Q72 (single).** What does `torch.zeros(3).index_add_(0, torch.tensor([2, 0]), torch.tensor([5., 6.]))` return?

- (A) `[6, 0, 5]`
- (B) `[0, 5, 6]`
- (C) `[5, 6, 0]`
- (D) `[11, 0, 0]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- `out[index[k]] += src[k]`: 5 goes to position 2, 6 to position 0 (verified).
- (B), (C) ignore or permute the index. (D) Wrong.

</details>

**Q73 (multiple — select all that apply).** In a message-passing layer with edges `src → dst`, node features `h (N, F)`, which compute $\mathbf{h}'_v = \sum_{e: dst_e = v} \mathbf{h}_{src_e}$?

- (A) `torch.zeros(N, F).scatter_add_(0, dst.unsqueeze(1).expand(-1, F), h[src])`
- (B) `torch.zeros(N, F).index_add_(0, dst, h[src])`
- (C) `A @ h` where `A[t, s]` counts edges `s → t`
- (D) `torch.zeros(N, F).scatter_(0, dst.unsqueeze(1).expand(-1, F), h[src])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (B)–(C) Right: the chapter verifies all three agree.
- (D) Wrong: `scatter_` assigns, so nodes with several incoming edges keep only one message.

</details>

**Q74 (single).** What does `torch.repeat_interleave(torch.tensor([2, 0, 3]))` return?

- (A) `[0, 1, 2]`
- (B) `[0, 0, 2, 2, 2]`
- (C) `[2, 2, 0, 0, 0, 3, 3, 3]`
- (D) `[2, 0, 3, 2, 0, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- With a single tensor of counts, it repeats each *index* $k$ `counts[k]` times: 0 twice, 1 zero times, 2 three times (verified). This builds segment ids from segment lengths.
- (C) repeats values by themselves. (D) tiles. (A) is `arange`.

</details>

**Q75 (single).** Why is `include_self=False` needed for a correct per-segment *mean* when the output starts as zeros?

- (A) Otherwise the result is not differentiable.
- (B) `include_self=True` is not supported for `mean`.
- (C) Otherwise the initial value in the output (0) counts as an extra element of every segment, biasing the mean toward 0.
- (D) It is not needed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Q71 shows the effect: with the initial ones included, the mean at position 0 is $(1+2+3)/3 = 2$ instead of $2.5$.
- (A), (B), (D) Wrong.

</details>

**Q76 (multiple — select all that apply).** Which statements about `F.one_hot(labels, num_classes)` and its scatter equivalent are correct?

- (A) `torch.zeros(B, C).scatter_(1, labels.unsqueeze(1), 1.0)` builds the same matrix as floats.
- (B) `F.one_hot` returns a view of `labels`.
- (C) `labels` must be an integer tensor.
- (D) `F.one_hot` returns an `int64` tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right (chapter: `F.one_hot equal: True` after converting).
- (B) Wrong: it allocates a new `(B, C)` tensor.
- (C) Right.
- (D) Right (verified dtype `torch.int64`); convert with `.float()` for arithmetic with float tensors.

</details>

---

## Part H — `einsum` and its relatives (Q77–Q88)

**Q77 (single).** What does `torch.einsum("ij->j", torch.arange(6.).reshape(2, 3))` return?

- (A) `15.`
- (B) the transpose
- (C) `[3., 12.]`
- (D) `[3., 5., 7.]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `i` is dropped, so it is summed: column sums of `[[0,1,2],[3,4,5]]` (verified).
- (C) are row sums (`"ij->i"`). (A) is `"ij->"`. (B) is `"ij->ji"`.

</details>

**Q78 (multiple — select all that apply).** Which equations are correct?

- (A) Trace: `"ii->"`
- (B) Outer product: `"i,j->ij"`
- (C) Matrix transpose: `"ij->ij"`
- (D) Dot product: `"i,i->"`
- (E) Batched matmul: `"bij,bjk->bik"`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A)–(B) Right.
- (C) Wrong: that is the identity; transpose is `"ij->ji"`.

</details>

**Q79 (single).** What is `torch.einsum("ba", torch.zeros(2, 3)).shape` (implicit mode)?

- (A) `(3, 2)`
- (B) An error: `->` is required.
- (C) `(2, 3)`
- (D) `()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- In implicit mode the output contains the letters appearing once, in *alphabetical* order: `a` then `b`. The input is labelled `b`=2, `a`=3, so the output is `(3, 2)`, a transpose (verified). This surprise is why explicit `->` is recommended.
- (C) assumes input order. (B), (D) Wrong.

</details>

**Q80 (single).** What happens with `torch.einsum("ij,jk->ik", torch.zeros(2, 3), torch.zeros(4, 5))`?

- (A) Broadcasts `j` to 12.
- (B) Raises: subscript `j` has size 4 for operand 1, which does not match size 3.
- (C) Returns `(2, 4, 5)`.
- (D) Returns `(2, 5)` zeros.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- A shared letter must have equal sizes (or 1, which broadcasts) (verified error).
- (A), (C), (D) Wrong.

</details>

**Q81 (multiple — select all that apply).** Which statements about `torch.matmul` shapes are correct?

- (A) `(2, 3) @ (3,)` → `(2,)`
- (B) `torch.bmm` accepts `(5, 2, 3)` and `(3, 4)` the same way.
- (C) `(3,) @ (3,)` → `()` (dot product)
- (D) `(3,) @ (3, 4)` → `(4,)`
- (E) `(5, 2, 3) @ (3, 4)` → `(5, 2, 4)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (C)–(E) Right (verified).
- (B) Wrong: `bmm` requires two 3-D tensors with equal batch size ("batch2 must be a 3D tensor").

</details>

**Q82 (single).** For $n\times n$ matrices $A, B$ and a vector $v$, which evaluation order of $ABv$ is cheaper and by how much (asymptotically)?

- (A) $(AB)v$: $O(n^2)$ vs $O(n^3)$
- (B) $(AB)v$ is cheaper because matrix products use BLAS.
- (C) $A(Bv)$: $O(n^2)$ vs $O(n^3)$
- (D) They cost the same.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- Two matrix–vector products cost $2n^2$ multiply-adds; forming $AB$ costs $n^3$ (the chapter times both).
- (A) reverses them. (B), (D) Wrong.

</details>

**Q83 (multiple — select all that apply).** Which statements about `einsum` performance are correct?

- (A) `einsum` is always slower than `@`.
- (B) Two-operand `einsum` usually reduces to a batched matrix multiplication internally.
- (C) With the `opt_einsum` package installed, `torch.einsum` can optimize the contraction order of three or more operands.
- (D) Without it, operands are contracted left to right.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (C)–(B) Right; `torch.backends.opt_einsum.is_available()` tells you which case applies.
- (A) Wrong: for equivalent contractions it dispatches to the same kernels; the overhead is small.

</details>

**Q84 (single).** What is `torch.kron(torch.tensor([1, 2]), torch.tensor([1, 10])).tolist()`?

- (A) `[1, 2, 10, 20]`
- (B) `[[1, 10], [2, 20]]`
- (C) `[2, 30]`
- (D) `[1, 10, 2, 20]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- The Kronecker product scales a copy of the second operand by each element of the first, in order (verified).
- (A) uses the opposite order. (B) is the outer product (a 2-D result). (C) Wrong.

</details>

**Q85 (multiple — select all that apply).** Which statements about `torch.tensordot` are correct?

- (A) Both operands must have identical shapes.
- (B) `torch.tensordot(a, b, dims=([1, 2], [0, 1]))` equals `torch.einsum("ijk,jkl->il", a, b)` for `a (2, 3, 4)` and `b (3, 4, 5)`.
- (C) `torch.tensordot(torch.ones(2, 3), torch.ones(3, 4), dims=1)` has shape `(2, 4)`.
- (D) `torch.tensordot(torch.ones(2, 3), torch.ones(2, 3), dims=2)` returns `tensor(6.)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: only the contracted dimensions must match.
- (B) Right: the chapter checks exactly this.
- (C) Right: an ordinary matrix product (verified).
- (D) Right: contracting the last 2 dims of the first with the first 2 of the second is the Frobenius inner product, $6$ (verified).

</details>

**Q86 (multiple — select all that apply).** In the two-site Hamiltonian $H = -J\sigma^z\otimes\sigma^z - h(\sigma^x\otimes I + I\otimes\sigma^x)$ with $J=1$, $h=0.5$, which statements are correct?

- (A) $H$ is not symmetric, so `eigvalsh` cannot be used.
- (B) `torch.kron` builds the $4\times4$ matrix from $2\times2$ Pauli matrices.
- (C) The ground-state energy is $-\sqrt{J^2 + 4h^2} = -\sqrt2$.
- (D) `torch.linalg.eigvalsh(H)` returns eigenvalues in ascending order.
- (E) The diagonal of $H$ is $(-1, 1, 1, -1)$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (B)–(E) Right (chapter output `[-1.4142, -1.0, 1.0, 1.4142]`).
- (A) Wrong: Pauli matrices are Hermitian and real here, so $H$ is symmetric.

</details>

**Q87 (single).** Which `einsum` computes attention scores for queries `(B, H, Q, D)` and keys `(B, H, K, D)`?

- (A) `"bhqd,bhkd->bhqk"`
- (B) `"bhqd,bhdk->bhqk"`
- (C) `"bqhd,bkhd->bqk"`
- (D) `"bhqd,bhkd->bhkq"`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Contract the feature index `d`, keep batch, heads, queries and keys: equivalent to `Q @ K.transpose(-2, -1)` (chapter verified).
- (D) gives the transposed scores. (B) requires keys stored as `(B, H, D, K)`. (C) uses the wrong axis order and drops heads.

</details>

**Q88 (multiple — select all that apply).** Which are correct translations?

- (A) Row-wise dot products of `X (B, d)` and `Y (B, d)`: `"bi,bi->b"`
- (B) $\sum_{ij}A_{ij}B_{ji} = \mathrm{tr}(AB)$: `"ij,ji->"`
- (C) Quadratic forms $x_b^\top M x_b$: `"bi,ij,bj->b"`
- (D) Batched outer product of `(B, n)` and `(B, m)`: `"bi,bj->ij"`
- (E) Per-batch trace of `S (B, n, n)`: `"bii->b"`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (B)–(A) Right (Exercise 3.9; verified `"bi,bi->b"` on ones gives `[3, 3]`).
- (D) Wrong: dropping `b` sums over the batch; the batched outer product is `"bi,bj->bij"`.

</details>

---

## Part I — Memory formats (Q89–Q93)

**Q89 (single).** What are the strides of `torch.zeros(2, 3, 4, 5).to(memory_format=torch.channels_last)`?

- (A) `(60, 20, 5, 1)`
- (B) `(60, 1, 3, 15)`
- (C) `(1, 2, 6, 24)`
- (D) `(60, 1, 15, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- NHWC order in memory: channel stride 1, width stride $C = 3$, height stride $WC = 15$, batch stride $HWC = 60$ (verified).
- (A) is NCHW. (B) swaps H and W strides. (C) is column-major.

</details>

**Q90 (multiple — select all that apply).** For `c = x.to(memory_format=torch.channels_last)` with a 4-D `x`, which statements are correct?

- (A) `c.is_contiguous()` is `False` (in general).
- (B) `c.view(2, -1)` works.
- (C) `c.contiguous()` returns a tensor in NCHW layout.
- (D) `c.is_contiguous(memory_format=torch.channels_last)` is `True`.
- (E) `c.shape == x.shape` and `torch.equal(c, x)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (E)–(D) Right: only strides differ.
- (B) Wrong: `view` fails on the channels-last layout (verified); `reshape` copies.
- (C) Right: `contiguous()` with the default memory format converts back (verified strides `(60, 20, 5, 1)`).

</details>

**Q91 (multiple — select all that apply).** Why can channels-last speed up convolutions?

- (A) Many convolution kernels (GPU tensor cores, oneDNN on CPUs) are designed for NHWC data, where all channels of a pixel are adjacent.
- (B) The number of floating-point operations is unchanged; the gain comes from memory access and avoiding layout conversions.
- (C) It avoids internal NCHW↔NHWC conversions that such kernels would otherwise perform.
- (D) It stores fewer elements.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right.
- (D) Wrong: same number of elements, only different strides.

</details>

**Q92 (single).** How do you convert a model's parameters to channels-last?

- (A) `model.channels_last()`
- (B) It happens automatically when the input is channels-last.
- (C) `model.to(memory_format=torch.channels_last)`
- (D) `torch.set_default_memory_format(torch.channels_last)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- `Module.to` accepts `memory_format` and converts 4-D parameters (conv weights).
- (A), (D) do not exist. (B) Wrong: operators *propagate* the format of their input, but parameters are not converted for you.

</details>

**Q93 (multiple — select all that apply).** Which statements are correct?

- (A) `torch.channels_last_3d` is the NDHWC format for 5-D tensors.
- (B) Channels-last applies to 2-D tensors (matrices) as well.
- (C) `torch.zeros(1, 3, 1, 1)` is contiguous in both the default and the channels-last sense.
- (D) Elementwise operations on a channels-last input typically produce a channels-last output.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right (verified strides `(360, 1, 90, 18, 3)` for shape `(2, 3, 4, 5, 6)`).
- (B) Wrong: it is defined for 4-D tensors (and the 3d variant for 5-D).
- (C) Right: with size-1 H and W, both stride patterns describe the same layout (verified).
- (D) Right: verified `(c + 1).is_contiguous(memory_format=torch.channels_last)` is `True`.

</details>

---

## Part J — Stride tricks (Q94–Q100)

**Q94 (single).** What are the shape and stride of `torch.arange(10.).unfold(0, 4, 2)`?

- (A) `(4, 4)`, `(1, 2)`
- (B) `(4, 4)`, `(2, 1)`
- (C) `(5, 4)`, `(2, 1)`
- (D) `(3, 4)`, `(2, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- Number of windows $\lfloor(10 - 4)/2\rfloor + 1 = 4$; window index steps by 2 elements, within-window index by 1 (verified; the last window is `[6, 7, 8, 9]`).
- (C), (D) count windows wrongly. (A) swaps the strides.

</details>

**Q95 (multiple — select all that apply).** Which statements about `Tensor.unfold` and `F.unfold` are correct?

- (A) Writing in place into overlapping windows of `Tensor.unfold` is safe.
- (B) `Tensor.unfold` returns a view; overlapping windows share memory.
- (C) `F.unfold` (im2col) materializes patches into a new `(N, C·k·k, L)` tensor.
- (D) A convolution can be written as `F.unfold` followed by a matrix product.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (B), (C), (D) Right (Worked example 3.2).
- (A) Wrong: one memory location appears in several windows.

</details>

**Q96 (single).** What is `torch.as_strided(torch.arange(6), (2, 2), (3, 1)).tolist()`?

- (A) `[[0, 1], [3, 4]]`
- (B) `[[0, 3], [1, 4]]`
- (C) `[[1, 2], [4, 5]]`
- (D) `[[0, 1], [2, 3]]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- Element $(i, j)$ is at position $3i + j$: positions 0, 1, 3, 4 (verified).
- (B) uses strides `(1, 3)`. (D) uses strides `(2, 1)`. (C) uses offset 1.

</details>

**Q97 (single).** What does `torch.tensor([1.0]).view(torch.int32).item()` return?

- (A) `1`
- (B) An error: dtypes differ.
- (C) `0`
- (D) `1065353216`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- `view(dtype)` reinterprets bits: float32 1.0 is `0x3F800000` = 1065353216 (sign 0, exponent 127, mantissa 0) (verified).
- (A) would be a *conversion* (`.int()`). (B) Wrong: same element size. (C) Wrong.

</details>

**Q98 (multiple — select all that apply).** Which `view(dtype)` calls succeed?

- (A) `torch.zeros(3, dtype=torch.float32).view(torch.uint8)` → shape `(12,)`
- (B) `torch.zeros(3, dtype=torch.float32).view(torch.float64)`
- (C) `torch.zeros(4, dtype=torch.int16).view(torch.int64)` → shape `(1,)`
- (D) `torch.zeros(4, dtype=torch.float32).view(torch.float64)` → shape `(2,)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C), (D) Right: when element sizes differ, the last dimension is rescaled, and it must be divisible accordingly (verified).
- (B) Wrong: 3 float32 values are 12 bytes, not divisible into 8-byte doubles: "self.size(-1) must be divisible by 2 to view Float as Double" (verified).

</details>

**Q99 (single).** Which statement about `torch.view_as_real` and `torch.view_as_complex` is correct?

- (A) `view_as_real` copies the data into a new real tensor.
- (B) `view_as_real` on a `complex64` tensor of shape `S` returns a `float32` view of shape `(*S, 2)`; writing into it changes the complex tensor.
- (C) They only work on the GPU.
- (D) `view_as_complex` accepts any tensor whose last dimension has size 2, whatever its stride.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is a view (the chapter modifies `z` through `r`).
- (B) Right (verified shape `(3, 2)`, dtype `float32`).
- (C) Wrong.
- (D) Wrong: the last dimension must have stride 1 ("Tensor must have a last dimension with stride 1", verified).

</details>

**Q100 (multiple — select all that apply).** Which are sound rules for using stride tricks?

- (A) Prefer specific functions (`unfold`, `expand`, `diagonal`) over raw `as_strided`.
- (B) Treat overlapping views as read-only.
- (C) Clone a strided view when you need an independent, writable copy.
- (D) Use `as_strided` views as the target of in-place updates to save memory.
- (E) `as_strided` checks bounds but not overlap, so correctness is your responsibility.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Right (Section 3.10.2: bounds are checked, e.g. the `(5, 5)` example raised).
- (D) Wrong: in-place writes into overlapping `as_strided` views have undefined, order-dependent results.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can reason about memory layout, aliasing and indexing like a library developer. Continue with [Chapter 4](../chapters/04-autograd-basics.md). |
| 75–89 | Solid: review the parts where you lost points; Parts E (in-place and autograd) and F (advanced indexing) are where most people slip. |
| 60–74 | Partial: redo Exercises 3.2, 3.3, 3.6, 3.10 and 3.11 by hand before running them. |
| below 60 | Rework the chapter with paper and pencil: draw storages, strides and offsets for each example. |
