# Chapter 12 quiz — Debugging and profiling

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on the concept sections of [Chapter 12](../chapters/12-debugging-profiling.md). **Single** questions have exactly one correct option; **multiple** questions have one or more and you should select all of them. Many questions show a short snippet: predict what it does before opening the answer. Outputs quoted in the answers were checked with PyTorch 2.x on CPU.

## Part A — A debugging workflow (Q1–Q8)

**Q1 (single).** A model "does not learn". What should you do *first*, according to the chapter's workflow?

- (A) Make the run reproducible and reduce it to something small and fast.
- (B) Run a large hyperparameter search.
- (C) Add more data augmentation.
- (D) Switch to a bigger model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Fixed seeds and a small, fast setting let you test hypotheses quickly and attribute changes to their causes.
- (B) Tuning hides bugs and wastes compute.
- (D), (C) Change the problem before understanding it.

</details>

**Q2 (multiple — select all that apply).** Which checks belong to the chapter's debugging workflow?

- (A) Look at a few inputs and labels after the full data pipeline.
- (B) Compare the initial loss with its expected value (e.g. $\log K$).
- (C) Overfit a single small batch.
- (D) Change several hyperparameters at once to save time.
- (E) Compare with a simple baseline.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Steps 3, 4, 5 and 7 of the workflow.
- (D) Wrong: change one thing at a time, or you cannot tell which change mattered.

</details>

**Q3 (single).** The loss decreases slightly, but the validation accuracy stays at chance. Which is the most likely first suspect?

- (A) The learning rate is a little too small.
- (B) Labels are misaligned with inputs (e.g. shuffled separately), or the metric is computed on the wrong axis.
- (C) The model is too deep.
- (D) Weight decay is too large.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Would not produce exactly chance accuracy with a decreasing loss.
- (B) A model that can only learn the class prior lowers the loss a little but stays at chance accuracy.

</details>

**Q4 (multiple — select all that apply).** Results change when you change the batch size (in eval mode) or the number of data-loader workers. Which causes are plausible?

- (A) An operation mixes examples across the batch axis.
- (B) Metrics averaged per batch without weighting.
- (C) Worker seeding problems in random augmentation.
- (D) The model has too few parameters.
- (E) BatchNorm evaluated in train mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) All make outputs or metrics depend on batch composition or worker setup.
- (D) Capacity does not create batch dependence.

</details>

**Q5 (single).** Why is reducing the problem (few batches, small model) so effective for debugging?

- (A) It removes the need for a validation set.
- (B) PyTorch is more accurate for small tensors.
- (C) Bugs usually survive the reduction while runs become fast enough to test many hypotheses.
- (D) Small models never have bugs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (C) The iteration speed is what makes hypothesis testing possible.
- (D), (B), (A) Wrong.

</details>

**Q6 (multiple — select all that apply).** A loss that becomes NaN after some hundred steps is most often caused by:

- (A) A learning rate that is too high.
- (B) `log` or division of a value that reaches zero.
- (C) Overflow in reduced precision.
- (D) Using `torch.manual_seed`.
- (E) Corrupted input values.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) The usual suspects listed in 12.4.
- (D) Seeding does not create non-finite values.

</details>

**Q7 (single).** "Training good, validation bad from the very first epoch" points first to:

- (A) Too much data.
- (B) A learning rate that is too small.
- (C) Overfitting.
- (D) Differences between the training and evaluation code paths (mode, preprocessing).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A) Wrong.
- (C) Usually appears later.
- (D) Overfitting needs time to develop; a gap from epoch one suggests the two paths compute different things.

</details>

**Q8 (multiple — select all that apply).** Which are good reasons to compare against a simple baseline such as a linear model?

- (A) A deep model performing worse than a linear model usually indicates a bug.
- (B) It calibrates what "good" means on your data.
- (C) It replaces the need for a test set.
- (D) It is cheap.
- (E) It can reveal data leakage if the baseline is implausibly good.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) Correct.
- (C) Wrong: baselines are evaluated on the same held-out data.

</details>

## Part B — Shape bugs (Q9–Q18)

**Q9 (single).** `pred` has shape `(4, 1)` and `target` has shape `(4,)`. What is the shape of `pred - target`?

- (A) `(4, 4)`
- (B) `(4,)`
- (C) It raises.
- (D) `(4, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Broadcasting aligns trailing dimensions: `(4, 1)` and `(1, 4)` give `(4, 4)` (printed in the chapter).

- (B), (D) Wrong.
- (C) Wrong: the shapes are broadcast-compatible, which is the danger.

</details>

**Q10 (multiple — select all that apply).** What happens with `F.mse_loss(pred, target)` for `pred` of shape `(N, 1)` and `target` of shape `(N,)`?

- (A) A `UserWarning` about different target and input sizes.
- (B) The loss compares every prediction with every target.
- (C) An exception is raised.
- (D) Training with this loss drives predictions towards the target mean.
- (E) The loss converges to about the target variance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B) Verified.
- (C) Wrong: it only warns.
- (D), (E) Exercise 12.13.1: the weights went to zero and the loss to the target variance (5.455).

</details>

**Q11 (single).** `x` has shape `(B, T, D)`. Which operation gives a `(B, D, T)` tensor with element `[b, d, t] == x[b, t, d]`?

- (A) `x.view(B, D, T)`
- (B) `x.permute(0, 2, 1)`
- (C) `x.reshape(B, D, T)`
- (D) `x.flatten(1).view(B, D, T)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong: they reinterpret the memory order and scramble time and features (the chapter printed `[0, 1, 2]` instead of `[0, 4, 8]`).
- (B) `permute` (or `transpose(1, 2)`) moves data between axes.

</details>

**Q12 (single).** `logits.softmax(dim=0)` is applied to a `(batch, classes)` tensor. What is wrong?

- (A) It raises for batch sizes larger than the number of classes.
- (B) Nothing.
- (C) The probabilities are normalized over the batch, so each row no longer sums to 1 and examples influence each other.
- (D) It is numerically unstable.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (B), (A), (D) Wrong.
- (C) The chapter printed row sums `[0.755, 0.755, 0.489]`.

</details>

**Q13 (multiple — select all that apply).** Which practices help prevent silent shape bugs?

- (A) Shape assertions at module boundaries.
- (B) Comments with the layout of every tensor (`# (B, T, D)`).
- (C) Named subscripts in `einsum`.
- (D) Using negative axes (`dim=-1`) for feature dimensions.
- (E) Using `reshape` everywhere instead of `permute`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Recommended in 12.2.
- (E) Wrong: `reshape` does not move data between axes; it is the cause of the `view`/`permute` bug.

</details>

**Q14 (single).** Why must the handles returned by `register_forward_hook` be removed after shape tracing?

- (A) Hooks make the model non-differentiable.
- (B) The model cannot be saved while hooks exist.
- (C) PyTorch removes them automatically after one call.
- (D) Otherwise the hooks keep running on every forward call (and keep any objects they reference alive).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A) Wrong.
- (C) Wrong: they are persistent.
- (D) Hooks persist until `handle.remove()`.

</details>

**Q15 (single).** For a `Sequential(Conv2d(3,8,3,padding=1), ReLU(), MaxPool2d(2), ...)` and input `(2, 3, 32, 32)`, what is the shape after `MaxPool2d(2)`?

- (A) `(2, 8, 16, 16)`
- (B) `(2, 3, 16, 16)`
- (C) `(2, 8, 32, 32)`
- (D) `(2, 16, 16, 16)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The padded 3×3 convolution keeps 32×32 with 8 channels; pooling halves the spatial size.
- (B) Wrong channel count.
- (C) Before pooling.
- (D) That is after the second convolution.

</details>

**Q16 (multiple — select all that apply).** Which of these bugs leave all tensor shapes correct?

- (A) `reshape` instead of `permute`.
- (B) Softmax over the wrong axis of a square `(K, K)` tensor.
- (C) Concatenating along the wrong axis of two `(N, N)` tensors.
- (D) Passing a `(N, 3)` tensor to `nn.Linear(4, 2)`.
- (E) Normalizing over the batch axis instead of the feature axis.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A), (B), (E) Shapes are unchanged.
- (C) Wrong: concatenating along a different axis gives a different shape (`(2N, N)` vs `(N, 2N)`).
- (D) Wrong: raises a shape-mismatch error.

</details>

**Q17 (single).** The chapter's `expect(t, *shape)` helper raises when:

- (A) The tensor is not contiguous.
- (B) The number of dimensions differs or any fixed size differs (sizes given as `None` are free).
- (C) The tensor requires grad.
- (D) The dtype is not float32.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (D), (C) Not checked.
- (B) That is its definition.

</details>

**Q18 (multiple — select all that apply).** How can you turn the broadcasting warning of `mse_loss` into an error during development?

- (A) `python -W error::UserWarning train.py`
- (B) `warnings.filterwarnings("error", category=UserWarning)`
- (C) `torch.set_warn_always(True)`
- (D) `torch.use_deterministic_algorithms(True)`
- (E) `warnings.filterwarnings("error", message="Using a target size")`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A), (B), (E) Python's warning filters convert warnings into exceptions (E is the targeted version).
- (C) Wrong: it makes certain warnings repeat, it does not raise.
- (D) Wrong: unrelated to broadcasting.

</details>

## Part C — Sanity checks (Q19–Q28)

**Q19 (single).** For a 10-class classifier at reasonable initialization on balanced data, the initial cross-entropy should be about:

- (A) 10
- (B) 1
- (C) $\log 10\approx2.30$
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Near-uniform predictions give $-\log(1/K)$ (the chapter printed 2.332).

- (D), (B), (A) Wrong.

</details>

**Q20 (single).** The initial loss of a 5-class model is 12.6. What is the most likely explanation?

- (A) The labels are leaking into the inputs.
- (B) The model is too small.
- (C) The data are perfectly separable.
- (D) The initial logits are very large (bad scale of the last layer or unnormalized inputs).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Leakage would give a loss *below* $\log K$ after training, not a huge initial loss.
- (C), (B) Wrong.
- (D) Exercise 12.13.2: multiplying the last layer by 50 gave 12.603.

</details>

**Q21 (multiple — select all that apply).** A model fails to overfit a single batch of 64 examples with random labels. Which conclusions are justified?

- (A) The bug is in the model, the loss or the update, not in generalization.
- (B) More training data would fix it.
- (C) The model may lack capacity for that batch (e.g. a hidden path is disconnected).
- (D) Check the gradient table and the optimizer's parameter list.
- (E) Regularization strength is too low.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C), (D) Correct.
- (B) Wrong: one batch is all it needs to fit.
- (E) Wrong: too *much* regularization could prevent fitting; too little cannot.

</details>

**Q22 (single).** In the chapter's overfit test, the buggy model reached a final loss of about 1.42 while the correct one reached about 0.0005. What was the bug?

- (A) The hidden path was multiplied by 0, leaving only a linear map that cannot fit 64 random labels.
- (B) Softmax before cross-entropy.
- (C) Wrong learning rate.
- (D) Missing `zero_grad`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) `self.skip(x) + 0 * self.l2(h)`.
- (C), (B), (D) Not the planted bug.

</details>

**Q23 (single).** How does the batch-independence test work?

- (A) Compute the Hessian.
- (B) Backpropagate the output of one example (in eval mode) and check that only that example's input receives a non-zero gradient.
- (C) Shuffle the batch and check that the loss is unchanged.
- (D) Train with two different batch sizes and compare losses.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Unnecessary.
- (B) It detects any computation that mixes examples.
- (C) Shuffling leaves a mean loss unchanged even with mixing bugs in many cases.
- (D) Confounded by optimization.

</details>

**Q24 (multiple — select all that apply).** Which implementations fail the batch-independence test?

- (A) `x / x.norm(dim=1, keepdim=True)` on `(B, D)`
- (B) `x / x.norm(dim=0, keepdim=True)` on `(B, D)`
- (C) `x / x.norm()`
- (D) `h - h.mean(0, keepdim=True)`
- (E) `self.net(x.reshape(T, B, F))` for `x` of shape `(B, T, F)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) Normalizes each example: independent.
- (B), (C) Exercise 12.13.4.
- (D) Subtracting the batch mean couples examples (Exercise 12.13.15).
- (E) The `reshape` interleaves batch and time (12.3).

</details>

**Q25 (single).** Why should the batch-independence test be run in eval mode?

- (A) Because gradients are not available in train mode.
- (B) Because dropout changes the shapes.
- (C) Because BatchNorm in train mode legitimately mixes examples through batch statistics.
- (D) It must be run in train mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A), (B), (D) Wrong.
- (C) In eval mode BatchNorm uses fixed running statistics, so any remaining coupling is a bug.

</details>

**Q26 (multiple — select all that apply).** In a buggy training script, the training loss plateaus around 0.75 for a 4-class problem with clean labels. Which hypotheses are consistent?

- (A) A softmax applied before `CrossEntropyLoss`, whose minimum for $K=4$ is $\approx0.744$.
- (B) The learning rate is exactly zero.
- (C) The output layer is not being trained.
- (D) The labels are perfect.
- (E) A "magic" plateau value suggests a structural loss bug rather than an optimization issue.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, E.**

- (A) $-\log\frac{e}{e+3}=0.7437$.
- (B) Wrong: with zero learning rate the loss would stay at the initial value near $\log4=1.386$.
- (C) Wrong as an explanation of this specific value: a frozen random head leaves the loss at some unpredictable level (in Worked example 12.12.1 the run with both the frozen head and the softmax bug plateaued at 0.865, above the softmax floor).
- (D) Not a hypothesis about the plateau.
- (E) Correct reasoning.

</details>

**Q27 (single).** In Worked example 12.12.1, which fix produced the largest improvement in validation accuracy?

- (A) Removing the extra softmax.
- (B) Rebuilding the optimizer after replacing the head.
- (C) Restoring `model.train()` each epoch.
- (D) Fixing the separate shuffle of labels.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (C), (A), (B) Smaller effects (0.946 → 0.964 for the head; no change or noise-level change for the others).
- (D) Accuracy rose from 0.092 to 0.946.

</details>

**Q28 (multiple — select all that apply).** Which checks can be automated into a "model doctor" run on every new model?

- (A) Initial loss versus $\log K$.
- (B) Overfitting one batch.
- (C) Batch independence in eval mode.
- (D) Listing parameters without gradient after one backward.
- (E) Guaranteeing that the model will generalize.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Exercise 12.13.15.
- (E) Wrong: no automatic check can guarantee generalization.

</details>

## Part D — NaN and Inf hunting (Q29–Q40)

**Q29 (single).** What is `torch.log_softmax(torch.tensor([1000.0, 0.0]), 0)`?

- (A) `[0.0, -1000.0]`
- (B) `[-inf, -inf]`
- (C) `[1000.0, 0.0]`
- (D) `[nan, -inf]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

`log_softmax` subtracts the maximum before exponentiating (log-sum-exp trick), so it is exact here.

- (B), (C) Wrong.
- (D) That is the *naive* `log(exp(x) / exp(x).sum())`, where `exp(1000)` overflows to `inf` and `inf/inf = nan` (printed in the chapter).

</details>

**Q30 (single).** What is the gradient of `torch.sqrt(x).sum()` at `x = 0`?

- (A) It raises.
- (B) `inf`
- (C) `nan`
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

$\frac{d}{dx}\sqrt x=\frac1{2\sqrt x}\to\infty$; PyTorch returns `inf` (verified).

- (D), (C), (A) Wrong. (A NaN appears only when this `inf` is multiplied by 0, as in the `where` trap.)

</details>

**Q31 (single).** What is `x.grad` after this?

```python
# no-check
x = torch.tensor([0.0, 4.0], requires_grad=True)
torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x)).sum().backward()
```

- (A) `[0.0, 0.5]`
- (B) `[0.0, 0.25]`
- (C) `[nan, 0.25]`
- (D) `[inf, 0.25]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

The `where` backward sends gradient 0 to the unselected `sqrt` branch at $x=0$, and `SqrtBackward` computes $0\cdot\infty=\mathrm{NaN}$. At $x=4$: $1/(2\cdot2)=0.25$.

- (B) The result of the double-`where` fix.
- (D), (A) Wrong.

</details>

**Q32 (multiple — select all that apply).** Which implementations give a finite gradient at `x = 0` for "$\sqrt{x}$ where $x>0$, else 0"?

- (A) `torch.where(x > 0, torch.sqrt(x), 0 * x)`
- (B) `s = torch.where(x > 0, x, torch.ones_like(x)); torch.where(x > 0, torch.sqrt(s), torch.zeros_like(x))`
- (C) `torch.sqrt(x.clamp_min(1e-12))` (approximately, with a large but finite gradient)
- (D) `torch.sqrt(x) * (x > 0)`
- (E) `torch.sqrt(x + 1e-12)` (approximately)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, E.**

- (B) The double-`where` trick: `sqrt` never sees 0.
- (C) Finite: `clamp_min` has zero gradient below the threshold, and `sqrt` is evaluated at $10^{-12}$ (its derivative is $5\times10^5$, finite), so the product is 0.
- (E) Finite but approximate (value shifted by $\sim10^{-6}$, gradient $5\times10^5$ at 0).
- (A), (D) Wrong: the `sqrt` backward still produces `inf` at 0, multiplied by 0 gives NaN.

</details>

**Q33 (single).** What does `torch.tensor(70000.0).half()` give?

- (A) 70000.0
- (B) 65504.0
- (C) `nan`
- (D) `inf`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

The largest finite float16 is 65504; larger values round to `inf` (verified).

- (A), (B), (C) Wrong.

</details>

**Q34 (multiple — select all that apply).** Which are numerically stable replacements?

- (A) `F.cross_entropy(logits, y)` instead of `-torch.log(logits.softmax(1))[range(N), y].mean()`
- (B) `F.binary_cross_entropy_with_logits(z, y)` instead of BCE on `torch.sigmoid(z)`
- (C) `torch.logsumexp(x, dim)` instead of `torch.log(torch.exp(x).sum(dim))`
- (D) `F.softplus(x)` instead of `torch.log(1 + torch.exp(x))`
- (E) `torch.exp(x).log()` instead of `x`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) All avoid overflow/underflow by working in log space or with max-subtraction.
- (E) Wrong: a round trip that overflows for large `x`.

</details>

**Q35 (single).** With `z = 40.0` in float32, why is `-torch.log(1 - torch.sigmoid(z))` infinite?

- (A) `sigmoid(40)` rounds to exactly 1.0, so the argument of `log` is 0.
- (B) It is not infinite.
- (C) `sigmoid` overflows to `inf`.
- (D) `log` is undefined for positive numbers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Verified in Exercise 12.13.5; the true value is about 40, which `binary_cross_entropy_with_logits` computes correctly.
- (D), (C), (B) Wrong.

</details>

**Q36 (multiple — select all that apply).** A forward hook that raises on the first non-finite module output:

- (A) Identifies the first module, in execution order, whose output is non-finite.
- (B) Catches NaNs that only appear in the backward pass.
- (C) Must handle outputs that are tuples or lists.
- (D) Should be removed after debugging.
- (E) Is useful for NaNs caused by bad input data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A), (C), (D), (E) Correct.
- (B) Wrong: backward NaNs need anomaly detection or gradient checks.

</details>

**Q37 (single).** In the chapter, the NaN hook fired on module `'2'` (a `LogLayer` after a ReLU). Why did it produce non-finite values?

- (A) The input contained NaN.
- (B) ReLU outputs exact zeros, and `log(0) = -inf`.
- (C) The Linear layer had NaN weights.
- (D) `log` of positive numbers overflows.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) 23 of the 40 outputs were zero after ReLU and became `-inf`.
- (C), (A), (D) Wrong.

</details>

**Q38 (multiple — select all that apply).** A good NaN guard in a long training run:

- (A) Checks `torch.isfinite(loss)` every step (on GPU, maybe every $k$ steps).
- (B) Saves the offending batch, step number and model state.
- (C) Skips the update for a non-finite loss as a stopgap.
- (D) Silently replaces NaN gradients by zeros forever without logging.
- (E) Lets you reproduce the failure offline.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Exercise 12.13.8.
- (D) Wrong: hiding NaNs without recording them destroys the evidence.

</details>

**Q39 (single).** Which function returns `False` for both `inf` and `nan` entries?

- (A) `torch.isinf`
- (B) `torch.isnan`
- (C) `torch.isfinite`
- (D) `torch.isreal`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (B) Flags only NaN; (A) only infinities; (D) checks for zero imaginary part.
- (C) `isfinite` is `True` only for finite values.

</details>

**Q40 (multiple — select all that apply).** In an energy computed from all pairwise distances including the self-pair $r_{ii}=0$, the forces come out NaN although the energy is finite. Which fixes work?

- (A) Replace the diagonal of $r^2$ by 1 *before* the square root, then mask the pair energies.
- (B) Compute distances only for $i<j$ pairs (an index list).
- (C) Mask the pair energies with `where` *after* computing `sqrt` of the full matrix.
- (D) Use `torch.cdist`-style kernels that handle zero distances internally, and still mask the self-pairs.
- (E) Multiply the final energy by a mask.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Worked example 12.12.2's fix (forces then matched finite differences and summed to zero).
- (B) Never computes the self-distance at all.
- (D) A valid alternative.
- (C), (E) Wrong: the `sqrt` at 0 is still in the graph and its `inf` derivative becomes NaN.

</details>

## Part E — Anomaly detection (Q41–Q47)

**Q41 (single).** What does `torch.autograd.detect_anomaly()` add?

- (A) Gradient clipping.
- (B) Automatic fixing of NaNs.
- (C) Mixed precision.
- (D) Forward-pass stack traces for every operation and a NaN check on the output of every backward function, raising an error that names the function.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A), (C) Wrong.
- (D) The chapter's error: "Function 'SqrtBackward0' returned nan values in its 0th output." plus a warning with the forward traceback.

</details>

**Q42 (single).** Does anomaly mode raise when a backward function returns `inf` (but no NaN)?

- (A) No; it checks for NaN only.
- (B) Only on GPU.
- (C) Yes, always.
- (D) Only with `check_nan=False`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) `sqrt(x).sum().backward()` at 0 gives `inf` gradients silently, even in anomaly mode.
- (C), (B), (D) Wrong.

</details>

**Q43 (multiple — select all that apply).** Why should anomaly detection not be left on during full training?

- (A) Recording a Python stack trace for every operation is slow.
- (B) Checking every backward output adds overhead.
- (C) It changes the numerical results.
- (D) PyTorch warns that it should only be enabled for debugging.
- (E) It disables autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct (the `UserWarning` "Anomaly Detection has been enabled. This mode will increase the runtime...").
- (C), (E) Wrong.

</details>

**Q44 (single).** After `with torch.autograd.detect_anomaly(): ...` exits, what does `torch.is_anomaly_enabled()` return (if it was off before)?

- (A) `True`
- (B) `False`
- (C) It raises.
- (D) `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

The context manager restores the previous state (printed `False`).

- (A), (D), (C) Wrong.

</details>

**Q45 (single).** Anomaly mode reports a NaN in `SigmoidBackward0` for the naive BCE `-(y*log(p) + (1-y)*log(1-p))` with `p = sigmoid(40)`. Where did the problem originate?

- (A) In `sigmoid` itself.
- (B) In the mean reduction.
- (C) In `log(1 - p)` with `1 - p == 0`, whose infinite derivative combined with zeros produced NaN that reached the sigmoid's backward.
- (D) In the optimizer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A), (B), (D) Wrong.
- (C) Anomaly mode names the first backward node that *outputs* NaN, which may be downstream (in backward order) of the true cause; read the forward trace and the neighboring operations.

</details>

**Q46 (multiple — select all that apply).** Which are valid ways to enable anomaly detection?

- (A) `with torch.autograd.detect_anomaly(): ...`
- (B) `torch.autograd.set_detect_anomaly(True)`
- (C) `torch.set_anomaly(True)`
- (D) `with torch.autograd.set_detect_anomaly(True): ...`
- (E) Environment variable `TORCH_ANOMALY=1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) The documented APIs; (D) `set_detect_anomaly` also works as a context manager.
- (C), (E) Do not exist.

</details>

**Q47 (single).** What is the best workflow with anomaly mode?

- (A) Enable it for the whole training run.
- (B) Enable it only on the test set.
- (C) Use it instead of unit tests.
- (D) Save the batch and state where the NaN appeared, then reproduce that single step offline with anomaly mode on.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Too slow.
- (C), (B) Wrong.
- (D) Cheap and targeted.

</details>

## Part F — Gradient flow (Q48–Q57)

**Q48 (single).** After `loss.backward()`, `p.grad is None` for some parameter `p` that requires grad. Which explanation is most likely?

- (A) `p` did not participate in computing `loss` (unused branch or detached path).
- (B) The learning rate is zero.
- (C) The gradient is exactly zero.
- (D) The optimizer deleted it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The chapter's `unused` layer.
- (B), (D) Unrelated to `.grad` after `backward()` (and before `zero_grad`).
- (C) A zero gradient is a tensor of zeros, not `None`.

</details>

**Q49 (multiple — select all that apply).** Which quantities are useful per-layer gradient-flow diagnostics?

- (A) Gradient norm after `backward()`.
- (B) Update-to-weight ratio $\|\Delta\theta\|/\|\theta\|$ after `step()`.
- (C) Fraction of exactly-zero ReLU outputs.
- (D) Fraction of saturated tanh/sigmoid units.
- (E) The Python id of each parameter.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Section 12.6.
- (E) Not a diagnostic of gradient flow (though identity checks are useful for optimizer membership).

</details>

**Q50 (single).** An update-to-weight ratio of $10^{-6}$ per step for a layer means:

- (A) The layer is healthy.
- (B) The layer is effectively frozen.
- (C) The layer is being rewritten each step.
- (D) The gradients are NaN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Healthy is roughly $10^{-3}$–$10^{-2}$.
- (B) It would take about a million steps to change the weights by their own size.
- (C) That would be ratios near $10^{-1}$ or above.
- (D) Wrong.

</details>

**Q51 (single).** In the chapter's 8-layer sigmoid MLP with default initialization, the first layer's gradient norm was about how many times smaller than the last layer's?

- (A) The same
- (B) About 100
- (C) About $10^{6}$
- (D) About 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Printed ratio $5.7\times10^{-7}$: vanishing gradients through saturating activations ($\sigma'\le1/4$) and small default weights.

- (D), (B), (A) Wrong; ReLU + Kaiming gave a ratio of about 1.5.

</details>

**Q52 (multiple — select all that apply).** Which conditions leave a parameter silently untrained?

- (A) `requires_grad=False`.
- (B) Not passed to the optimizer.
- (C) Not used in the forward pass.
- (D) Stored in a plain Python list of modules.
- (E) Initialized with Kaiming.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) All silent.
- (E) Wrong: initialization does not freeze.

</details>

**Q53 (single).** About what fraction of ReLU outputs are zero at initialization for symmetric pre-activations?

- (A) 0 %
- (B) 100 %
- (C) About 90 %
- (D) About 50 %

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Printed 0.496 and 0.505. A fraction near 1 indicates dead units (e.g. after a large negative bias shift or a too-high learning rate).

- (A), (C), (B) Wrong.

</details>

**Q54 (multiple — select all that apply).** In DDP, what happens with parameters that receive no gradient?

- (A) DDP can raise an error about parameters that were not used in producing the loss.
- (B) `find_unused_parameters=True` avoids the error at a performance cost.
- (C) The parameters are trained anyway.
- (D) The error is a useful signal of an unused branch.
- (E) DDP removes such parameters from the model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C), (E) Wrong.

</details>

**Q55 (single).** Adam's first update moves each weight by roughly:

- (A) The learning rate (because $m/\sqrt v\approx\pm1$ on the first step).
- (B) The gradient magnitude.
- (C) Zero.
- (D) The weight magnitude.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

With bias correction, $\hat m_1/\sqrt{\hat v_1}=g/|g|$. This is why the chapter's update ratios were about $\eta/|w|\approx10^{-2}$.

- (B), (C), (D) Wrong.

</details>

**Q56 (multiple — select all that apply).** Which statements about a `GradMonitor` that records per-layer gradient norms are correct?

- (A) It should be called after `backward()` and before `zero_grad()`.
- (B) Medians over steps are robust to occasional spikes.
- (C) Calling `.item()` per layer per step synchronizes on GPU, so log at intervals.
- (D) It can flag layers whose gradients are orders of magnitude below the largest.
- (E) It fixes vanishing gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: it diagnoses, the fix is architecture/initialization ([Chapter 11](../chapters/11-init-norm-regularization.md)).

</details>

**Q57 (single).** In Worked example 12.12.1, how was the "head replaced after creating the optimizer" bug detected?

- (A) By the initial loss.
- (B) By listing model parameters that are not in the optimizer's parameter groups.
- (C) By anomaly detection.
- (D) By the profiler.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong.
- (B) The report printed `['3.weight', '3.bias']`.

</details>

## Part G — Verifying gradients (Q58–Q63)

**Q58 (single).** The central difference $\frac{\mathcal L(\theta+hv)-\mathcal L(\theta-hv)}{2h}$ approximates the directional derivative with error of order:

- (A) $1/h$
- (B) $h^3$
- (C) $h^2$
- (D) $h$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

The odd terms of the Taylor expansion cancel; the error is $\frac{h^2}{6}\mathcal L'''$. (Rounding adds an $\epsilon/h$ term, which limits how small $h$ can be.)

- (B), (A) Wrong.
- (D) One-sided differences.

</details>

**Q59 (multiple — select all that apply).** Which statements about `torch.autograd.gradcheck` are correct?

- (A) It should be run in float64.
- (B) It compares the analytic Jacobian with a finite-difference Jacobian.
- (C) It caught the sign error in the custom softplus backward.
- (D) It works reliably in float16.
- (E) Testing at random points avoids accidental agreement at special points like $x=0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct (Exercise 12.13.12: $\sigma(-x)$ and $\sigma(x)$ agree at 0).
- (D) Wrong: finite differences in half precision are meaningless.

</details>

**Q60 (single).** In float32, roughly what step $h$ should a finite-difference check use, and how many digits should match?

- (A) $h=10^{-7}$, 7 digits
- (B) $h=1$, 1 digit
- (C) $h=10^{-10}$, 10 digits
- (D) $h\approx10^{-3}$, 3–4 digits

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

The optimum balances truncation $O(h^2)$ and rounding $O(\epsilon/h)$ with $\epsilon\approx10^{-7}$, giving $h\sim\epsilon^{1/3}\approx5\times10^{-3}$.

- (B) Truncation error dominates.
- (C), (A) Rounding error dominates.

</details>

**Q61 (single).** A finite-difference check fails at one point but passes at others, and the function contains `relu`. What is the most likely explanation?

- (A) The evaluation point is at (or near) a kink, where the function is not differentiable.
- (B) A bug in autograd.
- (C) The learning rate.
- (D) The model is too large.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Finite differences straddling a kink average the two one-sided derivatives.
- (B), (D), (C) Wrong.

</details>

**Q62 (multiple — select all that apply).** In Worked example 12.12.2, which checks confirmed that the fixed forces were correct?

- (A) Agreement with a central finite difference on one coordinate.
- (B) The forces summing to zero (translation invariance, Newton's third law).
- (C) The energy being positive.
- (D) The forces being finite.
- (E) `torch.equal` with the naive forces.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) 0.02910828 both ways.
- (B) Sums of order $10^{-17}$.
- (D) A necessary condition.
- (C) Irrelevant.
- (E) Wrong: the naive forces were NaN.

</details>

**Q63 (single).** Why is a directional check (random vector $v$) often preferred to checking every parameter element for large models?

- (A) It does not need autograd.
- (B) It costs two extra forward passes instead of two per parameter element, while still detecting most bugs.
- (C) It is exact.
- (D) It works without a loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) A random direction makes it unlikely that an error cancels out.
- (C), (A), (D) Wrong.

</details>

## Part H — Profiling and benchmarking (Q64–Q75)

**Q64 (multiple — select all that apply).** Which are rules for timing PyTorch code correctly?

- (A) Warm up before measuring.
- (B) On GPU, synchronize before reading the clock.
- (C) Repeat the measurement and report a robust statistic such as the median.
- (D) Time only the very first call, since it is the most representative.
- (E) Prefer `torch.utils.benchmark.Timer`, which handles warm-up, threads and synchronization.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) The three rules and the tool that implements them.
- (D) Wrong: the first call includes allocation, kernel selection and lazy initialization.

</details>

**Q65 (single).** On a GPU, `t0 = time.perf_counter(); y = x @ x; t1 = time.perf_counter()` (no synchronization) measures mostly:

- (A) Nothing; it raises.
- (B) The data transfer time.
- (C) The kernel launch time, because CUDA kernels run asynchronously.
- (D) The matrix multiplication time.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (C) The host returns as soon as the kernel is queued; a later synchronizing call absorbs the real cost.
- (D), (B), (A) Wrong.

</details>

**Q66 (single).** What does `Timer.blocked_autorange(min_run_time=0.3)` do?

- (A) Sets the number of threads to 0.3.
- (B) Runs the statement once.
- (C) Profiles every operator.
- (D) Runs the statement in blocks until at least 0.3 s of measurements are collected and returns a `Measurement` with median, mean and IQR.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (C), (A) Wrong.
- (D) As used in the chapter's loop-versus-matmul comparison.

</details>

**Q67 (multiple — select all that apply).** In a `torch.profiler` table, which statements are correct?

- (A) "Self CPU" excludes time spent in child operators; "CPU total" includes it.
- (B) Sorting by total time highlights expensive regions such as `record_function` labels.
- (C) With `profile_memory=True`, negative "Self CPU Mem" values indicate memory freed by the operator.
- (D) "# of Calls" counts how often each operator was invoked.
- (E) Times in the table are identical from run to run.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: times vary; call counts are deterministic, which is why the chapter compared counts.

</details>

**Q68 (single).** What does `with record_function("forward"): ...` do inside a profiler context?

- (A) Adds a labeled range that appears as its own row (and span in traces), aggregating the operators called inside.
- (B) Speeds up the block.
- (C) Disables autograd in the block.
- (D) Saves the block's outputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The chapter saw `forward`, `backward` and `optimizer` rows with 3 calls each.
- (C), (B), (D) Wrong.

</details>

**Q69 (single).** With `schedule(wait=1, warmup=1, active=2, repeat=1)` and `prof.step()` called after each of 6 iterations, which steps are recorded?

- (A) Steps 1 and 2.
- (B) Steps 3 and 4 (the third and fourth iterations); the trace is written once.
- (C) Only step 1.
- (D) All 6.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

One step skipped, one warm-up step (profiled but discarded), two active steps, then `on_trace_ready` fires once (the chapter's directory contained a single `trace_step4.json`).

- (D), (C), (A) Wrong.

</details>

**Q70 (multiple — select all that apply).** In Worked example 12.12.3 the loop-based loss produced 4822 `aten` calls versus 132 for the vectorized version. Which conclusions are correct?

- (A) Each operator call has dispatcher (and autograd) overhead, so many tiny calls are slow.
- (B) On a GPU, each call would also be a kernel launch, making the loop launch-bound.
- (C) Operator counts are a deterministic signal of Python loops over tensor elements.
- (D) The two losses computed different values.
- (E) A huge count of `aten::select`/`aten::div`/`aten::mul` suggests a Python loop.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct.
- (D) Wrong: `losses agree: True`.

</details>

**Q71 (single).** A training loop spends 98 % of its time waiting for the next batch. What should you improve first?

- (A) Use mixed precision.
- (B) The optimizer.
- (C) The data pipeline (more workers, cheaper transforms, prefetching, caching).
- (D) The model architecture.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (C) The GPU/CPU compute is idle most of the time.
- (D), (B), (A) Make the 2 % faster.

</details>

**Q72 (multiple — select all that apply).** Which are profiling pitfalls?

- (A) Profiling the first iteration only.
- (B) Comparing variants under different profiler settings.
- (C) Interpreting un-synchronized GPU timings as kernel durations.
- (D) Using `record_shapes=True` when shapes matter.
- (E) Ignoring Python-side overhead that appears only as gaps in the trace.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Pitfalls listed in 12.8.
- (D) Not a pitfall: it is the right option when shapes matter (it adds some overhead).

</details>

**Q73 (single).** Which tool is best for finding Python-level overhead such as slow metric code or logging?

- (A) `nvidia-smi`.
- (B) `torch.cuda.memory_summary()`.
- (C) `torch.profiler` only.
- (D) `cProfile` (e.g. `python -m cProfile -s cumtime train.py`).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (B) Not time profilers.
- (C) Shows PyTorch operators; Python overhead appears as gaps.
- (D) It attributes time to Python functions.

</details>

**Q74 (single).** How are CUDA events used for timing?

- (A) `start.record(); work; end.record(); torch.cuda.synchronize(); start.elapsed_time(end)` (milliseconds).
- (B) Events are only for memory.
- (C) `torch.cuda.Event().time()`.
- (D) `time.time()` inside the kernel.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Events are recorded on the stream; synchronize before reading the elapsed time.
- (C), (B), (D) Wrong.

</details>

**Q75 (multiple — select all that apply).** Which outputs can `torch.profiler` produce?

- (A) An aggregated table via `prof.key_averages().table(...)`.
- (B) A Chrome/Perfetto trace via `export_chrome_trace`.
- (C) Per-operator memory allocation with `profile_memory=True`.
- (D) Python stack attribution with `with_stack=True`.
- (E) Automatic code fixes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong.

</details>

## Part I — Memory problems (Q76–Q85)

**Q76 (single).** In a validation loop *without* `no_grad`, `total = total + loss` accumulates a tensor. What happens over many batches?

- (A) PyTorch raises after 100 batches.
- (B) `total`'s graph references every batch's forward graph and its saved activations, so memory grows with the number of batches.
- (C) Gradients are computed automatically.
- (D) Nothing; `total` is a scalar.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

The chapter measured 244 graph nodes reachable from `total` after 30 steps and resident memory growth of tens of megabytes.

- (A), (C) Wrong.
- (D) A 0-d tensor can still hold a huge graph.

</details>

**Q77 (multiple — select all that apply).** Which fixes stop the leak of Q76?

- (A) `total += loss.item()`
- (B) `total += loss.detach()`
- (C) Wrapping the loop in `torch.no_grad()`
- (D) `total = total + loss` followed by `gc.collect()`
- (E) `torch.cuda.empty_cache()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Cut the reference to the graph.
- (C) No graph is built at all.
- (D) Wrong: the graph is still referenced, so the garbage collector cannot free it.
- (E) Wrong: it releases cached *unused* blocks, not memory that is still referenced.

</details>

**Q78 (multiple — select all that apply).** Which are common sources of memory growth?

- (A) Forward hooks that append outputs to a list without `detach()`.
- (B) Module attributes caching tensors (`self.last_attn = attn`).
- (C) `retain_graph=True` used as a workaround.
- (D) Python lists of many small objects in a `Dataset` read by worker processes (copy-on-read).
- (E) Using `torch.no_grad()` in evaluation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Listed in 12.9 and Worked example 12.12.4.
- (E) Wrong: it *saves* memory.

</details>

**Q79 (single).** In Worked example 12.12.4, how much activation memory did the leaky hook hold after 20 steps?

- (A) 0.5 MB
- (B) 100 MB
- (C) 10 MB (20 tensors of 0.5 MB, all still attached to a graph)
- (D) Nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) The fixed version.
- (B), (D) Wrong.
- (C) Printed `cached tensors 20, holding 10.0 MB ..., 20 still attached to a graph`.

</details>

**Q80 (single).** Why does `nvidia-smi` often show more GPU memory in use than `torch.cuda.memory_allocated()`?

- (A) `memory_allocated()` counts only parameters.
- (B) Memory is leaking inside the driver.
- (C) `nvidia-smi` is wrong.
- (D) PyTorch's caching allocator reserves freed blocks for reuse; `memory_reserved()` (plus the CUDA context) is closer to what `nvidia-smi` shows.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (C), (B), (A) Wrong.
- (D) Allocated ≤ reserved; the context adds a few hundred MB.

</details>

**Q81 (multiple — select all that apply).** Which CUDA memory tools are described in the chapter?

- (A) `torch.cuda.max_memory_allocated()` with `reset_peak_memory_stats()`.
- (B) `torch.cuda.memory_summary()`.
- (C) Memory snapshots via `torch.cuda.memory._record_memory_history` and `_dump_snapshot`.
- (D) `torch.cuda.memory_leak_finder()`.
- (E) `torch.cuda.memory_reserved()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Real APIs.
- (D) Does not exist.

</details>

**Q82 (single).** What does `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` let you do in a debugging context?

- (A) Intercept every tensor saved for backward, e.g. to count the bytes pinned until backward.
- (B) Change the learning rate.
- (C) Profile CUDA kernels.
- (D) Disable autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Exercise 12.13.13 measured 6.13 MB for the MLP and 0.12 MB with checkpointing.
- (B), (D), (C) Wrong.

</details>

**Q83 (multiple — select all that apply).** In Exercise 12.13.13, `nn.ReLU(inplace=True)` showed the same saved bytes as `nn.ReLU()`. Why?

- (A) ReLU's backward needs its output in both variants.
- (B) The next `Linear` saves the same tensor as its input.
- (C) In-place only avoids allocating a separate output buffer in the forward pass, which the hook does not see.
- (D) In-place operations are not supported by autograd.
- (E) The hook counts a tensor once per save, so shared storage is counted more than once.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) As explained in the solution.
- (D) Wrong: many in-place ops are supported (version counters guard misuse).

</details>

**Q84 (single).** A "Trying to backward through the graph a second time" error appears. What is usually the right fix?

- (A) Use `torch.no_grad()` around the backward.
- (B) Recompute the forward pass, or `detach()` the part that should not be differentiated again; use `retain_graph=True` only when you really need two backward passes through the same graph.
- (C) Always add `retain_graph=True`.
- (D) Call `gc.collect()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) `retain_graph=True` as a reflex keeps graphs alive and often hides a logic bug (e.g. reusing a hidden state across iterations without detaching).
- (C), (D), (A) Wrong.

</details>

**Q85 (single).** Which metric is the most platform-independent way, used in the chapter, to show that a loss accumulator keeps graphs alive?

- (A) The resident set size of the process.
- (B) The wall-clock time.
- (C) The number of autograd graph nodes reachable from the accumulator's `grad_fn`.
- (D) The GPU temperature.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Useful but allocator-dependent (the chapter prints only a threshold).
- (B), (D) Wrong.
- (C) Deterministic: 244 nodes after 30 steps versus 0.

</details>

## Part J — Silent bugs (Q86–Q100)

**Q86 (single).** What is the minimum achievable value of `F.cross_entropy(logits.softmax(1), y)` for 3 classes, i.e. with an extra softmax before cross-entropy?

- (A) 1
- (B) 0
- (C) $\log 3\approx1.0986$
- (D) About 0.5514

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Working: the best input is the one-hot vector $(1,0,0)$, giving $-\log\frac{e}{e+2}=0.5514$ (printed in the chapter).

- (A) Wrong.
- (B) Only reachable without the extra softmax.
- (C) The loss of a uniform input.

</details>

**Q87 (multiple — select all that apply).** Which pairs are *wrong* combinations?

- (A) `nn.CrossEntropyLoss` on softmax outputs.
- (B) `nn.BCEWithLogitsLoss` on sigmoid outputs.
- (C) `nn.CrossEntropyLoss` on raw logits.
- (D) `nn.NLLLoss` on `log_softmax` outputs.
- (E) `nn.BCELoss` on raw logits.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A), (B) Double application of the output non-linearity.
- (E) `BCELoss` expects probabilities; logits outside $[0,1]$ raise, logits inside are misinterpreted.
- (C), (D) Correct pairings.

</details>

**Q88 (single).** After `X_bug, y_bug = X[torch.randperm(N)], y[torch.randperm(N)]` for a binary task, what is the label consistency?

- (A) About 0.5 (labels independent of inputs)
- (B) 1.0
- (C) It raises.
- (D) 0.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Two independent permutations decouple inputs and labels (printed 0.478).

- (B) Requires one permutation for both.
- (D), (C) Wrong.

</details>

**Q89 (multiple — select all that apply).** You replace `model[2]` with a new `nn.Linear` *after* creating the optimizer. Which statements are true?

- (A) The new layer receives gradients.
- (B) The optimizer does not update it.
- (C) The optimizer keeps updating the old, unused tensors (which get no gradient, so effectively nothing).
- (D) PyTorch raises an error.
- (E) `opt.add_param_group({"params": model[2].parameters()})` is one fix.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) Printed `True` and `False`.
- (C) The old parameters remain in the param groups.
- (D) Wrong: silent.
- (E) Correct (or rebuild the optimizer).

</details>

**Q90 (single).** For target distribution `p` and model distribution `q`, which call computes $\mathrm{KL}(p\|q)$ per sample?

- (A) `F.kl_div(p.log(), q, reduction="batchmean")`
- (B) `F.kl_div(q.log(), p, reduction="batchmean")`
- (C) `F.kl_div(p, q.log())`
- (D) `F.kl_div(q, p)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

`kl_div(input, target)` computes $\sum\text{target}\,(\log\text{target}-\text{input})$ with `input` = log-probabilities of the model (0.0851 in the chapter, equal to the definition).

- (A) Computes $\mathrm{KL}(q\|p)$ (0.0920).
- (C) Wrong argument roles.
- (D) Passes probabilities as if they were logs (−1.2318, meaningless).

</details>

**Q91 (single).** What does `torch.tensor([0.4, 1.6, 2.5]).long()` return?

- (A) `[0, 2, 2]`
- (B) `[0, 2, 3]`
- (C) `[0, 1, 2]`
- (D) `[1, 2, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Conversion truncates toward zero (verified).

- (A), (B) Would be rounding variants.
- (D) Ceiling.

</details>

**Q92 (multiple — select all that apply).** Which statements about `F.cross_entropy(logits, target)` targets are correct?

- (A) Integer class indices of shape `(N,)` are standard.
- (B) Float targets of shape `(N, K)` are interpreted as class probabilities.
- (C) Float targets of shape `(N,)` holding class indices raise an error.
- (D) One-hot float targets of shape `(N, K)` give the same loss as the corresponding indices.
- (E) Targets must be one-hot integers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Verified (Bug 5 in 12.10).
- (E) Wrong.

</details>

**Q93 (single).** What does this print?

```python
# no-check
a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.exp()
b.data.add_(1)
b.sum().backward()
print(a.grad)
```

- (A) A `RuntimeError` about in-place modification.
- (B) `tensor([1., 1.])`
- (C) `tensor([2.7183, 7.3891])`
- (D) `tensor([3.7183, 8.3891])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

`exp`'s backward uses its saved output, which `.data.add_(1)` modified without bumping the version counter, so the gradient is $e^a+1$ (printed in the chapter).

- (A) What `b.add_(1)` (without `.data`) raises.
- (B) Wrong.
- (C) The correct gradient, which you would get without the modification.

</details>

**Q94 (multiple — select all that apply).** In a TD-learning or distillation loss, which statements about `detach()` are correct?

- (A) The bootstrapped target `r + γ·Q_target(s')` should be detached so the target network gets no gradient.
- (B) Forgetting `detach()` changes the algorithm silently.
- (C) Calling `.item()` on a prediction that should be differentiated silently cuts the graph.
- (D) `detach()` copies the tensor's data.
- (E) A gradient table (12.6) reveals both the missing and the extra `detach()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct (Bug 7).
- (D) Wrong: `detach()` shares storage; it only removes the autograd history.

</details>

**Q95 (single).** A module stores its layers in a plain Python list. How many parameters does `list(model.parameters())` contain for those layers?

- (A) None.
- (B) All of them.
- (C) It raises.
- (D) Only the first layer's.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Plain lists are not registered (the chapter printed 0 parameters and 0 state-dict keys); use `nn.ModuleList`.

- (B), (D), (C) Wrong.

</details>

**Q96 (multiple — select all that apply).** Consequences of the plain-list bug include:

- (A) The listed layers are not trained by an optimizer built from `model.parameters()`.
- (B) `state_dict()` omits their weights, so checkpoints lose them.
- (C) `model.to(device)` does not move them.
- (D) `model.eval()` does not reach them.
- (E) They raise an error in the forward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) All module-level recursion skips unregistered children.
- (E) Wrong: the forward works, which is why the bug is silent.

</details>

**Q97 (single).** `torch.testing.assert_close(b, a)` fails with "Greatest absolute difference: 0.00999... at index (2,)". What does this tell you?

- (A) The dtypes differ.
- (B) Element 2 differs by about 0.01, beyond the default float32 tolerances.
- (C) The shapes differ.
- (D) All elements differ by 0.01.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C) Would produce different messages.
- (B) The report names the worst element and the allowed tolerance (`up to 1e-05 allowed`).
- (D) Only the largest difference is reported.

</details>

**Q98 (multiple — select all that apply).** In Exercise 12.13.14, which bugs together produced a validation accuracy of 0.492 and a final learning rate of $10^{-77}$?

- (A) A per-batch `scheduler.step()` for a `StepLR` meant in epochs.
- (B) `model.train()` never called after the first validation.
- (C) Inputs and labels shuffled with different permutations.
- (D) A missing `optimizer.zero_grad()`.
- (E) Softmax before cross-entropy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) $0.1^{\lfloor N_\text{batches}/5\rfloor}$ makes the LR vanish within the first epoch.
- (B), (C) The other two planted bugs.
- (D), (E) Not present.

</details>

**Q99 (single).** Which environment variable makes CUDA errors (such as a device-side assert from an out-of-range class index) appear at the line that caused them?

- (A) `OMP_NUM_THREADS=1`
- (B) `TORCH_SHOW_CPP_STACKTRACES=1`
- (C) `CUDA_LAUNCH_BLOCKING=1`
- (D) `PYTHONHASHSEED=0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A), (D) Unrelated.
- (B) Shows C++ frames in errors.
- (C) Kernels run synchronously, so the error surfaces at the launching line (slow; for debugging only).

</details>

**Q100 (multiple — select all that apply).** A GPU run fails with "CUDA error: device-side assert triggered" inside `cross_entropy`. Which steps help?

- (A) Re-run the same batch on CPU to get a readable `IndexError`.
- (B) Check that all labels lie in `[0, K)` (and that `ignore_index` is set correctly).
- (C) Set `CUDA_LAUNCH_BLOCKING=1` to locate the failing line.
- (D) Increase the batch size.
- (E) Restart the process before further GPU work, since the CUDA context is in an error state.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) Standard diagnosis of out-of-range indices.
- (E) Correct: after a device-side assert the context is corrupted and subsequent CUDA calls fail.
- (D) Wrong: unrelated.

</details>

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can debug and profile real research training code quickly and systematically. |
| 75–89 | Solid: revisit the parts where you lost points; NaN hunting and memory leaks are the usual gaps. |
| 60–74 | Working knowledge: redo Worked examples 12.12.1–12.12.4 and Exercises 12.13.5, 12.13.8 and 12.13.14. |
| below 60 | Re-read [Chapter 12](../chapters/12-debugging-profiling.md) and run every reproducer yourself before retrying. |
