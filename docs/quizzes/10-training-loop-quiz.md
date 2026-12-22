# Chapter 10 quiz — The training loop done right

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions grouped by the concept sections of [Chapter 10](../chapters/10-training-loop.md). **Single** questions have exactly one correct option; **multiple** questions have one or more correct options and you should select all of them. Try each question before opening the answer; every answer explains why each option is right or wrong. Code in the questions is not meant to be run blindly — predict first, then check in a Python session with PyTorch 2.x if you are unsure.

## Part A — Anatomy of a training step (Q1–Q12)

**Q1 (single).** Why must a standard training loop clear gradients before each `backward()` call?

- (A) Because `backward()` adds the new gradient to whatever is already stored in `.grad`.
- (B) Because the optimizer reads `.grad` only once and then deletes it.
- (C) Because `backward()` raises an error if `.grad` is not `None`.
- (D) Because the autograd graph is reused between steps.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Gradients accumulate: `p.grad += dL/dp`. Without clearing, step $t$ uses the sum of all gradients so far.
- (B) Wrong: `optimizer.step()` only reads `.grad`; clearing is done by `zero_grad()`.
- (C) Wrong: no error is raised; accumulation is silent, which is what makes the bug dangerous.
- (D) Wrong: the graph is freed after `backward()` (unless `retain_graph=True`); a new graph is built by every forward pass.

</details>

**Q2 (single).** In PyTorch 2.x, what is `lin.weight.grad` immediately after `opt.zero_grad()` with default arguments?

- (A) A tensor of zeros with the shape of the weight.
- (B) `None`.
- (C) A 0-d tensor holding 0.
- (D) The previous gradient, unchanged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is what `zero_grad(set_to_none=False)` gives.
- (B) Since PyTorch 2.0 `zero_grad(set_to_none=True)` is the default, so `.grad` is set to `None`.
- (C) Wrong: no scalar placeholder is created.
- (D) Wrong: clearing is the whole point of the call.

</details>

**Q3 (multiple — select all that apply).** Which are genuine advantages of `set_to_none=True` over filling gradients with zeros?

- (A) It avoids a memory write (a `fill_(0)` kernel) per parameter.
- (B) The next `backward()` can assign the gradient instead of adding into an existing buffer.
- (C) Optimizers can skip parameters whose `.grad` is `None` (no update, no state change).
- (D) It makes the gradient computation numerically more accurate.
- (E) It frees the gradient memory between `zero_grad()` and the next `backward()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: no kernel to zero each buffer.
- (B) Correct: autograd allocates or steals the gradient tensor instead of performing `grad += new`.
- (C) Correct: `torch.optim` optimizers skip `p.grad is None`; with zeros, Adam would still update its moments and, with weight decay, still shrink the weights.
- (D) Wrong: the arithmetic of the gradient is identical.
- (E) Correct: the gradient tensors are released (subject to the caching allocator) until the next backward.

</details>

**Q4 (single).** Which order of calls is correct for one plain optimization step?

- (A) `opt.step(); loss.backward(); opt.zero_grad()`
- (B) `loss.backward(); opt.zero_grad(); opt.step()`
- (C) `opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()`
- (D) `loss = loss_fn(model(x), y); opt.step(); loss.backward()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `step()` before `backward()` uses the previous step's gradient (or none).
- (B) Wrong: clearing between `backward()` and `step()` throws away the fresh gradient, so `step()` sees `None` and does nothing.
- (C) Clear, forward, loss, backward, update.
- (D) Wrong: same problem as B, and the update would invalidate tensors saved for the backward if they were modified in place.

</details>

**Q5 (multiple — select all that apply).** What does `model.eval()` do?

- (A) Sets `training=False` on the module and recursively on all submodules.
- (B) Disables gradient tracking for the forward pass.
- (C) Makes `nn.Dropout` behave as the identity.
- (D) Makes `nn.BatchNorm1d` use its running statistics and stop updating them.
- (E) Returns the module itself, so `model = model.eval()` is valid.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Correct: it is `self.train(False)`, which recurses through `children()`.
- (B) Wrong: outputs still have `requires_grad=True`; use `torch.no_grad()` or `torch.inference_mode()`.
- (C) Correct: dropout's forward checks `self.training`.
- (D) Correct: in eval mode BatchNorm normalizes with `running_mean`/`running_var` and does not update them.
- (E) Correct: `train()` and `eval()` return `self` to allow chaining.

</details>

**Q6 (single).** A network contains dropout. In train mode, `net(x)` is called twice on the same `x` with no seeding in between. What is `torch.equal(net(x), net(x))` most likely to print?

- (A) `True`, because dropout is only applied in `backward()`.
- (B) It raises, because dropout requires a seed.
- (C) `True`, because the weights did not change.
- (D) `False`, because each call draws a new dropout mask.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the mask is applied in forward; backward reuses the saved mask.
- (B) Wrong: no explicit seed is needed; the global generator is always available.
- (C) Wrong: unchanged weights do not imply identical outputs when the forward is stochastic.
- (D) Each forward samples a fresh Bernoulli mask from the global RNG; outputs differ.

</details>

**Q7 (multiple — select all that apply).** A validation loop is written as `model.eval(); for x, y in val_loader: loss += loss_fn(model(x), y)` without `torch.no_grad()`. Which consequences follow?

- (A) Autograd graphs are built for every batch, wasting memory and time.
- (B) Because `loss` is accumulated as a tensor, the graphs of all batches are kept alive until `loss` is freed.
- (C) The validation numbers are wrong.
- (D) BatchNorm running statistics are updated with validation data.
- (E) Memory use during validation can grow with the number of batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Correct: parameters require grad, so every operation is recorded.
- (B) Correct: `loss` references every batch's graph through the `+=` chain.
- (C) Wrong: the values are correct; only resources are wasted.
- (D) Wrong: `model.eval()` already froze the running statistics.
- (E) Correct: consequence of (B); with a large validation set this can run out of memory.

</details>

**Q8 (single).** What happens here?

```python
# no-check
lin = nn.Linear(2, 1)
with torch.inference_mode():
    cached = torch.ones(3, 2)
lin(cached).sum().backward()
```

- (A) `RuntimeError: Inference tensors cannot be saved for backward ...`
- (B) Works; `inference_mode` only affects tensors that require grad.
- (C) `AttributeError`, because inference tensors have no `.grad`.
- (D) Works, but `lin.weight.grad` is `None`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) `cached` is an inference tensor; the linear layer needs to save its input to compute the weight gradient, and inference tensors cannot be saved for backward. (Verified in PyTorch 2.x.)
- (B) Wrong: inference tensors are a distinct kind of tensor, not just "no-grad" tensors.
- (C) Wrong: the failure is a `RuntimeError` about saving for backward.
- (D) Wrong: the error is raised during the forward.

Fix: create cached data under `torch.no_grad()` or call `cached.clone()` outside inference mode.

</details>

**Q9 (single).** Why does calling `loss.item()` every step slow down GPU training?

- (A) `item()` disables asynchronous data loading.
- (B) `item()` forces the host to wait for all queued GPU work and copy the value to CPU memory (a synchronization).
- (C) `item()` recomputes the loss on the CPU.
- (D) `item()` triggers a garbage collection.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: data loader workers are unaffected.
- (B) CUDA kernels are launched asynchronously; reading a value on the host must wait for them, stalling the launch queue.
- (C) Wrong: nothing is recomputed.
- (D) Wrong: no garbage collection is triggered.

</details>

**Q10 (multiple — select all that apply).** A training loop calls `model.train()` once before the epoch loop and runs a validation pass (with `model.eval()`) at the end of each epoch. Which statements are true?

- (A) From epoch 2 on, training runs in eval mode.
- (B) Dropout is silently disabled during most of training.
- (C) BatchNorm stops updating running statistics during training from epoch 2.
- (D) Nothing is wrong, because `optimizer.step()` resets the mode.
- (E) The fix is to call `model.train()` at the top of every epoch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: the last mode set was `eval()`.
- (B) Correct: dropout is the identity in eval mode.
- (C) Correct: and it normalizes with running statistics instead of batch statistics.
- (D) Wrong: optimizers know nothing about module modes.
- (E) Correct: set the mode where it is needed.

</details>

**Q11 (single).** The loss returned by the loss function has shape `(32,)` (you used `reduction="none"`). What does `loss.backward()` do?

- (A) Backpropagates only the first element.
- (B) Backpropagates the mean.
- (C) Raises `RuntimeError: grad can be implicitly created only for scalar outputs`.
- (D) Backpropagates the sum.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (C) `backward()` without a `gradient=` argument requires a scalar.
- (D), (B), (A) Wrong: PyTorch does not guess a reduction; call `loss.mean().backward()` or pass `gradient=torch.ones_like(loss)` (which is the sum).

</details>

**Q12 (multiple — select all that apply).** Which of the following are orthogonal (independent) switches that an evaluation loop typically needs *both* of?

- (A) `model.eval()`
- (B) `torch.no_grad()` (or `torch.inference_mode()`)
- (C) `optimizer.zero_grad()`
- (D) `torch.manual_seed()`
- (E) `loss.backward()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Changes layer behavior (dropout, BatchNorm).
- (B) Changes autograd recording.
- (C) Wrong: evaluation does not compute gradients, so there is nothing to clear.
- (D) Wrong: evaluation in eval mode is deterministic; seeding is not part of the switch pair.
- (E) Wrong: evaluation must not call backward.

</details>

## Part B — Train, validation and test splits (Q13–Q22)

**Q13 (single).** What is the validation set allowed to influence?

- (A) The test-set labels.
- (B) Nothing; it is looked at once at the end.
- (C) Model parameters through gradients.
- (D) Hyperparameters, architecture choices, the early-stopping epoch and checkpoint selection.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: labels are never influenced by anything.
- (B) Wrong: that describes the test set.
- (C) Wrong: that is the training set's role.
- (D) That is the purpose of validation data.

</details>

**Q14 (single).** `random_split(range(10), [0.7, 0.15, 0.15], generator=g)` returns subsets of which lengths?

- (A) `[8, 1, 1]`
- (B) It raises because the fractions do not give integers.
- (C) `[7, 2, 1]`
- (D) `[7, 1, 1]` and one example is dropped.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: floors are $\lfloor7\rfloor=7$, $\lfloor1.5\rfloor=1$, $\lfloor1.5\rfloor=1$, total 9; the remaining 1 example is distributed round-robin starting with the first subset, giving `[8, 1, 1]` (verified).

- (B) Wrong: fractions summing to 1 are accepted since PyTorch 1.13.
- (C) Wrong: the remainder goes to the first split, not the second.
- (D) Wrong: no example is dropped.

</details>

**Q15 (multiple — select all that apply).** Which of these are data leakage?

- (A) Standardizing features with the mean and standard deviation of the full dataset before splitting.
- (B) Fitting the tokenizer vocabulary on the training split only.
- (C) Randomly splitting frames of one molecular-dynamics trajectory into train and test.
- (D) Using a feature computed from the target (e.g. the band gap when predicting "metal or not").
- (E) Choosing the number of epochs by looking at test accuracy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Leakage: test-set statistics enter the preprocessing.
- (B) Not leakage: this is the correct practice.
- (C) Leakage: consecutive frames are nearly identical, so test frames are memorized neighbors of training frames.
- (D) Target leakage: the feature encodes the label.
- (E) Leakage: the test set is being used as a validation set.

</details>

**Q16 (single).** Why pass an explicit `generator` to `random_split`?

- (A) To copy the data into new tensors.
- (B) So that the split depends only on that generator's seed, not on how much of the global RNG was consumed before.
- (C) To make the split stratified.
- (D) It is required; without it `random_split` raises.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `Subset` objects store indices; no copy is made.
- (B) Decoupling the split from global RNG consumption makes it stable across code changes.
- (C) Wrong: `random_split` is never stratified.
- (D) Wrong: it defaults to the global default generator.

</details>

**Q17 (single).** A dataset has 5 % positives and you split 1000 rows 70/15/15 completely at random. What is the approximate standard deviation of the number of positives in the 150-row validation set?

- (A) 27
- (B) 7.5
- (C) 2.7
- (D) 0.27

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: the count is approximately binomial with $n=150$, $p=0.05$: mean $7.5$, variance $np(1-p)=7.125$, standard deviation $\approx2.67$. (The exact distribution is hypergeometric, slightly narrower, but the order of magnitude is the point.)

- (A) Wrong: far too large.
- (B) Wrong: that is the mean, not the standard deviation.
- (D) Wrong by a factor 10.

</details>

**Q18 (multiple — select all that apply).** Which statements about $k$-fold cross-validation are correct?

- (A) Each example is used for validation exactly once.
- (B) It costs about $k$ trainings per configuration.
- (C) It reduces the variance of the performance estimate compared with one validation split of the same size.
- (D) It removes the need for a separate test set when you also use it for model selection.
- (E) Folds can be built with `torch.randperm(n).tensor_split(k)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct by construction.
- (B) Correct.
- (C) Correct: averaging $k$ estimates reduces variance (the estimates are correlated, so not by a full factor $k$).
- (D) Wrong: the CV score of the *selected* configuration is optimiztically biased; you still need an untouched test set (or nested CV).
- (E) Correct: `tensor_split` handles sizes that are not divisible by $k$.

</details>

**Q19 (single).** What are the fold sizes from `torch.arange(10).tensor_split(3)`?

- (A) `[3, 3, 4]`
- (B) `[3, 3, 3]` and one element dropped
- (C) `[4, 4, 2]`
- (D) `[4, 3, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the larger chunks come first.
- (B) Wrong: nothing is dropped.
- (C) Wrong: that is `chunk(3)`, which uses chunks of size $\lceil n/k\rceil$ (verified: `[4, 4, 2]`).
- (D) `tensor_split` makes the first `n % k` chunks one element larger (verified: `[4, 3, 3]`).

</details>

**Q20 (multiple — select all that apply).** You are building a dataset of DFT formation energies where many compositions appear several times (different polymorphs). Which splitting strategies avoid optimiztic test errors for the question "how well do we predict *new compositions*"?

- (A) Random split by row.
- (B) Group split by reduced formula.
- (C) Group $k$-fold with groups = reduced formula.
- (D) Stratified split by energy bins only.
- (E) Hold out entire chemical systems (e.g. all compounds containing a given element).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, E.**

- (A) Wrong: polymorphs of a test composition appear in training.
- (B) Correct: whole compositions go to one side.
- (C) Correct: the CV version of (B).
- (D) Wrong: stratifying on the target does not prevent the same composition from appearing on both sides.
- (E) Correct and even stricter: it tests extrapolation to new chemistry.

</details>

**Q21 (single).** For a time-series forecasting task, which split is appropriate?

- (A) Train on the earliest period, validate on a later period, test on the latest.
- (B) Random split of time steps.
- (C) Stratify by month.
- (D) Train on the latest period and test on the earliest.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) It mimics deployment: predict the future from the past.
- (B) Wrong: the model sees the future of the validation points (temporal leakage).
- (C) Wrong: stratification does not respect temporal order.
- (D) Wrong: backward in time; unrealistic and leaks trends.

</details>

**Q22 (multiple — select all that apply).** After model selection on a validation set you retrain on train+validation for the final model. Which statements are correct?

- (A) This is legitimate and common when data are scarce.
- (B) You can no longer use validation-based early stopping for this final run.
- (C) The number of epochs should be fixed from the selection runs (possibly rescaled for the larger dataset).
- (D) The test set may now be used to choose the number of epochs.
- (E) The test set is still evaluated only once.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct: the validation data are now training data.
- (C) Correct: the budget must be decided without looking at held-out data.
- (D) Wrong: that would turn the test set into a validation set.
- (E) Correct.

</details>

## Part C — Metrics computed correctly (Q23–Q34)

**Q23 (single).** A loader yields batches of sizes 4 and 1. The per-example losses are `[1, 1, 1, 1]` and `[5]`. What is the mean of the batch means, and what is the true per-example mean?

- (A) 1.8 and 1.8
- (B) 3.0 and 1.8
- (C) 1.8 and 3.0
- (D) 3.0 and 3.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: batch means are 1 and 5, their average is 3.0. The true mean is $(1+1+1+1+5)/5=9/5=1.8$.

- (A) Wrong: the naive average is not 1.8.
- (C) Wrong: reversed.
- (D) Wrong: the true mean is not 3.

</details>

**Q24 (multiple — select all that apply).** Which metrics can be computed exactly by averaging per-batch values weighted by batch size?

- (A) Accuracy.
- (B) Mean cross-entropy loss.
- (C) Mean absolute error.
- (D) Macro-F1.
- (E) AUROC.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Correct: these are means of per-example quantities, so a size-weighted average of batch means is exact.
- (D) Wrong: F1 is a non-linear function of counts; accumulate the confusion matrix instead.
- (E) Wrong: AUROC depends on the ranking across the whole set; accumulate scores and labels (or histograms).

</details>

**Q25 (single).** What does this compute?

```python
# no-check
idx = y_true * K + y_pred
M = torch.bincount(idx, minlength=K * K).reshape(K, K)
```

- (A) The confusion matrix with rows = predicted class, columns = true class.
- (B) A $K\times K$ matrix of per-class accuracies.
- (C) The confusion matrix with rows = true class, columns = predicted class.
- (D) A histogram of predicted classes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: the transpose.
- (B) Wrong: entries are counts, not accuracies.
- (C) Index $i\cdot K+j$ maps to row $i$ (true) and column $j$ (predicted) after reshaping.
- (D) Wrong: that would be `bincount(y_pred)`.

</details>

**Q26 (single).** For single-label multi-class classification, micro-averaged F1 equals:

- (A) Macro-F1.
- (B) Balanced accuracy.
- (C) The F1 of the largest class.
- (D) Accuracy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Every error is one false positive (for the predicted class) and one false negative (for the true class), so micro-precision = micro-recall = $\sum TP/N$ = accuracy, and their harmonic mean is accuracy.

- (A) Wrong in general: macro weights classes equally.
- (B) Wrong: balanced accuracy is macro-averaged recall.
- (C) Wrong: no single class determines it.

</details>

**Q27 (multiple — select all that apply).** In the confusion matrix $C$ (rows true, columns predicted), which formulas are correct for class $c$?

- (A) $\text{precision}_c=C_{cc}/\sum_i C_{ic}$ (column sum).
- (B) $\text{recall}_c=C_{cc}/\sum_j C_{cj}$ (row sum).
- (C) $\text{precision}_c=C_{cc}/\sum_j C_{cj}$.
- (D) $\text{accuracy}=\operatorname{tr}C/\sum_{ij}C_{ij}$.
- (E) $FP_c=\sum_i C_{ic}-C_{cc}$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Precision: of everything predicted $c$ (column), how much is truly $c$.
- (B) Recall: of everything truly $c$ (row), how much was found.
- (C) Wrong: that is recall.
- (D) Correct: diagonal over total.
- (E) Correct: predicted $c$ but not truly $c$.

</details>

**Q28 (single).** Which statement about AUROC is correct?

- (A) It equals the probability that a random positive is scored higher than a random negative (ties counted as ½).
- (B) It can be averaged across batches exactly.
- (C) It depends on the class prior in the test set.
- (D) It is the accuracy at threshold 0.5.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) This is the Mann–Whitney interpretation used in the chapter.
- (B) Wrong: positives in one batch must be compared with negatives in all batches.
- (C) Wrong: the TPR and FPR are each conditional on the class, so AUROC is invariant to the prior (unlike precision or AUPRC).
- (D) Wrong: AUROC is threshold-free.

</details>

**Q29 (single).** Two unit-variance Gaussians separate the score distributions of negatives (mean 0) and positives (mean $\Delta$). What is the theoretical AUROC?

- (A) $1-e^{-\Delta}$
- (B) $\Phi(\Delta/\sqrt2)$
- (C) $\Phi(\Delta\sqrt2)$
- (D) $\Phi(\Delta)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: $s_+-s_-\sim\mathcal N(\Delta,2)$, so $P(s_+>s_-)=P\big(Z>-\Delta/\sqrt2\big)=\Phi(\Delta/\sqrt2)$. For $\Delta=1.2$ this is about 0.802, as in the chapter.

- (A) Wrong: not derived from the Gaussian model.
- (C) Wrong: multiplies instead of divides.
- (D) Wrong: forgets the variance of the difference.

</details>

**Q30 (multiple — select all that apply).** You want to compute RMSE over a validation set streamed in batches of unequal size. Which approaches give the exact answer?

- (A) Average the per-batch RMSEs.
- (B) Accumulate the sum of squared errors and the count; take $\sqrt{\text{SSE}/N}$ at the end.
- (C) Average per-batch MSEs weighted by batch size, then take the square root.
- (D) Take the square root of each batch MSE, weight by batch size, then average.
- (E) Collect all predictions and targets and compute RMSE once.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, E.**

- (A) Wrong: square root of a mean is not the mean of square roots (Jensen), and the weighting is also wrong.
- (B) Correct.
- (C) Correct: the size-weighted average of batch MSEs is the overall MSE.
- (D) Wrong: weighting fixes the sizes but the square root is still taken too early.
- (E) Correct, if memory allows.

</details>

**Q31 (single).** Why does the chapter accumulate $\sum y$ and $\sum y^2$ in float64 when computing $R^2$ in a streaming fashion?

- (A) Because float32 cannot represent negative numbers.
- (B) Because `torch.sum` requires float64.
- (C) Because $\sum y^2-(\sum y)^2/N$ subtracts two large, nearly equal numbers, and float32 cancellation can destroy the result.
- (D) Because $R^2$ is defined only in double precision.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A), (B), (D) Wrong statements.
- (C) Catastrophic cancellation: with large $N$ and a large mean, both terms are big and their difference small. Welford's algorithm is the other remedy.

</details>

**Q32 (multiple — select all that apply).** Which statements about the `reset() / update() / compute()` metric pattern are correct?

- (A) `update` should run under `torch.no_grad()` (or detach inputs).
- (B) `compute` may apply non-linear functions (square root, F1) to accumulated sums.
- (C) Forgetting `reset()` between epochs makes later epochs include earlier epochs' data.
- (D) The pattern requires storing every prediction.
- (E) Accumulators can live on the GPU to avoid per-batch synchronization.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: metric code should not build graphs.
- (B) Correct: this is why the pattern exists.
- (C) Correct: a common bug that makes curves look smoother than they are.
- (D) Wrong: only sufficient statistics (sums, counts, confusion matrices) are needed for most metrics.
- (E) Correct: convert to Python numbers only in `compute`.

</details>

**Q33 (single).** Precision is undefined for a class that the model never predicts ($0/0$). What does the chapter's `clamp(min=1)` in the denominator do?

- (A) Sets precision to 1.
- (B) Removes the class from the macro average.
- (C) Raises an error so the user notices.
- (D) Sets precision for that class to 0 (since the numerator $TP$ is also 0).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: that would be `zero_division=1`.
- (B) Wrong: the class remains in the average and pulls it down, which is usually what you want to see.
- (C) Wrong: no error.
- (D) $0/\max(0,1)=0$; this matches scikit-learn's `zero_division=0` convention.

</details>

**Q34 (multiple — select all that apply).** An evaluation loop uses `nn.CrossEntropyLoss(reduction="sum")` and divides by the number of examples at the end. Which statements are true?

- (A) The result equals the full-dataset mean cross-entropy (up to rounding).
- (B) It is independent of the batch size.
- (C) It is biased when the last batch is smaller.
- (D) It needs a running count of examples.
- (E) It would also be correct to use `reduction="mean"` and multiply by `len(batch)` before summing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: sum of per-example losses over $N$.
- (B) Correct: the result does not depend on how examples are grouped.
- (C) Wrong: summation weights every example equally.
- (D) Correct: you divide by it.
- (E) Correct: mean × size = sum (watch out for `ignore_index` or class weights, where the mean's denominator is not the batch size).

</details>

## Part D — Logging (Q35–Q40)

**Q35 (single).** Why is appending `loss` (the tensor returned by the loss function) to a Python list every step a memory leak?

- (A) Each stored tensor references its autograd graph, which keeps the saved activations of that step alive.
- (B) Tensors are always copied to the GPU when appended.
- (C) It is not a leak; tensors are freed when the list grows.
- (D) Python lists cannot hold tensors efficiently.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The loss has a `grad_fn`; after `backward()` the saved tensors are freed, but if you do not call backward on it (e.g. in validation) or log a tensor computed from it with grad history, graph nodes and tensors persist. Even after backward, a list of non-detached loss tensors keeps `grad_fn` objects alive. Use `loss.item()` or `loss.detach()`.
- (B) Wrong: no device transfer happens.
- (C) Wrong: references in the list keep everything alive.
- (D) Wrong: lists can hold tensors.

</details>

**Q36 (multiple — select all that apply).** Which pieces of information should be logged *once* at the start of a run?

- (A) The full configuration (hyperparameters).
- (B) The random seed(s) and split seed.
- (C) The PyTorch and Python versions and the code version (e.g. git commit).
- (D) The training loss of every step.
- (E) Dataset sizes of each split.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct: they define what produced the run.
- (D) Wrong: that is per-step logging.

</details>

**Q37 (single).** A bias-corrected exponential moving average with $\beta=0.9$ is used to smooth the loss. What is the smoothed value after the very first update with raw value $\ell_1$?

- (A) 0
- (B) $\ell_1$
- (C) $0.9\,\ell_1$
- (D) $0.1\,\ell_1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: $\bar\ell_1=0.9\cdot0+0.1\,\ell_1$; bias correction divides by $1-0.9^1=0.1$, giving $\ell_1$.

- (A) Wrong: the initial state is 0 but the update adds $0.1\,\ell_1$.
- (C) Wrong: not the formula.
- (D) Wrong: that is the uncorrected value.

</details>

**Q38 (multiple — select all that apply).** Why is JSON lines (one JSON object per line) a good format for training logs?

- (A) Appending a line does not require rewriting the file.
- (B) A crash corrupts at most the last line.
- (C) It can be loaded with `pandas.read_json(path, lines=True)`.
- (D) It compresses tensors automatically.
- (E) Records of different types (config, step, epoch) can coexist.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct.
- (D) Wrong: JSON has no tensor support; log Python numbers.

</details>

**Q39 (single).** You log the step as `epoch * len(loader) + i`. After resuming with a different batch size, what goes wrong?

- (A) Nothing; the formula adapts.
- (B) The optimizer resets.
- (C) Step numbers jump or overlap because `len(loader)` changed, misaligning the curves.
- (D) The loss becomes NaN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: the formula depends on the loader length.
- (B), (D) Wrong: unrelated.
- (C) Keep an explicit `global_step` in the checkpoint instead.

</details>

**Q40 (multiple — select all that apply).** Which per-step quantities are especially useful to log when debugging training instability?

- (A) The learning rate actually used for the step.
- (B) The global gradient norm before clipping.
- (C) The loss scale (with mixed-precision `GradScaler`).
- (D) The Python object id of the model.
- (E) Throughput (samples per second).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) LR spikes or wrong schedules are a common cause of instability.
- (B) Gradient-norm spikes precede divergence; `clip_grad_norm_` returns it for free.
- (C) Repeated loss-scale reductions signal overflow.
- (D) Wrong: useless for training dynamics.
- (E) Throughput drops reveal data-loading or synchronization problems.

</details>

## Part E — Checkpointing and resuming (Q41–Q54)

**Q41 (multiple — select all that apply).** Which items belong in a checkpoint meant to *resume* training bit-exactly?

- (A) `model.state_dict()`
- (B) `optimizer.state_dict()`
- (C) `scheduler.state_dict()`
- (D) RNG states (torch, NumPy, Python, data-loader generator)
- (E) Epoch and global step counters (and early-stopping state)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.**

- (A) Parameters and buffers.
- (B) Momentum/Adam moments and step counts.
- (C) The scheduler's counter.
- (D) Data order, dropout masks and augmentations depend on them.
- (E) Loop state; without it you restart the schedule or patience.

The chapter's resume test shows that removing any one of these breaks bit-exactness.

</details>

**Q42 (single).** In PyTorch 2.6 and later, what is the default of `weights_only` in `torch.load`?

- (A) There is no such argument.
- (B) `None`, meaning "auto-detect"
- (C) `False`
- (D) `True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A) Wrong.
- (C) Wrong: that was the default before 2.6.
- (D) The default changed to `True` in 2.6 for security: pickles can execute arbitrary code.

</details>

**Q43 (single).** You `torch.save(model, path)` (the whole module object) and later call `torch.load(path)` with default arguments in PyTorch 2.x (≥ 2.6). What happens?

- (A) An `UnpicklingError` is raised because the restricted unpickler does not allow arbitrary classes.
- (B) The module is returned.
- (C) A state dict is returned instead.
- (D) The file is silently converted to safetensors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The `nn.Linear`/custom classes are not on the allow-list (verified: `UnpicklingError`). Save `state_dict()` instead, or load with `weights_only=False` only if you trust the file.
- (B) Wrong with the default; correct with `weights_only=False`.
- (C), (D) Wrong: no conversion happens.

</details>

**Q44 (multiple — select all that apply).** A checkpoint includes `np.random.get_state()` directly. Loading it with `weights_only=True` fails. Which fixes keep the safe loader?

- (A) Convert the state's key array to a tensor and the other fields to plain Python types before saving.
- (B) Store the NumPy generator's seed and a draw count, and re-derive the state.
- (C) Use a `np.random.default_rng` seeded from a stored integer per epoch (so no state needs saving).
- (D) Load with `weights_only=False` for files you did not create.
- (E) Register the needed globals with `torch.serialization.add_safe_globals`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: the chapter's `numpy_state_to_plain`.
- (B) Correct, if draws are deterministic per step; less convenient but valid.
- (C) Correct: making randomness a pure function of `(seed, epoch)` removes the need for state.
- (D) Wrong: disabling the safe loader for untrusted files is exactly the security hole the default closes.
- (E) Correct in principle: allow-listing specific types keeps the protection for everything else.

</details>

**Q45 (single).** Why does the chapter save to `path + ".tmp"` and then call `os.replace(tmp, path)`?

- (A) `torch.save` cannot write to an existing file.
- (B) To make the update atomic: an interrupted save never leaves a corrupt file at `path`.
- (C) To avoid needing write permission on `path`.
- (D) To compress the checkpoint.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `torch.save` overwrites happily — that is the danger.
- (B) `os.replace` is an atomic rename on POSIX (same filesystem): you have either the old or the new file.
- (D), (C) Wrong.

</details>

**Q46 (single).** The optimizer `state_dict()` refers to parameters how?

- (A) By a hash of the parameter values.
- (B) By the parameter's `data_ptr()`.
- (C) By integer position in the order the parameters were given to the optimizer.
- (D) By parameter name (`"0.weight"`).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong.
- (B) Wrong: memory addresses change between runs.
- (C) Verified: `param_groups[0]["params"]` is `[0, 1, ...]` and `state` is keyed by those integers. The new optimizer must be built with the same parameters in the same order.
- (D) Wrong: names belong to the module state dict.

</details>

**Q47 (multiple — select all that apply).** A `DataLoader(ds, shuffle=True, generator=g)` is used. Which statements are true?

- (A) The shuffle permutation for an epoch is drawn when `iter(loader)` is called.
- (B) Saving `g.get_state()` at an epoch boundary and restoring it reproduces the next epoch's order.
- (C) Without `generator=`, the loader draws from the global torch RNG.
- (D) The generator also seeds worker processes' torch RNG when `num_workers > 0`.
- (E) The generator state is a Python integer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: the sampler draws when its iterator is created.
- (B) Correct: demonstrated in the chapter's bit-exact resume.
- (C) Correct: which couples data order to unrelated random draws.
- (D) Correct: the base seed for workers is drawn from it each epoch.
- (E) Wrong: `get_state()` returns a `uint8` tensor (5056 bytes for the CPU generator).

</details>

**Q48 (single).** You resume a model trained with `torch.compile` and the keys look like `_orig_mod.0.weight`. Loading into an uncompiled model with `strict=True` gives:

- (A) Silent success with random weights.
- (B) Success; prefixes are ignored.
- (C) A warning only.
- (D) A `RuntimeError` listing missing and unexpected keys.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong with `strict=True`; with `strict=False` it *would* silently load nothing, which is why you must inspect `missing_keys`.
- (B), (C) Wrong: no automatic prefix handling in `load_state_dict`.
- (D) Strict loading requires exact key matches; strip the prefix (`k.removeprefix("_orig_mod.")`) or save from the original module.

</details>

**Q49 (multiple — select all that apply).** What does `model.load_state_dict(sd, strict=False)` return and when is it appropriate?

- (A) A named tuple with `missing_keys` and `unexpected_keys`.
- (B) It is appropriate for loading a backbone into a model with a new head.
- (C) It guarantees that shapes may differ between `sd` and the model.
- (D) You should inspect the returned lists instead of ignoring them.
- (E) It returns `None`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: `_IncompatibleKeys(missing_keys=[...], unexpected_keys=[...])`.
- (B) Correct: the chapter loads all but the `2.*` head keys.
- (C) Wrong: shape mismatches for keys that do match still raise.
- (D) Correct: a typo in a prefix silently loads nothing otherwise.
- (E) Wrong.

</details>

**Q50 (single).** A checkpoint saved on a GPU machine must be loaded on a CPU-only laptop. Which call works?

- (A) `torch.load(path, map_location="cpu")`
- (B) `torch.load(path, device="cpu")`
- (C) `torch.load(path).cpu()`
- (D) `torch.load(path)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) `map_location` remaps storages during unpickling.
- (B) Wrong: `torch.load` has no `device` argument.
- (C) Wrong: the error occurs inside `load`, before `.cpu()`; and a dict has no `.cpu()`.
- (D) Wrong: it tries to restore CUDA storages and fails without CUDA.

</details>

**Q51 (multiple — select all that apply).** For resumption *inside* an epoch without re-reading the consumed batches, which designs work?

- (A) A sampler whose permutation is a pure function of `(seed, epoch)` and that starts at an offset.
- (B) Saving the number of consumed batches and skipping that many samples in the sampler.
- (C) Restarting the epoch from the beginning (no skip).
- (D) Iterating the loader and discarding batches until the offset.
- (E) Calling `torch.manual_seed(epoch)` before building the loader without a generator.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) and (B) Correct: together this is the chapter's `ResumableRandomSampler`.
- (C) Wrong: repeats data (not bit-exact, and biased for long epochs).
- (D) Wrong for the stated requirement: it is correct but re-reads (and decodes) all skipped batches.
- (E) Wrong: it reproduces the permutation but still provides no way to skip.

</details>

**Q52 (single).** A SLURM job is launched with `#SBATCH --signal=USR1@300`. What should the training script do on receiving `SIGUSR1`?

- (A) Ignore it; SLURM will save the state.
- (B) Set a flag in the handler; at the next safe point (after an optimizer step) save an atomic checkpoint and exit for requeue.
- (C) Restart the epoch.
- (D) Save inside the signal handler immediately, even mid-backward.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the scheduler knows nothing about your model.
- (B) Handlers should be minimal; the main loop checks the flag at a consistent state.
- (C) Wrong.
- (D) Wrong: state may be inconsistent mid-step, and heavy work in handlers is fragile.

</details>

**Q53 (multiple — select all that apply).** Which statements about `model.state_dict()` are correct?

- (A) It contains parameters and persistent buffers.
- (B) Its tensors share storage with the live parameters.
- (C) Its tensors have `requires_grad=True`.
- (D) It is an `OrderedDict` keyed by dotted names.
- (E) Saving it with `torch.save` writes the values at the time of saving.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct (non-persistent buffers are excluded).
- (B) Correct: the chapter's aliasing demonstration.
- (C) Wrong: the tensors are detached (`requires_grad=False`, verified).
- (D) Correct.
- (E) Correct: serialization copies the current values to disk.

</details>

**Q54 (single).** After restoring model and optimizer but *not* the scheduler, with `StepLR(step_size=1, gamma=0.7)`, the resumed run happened to be bit-identical in a test, but with `step_size=3` it was not. Why?

- (A) It is a random coincidence.
- (B) The optimizer stores the scheduler state.
- (C) `StepLR` is chainable: at a decay step it multiplies the current group LR (restored with the optimizer) by `gamma`; with `step_size=1` every step decays, so the counter is irrelevant, while with `step_size=3` the counter decides *when* to decay.
- (D) `StepLR` ignores `step_size=1`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: it is deterministic.
- (B) Wrong: the optimizer stores the current LR, not the scheduler counter.
- (C) This is the subtlety from Exercise 10.13.6.
- (D) Wrong.

</details>

## Part F — Early stopping and model selection (Q55–Q62)

**Q55 (single).** What does this print?

```python
# no-check
model = nn.Linear(2, 1)
best = model.state_dict()
with torch.no_grad():
    model.weight.add_(1.0)
print(torch.equal(best["weight"], model.weight))
```

- (A) It depends on the random initialization.
- (B) `False`
- (C) It raises because `best` is read-only.
- (D) `True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: aliasing is independent of values.
- (B) Wrong: it would be `False` only with `copy.deepcopy` or `.clone()`.
- (C) Wrong: the tensors are writable.
- (D) `best["weight"]` is a detached view of the same storage; it changes with the parameter.

</details>

**Q56 (multiple — select all that apply).** Which snapshots of the best weights are safe from aliasing?

- (A) `copy.deepcopy(model.state_dict())`
- (B) `{k: v.detach().clone() for k, v in model.state_dict().items()}`
- (C) `dict(model.state_dict())`
- (D) `torch.save(model.state_dict(), "best.pt")`
- (E) `model.state_dict().copy()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Copy the tensor data.
- (C), (E) Wrong: shallow copies of the dictionary; the tensors are still aliases.
- (D) Correct: the file contains the values at save time.

</details>

**Q57 (single).** Early stopping with `patience=3`, `min_delta=0.01`, mode `min`, on validation losses `[1.0, 0.8, 0.7, 0.695, 0.69, 0.72]`. At which epoch index does it stop and which epoch is best?

- (A) Stops at 5, best 2.
- (B) Stops at 5, best 4.
- (C) Stops at 4, best 4.
- (D) Never stops.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: best becomes 0.7 at epoch 2. Epoch 3 (0.695) and epoch 4 (0.69) are not below $0.7-0.01=0.69$ (0.69 is not strictly less), so counter = 1, 2. Epoch 5 (0.72) makes counter = 3 = patience: stop. This matches the chapter's printed trace.

- (C), (B) Wrong: 0.69 is not an improvement by more than `min_delta`.
- (D) Wrong.

</details>

**Q58 (multiple — select all that apply).** Which are common early-stopping mistakes?

- (A) Forgetting to restore the best weights after stopping.
- (B) Using the test set to choose the stopping epoch.
- (C) Making early-stopping patience smaller than `ReduceLROnPlateau` patience.
- (D) Saving the early-stopping counter in the checkpoint.
- (E) Using a tiny, noisy validation set with patience 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) You end up evaluating the last, worse model.
- (B) Test-set leakage.
- (C) Training stops before the LR ever gets a chance to drop.
- (D) Not a mistake: it is required for correct resumption.
- (E) Noise triggers premature stopping.

</details>

**Q59 (single).** For linear least squares trained by gradient descent from zero, early stopping after $t$ steps with learning rate $\eta$ behaves approximately like which regularizer?

- (A) No regularization at all.
- (B) $L_2$ (ridge) penalty with strength roughly proportional to $1/(\eta t)$.
- (C) Dropout with rate $1/t$.
- (D) $L_1$ penalty with strength $\eta t$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

In the eigenbasis of $X^\top X$, gradient descent shrinks directions with eigenvalue $\lambda_i$ by $1-(1-\eta\lambda_i)^t$, which mimics the ridge factor $\lambda_i/(\lambda_i+\alpha)$ with $\alpha\sim1/(\eta t)$: small-eigenvalue directions are learned last.

- (A) Wrong: limiting $t$ restricts how far parameters move.
- (D), (C) Wrong regularizer types.

</details>

**Q60 (multiple — select all that apply).** You monitor validation accuracy with `mode="max"`. Which statements are true?

- (A) Improvement means `value > best + min_delta`.
- (B) The initial `best` should be $-\infty$ (or `None`).
- (C) Ties do not count as improvement with a strict inequality, which favors the earlier (cheaper-to-reach) model.
- (D) `min_delta` should be negative for `mode="max"`.
- (E) Accuracy on a small validation set moves in discrete steps, making ties common.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) Correct definitions.
- (C) Correct: as discussed in Exercise 10.13.7.
- (D) Wrong: `min_delta` is a non-negative margin in both modes; the sign is handled by the comparison.
- (E) Correct: steps of $1/N_\text{val}$.

</details>

**Q61 (single).** With a cosine schedule that decays the LR to almost zero at a fixed final epoch, what role does early stopping usually play?

- (A) It is essential; the final model is usually much worse than the best.
- (B) It must be disabled because it conflicts with schedulers.
- (C) Mostly a budget guard: the final model is often the best one, because the LR annealing itself acts as a convergence mechanism.
- (D) It replaces the schedule.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong in typical settings.
- (B), (D) Wrong.
- (C) As stated in the chapter's pitfalls box; stopping early also truncates the schedule, so the model never benefits from the low-LR phase.

</details>

**Q62 (multiple — select all that apply).** Which pieces of state must an early-stopping callback save so that a resumed run behaves exactly like an uninterrupted one?

- (A) The best value so far.
- (B) The number of non-improving checks (counter).
- (C) The best weights (or a path to `best.pt`).
- (D) The best epoch.
- (E) The Python id of the callback.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) All are needed to continue the patience count and to restore the best model at the end.
- (E) Wrong: meaningless across processes.

</details>

## Part G — Reproducibility (Q63–Q72)

**Q63 (single).** What does `torch.manual_seed(0)` seed?

- (A) Torch, NumPy and Python `random`.
- (B) Only the CPU generator.
- (C) Only CUDA.
- (D) The CPU generator and the default generators of all CUDA devices.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: NumPy and `random` need their own seeds.
- (B) Wrong: CUDA is included.
- (C) Wrong.
- (D) It seeds CPU and all CUDA devices (it also returns the default CPU `Generator`).

</details>

**Q64 (multiple — select all that apply).** Which settings are relevant for bitwise reproducibility on a GPU?

- (A) `torch.use_deterministic_algorithms(True)`
- (B) `torch.backends.cudnn.benchmark = False`
- (C) Environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- (D) `torch.set_printoptions(precision=10)`
- (E) Seeding all RNGs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Selects deterministic kernels or raises.
- (B) Autotuning may select different algorithms across runs.
- (C) Required by cuBLAS for deterministic behavior with CUDA ≥ 10.2.
- (D) Wrong: printing precision does not change computation.
- (E) Necessary.

</details>

**Q65 (single).** With deterministic algorithms enabled, an operation without a deterministic implementation is called. What happens by default?

- (A) It raises a `RuntimeError`.
- (B) It falls back to the CPU.
- (C) It returns NaNs.
- (D) It silently runs the non-deterministic kernel.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Unless `warn_only=True`, in which case a warning is issued instead.
- (B), (C) Wrong.
- (D) Wrong by default.

</details>

**Q66 (single).** Why may two CPU runs with the same seed but different `torch.set_num_threads` values differ in the last bits?

- (A) They cannot differ.
- (B) Parallel reductions sum in a different order, and floating-point addition is not associative.
- (C) Different threads use different random generators.
- (D) Thread count changes the dtype.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (B) $(a+b)+c\ne a+(b+c)$ in floating point; partitioning work differently changes rounding.
- (C) Wrong: the global RNG is not per-thread.
- (D) Wrong.

</details>

**Q67 (multiple — select all that apply).** In the chapter's exercise, adding an unused layer changed the data order. Which statements explain or fix this?

- (A) Initializing the extra layer consumed random numbers from the global RNG.
- (B) A loader without its own generator draws its shuffle seed from the global RNG after initialization.
- (C) Giving the loader `generator=torch.Generator().manual_seed(s)` decouples data order from model construction.
- (D) The extra layer changes the dataset.
- (E) Seeding again just before building the loader would also decouple them (at the cost of correlating streams).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) The mechanism.
- (C) The clean fix.
- (D) Wrong.
- (E) Correct but crude: reseeding the global RNG works, though it makes later global draws identical across configurations in a way you may not intend.

</details>

**Q68 (single).** What is the purpose of a `worker_init_fn` that calls `np.random.seed(torch.initial_seed() % 2**32)`?

- (A) To pin memory.
- (B) To speed up data loading.
- (C) To give each worker a distinct, reproducible NumPy seed derived from the per-worker torch seed.
- (D) To make all workers produce the same NumPy random numbers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (B), (A) Wrong.
- (C) Inside a worker, `torch.initial_seed()` returns `base_seed + worker_id`, distinct per worker and reproducible from the loader's generator.
- (D) Wrong: identical streams are the bug this prevents.

</details>

**Q69 (multiple — select all that apply).** Which are valid levels of reproducibility discussed in the chapter?

- (A) Bitwise identical results on the same machine and software with the same seed.
- (B) Statistically equivalent results across hardware or library versions.
- (C) The same scientific conclusions across seeds, reported with uncertainty.
- (D) Bitwise identical results across different GPU models by default.
- (E) Identical results regardless of the seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) The three levels.
- (D) Wrong: different kernels and hardware change rounding.
- (E) Wrong: different seeds give different runs by design.

</details>

**Q70 (single).** What does `torch.Generator().initial_seed()` return for a freshly constructed generator that was never seeded?

- (A) 0
- (B) It raises
- (C) A seed from the system clock
- (D) A fixed default seed (67280421310721)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (C), (B) Wrong.
- (D) Verified: new `torch.Generator` objects start from the same default seed, so two unseeded generators produce identical streams — another reason to seed explicitly.

</details>

**Q71 (multiple — select all that apply).** Which are costs or limits of `torch.use_deterministic_algorithms(True)`?

- (A) Slower GPU kernels for some operations (no atomics, no autotuning).
- (B) Some operations raise because they have no deterministic implementation.
- (C) It does not make results identical across different hardware.
- (D) It changes the model's accuracy systematically.
- (E) It must be set before importing torch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Correct.
- (D) Wrong: it changes rounding, not the expected quality.
- (E) Wrong: it is a runtime call after `import torch` (only `CUBLAS_WORKSPACE_CONFIG` must be set before CUDA initialization).

</details>

**Q72 (single).** Two runs differ only in `PYTHONHASHSEED`, and a script iterates over a Python `set` of strings to build the vocabulary order. What can happen?

- (A) The vocabulary order (and therefore embedding rows) can differ between runs.
- (B) Only performance changes.
- (C) Nothing; set order is always sorted.
- (D) The script crashes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) String hashing is randomized per process unless `PYTHONHASHSEED` is fixed, so set iteration order varies. Sort explicitly.
- (C) Wrong: sets are unordered.
- (D), (B) Wrong.

</details>

## Part H — Gradient accumulation (Q73–Q82)

**Q73 (single).** You accumulate over $k=4$ equal micro-batches with `mean` reduction. To reproduce the gradient of the full batch mean you must:

- (A) Multiply each micro-batch loss by 4.
- (B) Divide each micro-batch loss by 4 (or divide the learning rate by 4).
- (C) Do nothing; accumulation averages automatically.
- (D) Call `zero_grad()` after each micro-batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: summing four micro-batch mean gradients gives $4\times$ the big-batch mean gradient, so scale by $1/4$. Dividing the LR is equivalent for plain SGD but not for Adam-like optimizers' epsilon or for weight decay, so scaling the loss is the standard choice.

- (A) Wrong direction.
- (C) Wrong: `backward()` sums.
- (D) Wrong: that would discard the accumulation.

</details>

**Q74 (single).** Micro-batches have sizes 40, 40 and 16 (total 96). Which normalization reproduces the big-batch mean gradient?

- (A) Each micro-batch mean divided by 96.
- (B) Each micro-batch sum divided by 3.
- (C) Each micro-batch *sum* divided by 96.
- (D) Each micro-batch mean divided by 3.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: $\frac{1}{96}\sum_i\ell_i=\sum_j\frac{1}{96}\sum_{i\in B_j}\ell_i$.

- (A), (B) Wrong scale.
- (D) Wrong: gives the 16-example chunk the same weight as each 40-example chunk (the chapter measured a max gradient error of 0.15).

</details>

**Q75 (multiple — select all that apply).** In which situations is gradient accumulation *not* exactly equivalent to a larger batch?

- (A) The model contains BatchNorm in training mode.
- (B) The model contains only Linear and ReLU layers.
- (C) Dropout masks differ between the two procedures because random numbers are consumed in a different order.
- (D) The loss uses per-token normalization and micro-batches contain different numbers of tokens, but you divided each micro-batch mean by $k$.
- (E) The leftover micro-batches at the end of an epoch use `loss / accum` with fewer than `accum` micro-batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Batch statistics are computed per micro-batch.
- (B) Wrong: this case is exactly equivalent (up to rounding).
- (C) Correct: equivalent in distribution, but not bit-identical.
- (D) Correct: the chapter's token-weighting exercise.
- (E) Correct: the last update is scaled down.

</details>

**Q76 (single).** With 103 micro-batches per epoch, accumulation of 4 and stepping on leftovers, how many optimizer updates happen per epoch?

- (A) 412
- (B) 103
- (C) 25
- (D) 26

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Working: 25 full groups (100 micro-batches) plus one update for the 3 leftovers: $\lceil103/4\rceil=26$.

- (A) Wrong.
- (B) Wrong: counts micro-batches.
- (C) Wrong: drops the leftover update.

</details>

**Q77 (multiple — select all that apply).** Where should gradient clipping and scheduler stepping happen in a loop with accumulation?

- (A) Clip once per optimizer update, just before `opt.step()`.
- (B) Clip after every micro-batch `backward()`.
- (C) Step per-iteration schedulers once per optimizer update.
- (D) Step per-iteration schedulers once per micro-batch.
- (E) Compute `OneCycleLR(total_steps=...)` from the number of optimizer updates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Clipping must see the full accumulated gradient.
- (B) Wrong: clipping partial sums changes the direction of the total gradient.
- (C) Correct: schedules are defined over updates.
- (D) Wrong: the schedule would run `accum` times too fast.
- (E) Correct: see Exercise 10.13.10.

</details>

**Q78 (single).** In DDP, why wrap non-final micro-batches in `model.no_sync()`?

- (A) To avoid an all-reduce of gradients after every micro-batch; synchronization happens once on the final micro-batch.
- (B) To skip the forward pass.
- (C) To make BatchNorm synchronous.
- (D) To disable autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) All-reducing $k$ times wastes communication; the sum is what matters.
- (B), (D), (C) Wrong.

</details>

**Q79 (single).** Why does accumulation reduce memory but not the number of floating-point operations?

- (A) It uses lower precision.
- (B) It avoids storing activations of the whole large batch at once; the same number of examples is still processed.
- (C) It reduces the model size.
- (D) It skips the backward pass for some micro-batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C) Wrong.
- (B) Peak activation memory scales with the micro-batch size; total compute scales with the number of examples.
- (D) Wrong: every micro-batch has a backward.

</details>

**Q80 (multiple — select all that apply).** Variable-length sequences are padded per micro-batch. Which steps implement the correct token-mean loss over the whole accumulated batch?

- (A) Compute per-token losses with `reduction="none"`.
- (B) Mask out padding tokens.
- (C) Divide each micro-batch's masked sum by the *total* number of real tokens in the accumulated batch.
- (D) Count the total tokens before the first backward of the update.
- (E) Divide each micro-batch's masked mean by the number of micro-batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) The chapter's Exercise 10.13.8.
- (E) Wrong: it gives each micro-batch equal weight regardless of its token count.

</details>

**Q81 (single).** What does this loop do wrong?

```python
# no-check
for i, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / accum
    loss.backward()
    if i % accum == 0:
        opt.step(); opt.zero_grad()
```

- (A) `zero_grad()` must come before `step()`.
- (B) `loss / accum` should be `loss * accum`.
- (C) With `enumerate` starting at 0, the first update happens after one micro-batch, and later updates are offset; the condition should use `(i + 1) % accum == 0` (or `enumerate(..., start=1)`).
- (D) Nothing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: zeroing before stepping discards the gradient.
- (B) Wrong direction.
- (C) `0 % accum == 0` triggers an update after the first micro-batch, so the first update uses a gradient scaled by $1/\text{accum}$ of one micro-batch only.
- (D) Wrong.

</details>

**Q82 (multiple — select all that apply).** Which statements about the effective batch size are correct?

- (A) Effective batch = micro-batch size × accumulation steps (× number of data-parallel workers).
- (B) Changing the effective batch usually requires retuning the learning rate.
- (C) The linear scaling rule (LR ∝ batch) often holds up to a point, with warmup.
- (D) Accumulation changes the effective batch without changing the per-update gradient noise.
- (E) Effective batch size does not affect the number of updates per epoch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Correct (Goyal et al., 2017, for the rule and warmup).
- (D) Wrong: a larger effective batch averages more examples, reducing gradient noise per update.
- (E) Wrong: updates per epoch ≈ $N/B_\text{eff}$.

</details>

## Part I — Schedulers, clipping and per-step machinery (Q83–Q88)

**Q83 (single).** What happens if you call `scheduler.step()` before the first `optimizer.step()`?

- (A) An error.
- (B) The optimizer state is reset.
- (C) Nothing at all.
- (D) PyTorch emits a `UserWarning` and the first value of the schedule is skipped.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (C), (B) Wrong.
- (D) Verified: "Detected call of `lr_scheduler.step()` before `optimizer.step()`...".

</details>

**Q84 (single).** `sched = ReduceLROnPlateau(opt)`; you call `sched.step()` with no arguments. What happens?

- (A) `TypeError`: a metric argument is required.
- (B) It uses the last training loss automatically.
- (C) The LR is reduced.
- (D) Nothing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Verified: `step() missing 1 required positional argument: 'metrics'`.
- (C), (D), (B) Wrong: the scheduler cannot know your metric.

</details>

**Q85 (multiple — select all that apply).** Which schedulers are normally stepped once per *optimizer update* (iteration)?

- (A) `OneCycleLR`
- (B) `CyclicLR`
- (C) A warmup + cosine `LambdaLR` whose lambda is defined over steps
- (D) `ReduceLROnPlateau`
- (E) `MultiStepLR` with milestones given in epochs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Defined over iterations.
- (D) Wrong: stepped with a validation metric, usually per epoch.
- (E) Wrong: epoch milestones mean per-epoch stepping.

</details>

**Q86 (single).** `q.grad = torch.tensor([3., 4.])`; `n = clip_grad_norm_([q], 1.0)`. What are `n` and `q.grad`?

- (A) `n = 5.0`, `q.grad = [3, 4]`
- (B) `n = 5.0`, `q.grad = [0.6, 0.8]`
- (C) `n = 1.0`, `q.grad = [3, 4]`
- (D) `n = 1.0`, `q.grad = [0.6, 0.8]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: the norm is $\sqrt{9+16}=5$; the gradient is scaled by $1/5$ (more precisely $1/(5+10^{-6})$) to $[0.6, 0.8]$. The function returns the norm *before* clipping (verified).

- (A) Wrong: the gradient is modified in place.
- (C) Wrong on both.
- (D) Wrong: the returned value is the pre-clip norm.

</details>

**Q87 (single).** In the chapter's warmup + cosine schedule (10 warmup steps, 100 total, base LR $10^{-3}$, multiplier $(s+1)/10$ during warmup), what LR is used for step 0?

- (A) 0
- (B) $5\times10^{-4}$
- (C) $10^{-4}$
- (D) $10^{-3}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: `LambdaLR` applies the multiplier for step 0 at construction: $(0+1)/10\times10^{-3}=10^{-4}$ (the chapter printed `1.00e-04`).

- (A) Wrong: the `+1` avoids a zero LR.
- (B) Wrong: that is the mid-cosine value around step 55.
- (D) Wrong: reached at step 9.

</details>

**Q88 (multiple — select all that apply).** Where should gradient clipping go?

- (A) After `loss.backward()`.
- (B) Before `optimizer.step()`.
- (C) With mixed precision and `GradScaler`, after `scaler.unscale_(optimizer)`.
- (D) Before `loss.backward()`.
- (E) After `optimizer.step()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Between backward and step.
- (C) Otherwise you clip scaled gradients with an unscaled threshold ([Chapter 23](../chapters/23-performance.md)).
- (D) Wrong: no gradients exist yet.
- (E) Wrong: the update has already used the unclipped gradient.

</details>

## Part J — A reusable `Trainer` (Q89–Q94)

**Q89 (single).** What is the main advantage of callbacks over adding `if` statements to the training loop?

- (A) Callbacks are required by PyTorch.
- (B) Callbacks remove the need for an optimizer.
- (C) Callbacks run faster.
- (D) Extensions (early stopping, checkpointing, logging) hook into named events without changing the loop body, keeping it readable and testable.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (B) Wrong.
- (C) Wrong: they add slight overhead.
- (D) Separation of concerns.

</details>

**Q90 (multiple — select all that apply).** In the chapter's `Trainer`, which design choices make resumption correct?

- (A) `state_dict()` includes the callbacks' state.
- (B) `epoch` counts completed epochs and is saved.
- (C) The global step is saved separately from the epoch.
- (D) The torch RNG state is saved.
- (E) The trainer re-initializes the model weights on `load_state_dict`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: re-initializing would overwrite the loaded weights.

</details>

**Q91 (single).** In `train_epoch` the trainer accumulates `total += loss.detach() * len(xb)` and divides by the example count. Why `detach()`?

- (A) So the running sum does not keep every batch's autograd graph alive.
- (B) To make the value a Python float.
- (C) It is required by `backward()`.
- (D) To move it to the CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Without `detach()`, `total` would hold references to all graphs.
- (B) Wrong: that would be `.item()`; `detach()` keeps a tensor (and avoids a per-step sync).
- (D), (C) Wrong.

</details>

**Q92 (multiple — select all that apply).** The trainer's `evaluate` concatenates all predictions on the CPU and then applies metric functions. Which statements are correct?

- (A) It allows non-decomposable metrics such as AUROC and F1.
- (B) Memory grows with the validation set size.
- (C) It must run under `torch.no_grad()`.
- (D) For very large validation sets, streaming metrics are preferable.
- (E) It is wrong because metrics must be averaged over batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct trade-offs.
- (E) Wrong: computing metrics over the full split is the correct way.

</details>

**Q93 (single).** In the chapter's demo, the trainer stopped after 12 epochs with best epoch 7 and patience 4. How many non-improving epochs occurred after the best one?

- (A) 12
- (B) 4
- (C) 3
- (D) 5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: epochs 8, 9, 10 and 11 did not improve; the counter reached 4 = patience after epoch 11, and 12 epochs (0–11) had run.

- (C), (D), (A) Wrong counts.

</details>

**Q94 (multiple — select all that apply).** When should you *not* extend a generic trainer and instead write a custom loop?

- (A) When the algorithm has an unusual structure (e.g. GAN alternating updates, RL rollouts, meta-learning inner loops).
- (B) When the trainer would need dozens of flags to support the experiment.
- (C) When you need to change only the learning rate.
- (D) When you need fine control over what happens between forward and backward (e.g. multiple losses with different optimizers).
- (E) Whenever you add a metric.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) The loop itself changes shape; a custom loop is clearer.
- (C) Wrong: that is a configuration change.
- (E) Wrong: metrics plug in through `metric_fns`.

</details>

## Part K — Final evaluation protocol and statistics (Q95–Q100)

**Q95 (single).** A model has accuracy 0.9 on 1000 independent test examples. What is the approximate 95 % confidence half-width from the binomial normal approximation?

- (A) 0.0019
- (B) 0.0095
- (C) 0.019
- (D) 0.09

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: SE $=\sqrt{0.9\cdot0.1/1000}=0.0095$; half-width $=1.96\times0.0095\approx0.019$.

- (A), (D) Wrong by factors of 10 and ~5.
- (B) Wrong: that is the standard error, not the 95 % half-width.

</details>

**Q96 (multiple — select all that apply).** Two configurations are each trained with the same 8 seeds. Why is a paired test more powerful than an unpaired one here?

- (A) Seed-to-seed variation that affects both configurations similarly cancels in the paired differences.
- (B) The paired test uses more data.
- (C) The variance of the differences can be much smaller than the variance of each configuration.
- (D) In the chapter's example the unpaired p-value was 0.42 while the paired p-value was 0.004.
- (E) Paired tests do not require the same seeds.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C) The mechanism.
- (B) Wrong: both tests use the same 16 numbers.
- (D) Correct: printed values 0.4183 and 0.0041.
- (E) Wrong: pairing requires matched seeds (and splits).

</details>

**Q97 (single).** In McNemar's test for comparing two classifiers on the same test set, which examples carry the information?

- (A) Examples both models get wrong.
- (B) Examples both models get right.
- (C) All examples equally.
- (D) Discordant examples: one model right, the other wrong.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A) Concordant pairs do not discriminate.
- (C) Wrong.
- (D) Under the null, discordances in each direction are equally likely; the test is a binomial test on their counts.

</details>

**Q98 (multiple — select all that apply).** Which practices are forms of test-set overfitting?

- (A) Running 20 seeds and reporting only the best one.
- (B) Tuning the learning rate on the test set "just to check".
- (C) Reporting mean ± std over all seeds that were run.
- (D) Choosing the checkpoint epoch by test accuracy.
- (E) Reporting results on an additional, out-of-distribution test set chosen in advance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) All use test information for decisions.
- (C) Correct practice.
- (E) Correct practice if the set was fixed before looking.

</details>

**Q99 (single).** A paired bootstrap over test examples gives a 95 % interval $[+0.0095, +0.0290]$ for the accuracy difference B − A. What is the right conclusion?

- (A) B is better than A on this test distribution, with the difference estimated between about 1 and 3 percentage points.
- (B) The result is inconclusive because the interval contains 0.
- (C) B is better for all possible test sets.
- (D) A is better.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The interval excludes 0 and quantifies test-sampling noise only (not seed noise).
- (B) Wrong: the interval does not contain 0.
- (C) Wrong: the bootstrap says nothing about distribution shift or retraining variability.
- (D) Wrong.

</details>

**Q100 (multiple — select all that apply).** For an ML model of material properties, which evaluation choices give an honest picture of deployment performance?

- (A) An in-distribution test set with group-aware splitting.
- (B) An out-of-distribution test set (new chemistry, larger cells, other temperatures).
- (C) Reporting error in physical units together with uncertainty over seeds.
- (D) Reporting only the training error because it is the most precise.
- (E) Re-using the validation set as the test set to save data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Recommended in 10.2 and 10.11.
- (D) Wrong: training error is optimiztic.
- (E) Wrong: the validation set was used for decisions, so it is biased.

</details>

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can write and debug production training loops and evaluation protocols. |
| 75–89 | Solid: revisit the sections where you missed questions, especially checkpointing and accumulation. |
| 60–74 | Working knowledge: redo the chapter's exercises 10.13.5–10.13.12. |
| below 60 | Re-read [Chapter 10](../chapters/10-training-loop.md) and run every code block yourself before retrying. |
