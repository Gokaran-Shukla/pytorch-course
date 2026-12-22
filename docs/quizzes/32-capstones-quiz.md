# Chapter 32 quiz — Capstone projects: cumulative course review

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This final quiz reviews the **whole course** in 100 questions, organised by the five parts of the course (20 questions each), with questions drawn from the skills the capstones of [Chapter 32](../chapters/32-capstones.md) rely on. **Single** questions have exactly one correct option; **multiple** questions have one or more and you must select all of them. Work through it after finishing the course, or use it diagnostically before starting a capstone: each explanation points to the chapter to revisit. Claimed outputs were checked with PyTorch 2.x.

---

## Part I — Tensors, autograd and numerics (Q1–Q20)

**Q1 (single).** What is `torch.tensor([1, 2, 3]).dtype`?

- (A) `torch.int32`
- (B) `torch.int64`
- (C) `torch.float32`
- (D) `torch.float64`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Python integers become `int64` (Chapter 2).

- (A) Wrong: not the default integer type.
- (C) Wrong: that is the default for Python floats.
- (D) Wrong: NumPy's float default, not PyTorch's.

</details>

**Q2 (single).** What is `torch.tensor([1, 2.0]).dtype`?

- (A) `torch.int64`
- (B) `torch.float32`
- (C) `torch.float64`
- (D) An error: mixed types.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Type inference promotes to the default floating dtype, `float32`.

- (A) Wrong: a float forces a floating dtype.
- (C) Wrong: only if the default dtype was changed.
- (D) Wrong: mixing is allowed.

</details>

**Q3 (multiple — select all that apply).** Which operations return a tensor that shares storage with the original (a view)?

- (A) `x.view(-1)` on a contiguous tensor
- (B) `x.t()`
- (C) `x[::2]`
- (D) `x.clone()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 3.)

- (A), (B), (C) Right: they change shape, strides or offset only.
- (D) Wrong: `clone` copies the data.

</details>

**Q4 (single).** What is the shape of `torch.ones(3, 1) + torch.ones(4)`?

- (A) `(3, 1)`
- (B) `(4,)`
- (C) `(3, 4)`
- (D) An error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Align trailing dimensions: `(3, 1)` and `(1, 4)` broadcast to `(3, 4)`.

- (A), (B) Wrong: broadcasting expands, it does not keep one operand's shape.
- (D) Wrong: size-1 dimensions broadcast.

</details>

**Q5 (single).** `y = torch.randn(4, 5).t()`. What is `y.is_contiguous()`?

- (A) `True`
- (B) `False`
- (C) It depends on the random values.
- (D) An error: `t()` copies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The transpose swaps strides; memory order no longer matches row-major. `.view` on it may fail; use `.reshape` or `.contiguous()`.

- (A), (C), (D) Wrong.

</details>

**Q6 (multiple — select all that apply).** About leaf tensors and `.grad` (Chapter 4):

- (A) A tensor created by the user with `requires_grad=True` is a leaf.
- (B) After `backward()`, `.grad` is populated for leaves that require grad.
- (C) A non-leaf's `.grad` is `None` unless `retain_grad()` was called.
- (D) `y = x * 2` is a leaf when `x` requires grad.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: `y` has a `grad_fn`; it is an interior node.

</details>

**Q7 (single).** Calling `loss.backward()` a second time on the same graph, without `retain_graph=True`, typically

- (A) doubles the gradients silently.
- (B) raises a `RuntimeError` because saved tensors were freed.
- (C) does nothing.
- (D) resets the gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** "Trying to backward through the graph a second time…" (Appendix B; we met it while writing Capstone 1).

- (A) Wrong: that happens when you build the graph again and call backward twice (accumulation), not when reusing a freed graph.
- (C), (D) Wrong.

</details>

**Q8 (single).** `x = torch.ones(3, requires_grad=True)`; then `(x * 3).sum().backward()` is executed twice (building a new graph each time). What is `x.grad`?

- (A) `tensor([3., 3., 3.])`
- (B) `tensor([6., 6., 6.])`
- (C) `tensor([9., 9., 9.])`
- (D) `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Gradients accumulate across `backward` calls; that is why training loops call `zero_grad()`.

- (A) Wrong: only after one call.
- (C), (D) Wrong.

</details>

**Q9 (multiple — select all that apply).** Which statements about `torch.no_grad()` and `torch.inference_mode()` are true?

- (A) Both stop operations from being recorded for autograd.
- (B) Tensors created under `inference_mode` cannot later be used in operations recorded by autograd.
- (C) `inference_mode` can be faster because it also skips view and version-counter tracking.
- (D) `no_grad` changes the behaviour of dropout layers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 4.)

- (D) Wrong: dropout follows `model.train()`/`eval()`, not grad mode.

</details>

**Q10 (multiple — select all that apply).** About `torch.func`:

- (A) `grad(f)` returns a new function computing the gradient of scalar `f`.
- (B) `vmap(f)` vectorizes `f` over a batch dimension without a Python loop.
- (C) `jacrev` computes Jacobians with reverse-mode AD.
- (D) `functional_call(module, params, args)` runs a module with the given parameter tensors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** (Chapter 5; Chapter 30 uses all four for ensembles and Laplace.)

</details>

**Q11 (single).** What is `torch.func.hessian(lambda x: x ** 3)(torch.tensor(2.0))`?

- (A) `tensor(6.)`
- (B) `tensor(8.)`
- (C) `tensor(12.)`
- (D) `tensor(24.)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $d^2(x^3)/dx^2=6x=12$ at $x=2$.

- (A) Wrong: $6$ without the factor $x$.
- (B) Wrong: the value $x^3$.
- (D) Wrong.

</details>

**Q12 (single).** The `backward` of a custom `torch.autograd.Function` must return

- (A) the loss.
- (B) one gradient per input of `forward` (or `None` for non-differentiable inputs).
- (C) the gradient with respect to the output.
- (D) the Hessian.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 5.)

- (A), (C), (D) Wrong.

</details>

**Q13 (multiple — select all that apply).** About `torch.autograd.gradcheck`:

- (A) Inputs should be `float64` with `requires_grad=True`.
- (B) It compares analytical gradients with finite-difference estimates.
- (C) It is the standard test for a custom `autograd.Function`.
- (D) It proves the forward pass is correct.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it checks consistency of the backward with the forward, not that the forward computes the intended function.

</details>

**Q14 (single).** For `x = torch.tensor([1000., 1000.])`, what does `torch.logsumexp(x, 0)` return, and what does `torch.log(torch.exp(x).sum())` return?

- (A) `1000.6932` and `inf`
- (B) `inf` and `inf`
- (C) `2000.` and `2000.`
- (D) `1000.6932` and `1000.6932`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** `logsumexp` subtracts the maximum first: $1000+\log2$. The naive form overflows ($e^{1000}=\infty$ in float32) (Chapter 6).

- (B), (C), (D) Wrong.

</details>

**Q15 (single).** What is the largest finite `float16` value?

- (A) 65504
- (B) $3.4\times10^{38}$
- (C) 32767
- (D) 1024

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** `torch.finfo(torch.float16).max`. Activations above it become `inf`, one reason fp16 training needs care.

- (B) Wrong: the float32 (and bfloat16) maximum.
- (C) Wrong: the int16 maximum.
- (D) Wrong.

</details>

**Q16 (multiple — select all that apply).** About `bfloat16`:

- (A) It has the same exponent range as `float32`.
- (B) It has 8 significant bits (7 stored).
- (C) Training in bf16 typically needs no loss scaling.
- (D) It is more precise than `float16`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Exercise 32.12.)

- (D) Wrong: fewer mantissa bits than fp16 (11 significant bits); bf16 trades precision for range.

</details>

**Q17 (single).** In what order does `torch.linalg.eigh` return eigenvalues of a Hermitian matrix?

- (A) Descending.
- (B) Ascending.
- (C) Unordered.
- (D) By magnitude.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Capstone 3 relies on this: the lower band is column 0 of the eigenvectors.

- (A), (C), (D) Wrong.

</details>

**Q18 (single).** `torch.fft.rfft` of a real signal of length 64 returns how many complex coefficients?

- (A) 32
- (B) 33
- (C) 64
- (D) 128

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $N/2+1=33$; the negative frequencies are redundant for real input. `irfft` needs `n=64` to invert unambiguously (Capstone 2).

- (A) Wrong: misses the Nyquist (or zero) frequency.
- (C) Wrong: that is `fft`.
- (D) Wrong.

</details>

**Q19 (single).** After `torch.manual_seed(0)`, two consecutive calls `torch.rand(1)` return

- (A) the same number twice.
- (B) two different numbers, but the same pair every time the program runs.
- (C) different numbers on every run.
- (D) zeros.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Seeding fixes the *stream*, not each draw.

- (A), (C), (D) Wrong.

</details>

**Q20 (multiple — select all that apply).** Which `torch.einsum` equations are correct?

- (A) `"ij,jk->ik"` is matrix multiplication.
- (B) `"ii->"` is the trace.
- (C) `"ij->ji"` is the transpose.
- (D) `"i,i->i"` is the dot product.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it is the elementwise product; the dot product is `"i,i->"`.

</details>

---

## Part II — Building and training models (Q21–Q40)

**Q21 (multiple — select all that apply).** A tensor registered with `self.register_buffer("mu", t)`

- (A) is saved in `state_dict`.
- (B) is moved by `model.to(device)`.
- (C) is not returned by `model.parameters()`, so the optimizer does not update it.
- (D) must require grad.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Capstone 1 stores descriptor normalization statistics this way (Chapter 7).

- (D) Wrong: buffers are usually plain tensors without gradients (pass `persistent=False` to keep one out of the `state_dict`).

</details>

**Q22 (multiple — select all that apply).** What does `model.eval()` change?

- (A) Dropout becomes the identity.
- (B) BatchNorm uses running statistics instead of batch statistics.
- (C) Gradient computation is disabled.
- (D) The `training` flag of every submodule becomes `False`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: use `torch.no_grad()` or `inference_mode()` for that.

</details>

**Q23 (single).** `nn.CrossEntropyLoss` expects as input

- (A) probabilities after softmax.
- (B) unnormalized logits.
- (C) log-probabilities from `log_softmax`, like `NLLLoss`.
- (D) one-hot labels as input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It applies `log_softmax` internally. Feeding softmax outputs is a silent bug (Appendix B).

- (A) Wrong: double softmax.
- (C) Wrong: that is `NLLLoss`'s input.
- (D) Wrong: one-hot (or class probabilities) are *targets*.

</details>

**Q24 (multiple — select all that apply).** Why prefer `BCEWithLogitsLoss` over `sigmoid` followed by `BCELoss`?

- (A) It fuses the two with the log-sum-exp trick, avoiding overflow for large logits.
- (B) It avoids $\log 0$ when the sigmoid saturates to exactly 0 or 1 in floating point.
- (C) It supports `pos_weight` for imbalanced binary problems.
- (D) `BCELoss` cannot handle batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 8.)

- (D) Wrong: both handle batches.

</details>

**Q25 (single).** Why must `optimizer.zero_grad()` be called every iteration (or `set_to_none`)?

- (A) Because `backward` accumulates into `.grad`.
- (B) Because the optimizer forgets its state otherwise.
- (C) To free the model's weights.
- (D) It is optional.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** See Q8.

- (B), (C), (D) Wrong (it is optional only when you intentionally accumulate).

</details>

**Q26 (multiple — select all that apply).** About AdamW versus Adam with an L2 penalty:

- (A) AdamW decouples weight decay from the adaptive gradient scaling.
- (B) With Adam + L2, the decay of each weight is divided by its adaptive denominator.
- (C) For plain SGD (no adaptive scaling), L2 regularization and decoupled weight decay are equivalent up to rescaling the coefficient by the learning rate.
- (D) AdamW applies no weight decay by default.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: `torch.optim.AdamW` defaults to `weight_decay=0.01`.

</details>

**Q27 (single).** In PyTorch 2.x, the correct order inside a training step is

- (A) `scheduler.step()` then `optimizer.step()`.
- (B) `optimizer.step()` then `scheduler.step()`.
- (C) Only `scheduler.step()`.
- (D) The order does not matter.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The reverse skips the first learning-rate value (and PyTorch warns).

- (A), (C), (D) Wrong.

</details>

**Q28 (single).** A parameter of 4 elements has gradient `[3, 3, 3, 3]`. What does `torch.nn.utils.clip_grad_norm_([p], 1.0)` return, and what is the gradient afterwards?

- (A) `1.0`; `[3, 3, 3, 3]`
- (B) `6.0`; `[0.5, 0.5, 0.5, 0.5]`
- (C) `6.0`; `[3, 3, 3, 3]`
- (D) `0.5`; `[0.5, 0.5, 0.5, 0.5]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It returns the total norm *before* clipping, $\sqrt{4\cdot9}=6$, and scales the gradient by $1/6$ (we checked).

- (A), (C), (D) Wrong.

</details>

**Q29 (multiple — select all that apply).** About `DataLoader`:

- (A) `num_workers > 0` loads batches in worker processes.
- (B) `pin_memory=True` speeds up host-to-GPU copies.
- (C) `shuffle=True` cannot be combined with a custom `sampler`.
- (D) `collate_fn` controls how samples are merged into a batch (e.g. graphs in Capstone 5).
- (E) It automatically moves batches to the GPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) Wrong: you move batches yourself (`.to(device, non_blocking=True)`).

</details>

**Q30 (single).** What does `drop_last=True` do?

- (A) Drops the last layer of the model.
- (B) Discards the final incomplete batch of an epoch.
- (C) Drops the last epoch.
- (D) Removes the last feature.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Useful with BatchNorm (a batch of one) and for equal shard sizes (Exercise 32.8).

- (A), (C), (D) Wrong.

</details>

**Q31 (multiple — select all that apply).** For an exact (bitwise) resume of training, what must a checkpoint contain?

- (A) The model's `state_dict`.
- (B) The optimizer's `state_dict` (e.g. Adam's moments and step counts).
- (C) The learning-rate scheduler's state.
- (D) The RNG states that drive sampling, dropout and augmentation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** Exercise 31.10 shows that forgetting the RNG state breaks bitwise equality even though training is statistically fine.

</details>

**Q32 (single).** With gradient accumulation over 4 micro-batches and a mean loss, what should you do to match one large batch?

- (A) Multiply the learning rate by 4.
- (B) Divide each micro-batch loss by 4 before `backward`.
- (C) Call `optimizer.step()` after every micro-batch.
- (D) Nothing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The accumulated gradient then equals the gradient of the mean over all examples.

- (A) Wrong: without dividing, gradients are 4× too large; changing the LR conflates this with tuning (and differs for Adam).
- (C) Wrong: that is ordinary small-batch training.
- (D) Wrong.

</details>

**Q33 (single).** Kaiming (He) initialization for ReLU layers sets the weight variance to

- (A) $1/\text{fan\_in}$
- (B) $2/\text{fan\_in}$
- (C) $2/(\text{fan\_in}+\text{fan\_out})$
- (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** ReLU zeroes half the pre-activations, halving the variance; the factor 2 compensates (Chapter 11).

- (A) Wrong: LeCun init (for linear/tanh-like units).
- (C) Wrong: Xavier/Glorot.
- (D) Wrong: explodes activations.

</details>

**Q34 (multiple — select all that apply).** BatchNorm versus LayerNorm:

- (A) BatchNorm normalizes each feature over the batch (and spatial) dimensions.
- (B) LayerNorm normalizes each example over its feature dimension(s).
- (C) BatchNorm keeps running statistics for evaluation.
- (D) LayerNorm behaves differently in train and eval mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: LayerNorm uses the same per-example computation in both modes.

</details>

**Q35 (single).** `nn.Dropout(0.5)` in training mode applied to `torch.ones(6)` returns values that are

- (A) all 0.5.
- (B) each either 0 or 2.
- (C) each either 0 or 1.
- (D) all 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Inverted dropout scales kept units by $1/(1-p)=2$ (our seeded run printed `[0, 0, 2, 0, 0, 0]`).

- (A) Wrong: that would be scaling without dropping.
- (C) Wrong: no rescaling.
- (D) Wrong: eval behaviour.

</details>

**Q36 (single).** With `label_smoothing=0.1` and $K=10$ classes, the target probability assigned to the true class is

- (A) 0.9
- (B) 0.91
- (C) 0.99
- (D) 1.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $1-\varepsilon+\varepsilon/K=0.9+0.01$; each other class gets $0.01$.

- (A) Wrong: forgets that the smoothing mass is spread over *all* classes, including the true one.
- (C), (D) Wrong.

</details>

**Q37 (multiple — select all that apply).** About the "overfit one batch" test (Chapter 12):

- (A) Success shows that model, loss and optimizer are wired so that learning is possible.
- (B) Failure to reach near-zero loss on a tiny batch points to a bug (or far too little capacity).
- (C) Success shows that the model will generalize.
- (D) Dropout and data augmentation should be switched off for it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: memorizing a few examples says nothing about generalization.

</details>

**Q38 (multiple — select all that apply).** Reasonable steps when a loss becomes NaN:

- (A) Run with `torch.autograd.set_detect_anomaly(True)` to locate the backward op.
- (B) Check inputs and targets for NaN/inf.
- (C) Lower the learning rate or add gradient clipping.
- (D) Register hooks that check activations or gradients for non-finite values.
- (E) Increase the learning rate to escape the NaN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) Wrong: NaNs propagate; a larger step usually causes them.

</details>

**Q39 (single).** `torch.profiler.profile(...).key_averages().table(sort_by="self_cpu_time_total")` shows

- (A) the model's accuracy.
- (B) per-operator time statistics, e.g. that `aten::mm` dominates a training step.
- (C) the memory of each parameter.
- (D) the gradient norms.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Capstone 10's starter prints exactly this table.

- (A), (C), (D) Wrong (memory profiling is a separate option).

</details>

**Q40 (single).** Validation accuracy is lower than expected and varies between identical runs of the evaluation; the model has dropout and BatchNorm. The most likely silent bug is

- (A) a wrong learning rate.
- (B) evaluating without calling `model.eval()`.
- (C) using `float32`.
- (D) too many epochs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dropout stays on and BatchNorm uses batch statistics, so outputs are random and batch-dependent.

- (A), (C), (D) Wrong: none makes evaluation non-deterministic.

</details>

---

## Part III — Architectures (Q41–Q60)

**Q41 (single).** How many parameters does `nn.Conv2d(3, 16, 5)` have?

- (A) 1200
- (B) 1216
- (C) 400
- (D) 3856

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $16\cdot3\cdot5\cdot5+16=1216$ (we checked).

- (A) Wrong: forgets the 16 biases.
- (C) Wrong: one input channel.
- (D) Wrong.

</details>

**Q42 (single).** Input 32×32, `Conv2d(3, 8, kernel_size=3, stride=2, padding=1)`: output spatial size?

- (A) 32×32
- (B) 16×16
- (C) 15×15
- (D) 31×31

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\lfloor(32+2-3)/2\rfloor+1=16$.

- (A) Wrong: stride 1.
- (C) Wrong: no padding.
- (D) Wrong.

</details>

**Q43 (multiple — select all that apply).** A depthwise-separable convolution

- (A) uses a depthwise convolution with `groups=in_channels`.
- (B) follows it with a 1×1 pointwise convolution.
- (C) has far fewer parameters than a standard convolution with the same channels and kernel.
- (D) mixes channels in the depthwise step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: channel mixing happens only in the pointwise step.

</details>

**Q44 (single).** How many parameters does `nn.LSTM(10, 20)` (one layer) have?

- (A) 640
- (B) 1280
- (C) 2560
- (D) 2400

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Four gates, each with input weights $20\times10$, hidden weights $20\times20$ and two bias vectors of 20 (PyTorch keeps `b_ih` and `b_hh`): $4(200+400+40)=2560$.

- (A) Wrong: one gate.
- (B) Wrong: two gates.
- (D) Wrong: forgets one bias vector per gate.

</details>

**Q45 (multiple — select all that apply).** About variable-length sequences in recurrent networks (Chapter 14):

- (A) `pad_sequence` pads a list of sequences to a common length.
- (B) `pack_padded_sequence` lets an RNN skip padded time steps.
- (C) Without packing (or masking), padded steps change the final hidden state.
- (D) Packing changes the number of parameters of the RNN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it only changes how the input is fed.

</details>

**Q46 (multiple — select all that apply).** About the scale $1/\sqrt{d_k}$ in scaled dot-product attention:

- (A) Dot products of $d_k$-dimensional vectors with unit-variance entries have variance about $d_k$.
- (B) Without the scale, large logits saturate the softmax and shrink gradients.
- (C) `F.scaled_dot_product_attention` applies it by default.
- (D) It makes attention causal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 15.)

- (D) Wrong: causality comes from the mask.

</details>

**Q47 (multiple — select all that apply).** About `F.scaled_dot_product_attention`:

- (A) `is_causal=True` applies a causal mask for full sequences.
- (B) With a single query and `is_causal=True`, the query sees only the first key (the mask is aligned to the top-left).
- (C) `attn_mask` can be a boolean mask where `True` means "may attend".
- (D) It always materializes the full attention matrix.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Exercise 32.3 shows (B) producing a large error in a KV-cache step.

- (D) Wrong: it dispatches to fused kernels (flash, memory-efficient) when possible.

</details>

**Q48 (multiple — select all that apply).** About rotary position embeddings (RoPE):

- (A) They rotate pairs of query and key dimensions by position-dependent angles.
- (B) The resulting attention score depends on the relative position of query and key.
- (C) They are applied to queries and keys, not to values.
- (D) They add a learned vector to each token embedding.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 15.)

- (D) Wrong: that describes learned absolute position embeddings.

</details>

**Q49 (single).** A language model's mean cross-entropy is 2.0 nats per token. Its perplexity is

- (A) 2.0
- (B) 4.0
- (C) about 7.39
- (D) about 0.135

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $e^{2}=7.389$ (Chapter 16).

- (A) Wrong: the loss.
- (B) Wrong: $2^2$, which would apply to bits.
- (D) Wrong: $e^{-2}$.

</details>

**Q50 (multiple — select all that apply).** About sampling from language models:

- (A) Temperature below 1 sharpens the distribution.
- (B) Top-$k$ keeps the $k$ most likely tokens and renormalizes.
- (C) Top-$p$ keeps the smallest set of tokens whose probabilities sum to at least $p$.
- (D) Greedy decoding with a KV cache must give the same tokens as greedy decoding without it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** (D) is a test in Capstone 6.

</details>

**Q51 (single).** In a message-passing GNN in pure PyTorch, messages are summed into receiving nodes with

- (A) `torch.matmul`
- (B) `torch.zeros(N, d).index_add_(0, dst, messages)`
- (C) `torch.cat`
- (D) `torch.sort`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 17; Capstone 5.)

- (A) Wrong: possible with a sparse adjacency matrix, but `index_add_` is the scatter-sum idiom.
- (C), (D) Wrong.

</details>

**Q52 (single).** The GCN propagation rule uses the normalized adjacency

- (A) $A$
- (B) $D^{-1/2}(A+I)D^{-1/2}$ with $D$ the degree matrix of $A+I$
- (C) $A^2$
- (D) $I-A$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Self-loops plus symmetric normalization (Kipf & Welling, 2017).

- (A), (C), (D) Wrong.

</details>

**Q53 (multiple — select all that apply).** About VAEs:

- (A) The encoder outputs $\mu$ and $\log\sigma^2$ and samples $z=\mu+\sigma\varepsilon$.
- (B) The loss is the negative ELBO: reconstruction term plus KL to the prior.
- (C) The KL between a diagonal Gaussian and $\mathcal N(0,I)$ is closed form.
- (D) The KL term is computed by sampling only, never in closed form.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 18.)

- (D) Wrong: see (C).

</details>

**Q54 (multiple — select all that apply).** About GAN training (Chapter 19):

- (A) Mode collapse means the generator covers only a few modes of the data distribution.
- (B) WGAN-GP replaces the discriminator's classification loss with a critic constrained by a gradient penalty.
- (C) The generator and discriminator losses are minimized jointly as one objective by one optimizer.
- (D) Monitoring sample diversity (not only the losses) is necessary, because GAN losses do not directly measure quality.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: it is a two-player game, usually with two optimizers and alternating updates.

</details>

**Q55 (single).** In a RealNVP affine coupling layer $y_2=x_2\odot e^{s(x_1)}+t(x_1)$, $y_1=x_1$, the log-determinant of the Jacobian is

- (A) $\sum s(x_1)$
- (B) $\sum t(x_1)$
- (C) $\log|\det\partial s/\partial x_1|$
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The Jacobian is triangular with diagonal $1$ and $e^{s}$.

- (B) Wrong: translations have unit Jacobian.
- (C) Wrong: $s$'s own Jacobian sits off the diagonal block.
- (D) Wrong: only for additive (NICE) coupling.

</details>

**Q56 (single).** The DDPM forward process gives $x_t$ in closed form as

- (A) $x_t=x_0+t\varepsilon$
- (B) $x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon$
- (C) $x_t=(1-t)x_0+t\varepsilon$
- (D) $x_t=\bar\alpha_tx_0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 20.)

- (A) Wrong: variance-exploding style, not DDPM.
- (C) Wrong: the rectified-flow interpolant (with noise at $t=1$).
- (D) Wrong: no noise.

</details>

**Q57 (single).** Classifier-free guidance with scale $w$ uses the velocity (or noise prediction)

- (A) $v_c$
- (B) $v_\varnothing+w(v_c-v_\varnothing)$
- (C) $w\,v_\varnothing$
- (D) $v_c-v_\varnothing$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $w=1$ recovers the conditional model; $w>1$ extrapolates away from the unconditional one (Capstone 8).

- (A), (C), (D) Wrong.

</details>

**Q58 (multiple — select all that apply).** About SimCLR-style contrastive learning (InfoNCE):

- (A) Positives are two augmented views of the same example.
- (B) A temperature scales the similarities before the softmax.
- (C) Larger batches provide more negatives.
- (D) It requires class labels.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 21.)

- (D) Wrong: it is self-supervised.

</details>

**Q59 (single).** LoRA with rank $r$ on a $d\times d$ weight adds how many trainable parameters?

- (A) $d^2$
- (B) $2dr$
- (C) $r^2$
- (D) $dr$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $A\in\mathbb R^{r\times d}$ and $B\in\mathbb R^{d\times r}$ (Chapter 21).

- (A), (C), (D) Wrong.

</details>

**Q60 (single).** The clipped PPO objective $\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)$ mainly

- (A) makes the value function unbiased.
- (B) removes the incentive to move the policy ratio far from 1 in one update, stabilizing reuse of a rollout for several epochs.
- (C) replaces the advantage with the return.
- (D) adds exploration noise.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 22; Capstone 9.)

- (A), (C), (D) Wrong.

</details>

---

## Part IV — Performance, scale and deployment (Q61–Q80)

**Q61 (multiple — select all that apply).** Which typically cause graph breaks in `torch.compile`?

- (A) Printing a tensor inside the compiled function.
- (B) Python control flow that depends on a tensor's *value* (e.g. `if x.sum() > 0:`).
- (C) Calling `.item()` and using the result in Python logic.
- (D) Ordinary arithmetic on tensors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 23.)

- (D) Wrong: that is what Dynamo captures into the graph.

</details>

**Q62 (multiple — select all that apply).** Under `torch.autocast` (CUDA, float16 or bfloat16):

- (A) matrix multiplications and convolutions run in the low-precision dtype.
- (B) numerically sensitive ops such as softmax, log and reductions are kept in float32.
- (C) float16 training normally needs a `GradScaler` to avoid gradient underflow.
- (D) bfloat16 training normally needs a `GradScaler` too.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Exercise 32.12 shows the underflow that scaling prevents.

- (D) Wrong: bf16 has float32's exponent range, so gradients rarely underflow.

</details>

**Q63 (multiple — select all that apply).** About timing GPU code:

- (A) CUDA kernels launch asynchronously, so a timer without synchronization measures little more than the launch.
- (B) `torch.cuda.synchronize()` before reading the clock fixes this.
- (C) `torch.utils.benchmark.Timer` handles synchronization and warm-up for you.
- (D) Synchronizing makes the kernels themselves faster.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 23; Capstone 10.)

- (D) Wrong: it only waits for them.

</details>

**Q64 (multiple — select all that apply).** Activation checkpointing (`torch.utils.checkpoint`)

- (A) discards selected activations in the forward pass and recomputes them during backward.
- (B) trades extra compute for lower memory.
- (C) can enable larger batches or models on the same GPU.
- (D) saves the model weights to disk periodically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: that is model checkpointing, an unrelated meaning of the word.

</details>

**Q65 (multiple — select all that apply).** Good benchmarking practice:

- (A) Warm up before timing (first calls include allocation, compilation and caching).
- (B) Report medians and interquartile ranges over many runs.
- (C) Fix the number of threads and note the hardware and load.
- (D) Time a single call once with `time.time()` and report it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: noisy and biased by warm-up effects.

</details>

**Q66 (multiple — select all that apply).** About `DistributedDataParallel`:

- (A) It runs one process per device (typically one per GPU).
- (B) It all-reduces (averages) gradients during the backward pass, in buckets.
- (C) Each rank keeps a full copy of the model and optimizer state.
- (D) It shards parameters across ranks to save memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 24; Capstone 11.)

- (D) Wrong: that is FSDP / ZeRO-3.

</details>

**Q67 (single).** Why call `sampler.set_epoch(epoch)` on a `DistributedSampler` each epoch?

- (A) To change the batch size.
- (B) So that the shuffled order differs between epochs; otherwise every epoch repeats the same order.
- (C) To synchronize the ranks.
- (D) To checkpoint the sampler.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The sampler seeds its shuffle with `seed + epoch`.

- (A), (C), (D) Wrong.

</details>

**Q68 (single).** Four ranks each hold `torch.tensor([rank + 1.0])` and call `dist.all_reduce(t, op=dist.ReduceOp.SUM)`. What does every rank hold afterwards?

- (A) `[1.0]`
- (B) `[4.0]`
- (C) `[10.0]`
- (D) Rank 0 holds `[10.0]`, the others are unchanged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $1+2+3+4=10$ on *every* rank (Capstone 11 printed 3.0 on both of its two ranks).

- (A), (B) Wrong.
- (D) Wrong: that describes `reduce` to a destination rank, not `all_reduce`.

</details>

**Q69 (multiple — select all that apply).** FSDP (and ZeRO stage 3):

- (A) shard parameters across ranks.
- (B) shard gradients and optimizer states across ranks.
- (C) gather a layer's full parameters only when that layer runs.
- (D) quantize the weights to int8 to save memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 24.)

- (D) Wrong: sharding is about partitioning, not precision.

</details>

**Q70 (multiple — select all that apply).** Collective semantics:

- (A) `broadcast` copies a tensor from one source rank to all ranks.
- (B) `all_gather` gives every rank the concatenation of all ranks' tensors.
- (C) `reduce_scatter` reduces across ranks and gives each rank one shard of the result.
- (D) `all_reduce` leaves the result only on rank 0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: see Q68.

</details>

**Q71 (single).** `torchrun --nproc_per_node=4 train.py` provides each process with

- (A) a separate copy of the dataset on disk.
- (B) environment variables such as `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`.
- (C) a GPU automatically assigned by `model.cuda()`.
- (D) nothing; it only starts one process.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Your script reads them (and selects `cuda:LOCAL_RANK`).

- (A), (C), (D) Wrong.

</details>

**Q72 (multiple — select all that apply).** Registering a custom operator with `torch.library`:

- (A) lets `torch.compile` and `torch.export` treat calls to it as an opaque graph node.
- (B) needs a fake (meta) implementation that computes output shapes and dtypes without real data.
- (C) can register a backward formula (`register_autograd`) so autograd works through it.
- (D) makes Python code run on the GPU automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 25.)

- (D) Wrong: the op still needs a real kernel for each device.

</details>

**Q73 (multiple — select all that apply).** About custom kernels (Chapter 25):

- (A) Triton kernels are written in Python and compiled for GPUs.
- (B) C++ extensions can be built ahead of time or loaded just in time with `torch.utils.cpp_extension.load`.
- (C) Fusing element-wise ops into one kernel reduces memory traffic.
- (D) A custom kernel is always faster than PyTorch's built-in op.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: built-ins are heavily optimized; measure.

</details>

**Q74 (single).** `torch.export.export(model, (x,), dynamic_shapes=({0: Dim("batch")},))` produces

- (A) an ONNX file.
- (B) an `ExportedProgram`: a traced, Python-free graph in which dimension 0 of the input may vary.
- (C) a TorchScript module.
- (D) a quantized model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Capstone 12 saves and reloads one with `torch.export.save`/`load`.

- (A) Wrong: ONNX export is a separate step.
- (C) Wrong: TorchScript is the legacy path.
- (D) Wrong.

</details>

**Q75 (single).** Dynamic quantization of a `Linear` layer means

- (A) weights and activations are quantized ahead of time with calibration data.
- (B) weights are quantized ahead of time; activations are quantized on the fly per batch from their observed range.
- (C) the model is retrained with fake quantization.
- (D) only biases are quantized.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 26.)

- (A) Wrong: that is static quantization.
- (C) Wrong: that is quantization-aware training.
- (D) Wrong.

</details>

**Q76 (multiple — select all that apply).** Which deployment artefacts can be loaded and run without the original Python model class?

- (A) An `ExportedProgram` saved with `torch.export.save`.
- (B) An ONNX model in ONNX Runtime.
- (C) A TorchScript archive (legacy).
- (D) A plain `state_dict`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: a `state_dict` is only tensors; you need the class to rebuild the module.

</details>

**Q77 (single).** In PyTorch 2.x, `torch.load(path)` defaults to

- (A) `weights_only=False`.
- (B) `weights_only=True`, refusing arbitrary pickled objects.
- (C) loading onto the GPU.
- (D) memory-mapping the file.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapters 26, 31.)

- (A), (C), (D) Wrong (memory mapping is opt-in with `mmap=True`).

</details>

**Q78 (single).** Exercise 32.10 quantized a weight matrix whose rows differ in scale by 100×. Which statement matches its result?

- (A) Per-tensor and per-channel scales give the same error.
- (B) Per-channel scales keep every row's error near the int8 floor (below about 1%), while a single per-tensor scale destroys the small rows (worst-row error above 60%).
- (C) Per-tensor is better because it uses one scale.
- (D) Both fail completely.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Measured: per-channel mean 0.66%, worst 0.98%; per-tensor mean 12%, worst 62%.

- (A), (C), (D) Wrong.

</details>

**Q79 (single).** Quantization-aware training (QAT)

- (A) quantizes the dataset.
- (B) inserts fake-quantization (quantize–dequantize) ops during training so the model adapts to rounding, using straight-through gradients.
- (C) trains in int8 arithmetic end to end.
- (D) requires no calibration or retraining.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong.

</details>

**Q80 (single).** Unstructured magnitude pruning to 50% sparsity usually

- (A) halves inference latency on any hardware.
- (B) reduces latency only with sparse kernels or hardware support; dense kernels still do the full work.
- (C) increases accuracy.
- (D) changes the model's output shape.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Structured pruning (removing whole channels) gives dense speed-ups (Chapter 26).

- (A), (C), (D) Wrong.

</details>

---

## Part V — PyTorch for science and research (Q81–Q100)

**Q81 (multiple — select all that apply).** In a PINN for $u_t=\nu u_{xx}$:

- (A) Derivatives of the network output with respect to its inputs are computed with `torch.autograd.grad`.
- (B) `create_graph=True` is needed so that the residual can be back-propagated to the weights and differentiated again for $u_{xx}$.
- (C) The collocation inputs must have `requires_grad=True`.
- (D) Finite differences on a grid are required to compute the residual.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 27.)

- (D) Wrong: avoiding grids is a key feature of PINNs.

</details>

**Q82 (single).** Why can an FNO trained at 64 grid points be evaluated at 256 points (Capstone 2)?

- (A) It interpolates its input to 64 points internally.
- (B) Its learnable weights are Fourier coefficients of a global kernel on the first $k_{\max}$ modes, which are defined independently of the grid resolution.
- (C) FFTs are only defined for power-of-two sizes.
- (D) It cannot; the starter's 256-point result was a coincidence.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 32.4 shows the layer is a convolution with a resolution-independent kernel.

- (A) Wrong: no interpolation happens.
- (C) Wrong: FFTs work for any length.
- (D) Wrong: the errors at 64 and 256 points were nearly equal (0.35% vs 0.37%).

</details>

**Q83 (multiple — select all that apply).** For a machine-learned interatomic potential:

- (A) Forces are computed as $-\nabla_{\mathbf R}E$ with autograd, which guarantees an energy-conserving force field.
- (B) Smooth activations (SiLU, tanh) and a smooth cutoff are preferred for MD.
- (C) Training on forces provides $3N$ labels per configuration.
- (D) ReLU is ideal because it makes forces piecewise constant.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 28; Capstone 1.)

- (D) Wrong: discontinuous forces break energy conservation in MD.

</details>

**Q84 (single).** In a Behler–Parrinello network, the total energy is

- (A) the output of one network applied to all coordinates at once.
- (B) the sum of atomic energies, each predicted from that atom's local environment descriptor.
- (C) the product of atomic energies.
- (D) the maximum atomic energy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** This makes the model size-extensive and permutation invariant.

- (A), (C), (D) Wrong.

</details>

**Q85 (multiple — select all that apply).** In Capstone 1's descriptor, the diagonal of the squared-distance matrix is filled with 1 *before* the square root, and the cutoff function is set to 0 on the diagonal afterwards. Why?

- (A) The derivative of $\sqrt{x}$ is infinite at $x=0$; without the fill, the gradient on the diagonal is NaN even if the term is masked later.
- (B) The later mask removes the (now harmless) self-interaction terms from the descriptor.
- (C) It makes the descriptor faster to compute.
- (D) Masking after the square root alone would give correct values but NaN gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Worked example 2 of Chapter 31 makes the same point; Appendix B lists it as a silent bug.

- (C) Wrong: speed is unaffected.

</details>

**Q86 (single).** In VMC, the local energy is

- (A) $\langle\psi|H|\psi\rangle$
- (B) $E_{\text{loc}}(s)=\sum_{s'}H_{ss'}\,\psi(s')/\psi(s)$
- (C) the lowest eigenvalue of $H$
- (D) $|\psi(s)|^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Its average over $|\psi|^2$-distributed samples is the variational energy (Chapter 29; Capstone 4).

- (A) Wrong: unnormalized total expectation, not a per-configuration quantity.
- (C), (D) Wrong.

</details>

**Q87 (single).** Exercise 32.6 computes the Chern number of the Qi–Wu–Zhang model at $m=3$. The result is

- (A) $+1$
- (B) $-1$
- (C) $0$
- (D) $2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** For $|m|>2$ the band is trivial; $C=\pm1$ only for $0<|m|<2$.

- (A), (B) Wrong: those are the values at $m=1$ and $m=-1$.
- (D) Wrong.

</details>

**Q88 (multiple — select all that apply).** When fitting tight-binding parameters through `torch.linalg.eigh`/`eigvalsh`:

- (A) Eigenvector gradients contain $1/(E_i-E_j)$ factors and blow up at degeneracies.
- (B) Fitting only eigenvalues (sorted ascending) avoids eigenvector gradients.
- (C) Complex Hermitian Hamiltonians are supported.
- (D) Band crossings make the problem easier to optimize.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Chapter 29; Capstone 3.)

- (D) Wrong: crossings make sorted eigenvalues non-smooth functions of the parameters.

</details>

**Q89 (single).** During on-the-fly MD with an ensemble potential, new reference (e.g. DFT) calculations are triggered when

- (A) the temperature exceeds a threshold.
- (B) the ensemble's force disagreement (standard deviation) exceeds a threshold.
- (C) the energy is negative.
- (D) every 100 steps regardless.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Chapter 30's Worked example 3 shows the spread growing for an out-of-distribution configuration.

- (A), (C), (D) Wrong (D is a baseline, not uncertainty-driven).

</details>

**Q90 (single).** Split conformal prediction guarantees coverage under which assumption?

- (A) Gaussian residuals.
- (B) Exchangeability of calibration and test points.
- (C) A well-calibrated model.
- (D) Large training sets.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 30.)

- (A), (C), (D) Wrong.

</details>

**Q91 (single).** Temperature scaling changes a classifier's

- (A) accuracy.
- (B) confidence (and hence NLL and ECE), but not its accuracy.
- (C) number of parameters in the network body.
- (D) training data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong.

</details>

**Q92 (multiple — select all that apply).** Deep ensembles versus MC dropout (Chapter 30):

- (A) Ensembles capture diversity across modes of the loss landscape.
- (B) MC dropout needs only one trained network.
- (C) Both average predictive distributions over samples.
- (D) MC dropout's uncertainty always grows far from the data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: Chapter 30 showed a confident MC-dropout prediction far from the data.

</details>

**Q93 (single).** Two methods are run with the same 10 seeds. Which test uses that design?

- (A) Welch's unpaired $t$-test.
- (B) A paired $t$-test (or Wilcoxon signed-rank) on the per-seed differences.
- (C) A $\chi^2$ test.
- (D) No test is needed with 10 seeds.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 31.)

- (A) Wrong: ignores pairing and loses power.
- (C), (D) Wrong.

</details>

**Q94 (single).** You compare 8 ablation variants against a baseline. What protects the claims in your paper from a false "win"?

- (A) Reporting the smallest $p$-value.
- (B) A family-wise correction such as Holm–Bonferroni.
- (C) Running one seed per variant.
- (D) Removing the variants that did not win.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong: all increase the chance of a spurious claim.

</details>

**Q95 (multiple — select all that apply).** Which tests belong in the test suite of a learned interatomic potential?

- (A) Rotation and translation invariance of the energy.
- (B) Rotation equivariance of the forces.
- (C) Forces summing to zero.
- (D) Forces matching finite differences of the energy.
- (E) The training loss is below 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** (Exercise 31.8.)

- (E) Wrong: a training-loss threshold is not a correctness test and depends on units.

</details>

**Q96 (single).** Why hash the full resolved configuration of each run?

- (A) To encrypt it.
- (B) To name runs reproducibly and detect when two runs used identical settings.
- (C) To compress the config.
- (D) To speed up training.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (Chapter 31.)

- (A), (C), (D) Wrong.

</details>

**Q97 (single).** Successive halving with 27 configurations and $\eta=3$ spends 81 epochs where full training of all would spend 729. The saving comes from

- (A) training each configuration with a smaller model.
- (B) discarding the worst two thirds of configurations at each rung and spending more epochs only on survivors.
- (C) skipping validation.
- (D) using a larger learning rate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong.

</details>

**Q98 (single).** What is the exact ground-state energy of the periodic transverse-field Ising chain with $N=8$, $J=h=1$ (Exercise 32.7)?

- (A) $-8.0000$
- (B) $-10.2517$
- (C) $-11.3137$
- (D) $-12.0000$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $-\sum_k 2|\sin(k/2)|$ over the eight antiperiodic momenta gives $-10.25166179$, matching exact diagonalization.

- (A) Wrong: $-N$, the classical value at $h=0$ or $J=0$ with one coupling.
- (C) Wrong: $-8\sqrt2$, as if each mode had energy $\sqrt{J^2+h^2}$.
- (D) Wrong.

</details>

**Q99 (single).** The flow-matching loss in Capstone 8 does not approach zero even when the model is perfect. Why?

- (A) The learning rate is too high.
- (B) The regression target $x_1-x_0$ is random given $(x_t,t)$; the network can only learn its conditional mean, and the remaining variance is irreducible.
- (C) The model is too small.
- (D) Euler integration is inaccurate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Judge flow-matching models by sample quality (MMD, mode coverage), not by the raw loss.

- (A), (C) Wrong: they may matter, but not for the floor.
- (D) Wrong: integration is not used in the loss.

</details>

**Q100 (single).** In Capstone 6, why does the KV-cached generation step call `scaled_dot_product_attention` *without* `is_causal=True` when processing one new token?

- (A) Causal masking is never needed in a decoder.
- (B) With one query, `is_causal=True` would mask all keys except the first; the new token must attend to every cached key, and the cache contains only past positions anyway.
- (C) It is faster.
- (D) The cache stores future tokens.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 32.3 measured an error of about 1.5 for the wrongly masked call.

- (A) Wrong: needed when processing a whole prompt (prefill).
- (C) Wrong: speed is not the reason.
- (D) Wrong: the cache holds only past keys and values.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Course mastery: pick any capstone and aim for its stretch goals. |
| 75–89 | Strong: revisit the parts where you lost the most points before starting a capstone. |
| 60–74 | Working knowledge: redo the quizzes of the chapters behind your wrong answers. |
| below 60 | Go back through Parts I and II; the capstones build on them throughout. |
