# Chapter 8 quiz — Losses and optimizers

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 8](../chapters/08-losses-optimizers.md), grouped by the sections of the chapter. **Single** questions have exactly one correct option; **multiple** questions ("select all that apply") have one or more. Work out numerical answers on paper before opening the explanation; every explanation goes through each option. All outputs quoted were produced with PyTorch 2.x on CPU.

---

## Part A — Losses as likelihoods; regression losses (Q1–Q11)

**Q1 (single).** Minimizing the mean squared error is equivalent to maximum likelihood under which noise model?

- (A) Laplace noise with fixed scale
- (B) Gaussian noise with fixed variance
- (C) Poisson noise
- (D) Uniform noise on $[-1,1]$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: Laplace noise gives the absolute error (L1).
- (B) Right: $-\log\mathcal{N}(y;\hat y,\sigma^2)=(y-\hat y)^2/(2\sigma^2)+\text{const}$.
- (C) Wrong: Poisson gives $\lambda-k\log\lambda$.
- (D) Wrong: uniform noise gives a feasibility constraint, not a squared error.

</details>

**Q2 (single).** What does `nn.MSELoss(reduction="sum")(torch.tensor([1., 2., 4.]), torch.tensor([1.5, 2., 2.]))` return?

- (A) `tensor(1.4167)`
- (B) `tensor(2.5000)`
- (C) `tensor(4.2500)`
- (D) `tensor([0.25, 0.00, 4.00])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: squared errors $0.25, 0, 4$; sum $4.25$.

- (A) Wrong: that is the mean (`reduction="mean"`).
- (B) Wrong: that is the sum of absolute errors ($0.5+0+2$).
- (C) Right.
- (D) Wrong: that is `reduction="none"`.

</details>

**Q3 (multiple — select all that apply).** Which statements about loss reductions are correct?

- (A) With `reduction="sum"`, the gradient magnitude grows with the batch size, changing SGD's effective learning rate
- (B) Adam is nearly invariant to multiplying the loss by a constant, so mean versus sum matters much less for it
- (C) `reduction="none"` returns one loss value per element, which you can weight or mask
- (D) `reduction="mean"` and `reduction="sum"` give the same gradients
- (E) The default reduction of PyTorch's loss modules is `"mean"`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the sum over $B$ items scales the gradient by $B$.
- (B) Right: $m$ and $\sqrt v$ both scale with the constant (Exercise 8.13).
- (C) Right.
- (D) Wrong: they differ by the factor $N$.
- (E) Right.

</details>

**Q4 (single).** For residuals $r=(-3,-0.5,0,0.5,3)$, which gradient vector does `nn.HuberLoss(delta=1.0, reduction="sum")` produce with respect to the predictions?

- (A) $(-6,-1,0,1,6)$
- (B) $(-1,-1,0,1,1)$
- (C) $(-3,-0.5,0,0.5,3)$
- (D) $(-1,-0.5,0,0.5,1)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Huber's derivative is $r$ inside $[-\delta,\delta]$ and $\pm\delta$ outside (Section 8.1 printed `[-1.0, -0.5, 0.0, 0.5, 1.0]`).

- (A) Wrong: that is MSE's $2r$.
- (B) Wrong: that is L1's sign (with 0 at 0).
- (C) Wrong: that would be an unclipped $r$ (i.e. $\tfrac12 r^2$ everywhere).
- (D) Right.

</details>

**Q5 (multiple — select all that apply).** Which statements about L1, Huber and Smooth L1 are true?

- (A) L1 regression estimates the conditional median
- (B) `HuberLoss(delta=d)` equals `d * SmoothL1Loss(beta=d)`
- (C) With their default parameters (`delta=1`, `beta=1`) Huber and Smooth L1 coincide
- (D) Huber's gradient magnitude is bounded by `delta`, which limits the influence of outliers
- (E) L1's gradient shrinks as the residual goes to zero, so SGD converges smoothly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the minimizer of $\mathbb{E}|y-c|$ is the median.
- (B) Right: verified with `allclose` in Section 8.1.
- (C) Right: with $d=1$ the factor is 1 (both give 1.26 on $(3, 0.2)$).
- (D) Right.
- (E) Wrong: L1's gradient is $\pm1$ right up to zero, which makes SGD oscillate without a decaying learning rate.

</details>

**Q6 (single).** In the outlier experiment of Section 8.1 (true line $y=2x$, every tenth point shifted up by 8), which loss gave the intercept closest to $0.8$?

- (A) L1
- (B) MSE
- (C) Huber with `delta=0.5`
- (D) None; all three gave intercepts near 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: L1 gave intercept 0.023, essentially ignoring the outliers.
- (B) Right: MSE estimates the mean, and 10 % of points shifted by 8 move the mean by $0.8$ (it printed 0.804).
- (C) Wrong: Huber gave 0.060.
- (D) Wrong: MSE was pulled strongly.

</details>

**Q7 (single).** `F.mse_loss(pred, target)` is called with `pred` of shape `(3, 1)` holding `[[1], [2], [3]]` and `target` of shape `(3,)` holding `[1, 2, 3]`. What is returned?

- (A) `0.0`, with no warning
- (B) `1.3333`, with a `UserWarning` about different target and input sizes
- (C) A `RuntimeError` about mismatched shapes
- (D) `0.0`, with a warning

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Broadcasting makes a $3\times3$ matrix of differences $i-j$; the mean of $(i-j)^2$ is $12/9=1.3333$ (Exercise 8.3).

- (A) Wrong: the predictions are perfect, but the loss compares every prediction with every target.
- (B) Right.
- (C) Wrong: the shapes are broadcastable, so there is no error, which is what makes the bug dangerous.
- (D) Wrong: the value is not zero.

</details>

**Q8 (multiple — select all that apply).** About `nn.GaussianNLLLoss`, which are true?

- (A) It is called as `loss(input, target, var)`
- (B) The variance must be positive; a `softplus` or `exp` on the raw network output is the usual way to guarantee it
- (C) It lets a network learn input-dependent (heteroscedastic) noise
- (D) Minimizing it with a fixed variance is equivalent to minimizing MSE
- (E) It takes the standard deviation, not the variance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: note the order (mean first, then target, then variance).
- (B) Right: it also clamps with `eps` for safety.
- (C) Right: Section 8.1 recovered the noise profile $0.05+0.3|x|$.
- (D) Right: with constant $\sigma^2$, only the squared-error term depends on the mean.
- (E) Wrong: it takes the variance.

</details>

**Q9 (single).** Which loss is most appropriate for predicting photon counts per detector pixel?

- (A) `nn.PoissonNLLLoss(log_input=True)`
- (B) `nn.BCEWithLogitsLoss`
- (C) `nn.CrossEntropyLoss`
- (D) `nn.CosineEmbeddingLoss`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: counts are Poisson; the network outputs $\log\lambda$, which keeps the rate positive.
- (B) Wrong: BCE is for binary outcomes.
- (C) Wrong: counts are not mutually exclusive classes.
- (D) Wrong: that compares embedding directions.

</details>

**Q10 (multiple — select all that apply).** With `nn.PoissonNLLLoss(log_input=True)`, input `0.0` and target `2.0`, which statements hold?

- (A) The loss is $e^0-2\cdot0=1$
- (B) The network's output is interpreted as $\log\lambda$
- (C) The $\log k!$ term is omitted by default (`full=False`)
- (D) The loss is $\lambda-k\log\lambda$ with $\lambda=0$, i.e. infinite
- (E) This loss is the negative log-likelihood of a Poisson model up to a constant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right (verified: 1.0).
- (B) Right.
- (C) Right: it does not depend on the parameters.
- (D) Wrong: the input is $\log\lambda=0$, so $\lambda=1$.
- (E) Right.

</details>

**Q11 (single).** You add a learned noise variance to a regression model but forget to keep it bounded away from zero. What is the most likely symptom?

- (A) The loss decreases without bound towards $-\infty$ as the model fits one point exactly and drives its variance to zero
- (B) The loss becomes exactly zero
- (C) Training becomes faster with no side effects
- (D) The gradients become all zeros

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: $\tfrac12\log\sigma^2\to-\infty$ when the residual is zero; clamp the variance (`eps`) or add a floor.
- (B) Wrong: the NLL contains $\tfrac12\log\sigma^2$, which can go negative.
- (C) Wrong.
- (D) Wrong: gradients typically blow up instead.

</details>

---

## Part B — Classification losses (Q12–Q26)

**Q12 (single).** What should the last layer of a $C$-class classifier output when trained with `nn.CrossEntropyLoss`?

- (A) Probabilities from a softmax layer
- (B) Raw logits
- (C) Log-probabilities from `log_softmax`
- (D) One-hot vectors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the loss applies its own `log_softmax`; feeding probabilities trains badly.
- (B) Right.
- (C) Wrong: that is what `NLLLoss` expects; `CrossEntropyLoss` would apply `log_softmax` again (which happens to be harmless mathematically, since `log_softmax` is idempotent on log-probabilities, but it is redundant and confusing).
- (D) Wrong: those are targets, not outputs.

</details>

**Q13 (single).** For logits $(2,1,0)$ and target class 0, the cross-entropy is closest to:

- (A) 0.6652
- (B) 0.4076
- (C) 1.4076
- (D) 2.4076

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: $-2+\log(e^2+e^1+e^0)=-2+2.4076=0.4076$ (Exercise 8.1).

- (A) Wrong: that is $p_0$, the probability, not the loss.
- (B) Right.
- (C) Wrong: arithmetic slip ($-1+\dots$).
- (D) Wrong: that is the log-sum-exp alone, forgetting $-z_c$.

</details>

**Q14 (multiple — select all that apply).** Which statements about the gradient of cross-entropy with respect to the logits are true?

- (A) For one example it is $\mathbf p-\text{onehot}(c)$
- (B) With `reduction="mean"` over $N$ examples it is divided by $N$
- (C) Each row sums to zero
- (D) It is zero whenever the prediction is correct (argmax equals the target)
- (E) Its components lie in $[-1,1]$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: Section 8.2 checked it with `allclose`.
- (B) Right.
- (C) Right: probabilities and the one-hot both sum to 1 (Exercise 8.2).
- (D) Wrong: it is zero only when $p_c=1$, i.e. never exactly; a correct but unconfident prediction still has a gradient.
- (E) Right: $p_k\in[0,1]$, so $p_k-\mathbb{1}[k=c]\in[-1,1]$.

</details>

**Q15 (single).** What does `-torch.log(torch.softmax(torch.tensor([[1000., 0., -1000.]]), 1))[0, 1]` evaluate to in float32?

- (A) `1000.0`
- (B) `inf`
- (C) `nan`
- (D) `0.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the exact answer, which `F.cross_entropy` returns.
- (B) Right: the softmax underflows to exactly 0 for class 1, and $-\log0=\infty$.
- (C) Wrong: the softmax itself is computed stably; only the separate log fails.
- (D) Wrong.

</details>

**Q16 (multiple — select all that apply).** Why prefer `BCEWithLogitsLoss` over `sigmoid` followed by `BCELoss`?

- (A) It computes $\max(z,0)-zy+\log(1+e^{-|z|})$, exact for any logit
- (B) `sigmoid(40.)` rounds to exactly 1 in float32, so `BCELoss` on the probability with target 0 returns the clamped value 100 instead of about 40
- (C) It supports `pos_weight` for class imbalance
- (D) `BCELoss` raises an error for probabilities exactly 0 or 1
- (E) It is faster because the operations are fused

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: Section 8.2 printed `100.0` versus `40.0`.
- (C) Right: `BCELoss` has no `pos_weight` argument.
- (D) Wrong: it clamps the log at $-100$ instead of raising (it raises only for values *outside* $[0,1]$).
- (E) Right: one fused kernel instead of two separate operations.

</details>

**Q17 (single).** Logits of shape `(N, T, C)` come from a sequence model, targets have shape `(N, T)`. Which call is correct?

- (A) `F.cross_entropy(logits, targets)`
- (B) `F.cross_entropy(logits.transpose(0, 1), targets)`
- (C) `F.cross_entropy(logits.softmax(-1), targets)`
- (D) `F.cross_entropy(logits.permute(0, 2, 1), targets)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: PyTorch treats dimension 1 (here $T$) as the class dimension; it raised `Expected target size [2, 7], got [2, 5]` in Section 8.2, and it is silently wrong when $T=C$.
- (B) Wrong: swaps batch and time, not time and classes.
- (C) Wrong: probabilities instead of logits, and still the wrong layout.
- (D) Right: `(N, C, T)` puts classes in dimension 1. Flattening to `(N*T, C)` is equally correct.

</details>

**Q18 (multiple — select all that apply).** Which target formats does `F.cross_entropy(logits_NC, target)` accept?

- (A) `int64` class indices of shape `(N,)`
- (B) `float` class probabilities of shape `(N, C)`
- (C) `float` class indices of shape `(N,)`
- (D) `int32` class indices of shape `(N,)`
- (E) `uint8` (byte) class indices of shape `(N,)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: the standard form.
- (B) Right: soft targets, same shape as the input.
- (C) Wrong: `RuntimeError: expected target dtype to be Long or Byte, but got Float`.
- (D) Wrong: `... but got Int` (verified).
- (E) Right: the error message itself says Long or Byte are accepted.

</details>

**Q19 (single).** With `weight=w` and `reduction="mean"`, `F.cross_entropy` returns:

- (A) $\sum_nw_{y_n}\ell_n\big/\sum_nw_{y_n}$
- (B) $\frac1N\sum_nw_{y_n}\ell_n$
- (C) $\frac1N\sum_n\ell_n$, the weights only affect gradients
- (D) $\sum_nw_{y_n}\ell_n$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: verified in Section 8.2 (1.2446 both ways).
- (B) Wrong: the denominator is the sum of the weights, not $N$.
- (C) Wrong: the weights change the value as well.
- (D) Wrong: that is `reduction="sum"`.

</details>

**Q20 (multiple — select all that apply).** About `ignore_index`, which are true?

- (A) Targets equal to it contribute nothing to the loss or the gradient
- (B) They are excluded from the denominator of the mean
- (C) The default is `-100`
- (D) If every target in the batch is ignored, the mean is `nan`
- (E) It is used for padding tokens in language modelling

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.**

- (A) Right.
- (B) Right: Section 8.2 matched the mean over the two kept elements.
- (C) Right.
- (D) Right (verified): $0/0$. Guard against fully padded batches.
- (E) Right.

</details>

**Q21 (single).** `F.cross_entropy(torch.zeros(1, 10), torch.tensor([3]))` returns approximately:

- (A) 0
- (B) 1
- (C) 10
- (D) 2.3026

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Uniform logits give $p=1/10$ for every class, so the loss is $\log10=2.3026$ (verified). This is the value to expect at initialization for a 10-class problem: a useful sanity check ([Chapter 12](../chapters/12-debugging-profiling.md)).

- (A) Wrong: that requires $p_3=1$.
- (B) Wrong.
- (C) Wrong: $\log C$, not $C$.
- (D) Right.

</details>

**Q22 (multiple — select all that apply).** `label_smoothing=0.1` with $C=4$ classes. Which statements hold?

- (A) The target distribution puts $0.925$ on the true class and $0.025$ on each other class
- (B) It equals cross-entropy against the smoothed soft target
- (C) The minimum achievable loss is no longer zero
- (D) It is the same as multiplying the loss by 0.9
- (E) It discourages over-confident logits

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: $(1-0.1)+0.1/4=0.925$ and $0.1/4=0.025$.
- (B) Right: Section 8.2 checked it.
- (C) Right: the minimum is the entropy of the smoothed target (about 0.12 nats for $\varepsilon=0.05$, $C=2$ in Worked example 2).
- (D) Wrong: smoothing changes the target, not a scale.
- (E) Right: driving logits to infinity no longer lowers the loss.

</details>

**Q23 (single).** A multi-label task has labels whose positive rate is 1/6. Which `pos_weight` balances the positive and negative terms of `BCEWithLogitsLoss` for that label?

- (A) 1/6
- (B) 6
- (C) 1/5
- (D) 5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

$N_\text{neg}/N_\text{pos}=(5/6)/(1/6)=5$ (Section 8.2 printed 5 for the label with one positive in six).

- (A) Wrong: inverted and wrong formula.
- (B) Wrong: $1/p$ rather than $(1-p)/p$.
- (C) Wrong: inverted.
- (D) Right.

</details>

**Q24 (multiple — select all that apply).** Which pairings of task and loss are correct?

- (A) Exactly one of $C$ classes is correct: `CrossEntropyLoss` on `(N, C)` logits
- (B) Several labels can be true at once: `BCEWithLogitsLoss` on `(N, K)` logits
- (C) Binary task: one logit with `BCEWithLogitsLoss`, or two logits with `CrossEntropyLoss`
- (D) The model already outputs `log_softmax`: `NLLLoss`
- (E) Multi-label task: `CrossEntropyLoss` with multi-hot targets of shape `(N,)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: $\sigma(z_1-z_0)$ is the two-class softmax.
- (D) Right.
- (E) Wrong: index targets cannot express several true labels; and soft-target cross-entropy would treat labels as competing, which they are not.

</details>

**Q25 (single).** What does `F.nll_loss(torch.tensor([[2.0, -1.0]]), torch.tensor([0]))` return?

- (A) `tensor(0.0486)`
- (B) An error, because the input is not normalized
- (C) `tensor(2.)`
- (D) `tensor(-2.)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

`nll_loss` simply returns $-\text{input}[c]$ averaged; it does not check that the input is a log-probability (verified: $-2$).

- (A) Wrong: that would be cross-entropy of those logits ($-2+\log(e^2+e^{-1})=0.0486$).
- (B) Wrong: no check is made.
- (C) Wrong: sign.
- (D) Right. A negative "loss" is the classic symptom of feeding logits to `NLLLoss`.

</details>

**Q26 (multiple — select all that apply).** In the focal loss $-(1-p_t)^\gamma\log p_t$, which are true?

- (A) With $\gamma=0$ it equals cross-entropy
- (B) The ratio focal/CE for an example is exactly $(1-p_t)^\gamma$
- (C) Confident correct predictions ($p_t\approx1$) are strongly down-weighted
- (D) Misclassified examples ($p_t$ small) keep nearly their full cross-entropy
- (E) It should be computed as `-(1 - p)**g * torch.log(torch.softmax(z, 1))` for numerical stability

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: checked in Section 8.2.
- (B) Right: the printed ratios equal $(1-p_t)^2$.
- (C) Right: $p_t=0.976$ gave ratio $0.001$.
- (D) Right: $p_t=0.027$ gave ratio $0.947$.
- (E) Wrong: `log(softmax)` is the unstable route; use `log_softmax`, then `exp` to get $p_t$.

</details>

---

## Part C — Other losses (Q27–Q35)

**Q27 (single).** What must the *input* of `nn.KLDivLoss` be?

- (A) Probabilities of the model distribution
- (B) Logits of the model distribution
- (C) Probabilities of the target distribution
- (D) Log-probabilities of the model distribution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: passing probabilities computes a meaningless quantity silently.
- (B) Wrong: logits are not normalized.
- (C) Wrong: that is the *target* argument (or log-probabilities with `log_target=True`).
- (D) Right: typically `F.log_softmax(student_logits, 1)`.

</details>

**Q28 (multiple — select all that apply).** Which statements about `F.kl_div` reductions are correct?

- (A) `reduction="batchmean"` gives the mean KL divergence per example
- (B) The default `"mean"` divides by batch size times number of classes, and PyTorch warns about it
- (C) In Section 8.3 the `"mean"` value was exactly the true KL divided by $C=5$
- (D) `"sum"` divided by the batch size equals `"batchmean"`
- (E) `"mean"` is the mathematically correct KL

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right (the warning recommends `batchmean`).
- (C) Right: 0.5777 / 5 = 0.1155.
- (D) Right: that is the definition of `batchmean`.
- (E) Wrong: it is off by the factor $C$.

</details>

**Q29 (single).** Why do minimizing $\mathrm{KL}(q\Vert p_\theta)$ and minimizing the soft-target cross-entropy $H(q,p_\theta)$ give the same gradients in $\theta$?

- (A) Because KL is symmetric
- (B) Because both are zero at the optimum
- (C) They do not give the same gradients
- (D) Because $\mathrm{KL}(q\Vert p)=H(q,p)-H(q)$ and $H(q)$ does not depend on $\theta$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: KL is not symmetric.
- (B) Wrong: the cross-entropy is not zero at the optimum (it equals $H(q)$).
- (C) Wrong.
- (D) Right: Section 8.3 checked $\mathrm{CE}-H=\mathrm{KL}$ numerically.

</details>

**Q30 (multiple — select all that apply).** In knowledge distillation with temperature $T$, which are true?

- (A) Both teacher and student logits are divided by $T$ before the softmax
- (B) The KL term is multiplied by $T^2$ to keep its gradient scale comparable across temperatures
- (C) Larger $T$ makes the soft targets more uniform, exposing relative probabilities of wrong classes
- (D) The teacher's forward pass should run under `torch.no_grad()` and in eval mode
- (E) Distillation requires the student to have the same architecture as the teacher

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: soft-target gradients scale as $1/T^2$.
- (C) Right: the "dark knowledge".
- (D) Right: the teacher is fixed.
- (E) Wrong: the point is usually a smaller student (Exercise 8.14 used 8 hidden units versus 256).

</details>

**Q31 (single).** `nn.TripletMarginLoss(margin=1.0)` for one triplet with $d(a,p)=0.4$ and $d(a,n)=1.2$ returns:

- (A) 0
- (B) 0.2
- (C) 0.8
- (D) 1.8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

$\max(0,0.4-1.2+1.0)=0.2$ (ignoring the tiny `eps` inside the distance).

- (A) Wrong: the negative is not yet a full margin farther than the positive.
- (B) Right.
- (C) Wrong: forgets the margin.
- (D) Wrong: adds the distances.

</details>

**Q32 (multiple — select all that apply).** `nn.MarginRankingLoss(margin=0.1, reduction="none")` with $x_1=(0.9,0.2,0.5)$, $x_2=(0.1,0.8,0.5)$, $y=(1,-1,1)$. Which statements are true?

- (A) The first pair has loss 0
- (B) The second pair has loss 0
- (C) The third pair has loss 0.1
- (D) The second pair has loss 0.7
- (E) The formula is $\max(0,-y(x_1-x_2)+m)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: $\max(0,-(0.8)+0.1)=0$.
- (B) Right: $y=-1$: $\max(0,(0.2-0.8)+0.1)=\max(0,-0.5)=0$.
- (C) Right: tie, $\max(0,0+0.1)=0.1$ (Section 8.3 printed `[0.0, 0.0, 0.1]`).
- (D) Wrong: with $y=-1$ the pair is already correctly ordered.
- (E) Right.

</details>

**Q33 (single).** `nn.CosineEmbeddingLoss()` for $x_1=(1,0)$, $x_2=(0,1)$ and $y=1$ returns:

- (A) 0
- (B) 0.5
- (C) 2
- (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

For $y=1$ the loss is $1-\cos\theta$; orthogonal vectors have $\cos=0$, so the loss is 1 (verified).

- (A) Wrong: that would need parallel vectors.
- (B) Wrong.
- (C) Wrong: that would need antiparallel vectors.
- (D) Right.

</details>

**Q34 (multiple — select all that apply).** Which practices are sound when writing a custom loss?

- (A) Build it from stable primitives (`log_softmax`, `logsumexp`, `logsigmoid`, `log1p`)
- (B) Check its gradient with `torch.autograd.gradcheck` in float64
- (C) Use `.item()` inside the loss to convert intermediate values for clarity
- (D) Return detached components for logging alongside the total
- (E) Wrap it in an `nn.Module` when it has hyperparameters or buffers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right.
- (B) Right: Section 8.3 did this for the energy-force loss.
- (C) Wrong: `.item()` produces a Python number and cuts the graph.
- (D) Right.
- (E) Right.

</details>

**Q35 (single).** In the energy-plus-force loss of Section 8.3, why is the energy error divided by the number of atoms?

- (A) Because total energy is extensive: without normalization, large structures would dominate the energy term
- (B) To make the loss dimensionless
- (C) Because forces are already per atom and the two must have the same units
- (D) To make gradcheck pass

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: per-atom errors put small and large systems on an equal footing.
- (B) Wrong: per-atom energy still has energy units.
- (C) Wrong: forces have units of energy/length; the weight $w_F$ handles the relative scale.
- (D) Wrong: gradcheck would pass either way.

</details>

---

## Part D — Gradient descent and SGD (Q36–Q43)

**Q36 (single).** For $\mathcal{L}=\tfrac12\theta^\top A\theta$ with eigenvalues $1$ and $10$, gradient descent converges if and only if the learning rate satisfies:

- (A) $\eta<1$
- (B) $\eta<2$
- (C) $\eta<0.1$
- (D) $\eta<0.2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Convergence requires $|1-\eta\lambda_i|<1$ for every $i$, i.e. $\eta<2/\lambda_\text{max}=0.2$.

- (A) Wrong: $\eta=0.5$ gives $|1-5|=4$ along the stiff direction.
- (B) Wrong: that is $2/\lambda_\text{min}$.
- (C) Wrong: that is $1/\lambda_\text{max}$, sufficient but not necessary.
- (D) Right.

</details>

**Q37 (multiple — select all that apply).** In the same problem with the optimal fixed step $\eta=2/(\lambda_\text{min}+\lambda_\text{max})=2/11$, which are true?

- (A) Both error components shrink by the factor $9/11$ in magnitude each step
- (B) The component along the stiff direction alternates in sign
- (C) After 30 steps the error has shrunk by about $2.4\times10^{-3}$
- (D) The rate is $(\kappa-1)/(\kappa+1)$ with $\kappa=10$
- (E) Larger condition numbers give faster convergence

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: $1-\eta\cdot1=9/11$ and $1-\eta\cdot10=-9/11$.
- (B) Right: step 1 printed $(0.818,-0.818)$.
- (C) Right: $(9/11)^{30}=2.43\times10^{-3}$.
- (D) Right.
- (E) Wrong: the rate approaches 1 as $\kappa$ grows; ill-conditioning slows descent.

</details>

**Q38 (single).** Which line correctly performs one manual SGD step on parameter `p`?

- (A) `p = p - lr * p.grad`
- (B) `with torch.no_grad(): p -= lr * p.grad`
- (C) `p.data = lr * p.grad`
- (D) `p.grad -= lr * p`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: rebinds the local name to a new non-leaf tensor; the model's parameter is unchanged.
- (B) Right: in-place update without recording history.
- (C) Wrong: replaces the weights by the scaled gradient.
- (D) Wrong: modifies the gradient, not the parameter.

</details>

**Q39 (multiple — select all that apply).** Which are properties of stochastic (minibatch) gradients?

- (A) They are unbiased estimates of the full gradient when batches are sampled uniformly
- (B) Their variance decreases roughly as $1/|B|$
- (C) The noise prevents convergence to the exact minimum at a fixed learning rate
- (D) They are always smaller in norm than the full gradient
- (E) Each step is much cheaper than a full-batch step

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right.
- (C) Right: hence learning-rate decay.
- (D) Wrong: noise usually makes them *larger* in norm.
- (E) Right.

</details>

**Q40 (single).** What does `torch.optim.SGD(params, lr=0.1)` execute for each parameter in `step()` (no momentum, no weight decay)?

- (A) `p.add_(p.grad, alpha=-0.1)`
- (B) `p.mul_(0.9)`
- (C) `p.grad.zero_()`
- (D) `p.copy_(p.grad)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: Section 8.4 matched it bit for bit.
- (B) Wrong: that would be decay without the gradient.
- (C) Wrong: zeroing is `zero_grad`, a separate call.
- (D) Wrong.

</details>

**Q41 (single).** What is the default learning rate of `torch.optim.SGD` in PyTorch 2.x?

- (A) There is none; `lr` is required
- (B) `1e-2`
- (C) `1e-3`
- (D) `0.1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Recent PyTorch 2.x releases give SGD a default `lr=1e-3` (verified). Older versions required it. In any case, always set it explicitly: SGD's learning rate is problem-specific.

- (A) Wrong for current versions.
- (B) Wrong: that is RMSprop's and Adagrad's default.
- (C) Right.
- (D) Wrong.

</details>

**Q42 (multiple — select all that apply).** You call `opt.step()` on an SGD-with-momentum optimizer before any `backward()` has run. What happens?

- (A) Nothing changes, because parameters whose `.grad` is `None` are skipped
- (B) No momentum state is created for those parameters
- (C) An error is raised
- (D) The parameters are set to zero
- (E) The same holds for frozen parameters that never receive gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right (verified: values stayed at 1).
- (B) Right: `len(opt.state)` was 0.
- (C) Wrong.
- (D) Wrong.
- (E) Right: this is why frozen parameters in an optimizer are harmless.

</details>

**Q43 (single).** The loss explodes to `nan` within the first 10 steps of a new training run. What should you try first?

- (A) Add more layers
- (B) Increase the batch size tenfold
- (C) Switch off `zero_grad`
- (D) Divide the learning rate by 10

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: unrelated to an immediate divergence.
- (B) Wrong: reduces noise but not the curvature limit.
- (C) Wrong: that makes it worse by accumulating gradients.
- (D) Right: the most common cause is $\eta>2/\lambda_\text{max}$. If a smaller rate does not help, look for data or loss bugs ([Chapter 12](../chapters/12-debugging-profiling.md)).

</details>

---

## Part E — Momentum and Nesterov (Q44–Q51)

**Q44 (single).** In PyTorch's SGD with `momentum=μ`, `dampening=0`, what is the momentum buffer after the first step?

- (A) Zero
- (B) $(1-\mu)\,g_1$
- (C) $\mu\,g_1$
- (D) $g_1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: PyTorch initializes the buffer with the first gradient, not with zeros.
- (B) Wrong: that would be an exponential average starting from zero (and dampening is not applied at the first step anyway).
- (C) Wrong.
- (D) Right: `buf = g.clone()` at the first step, then `buf = μ buf + (1-τ) g`.

</details>

**Q45 (multiple — select all that apply).** Which statements about heavy-ball momentum are true?

- (A) Along a consistent gradient direction the effective step is about $\eta/(1-\mu)$
- (B) Oscillating components across a narrow valley partly cancel in the buffer
- (C) On a quadratic, optimally tuned momentum improves the rate from $(\kappa-1)/(\kappa+1)$ to $(\sqrt\kappa-1)/(\sqrt\kappa+1)$
- (D) Switching from plain SGD to momentum 0.9 at the same learning rate leaves the effective step size unchanged
- (E) Momentum buffers are stored in `optimizer.state`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the geometric series $1+\mu+\mu^2+\dots$.
- (B) Right.
- (C) Right: Polyak (1964); Section 8.5 showed the effect for $\kappa=100$ and $1000$.
- (D) Wrong: the effective step grows tenfold; retune.
- (E) Right: under the key `momentum_buffer`.

</details>

**Q46 (single).** What does `torch.optim.SGD(params, lr=0.1, nesterov=True)` (momentum left at its default 0) do?

- (A) Runs Nesterov momentum with $\mu=0.9$
- (B) Silently runs plain SGD
- (C) Runs Nesterov with $\mu=0.5$
- (D) Raises `ValueError: Nesterov momentum requires a momentum and zero dampening`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: there is no default momentum of 0.9.
- (B) Wrong: PyTorch validates the combination.
- (C) Wrong.
- (D) Right (verified).

</details>

**Q47 (multiple — select all that apply).** How does PyTorch implement `nesterov=True`?

- (A) It evaluates the gradient at a look-ahead point by temporarily moving the parameters
- (B) It uses the update direction $g_t+\mu\,b_t$ instead of $b_t$
- (C) It only needs the gradient at the current parameters
- (D) It requires `dampening=0`
- (E) It requires a closure

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: that is the textbook formulation; PyTorch uses an algebraically rearranged one.
- (B) Right: as in `MySGD` in Section 8.5, which matched PyTorch to $10^{-7}$.
- (C) Right: hence no closure is needed.
- (D) Right.
- (E) Wrong.

</details>

**Q48 (single).** Exercise 8.6 compares PyTorch's momentum ($b\leftarrow\mu b+g$, $\theta\leftarrow\theta-\eta b$) with the "physics" form ($v\leftarrow\mu v-\eta g$, $\theta\leftarrow\theta+v$). What happens right after the learning rate is divided by 10?

- (A) PyTorch's step shrinks tenfold immediately; the physics form keeps its old velocity, which decays only at rate $\mu$
- (B) Both forms behave identically
- (C) The physics form's step shrinks immediately; PyTorch's decays slowly
- (D) Both diverge

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: in the printout PyTorch's trajectory went $2.43\to2.30$ while the physics form went $2.43\to1.35$.
- (B) Wrong: they coincide only for a constant learning rate.
- (C) Wrong: the reverse.
- (D) Wrong.

</details>

**Q49 (multiple — select all that apply).** With `weight_decay=λ` in `torch.optim.SGD`, which are true?

- (A) $\lambda\theta$ is added to the gradient before the momentum update
- (B) For SGD this is equivalent to adding $\tfrac\lambda2\|\theta\|^2$ to the loss
- (C) It is applied to all parameters in the group, including biases, unless you use parameter groups
- (D) It is identical to decoupled weight decay even when momentum is used
- (E) It increases the optimizer's memory use

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right.
- (B) Right: the gradient of $\tfrac\lambda2\|\theta\|^2$ is $\lambda\theta$.
- (C) Right: hence the no-decay groups of Section 8.8.
- (D) Wrong: without momentum, $\theta-\eta(g+\lambda\theta)=\theta(1-\eta\lambda)-\eta g$ is exactly decoupled decay; with momentum the $\lambda\theta$ term is accumulated into the buffer and the two differ (and for adaptive methods they differ even more, Section 8.6).
- (E) Wrong: no extra state is needed.

</details>

**Q50 (single).** In Section 8.5, for $\kappa=1000$ and 100 steps, which statement matches the printed results?

- (A) Gradient descent converged to $10^{-9}$
- (B) Momentum diverged
- (C) Gradient descent barely moved along the flat direction (error 1.16 from 1.41), while momentum had reduced the error to about 0.35
- (D) Both reached machine precision

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that was $\kappa=10$.
- (B) Wrong.
- (C) Right: GD contracts at $0.998$ per step along the flat direction; momentum at about $0.94$.
- (D) Wrong: only $\kappa=10$ with momentum reached exactly zero.

</details>

**Q51 (multiple — select all that apply).** You resume training from a checkpoint that contains only the model's `state_dict`, using SGD with momentum. Which are likely?

- (A) The momentum buffers restart from the first new gradient
- (B) A visible jump or spike in the loss curve right after resuming
- (C) An error because the optimizer state is missing
- (D) Different results from an uninterrupted run
- (E) Identical results, because momentum does not affect the trajectory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the new optimizer has empty state.
- (B) Right: a typical symptom.
- (C) Wrong: nothing checks for it.
- (D) Right: Exercise 8.10 shows that bitwise reproduction needs the optimizer and scheduler states.
- (E) Wrong.

</details>

---

## Part F — Adaptive methods (Q52–Q63)

**Q52 (single).** Why does Adam divide $m_t$ by $1-\beta_1^t$?

- (A) To correct the bias towards zero of an exponential average initialized at zero
- (B) To make the learning rate decay over time
- (C) To normalize the gradient to unit length
- (D) To implement weight decay

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: $\mathbb{E}[m_t]=(1-\beta_1^t)\mathbb{E}[g]$ for stationary gradients.
- (B) Wrong: the correction tends to 1; it does not decay the rate.
- (C) Wrong: that is the role of the division by $\sqrt{\hat v}$, approximately.
- (D) Wrong.

</details>

**Q53 (multiple — select all that apply).** A fresh `torch.optim.Adam([w], lr=0.1)` performs its first step on a scalar `w=1.0`. Which are true?

- (A) With gradient $10^{-3}$, `w` becomes about $0.9$
- (B) With gradient $10^{3}$, `w` becomes about $0.9$
- (C) The first step has magnitude close to `lr` regardless of the gradient's scale
- (D) The first step is proportional to the gradient's magnitude
- (E) Without bias correction, the first step would be much larger than `lr`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

At $t=1$, $\hat m=g$ and $\hat v=g^2$, so the step is $\eta\,g/(|g|+\epsilon)\approx\eta\,\mathrm{sign}(g)$.

- (A) Right (verified: 0.900001).
- (B) Right (verified: 0.9).
- (C) Right.
- (D) Wrong: that describes SGD.
- (E) Right: $m_1/\sqrt{v_1}=(1-\beta_1)g/(\sqrt{1-\beta_2}|g|)=0.1/0.0316\approx3.2$ times larger.

</details>

**Q54 (single).** What are the defaults of `torch.optim.Adam`?

- (A) `lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0`
- (B) `lr=1e-2, betas=(0.9, 0.99), eps=1e-6, weight_decay=0`
- (C) `lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01`
- (D) `lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right (verified).
- (B) Wrong: those are not Adam's defaults.
- (C) Wrong: that is AdamW (default `weight_decay=0.01`).
- (D) Wrong: these are popular settings for large language models, not defaults.

</details>

**Q55 (multiple — select all that apply).** Which statements about `Adam(weight_decay=λ)` versus `AdamW(weight_decay=λ)` are correct?

- (A) `Adam` adds $\lambda\theta$ to the gradient, which is then divided by $\sqrt{\hat v}$
- (B) `AdamW` multiplies the parameters by $1-\eta\lambda$, independently of the gradient statistics
- (C) Under `Adam`'s L2, coordinates with large gradients are barely regularized
- (D) In Section 8.6, `AdamW` shrank both coordinates by about $(1-\eta\lambda)^{300}\approx0.22$
- (E) They are identical when $\beta_2=0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: decoupled decay (Loshchilov and Hutter, 2019).
- (C) Right: the printed Adam+L2 weights were $(1.142, 0.002)$.
- (D) Right: $(0.218, 0.202)$ against the predicted $0.222$.
- (E) Wrong: with $\beta_2=0$, Adam+L2 still divides the decay term by $|g+\lambda\theta|$.

</details>

**Q56 (single).** How much optimizer state does Adam keep compared with the number of model parameters $P$ (ignoring step counters)?

- (A) None
- (B) $P$
- (C) $P^2$
- (D) $2P$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: that is plain SGD.
- (B) Wrong: that is SGD with momentum, or Lion.
- (C) Wrong: that would be a full preconditioner matrix.
- (D) Right: $m$ and $v$, one each per parameter.

</details>

**Q57 (multiple — select all that apply).** Which are true of RMSprop and Adagrad as implemented in `torch.optim`?

- (A) Adagrad accumulates $\sum g^2$, so its effective step size decays forever
- (B) RMSprop uses an exponential average of $g^2$ with default `alpha=0.99`
- (C) Both use per-coordinate scaling
- (D) Adagrad's default `eps` is `1e-10`
- (E) RMSprop applies bias correction by default

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right (verified default).
- (C) Right.
- (D) Right (verified).
- (E) Wrong: RMSprop has no bias correction; that is part of Adam.

</details>

**Q58 (single).** Exercise 8.13 multiplies the loss by $10^{-6}$ and observes that Adam's trajectory changes (difference $5\times10^{-3}$). Why?

- (A) Adam is not scale invariant at all
- (B) Bias correction fails for small gradients
- (C) The learning rate is rescaled automatically
- (D) The gradients become so small that $\epsilon=10^{-8}$ is no longer negligible against $\sqrt{\hat v}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: scaling by 1000 changed the trajectory by only $2\times10^{-8}$.
- (B) Wrong: bias correction is scale-free.
- (C) Wrong.
- (D) Right: the step $\hat m/(\sqrt{\hat v}+\epsilon)$ shrinks when $\sqrt{\hat v}\sim\epsilon$.

</details>

**Q59 (multiple — select all that apply).** AMSGrad (`Adam(amsgrad=True)`) in PyTorch:

- (A) Keeps a running maximum of the second-moment estimate
- (B) Ensures the per-coordinate effective learning rate never increases
- (C) Takes the maximum of the *uncorrected* $v_t$ and divides by $1-\beta_2^t$ afterwards
- (D) Uses an additional state tensor per parameter
- (E) Removes the need for $\epsilon$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: Reddi et al. (2018), the fix for a convergence counterexample.
- (C) Right: Exercise 8.7 matched PyTorch with exactly this.
- (D) Right: `max_exp_avg_sq`.
- (E) Wrong.

</details>

**Q60 (single).** With AdamW, a typical `weight_decay` value is $0.01$–$0.1$, much larger than the $10^{-4}$ common for SGD. Why?

- (A) PyTorch's AdamW multiplies the decay by the learning rate ($\theta\leftarrow\theta(1-\eta\lambda)$), and Adam learning rates are small
- (B) AdamW ignores weight decay for most parameters
- (C) Adam gradients are larger
- (D) The values are interchangeable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: with $\eta=10^{-3}$ and $\lambda=0.1$, the per-step shrink is $10^{-4}$.
- (B) Wrong.
- (C) Wrong: Adam's step magnitude is about $\eta$ whatever the gradient scale.
- (D) Wrong.

</details>

**Q61 (multiple — select all that apply).** Which reasons explain why Adam's learning rate can be read as "maximum change per step of each weight"?

- (A) $|\hat m/\sqrt{\hat v}|$ is roughly bounded by 1 in each coordinate
- (B) Adam clips the gradient to norm 1
- (C) The first step is approximately $\eta\,\mathrm{sign}(g)$
- (D) Adam normalizes the parameters
- (E) The ratio is at most about 1 when the gradient's sign is consistent and smaller when it is noisy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Right: in typical conditions $|\hat m|\lesssim\sqrt{\hat v}$, since the square of an average is at most the average of squares (Jensen); Kingma and Ba give the exact bounds.
- (B) Wrong: Adam does no clipping.
- (C) Right: Q53.
- (D) Wrong.
- (E) Right: noisy gradients make $|\hat m|\ll\sqrt{\hat v}$.

</details>

**Q62 (single).** Which optimizer is designed for sparse gradients from `nn.Embedding(sparse=True)`?

- (A) `SparseAdam`
- (B) `Adagrad`
- (C) `LBFGS`
- (D) `Rprop`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right.
- (B) Wrong: Adagrad supports sparse gradients too, but `SparseAdam` is the Adam variant built specifically for them (it lazily updates only the rows present).
- (C) Wrong: full-batch, dense.
- (D) Wrong: full-batch sign-based method.

</details>

**Q63 (multiple — select all that apply).** When you write Adam from scratch as in Section 8.6, which are needed to match `torch.optim.Adam` to round-off?

- (A) A per-parameter `m` and `v` initialized to zeros of the parameter's shape
- (B) A global step counter used in both bias corrections
- (C) The update `p -= lr * m_hat / (sqrt(v_hat) + eps)`, with `eps` added after the square root
- (D) Running the update under `torch.no_grad()`
- (E) Adding `eps` inside the square root

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right (PyTorch keeps it per parameter, but they advance together).
- (C) Right: PyTorch adds `eps` to $\sqrt{\hat v}$.
- (D) Right.
- (E) Wrong: that is a different (also used) variant, which would not match.

</details>

---

## Part G — Inside torch.optim.Optimizer (Q64–Q71)

**Q64 (single).** In `opt.state_dict()`, how are parameters identified?

- (A) By their names in the model
- (B) By `id(param)`
- (C) By integer indices in the order they appear across `param_groups`
- (D) By their shapes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: optimizers do not know parameter names.
- (B) Wrong: object ids change between processes; that is precisely why indices are used.
- (C) Right: Section 8.7 printed `[0, 1, 2, 3]`.
- (D) Wrong.

</details>

**Q65 (multiple — select all that apply).** Which statements about `Optimizer` internals are true?

- (A) Keyword arguments to the constructor become `defaults` used by every group that does not override them
- (B) `opt.state` is keyed by the parameter tensor
- (C) After one AdamW step, the state of a parameter holds `exp_avg`, `exp_avg_sq` and `step`
- (D) The optimizer creates state for all parameters in its constructor
- (E) Loading an optimizer state dict requires the same parameter order as when it was saved

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: a `defaultdict(dict)`.
- (C) Right (printed).
- (D) Wrong: state is created lazily at the first `step` (printed `state before step: 0`).
- (E) Right: indices are positional.

</details>

**Q66 (single).** What does `torch.optim.SGD([torch.ones(2, requires_grad=True) * 2], lr=0.1)` do?

- (A) Works normally
- (B) Raises `ValueError: can't optimize a non-leaf Tensor`
- (C) Optimizes the leaf behind the product
- (D) Raises `TypeError` because a list was passed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: optimizers update tensors in place, which must be leaves.
- (B) Right (verified).
- (C) Wrong: the optimizer never looks through the graph.
- (D) Wrong: lists are the normal input.

</details>

**Q67 (multiple — select all that apply).** A custom optimizer that subclasses `torch.optim.Optimizer` correctly should:

- (A) Pass a `defaults` dict to `super().__init__(params, defaults)`
- (B) Decorate `step` with `@torch.no_grad()`
- (C) Create per-parameter state lazily with `zeros_like(p)` inside `step`
- (D) Evaluate an optional closure under `torch.enable_grad()`
- (E) Override `zero_grad` and `state_dict`, which the base class does not provide

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: the state then lives on the parameter's device and dtype.
- (D) Right: the closure must be able to call `backward`.
- (E) Wrong: the base class provides them; that is the benefit of subclassing.

</details>

**Q68 (single).** Lion's update uses `sign(β1 m + (1 - β1) g)`. In Section 8.7 the loss stalled at about $8\times10^{-3}$. Why?

- (A) Every coordinate moves by $\pm\eta$ even near the optimum, so it hovers within about $\eta$ of it unless the learning rate decays
- (B) Lion cannot fit linear models
- (C) The momentum buffer overflowed
- (D) Weight decay pulled the weights to zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: a sign-based method has no natural slowdown; schedules matter for it.
- (B) Wrong.
- (C) Wrong.
- (D) Wrong: weight decay was 0 in that run.

</details>

**Q69 (multiple — select all that apply).** About `foreach` and `fused` implementations, which are true?

- (A) They compute the same mathematical update as the for-loop implementation
- (B) `foreach` applies each operation to a list of tensors with multi-tensor kernels
- (C) `fused` performs the whole update in one kernel on supported devices
- (D) They can differ in the last bits from the for-loop path
- (E) They change the algorithm's hyperparameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right: different operation orders round differently.
- (E) Wrong.

</details>

**Q70 (single).** Which object must a closure passed to `opt.step(closure)` return?

- (A) The gradient tensor
- (B) `None`
- (C) The model output
- (D) The loss, after having zeroed gradients and called `backward()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong: L-BFGS needs the loss value.
- (C) Wrong.
- (D) Right: L-BFGS and SAM re-evaluate the loss through it.

</details>

**Q71 (multiple — select all that apply).** Exercise 8.12's SAM optimizer constructs its base optimizer as `base_optimizer_cls(self.param_groups, **kwargs)`. Which consequences follow?

- (A) SAM and the base optimizer share the same param-group dictionaries
- (B) An LR scheduler attached to SAM also changes the base optimizer's learning rate
- (C) The closure is evaluated twice per step
- (D) SAM costs about the same as one SGD step
- (E) The perturbation is stored in `self.state` so it can be undone exactly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: because the dictionaries are shared.
- (C) Right.
- (D) Wrong: two forward-backward passes per step, about twice the cost.
- (E) Right.

</details>

---

## Part H — Parameter groups (Q72–Q78)

**Q72 (single).** Under the standard rule "decay tensors with `ndim >= 2`", which parameter receives weight decay?

- (A) A LayerNorm weight
- (B) An Embedding weight
- (C) A Linear bias
- (D) A BatchNorm bias

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: 1-D, no decay.
- (B) Right: a 2-D matrix.
- (C) Wrong: 1-D.
- (D) Wrong: 1-D.

</details>

**Q73 (multiple — select all that apply).** For the model `Embedding(100, 32), LayerNorm(32), Linear(32, 64), GELU, Linear(64, 10)` split by `ndim`, which are correct?

- (A) The decay group has 3 tensors
- (B) The no-decay group has 4 tensors
- (C) The decay group holds $3200+2048+640=5888$ parameters
- (D) The no-decay group holds $32+32+64+10=138$ parameters
- (E) The `lr` of both groups is the optimizer default unless specified

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.**

- (A) Right: embedding weight and two linear weights.
- (B) Right: LayerNorm weight and bias and two linear biases.
- (C) Right (printed 5888).
- (D) Right (printed 138).
- (E) Right: both printed `lr=0.0003`.

</details>

**Q74 (single).** `opt.add_param_group({"params": head.parameters()})` is called for a `head` already in the optimizer. What happens?

- (A) The head gets two learning rates
- (B) `ValueError: some parameters appear in more than one parameter group`
- (C) The call is ignored
- (D) The previous group is replaced

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: PyTorch forbids it.
- (B) Right (printed in Section 8.8).
- (C) Wrong.
- (D) Wrong.

</details>

**Q75 (multiple — select all that apply).** Which are valid uses of parameter groups?

- (A) A smaller learning rate for a pretrained backbone than for a new head
- (B) Layer-wise learning-rate decay $\eta\gamma^{L-\ell}$
- (C) Disabling weight decay for biases and normalization parameters
- (D) Adding newly unfrozen parameters mid-training with `add_param_group`
- (E) Giving each group a different loss function

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: Exercise 8.9.
- (C) Right.
- (D) Right.
- (E) Wrong: losses are computed outside the optimizer.

</details>

**Q76 (single).** A param group dict contains an extra key `"name": "head"`. What does PyTorch do with it?

- (A) Keeps it in the group, so it can be used for logging
- (B) Raises an error
- (C) Uses it as the learning-rate schedule name
- (D) Deletes it silently

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: Exercise 8.9 printed the names back.
- (B) Wrong: extra keys are allowed.
- (C) Wrong.
- (D) Wrong.

</details>

**Q77 (multiple — select all that apply).** Which checks catch common param-group mistakes?

- (A) `sum(len(g["params"]) for g in opt.param_groups) == sum(p.requires_grad for p in model.parameters())`
- (B) Printing the number of parameters and the hyperparameters per group
- (C) Calling `model.parameters()` once and reusing the generator for every group
- (D) Comparing the set of parameter ids in the groups with the set of the model's trainable parameter ids
- (E) Checking that no group is empty

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: detects parameters that were forgotten or duplicated in count.
- (B) Right.
- (C) Wrong: that is a mistake, not a check (the generator is exhausted after the first group).
- (D) Right: a stricter version of (A).
- (E) Right: empty groups usually reveal a filtering bug.

</details>

**Q78 (single).** What does writing `for g in opt.param_groups: g["lr"] *= 0.5` do?

- (A) Halves the learning rate of every group from the next `step()` on
- (B) Nothing; the learning rate is read only at construction
- (C) Halves the learning rate permanently even if a scheduler is attached
- (D) Raises an error because `param_groups` is immutable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: this is all schedulers do (Section 8.8).
- (B) Wrong: `step` reads `group["lr"]` each time.
- (C) Wrong: a scheduler recomputes the value from its own state at its next step and may overwrite it.
- (D) Wrong.

</details>

---

## Part I — Learning-rate schedulers (Q79–Q88)

**Q79 (single).** In a per-iteration loop, what is the correct order of calls?

- (A) `scheduler.step(); optimizer.step(); loss.backward(); optimizer.zero_grad()`
- (B) `loss.backward(); scheduler.step(); optimizer.step(); optimizer.zero_grad()`
- (C) `optimizer.zero_grad(); scheduler.step(); loss.backward(); optimizer.step()`
- (D) `optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: steps the scheduler before the optimizer and zeroes gradients after the step.
- (B) Wrong: the scheduler steps before the optimizer (PyTorch warns "Detected call of `lr_scheduler.step()` before `optimizer.step()`").
- (C) Wrong: the scheduler again steps before the optimizer, which skips the first value of the schedule.
- (D) Right.

</details>

**Q80 (single).** `StepLR(opt, step_size=3, gamma=0.1)` with initial lr 0.1, stepped once per epoch. What is the lr used in epochs 0 to 7?

- (A) `0.1, 0.1, 0.01, 0.01, 0.001, 0.001, 0.0001, 0.0001`
- (B) `0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.001, 0.001`
- (C) `0.1, 0.01, 0.001, ...`
- (D) `0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.01`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

$\eta_0\gamma^{\lfloor t/3\rfloor}$ (verified).

- (A) Wrong: that is step size 2.
- (B) Right.
- (C) Wrong: that is `ExponentialLR(0.1)`.
- (D) Wrong: that is step size 4.

</details>

**Q81 (multiple — select all that apply).** `CosineAnnealingLR(opt, T_max=4)` with base lr 1 is stepped 8 times. Which values appear?

- (A) 1.0 at step 0
- (B) 0.5 at step 2
- (C) 0.0 at step 4
- (D) 0.5 again at step 6, because the schedule rises after `T_max`
- (E) 0.0 at every step after 4

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

Verified sequence: `1.0, 0.854, 0.5, 0.146, 0.0, 0.146, 0.5, 0.854, 1.0`.

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right: cosine annealing is periodic; this is why `T_max` must match the number of times you step.
- (E) Wrong.

</details>

**Q82 (single).** `LinearLR(opt)` with default arguments and base lr 0.3: what is the learning rate at steps 0 and 5?

- (A) 0.3 and 0.3
- (B) 0.1 and 0.3
- (C) 0.0 and 0.3
- (D) 0.03 and 0.3

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Defaults: `start_factor=1/3`, `end_factor=1.0`, `total_iters=5`; sequence `0.1, 0.14, 0.18, 0.22, 0.26, 0.3` (verified).

- (A) Wrong: ignores the warm-up.
- (B) Right.
- (C) Wrong: the start factor is not 0.
- (D) Wrong.

</details>

**Q83 (multiple — select all that apply).** About `OneCycleLR(opt, max_lr=1.0, total_steps=20)` with SGD momentum, which are true?

- (A) It starts at `max_lr/25 = 0.04`
- (B) It peaks at `max_lr` after about 30 % of the steps
- (C) Momentum is cycled inversely to the learning rate, between 0.85 and 0.95
- (D) It must be stepped once per epoch
- (E) It ends far below the starting learning rate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right (printed 0.04).
- (B) Right: `pct_start=0.3`.
- (C) Right (printed 0.95 down to 0.86 and back).
- (D) Wrong: it is stepped once per batch for `total_steps` batches.
- (E) Right: `max_lr/(25*1e4)`.

</details>

**Q84 (single).** In Section 8.9, `ReduceLROnPlateau(factor=0.5, patience=2)` saw validation losses `1.0, 0.8, 0.79, 0.79, 0.80, 0.81, ...`. In which epoch was the learning rate first halved?

- (A) Epoch 3
- (B) Epoch 4
- (C) Epoch 6
- (D) Epoch 5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

The best value 0.79 was set at epoch 2; epochs 3, 4 and 5 did not improve on it (an equal value does not count, given the relative threshold). After the third bad epoch the count exceeds `patience=2`, so the learning rate drops at epoch 5.

- (A) Wrong: only one bad epoch so far.
- (B) Wrong: two bad epochs equals, but does not exceed, the patience.
- (C) Wrong.
- (D) Right.

</details>

**Q85 (multiple — select all that apply).** Which are true about schedulers in PyTorch?

- (A) `scheduler.get_last_lr()` returns a list, one value per param group
- (B) Schedulers have `state_dict()` and `load_state_dict()` and must be checkpointed
- (C) `ReduceLROnPlateau.step` takes the monitored metric as an argument
- (D) `LambdaLR` multiplies the *initial* learning rate by the function's value
- (E) Two schedulers on the same optimizer should be composed with `SequentialLR` or `ChainedScheduler` rather than stepped independently

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.**

- (A) Right.
- (B) Right: Exercise 8.10.
- (C) Right.
- (D) Right: $\eta_0\cdot f(t)$.
- (E) Right.

</details>

**Q86 (single).** In the Noam schedule $d^{-1/2}\min(t^{-1/2},tw^{-3/2})$ with $d=512$, $w=4000$, where is the peak?

- (A) At $t=1$
- (B) At $t=d=512$
- (C) There is no peak; it decays monotonically
- (D) At $t=w=4000$, with value $(dw)^{-1/2}\approx6.99\times10^{-4}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the warm-up starts at $1.75\times10^{-7}$.
- (B) Wrong.
- (C) Wrong.
- (D) Right: the two terms are equal at $t=w$ (Exercise 8.8 printed 6.988e-04).

</details>

**Q87 (multiple — select all that apply).** Why is a learning-rate warm-up commonly used for transformers with Adam?

- (A) Adam's second-moment estimate is unreliable in the first steps
- (B) Large early updates can push the model into a bad region from which it does not recover
- (C) Warm-up reduces the memory used by Adam
- (D) Large-batch training is more sensitive to the early learning rate
- (E) Warm-up is required for bias correction to work

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: Liu et al. (2020) analysed this variance.
- (B) Right.
- (C) Wrong.
- (D) Right.
- (E) Wrong: bias correction works without it.

</details>

**Q88 (single).** In Section 8.9, `SequentialLR(LinearLR → CosineAnnealingLR)` and a single `LambdaLR` implementing the same warm-up-plus-cosine produced:

- (A) Different schedules, because SequentialLR restarts the cosine
- (B) A warning about chaining
- (C) The same learning rates up to about $10^{-19}$
- (D) The same values only during warm-up

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong.
- (B) Wrong.
- (C) Right: maximum difference 5.4e-19.
- (D) Wrong: they agreed everywhere.

</details>

---

## Part J — Gradient clipping (Q89–Q95)

**Q89 (single).** What does `torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)` return?

- (A) `None`
- (B) The total norm after clipping
- (C) The total gradient norm *before* clipping, as a tensor
- (D) The list of clipped gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong.
- (B) Wrong: after clipping it would be at most `max_norm`.
- (C) Right: Section 8.10 printed 136.954, equal to the manual norm before clipping. Log it.
- (D) Wrong: gradients are modified in place.

</details>

**Q90 (multiple — select all that apply).** Which are true of clipping by global norm?

- (A) It preserves the direction of the full gradient
- (B) It rescales all gradients by `max_norm / (total_norm + 1e-6)` when the total exceeds `max_norm`
- (C) It leaves gradients untouched when the total norm is below `max_norm`
- (D) It clamps each component to `[-max_norm, max_norm]`
- (E) The total norm equals the norm of the vector of per-tensor norms

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: cosine 1.000000 in Section 8.10.
- (B) Right.
- (C) Right.
- (D) Wrong: that is `clip_grad_value_`, which changes the direction.
- (E) Right: Exercise 8.11 uses this identity.

</details>

**Q91 (single).** Where should clipping go in a training step?

- (A) Before `loss.backward()`
- (B) After `optimizer.step()`
- (C) Before `optimizer.zero_grad()`
- (D) After `loss.backward()` and before `optimizer.step()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: there are no gradients yet.
- (B) Wrong: the step has already used the unclipped gradients.
- (C) Wrong: the order relative to zeroing is irrelevant if zeroing comes at the start of the step; what matters is between backward and step.
- (D) Right.

</details>

**Q92 (multiple — select all that apply).** Which statements about clipping in more complex setups are correct?

- (A) With `GradScaler`, call `scaler.unscale_(optimizer)` before clipping
- (B) With gradient accumulation, clip once after the last micro-batch
- (C) In sharded (FSDP) training, use the wrapper's own clipping so the norm includes all shards
- (D) Clipping should be applied separately to each micro-batch's gradient during accumulation
- (E) `error_if_nonfinite=True` raises if the total norm is NaN or infinite

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: otherwise you clip scaled gradients.
- (B) Right.
- (C) Right.
- (D) Wrong: the accumulated gradient is what the step uses.
- (E) Right: Section 8.10 showed the `RuntimeError`.

</details>

**Q93 (single).** The logged gradient norm exceeds `max_norm` in 95 % of steps. What does that most likely mean?

- (A) Clipping is working as a rare safety net
- (B) Clipping has become a hidden learning-rate cap; consider lowering the learning rate
- (C) The model has converged
- (D) The gradients are vanishing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a safety net is rarely active (0 % in Worked example 2).
- (B) Right: the optimizer is effectively normalized gradient descent.
- (C) Wrong.
- (D) Wrong: the opposite.

</details>

**Q94 (multiple — select all that apply).** `clip_grad_value_(params, clip_value=0.1)`:

- (A) Clamps every gradient component to $[-0.1, 0.1]$
- (B) Can change the direction of the gradient
- (C) Returns the total norm
- (D) Is usually preferred over norm clipping
- (E) Works in place

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: the maximum component printed was 0.1.
- (B) Right: large components are cut more than small ones.
- (C) Wrong: it returns `None`.
- (D) Wrong: norm clipping is the default choice.
- (E) Right.

</details>

**Q95 (single).** Exercise 8.11 computes the `inf`-norm version of clipping. What is the total norm in that case?

- (A) The sum of absolute values of all gradient entries
- (B) The largest absolute value among all gradient entries
- (C) The number of non-zero gradients
- (D) The square root of the sum of squares

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the 1-norm.
- (B) Right.
- (C) Wrong.
- (D) Wrong: that is the 2-norm.

</details>

---

## Part K — L-BFGS and closures (Q96–Q100)

**Q96 (single).** Why does `torch.optim.LBFGS.step` require a closure?

- (A) Because the line search must evaluate the loss and gradient several times per step
- (B) To compute gradients in float64
- (C) To zero gradients automatically
- (D) It does not; the closure is optional

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: Section 8.11 counted 21 evaluations.
- (B) Wrong: dtype is your choice.
- (C) Wrong: the closure itself must zero them.
- (D) Wrong: it is required.

</details>

**Q97 (multiple — select all that apply).** For which problems is L-BFGS a good choice?

- (A) Fitting four parameters of a damped oscillator to 200 data points
- (B) Training a large CNN with minibatches of noisy gradients
- (C) A small PINN with a fixed set of collocation points, after an Adam warm-start
- (D) The Rosenbrock function in two dimensions
- (E) Online learning from a data stream

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: Section 8.11.
- (B) Wrong: minibatch noise corrupts the curvature pairs.
- (C) Right: a common recipe in scientific ML.
- (D) Right: Worked example 1 reached $f\approx10^{-10}$.
- (E) Wrong: non-stationary, noisy.

</details>

**Q98 (single).** What happens with `torch.optim.LBFGS([{"params": [a]}, {"params": [b], "lr": 0.1}])`?

- (A) Two learning rates are used
- (B) The second group is ignored
- (C) `ValueError: LBFGS doesn't support per-parameter options (parameter groups)`
- (D) It works but disables the line search

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong.
- (B) Wrong.
- (C) Right (verified).
- (D) Wrong.

</details>

**Q99 (multiple — select all that apply).** Which practices make L-BFGS fits robust?

- (A) Using `line_search_fn="strong_wolfe"`
- (B) Using float64 for small scientific fits
- (C) Starting from a reasonable initial guess for multimodal objectives
- (D) Using a large `history_size` to save memory
- (E) Zeroing gradients inside the closure

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: guarantees sufficient decrease and curvature conditions.
- (B) Right.
- (C) Right: an oscillator fit has local minima at wrong frequencies.
- (D) Wrong: memory grows with `history_size`.
- (E) Right.

</details>

**Q100 (single).** In Section 8.11, both L-BFGS and Adam ended with a residual MSE of $3.84\times10^{-4}$, slightly below the noise variance $4\times10^{-4}$. Why is "slightly below" expected?

- (A) Because Adam overfits
- (B) Because the noise was not Gaussian
- (C) Because the four fitted parameters absorb a little of the noise, so the residual variance is about $\sigma^2(1-p/N)$
- (D) Because float64 rounding lowers the loss

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: both optimizers reached the same minimum; nothing specific to Adam.
- (B) Wrong: it was Gaussian.
- (C) Right: with $p=4$ parameters and $N=200$ points, the expected residual is about $0.98\,\sigma^2$, and sampling fluctuation adds a little more.
- (D) Wrong.

</details>

---

## Score guide

| Score | Level | What to do next |
|---|---|---|
| 90–100 | Mastery | Move on to [Chapter 9](../chapters/09-data-pipelines.md); attempt Project 8.1 or 8.2. |
| 75–89 | Solid | Redo Exercises 8.6–8.12 without looking at the solutions. |
| 60–74 | Developing | Re-derive the CE gradient and Adam's bias correction on paper, rerun Sections 8.2 and 8.6, retake in a week. |
| below 60 | Foundations missing | Review [Chapter 4](../chapters/04-autograd-basics.md) and [Chapter 7](../chapters/07-nn-module.md), then work through Chapter 8 again. |
