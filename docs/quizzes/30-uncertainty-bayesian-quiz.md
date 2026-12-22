# Chapter 30 quiz — Uncertainty and Bayesian deep learning

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions, grouped by the concepts of [Chapter 30](../chapters/30-uncertainty-bayesian.md). **Single** questions have exactly one correct option; **multiple** questions have one or more correct options and you must select all of them. Try each question before opening the answer: every explanation says why the correct options are right and why each wrong option is wrong. Numerical answers were checked with PyTorch 2.x.

---

## Part A — Aleatoric vs epistemic uncertainty, predictive distributions and proper scoring rules (Q1–Q10)

**Q1 (single).** Which of the following is an example of *epistemic* uncertainty?

- (A) Shot noise in a photon-counting detector.
- (B) Ambiguity in whether a blurry image shows a cat or a dog.
- (C) Uncertainty about a network's weights because only 200 training points were available.
- (D) Thermal fluctuations of a measured resistance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Epistemic uncertainty is ignorance about the model (its parameters or the function) that shrinks as we collect more data.

- (A) Wrong: detector shot noise is part of the data-generating process; more data does not remove it (aleatoric).
- (B) Wrong: if the image is genuinely ambiguous, even a perfect model cannot be sure: aleatoric.
- (C) Right: with more data the posterior over weights concentrates.
- (D) Wrong: thermal noise is intrinsic randomness of the measurement: aleatoric.

</details>

**Q2 (multiple — select all that apply).** Which statements about aleatoric uncertainty are true?

- (A) It does not vanish when more data from the same distribution is collected.
- (B) It is modelled by letting the network output a distribution, e.g. a mean and a variance.
- (C) It is reduced by averaging the predictions of an ensemble.
- (D) It can depend on the input (heteroscedastic noise).
- (E) For classifiers it equals the mutual information between the label and the parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: it is a property of the data-generating process.
- (B) Right: a variance head (regression) or a softmax (classification) represents it.
- (C) Wrong: ensembling averages over *parameters*; it estimates epistemic uncertainty. Averaging members that all predict variance $\sigma^2$ still gives aleatoric variance $\sigma^2$.
- (D) Right: e.g. noise growing with $|x|$ in Section 30.1.
- (E) Wrong: the mutual information is the *epistemic* part; the aleatoric part is the expected entropy.

</details>

**Q3 (single).** What does this print?

```python
# no-check
import torch
L = torch.nn.GaussianNLLLoss(reduction="none")
print(L(torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([1.0])))
```

- (A) `tensor([1.4189])`
- (B) `tensor([0.5000])`
- (C) `tensor([1.0000])`
- (D) `tensor([0.9189])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With `full=False` (the default) the loss is $\tfrac12[\log\sigma^2+(y-\mu)^2/\sigma^2]=\tfrac12[\log1+1/1]=0.5$.

- (A) Wrong: $1.4189=0.5+\tfrac12\log2\pi$ is what `full=True` returns.
- (B) Right, as computed.
- (C) Wrong: forgets the factor $\tfrac12$.
- (D) Wrong: $0.9189$ is the constant $\tfrac12\log 2\pi$ alone.

</details>

**Q4 (single).** A two-member ensemble predicts Gaussians $\mathcal N(1,0.5)$ and $\mathcal N(3,1.5)$ (mean, variance) at some $x$. What is the variance of the equally weighted mixture?

- (A) 1.0
- (B) 1.5
- (C) 2.0
- (D) 3.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Law of total variance: mean of variances $(0.5+1.5)/2=1.0$ (aleatoric) plus variance of means: $\bar\mu=2$, $\frac12[(1-2)^2+(3-2)^2]=1.0$ (epistemic). Total $2.0$.

- (A) Wrong: only the aleatoric part.
- (B) Wrong: the larger member variance; mixture variance is not a max.
- (C) Right.
- (D) Wrong: adds the variance of the means with $M-1=1$ in the denominator ($2.0$) to 1.0; the mixture divides by $M$.

</details>

**Q5 (multiple — select all that apply).** Which of these are (strictly) proper scoring rules for probabilistic forecasts?

- (A) The log-likelihood (negative log-likelihood as a loss).
- (B) The Brier score.
- (C) Classification accuracy.
- (D) The continuous ranked probability score (CRPS).
- (E) Expected calibration error (ECE).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: expected log score is maximized only by the true distribution.
- (B) Right: the expected squared error of the probability vector is minimized by the true probabilities.
- (C) Wrong: accuracy only depends on the argmax; many wrong distributions achieve the same accuracy.
- (D) Right: CRPS is strictly proper for distributions with finite mean.
- (E) Wrong: ECE is a calibration diagnostic, not a scoring rule; a forecaster that always predicts the base rate has ECE 0 but no skill.

</details>

**Q6 (single).** An event happens with probability 0.7. A forecaster always predicts $q$. Which $q$ minimizes the expected Brier score $0.7(1-q)^2+0.3q^2$?

- (A) 0.5
- (B) 0.7
- (C) 0.9
- (D) 1.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Differentiate: $-1.4(1-q)+0.6q=0\Rightarrow q=0.7$. This is properness in action; Section 30.1's simulation printed the lowest Brier (0.2097) at 0.70.

- (A) Wrong: expected Brier at 0.5 is 0.25.
- (B) Right.
- (C) Wrong: overclaims; expected Brier $0.7\cdot0.01+0.3\cdot0.81=0.25$.
- (D) Wrong: $0.3$ expected Brier, the worst of the four.

</details>

**Q7 (multiple — select all that apply).** Why does the variance head in Section 30.1 use `softplus(raw) + 1e-6` rather than the raw linear output?

- (A) The variance must be positive for $\log\sigma^2$ and $1/\sigma^2$ to be defined.
- (B) A floor avoids division by (nearly) zero and the resulting huge gradients.
- (C) `softplus` grows linearly for large inputs, so it is less prone to overflow than `exp`.
- (D) `softplus` makes the loss convex in the network parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: a raw linear output can be negative.
- (B) Right: tiny variances make $(y-\mu)^2/\sigma^2$ explode.
- (C) Right: $\operatorname{softplus}(z)\approx z$ for large $z$, while $\exp(z)$ can overflow early in training.
- (D) Wrong: nothing about a neural network's loss is convex in its parameters.

</details>

**Q8 (multiple — select all that apply).** A heteroscedastic regression net fits the mean poorly because it learned to predict large variances everywhere. Which remedies address this?

- (A) Train with MSE for a warm-up period before switching to Gaussian NLL.
- (B) Use the $\beta$-NLL loss, weighting each term by a stop-gradient $\sigma^{2\beta}$.
- (C) Pass `full=True` to `GaussianNLLLoss`.
- (D) Remove the $\log\sigma^2$ term from the loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: the mean gets a good fit before the variance can absorb the residual.
- (B) Right: $\beta>0$ restores gradient weight on the mean for points with large predicted variance (Exercise 30.5).
- (C) Wrong: adds a constant; gradients are unchanged.
- (D) Wrong: without $\log\sigma^2$, the loss $(y-\mu)^2/\sigma^2$ is minimized by $\sigma\to\infty$, which makes the problem worse.

</details>

**Q9 (single).** The Bayesian predictive distribution $p(y\mid x,\mathcal D)$ is approximated with samples $\theta_s\sim q(\theta)$ by

- (A) $p\big(y\mid x,\tfrac1S\sum_s\theta_s\big)$
- (B) $\tfrac1S\sum_s p(y\mid x,\theta_s)$
- (C) $\max_s p(y\mid x,\theta_s)$
- (D) $\prod_s p(y\mid x,\theta_s)^{1/S}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The integral $\int p(y\mid x,\theta)q(\theta)d\theta$ is estimated by the average of the *predictive distributions*.

- (A) Wrong: evaluating at the mean parameters is a point estimate (and for non-linear networks a different function); this is what SWA does, not Bayesian model averaging.
- (B) Right.
- (C) Wrong: not a distribution and not an expectation.
- (D) Wrong: a geometric mean (like averaging logits); it is sharper than the true mixture.

</details>

**Q10 (multiple — select all that apply).** Which statements about `nn.GaussianNLLLoss` in PyTorch 2.x are true?

- (A) With the default `full=False`, the constant $\tfrac12\log2\pi$ is omitted.
- (B) The variance is clamped below at `eps` (default $10^{-6}$) for stability.
- (C) For `input` of shape `(4, 3)`, a `var` of shape `(4, 1)` or `(4,)` is accepted (one variance per sample).
- (D) The default reduction sums over the batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: `full=True` adds it.
- (B) Right: `eps=1e-6`; note the gradient through the clamp is zero where it is active.
- (C) Right: we checked that both shapes run and give the same value; a `var` of shape `(3,)` raises "var is of incorrect size".
- (D) Wrong: the default reduction is `"mean"`.

</details>

---

## Part B — Calibration, ECE and temperature scaling (Q11–Q22)

**Q11 (single).** A classifier is perfectly calibrated if

- (A) its accuracy equals 1.
- (B) among inputs where it reports confidence $c$, the fraction of correct predictions is $c$, for every $c$.
- (C) its average confidence equals its accuracy.
- (D) its predicted probabilities sum to one.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\Pr(\hat y=y\mid\hat p=c)=c$ for all $c$.

- (A) Wrong: accuracy and calibration are different properties.
- (B) Right.
- (C) Wrong: necessary but not sufficient (over- and under-confidence in different bins can cancel).
- (D) Wrong: softmax always sums to one.

</details>

**Q12 (single).** Four predictions have confidences $[0.9,0.9,0.6,0.6]$ and correctness $[1,0,1,1]$. With bins that put the two 0.9s together and the two 0.6s together, what is the ECE?

- (A) 0.0
- (B) 0.2
- (C) 0.4
- (D) 0.8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Bin 0.9: accuracy 0.5, confidence 0.9, gap 0.4, weight 2/4. Bin 0.6: accuracy 1.0, confidence 0.6, gap 0.4, weight 2/4. ECE $=0.5\cdot0.4+0.5\cdot0.4=0.4$.

- (A) Wrong: both bins have gaps.
- (B) Wrong: half the answer (forgot one bin or used signed gaps averaged differently).
- (C) Right.
- (D) Wrong: summed the gaps without weighting.

</details>

**Q13 (single).** After temperature scaling with any $T>0$, the test accuracy

- (A) increases if $T>1$.
- (B) decreases if $T>1$.
- (C) is unchanged.
- (D) changes in a way that depends on the class balance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Dividing all logits of an example by the same positive number preserves their order, so the argmax is unchanged.

- (A), (B), (D) Wrong for the same reason: only the sharpness of the softmax changes.

</details>

**Q14 (multiple — select all that apply).** Section 30.2 optimizes $\log T$ rather than $T$. Why?

- (A) $T=e^{\log T}$ is positive for any real value of the optimized variable.
- (B) It turns a constrained problem into an unconstrained one that L-BFGS can handle.
- (C) L-BFGS cannot optimize scalar parameters.
- (D) The temperature would otherwise be stuck at its initial value.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: negative temperatures would flip the ranking.
- (B) Right: `torch.optim.LBFGS` has no bound constraints.
- (C) Wrong: it optimizes tensors of any size, including one element.
- (D) Wrong: optimizing $T$ directly also moves it; the issue is only positivity.

</details>

**Q15 (single).** On which data should the temperature be fitted?

- (A) The training set.
- (B) A held-out validation set.
- (C) The test set.
- (D) Any of them; a one-parameter model cannot overfit.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: training logits are overconfident *by construction* (the network fitted these points), so the fitted $T$ would be too small.
- (B) Right.
- (C) Wrong: then the test set no longer estimates performance on new data.
- (D) Wrong: overfitting is not the only concern; the training set is biased (A) and the test set must stay untouched (C).

</details>

**Q16 (single).** For an overconfident network, the fitted temperature is typically

- (A) $T<1$, which sharpens the softmax.
- (B) $T>1$, which softens the softmax.
- (C) exactly 1.
- (D) negative.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Overconfident logits are too large; dividing by $T>1$ shrinks them (Section 30.2 fitted $T\approx15.8$ for a severely over-trained network).

- (A) Wrong: sharpening would make overconfidence worse.
- (C) Wrong: $T=1$ means no change.
- (D) Wrong: impossible with the $\log T$ parameterization and meaningless.

</details>

**Q17 (multiple — select all that apply).** Which are known limitations of ECE?

- (A) Its value depends on the number and placement of bins.
- (B) It is biased upwards for small test sets.
- (C) A useless classifier that always predicts the class frequencies can have ECE near 0.
- (D) It is a strictly proper scoring rule, so it cannot be gamed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: equal-width vs equal-mass bins, 10 vs 15 bins give different values.
- (B) Right: sampling noise in each bin's accuracy adds positive gaps (Exercise 30.1).
- (C) Right: its confidence equals its accuracy in aggregate.
- (D) Wrong: it is not a scoring rule and can be gamed (C).

</details>

**Q18 (single).** What is `torch.tensor([2.0, 0.0]).div(1e6).softmax(0)`, to four decimals?

- (A) `tensor([0.8808, 0.1192])`
- (B) `tensor([0.5000, 0.5000])`
- (C) `tensor([1.0000, 0.0000])`
- (D) `tensor([0.6667, 0.3333])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A huge temperature makes the logits nearly equal ($2\times10^{-6}$ and 0), so the softmax is uniform to four decimals.

- (A) Wrong: that is the softmax at $T=1$.
- (C) Wrong: that would be $T\to0$.
- (D) Wrong: ratio of logits, not a softmax.

</details>

**Q19 (single).** A model trained with label smoothing $\varepsilon=0.1$ is evaluated for calibration. What is the most common finding?

- (A) It is perfectly calibrated, so temperature scaling is never needed.
- (B) It is often slightly *under*-confident, and temperature scaling may choose $T<1$.
- (C) It is always more overconfident than without smoothing.
- (D) Its accuracy is necessarily lower.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Smoothing caps the target probability at $1-\varepsilon+\varepsilon/K$, pulling confidences down; post-hoc scaling can sharpen them again.

- (A) Wrong: it changes calibration, not necessarily to perfect.
- (C) Wrong: the opposite tendency.
- (D) Wrong: accuracy is often unchanged or improved.

</details>

**Q20 (multiple — select all that apply).** Which are post-hoc calibration methods applied to a trained classifier's outputs?

- (A) Temperature scaling.
- (B) Vector scaling (per-class temperature and bias).
- (C) Isotonic regression.
- (D) Dropout.
- (E) Histogram binning.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) Right: parametric maps on logits fitted on validation data.
- (C), (E) Right: non-parametric maps from scores to calibrated probabilities.
- (D) Wrong: dropout is a training-time regularizer (or an MC approximation), not a post-hoc calibrator.

</details>

**Q21 (single).** A regression model's standardized validation residuals $(y-\mu)/\sigma$ are $[2,-2,2,-2]$. What NLL-optimal scale $s$ should multiply its predicted $\sigma$?

- (A) 0.5
- (B) 1
- (C) 2
- (D) 4

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $s^2=\frac1N\sum z_i^2=4$, so $s=2$ (Exercise 30.10).

- (A) Wrong: would shrink already too-small sigmas.
- (B) Wrong: residuals twice as large as predicted mean the sigmas are too small.
- (C) Right.
- (D) Wrong: that is $s^2$, not $s$.

</details>

**Q22 (single).** Why do networks trained to near-zero training loss tend to be overconfident?

- (A) Softmax outputs cannot represent probabilities below 0.5.
- (B) Cross-entropy keeps rewarding larger logit margins even after every training point is classified correctly, so logits (and confidences) grow.
- (C) Weight decay makes logits larger.
- (D) Batch normalization forces confidences towards 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $-\log p_y$ only reaches zero as the margin goes to infinity; the optimizer keeps scaling up the logits.

- (A) Wrong: softmax can output any probability.
- (C) Wrong: weight decay shrinks weights and tends to reduce overconfidence.
- (D) Wrong: BatchNorm has no such effect by itself.

</details>

---

## Part C — MC dropout and the entropy decomposition (Q23–Q31)

**Q23 (single).** What does `model.eval()` do to an `nn.Dropout` module?

- (A) Nothing; dropout is always active.
- (B) Sets its `training` flag to `False`, so it becomes the identity.
- (C) Halves its dropout rate.
- (D) Removes it from `model.modules()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `eval()` recursively sets `training=False`; inverted dropout then passes inputs through unchanged.

- (A) Wrong: `nn.Dropout` respects the flag (unlike a bare `F.dropout(x, p)`, see Q25).
- (C) Wrong: no such behaviour.
- (D) Wrong: modules are not removed.

</details>

**Q24 (multiple — select all that apply).** Why does `enable_mc_dropout` call `model.eval()` and then `train()` only on dropout modules, instead of calling `model.train()`?

- (A) In train mode, BatchNorm normalizes with the statistics of the current test batch.
- (B) In train mode, BatchNorm updates its running statistics, even under `torch.no_grad()`.
- (C) In train mode, gradients are always computed.
- (D) Other stochastic layers in train mode would add randomness we did not intend.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: predictions then depend on the batch composition.
- (B) Right: buffer updates happen in `forward`, not through autograd (Exercise 30.2 shows the running mean changing).
- (C) Wrong: the training flag has nothing to do with autograd; gradients depend on `requires_grad` and grad mode.
- (D) Right: e.g. layers with training-only noise or stochastic depth.

</details>

**Q25 (multiple — select all that apply).** A custom module's `forward` contains `x = F.dropout(x, 0.2)` (no `training=` argument). Which statements are true?

- (A) Dropout is applied even after `model.eval()`.
- (B) The deployed model is accidentally doing a single MC-dropout sample per prediction.
- (C) `model.eval()` disables it because `F.dropout` reads the module's flag automatically.
- (D) Writing `F.dropout(x, 0.2, training=self.training)` fixes it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the functional form defaults to `training=True`.
- (B) Right: test predictions are stochastic and noisier than intended.
- (C) Wrong: functions do not know about modules.
- (D) Right: the flag ties it to `train()`/`eval()`; using `nn.Dropout` also works.

</details>

**Q26 (single).** Four MC samples for one input are $[0.99,0.01]$, $[0.01,0.99]$, $[0.99,0.01]$, $[0.01,0.99]$. Which uncertainty dominates?

- (A) Aleatoric: the mean prediction is 50/50.
- (B) Epistemic: each sample is confident but they disagree.
- (C) Neither: total entropy is zero.
- (D) Both are exactly equal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 30.3 printed total 0.693, aleatoric 0.056, epistemic 0.637 for this case.

- (A) Wrong: the mean is 50/50, but each member is sure; the expected entropy (aleatoric) is small.
- (C) Wrong: the entropy of the mean is $\log 2$.
- (D) Wrong: see the numbers.

</details>

**Q27 (single).** Two MC samples are exactly $[1,0]$ and $[0,1]$. What are the total entropy, aleatoric part and mutual information (natural log)?

- (A) 0.693, 0.693, 0
- (B) 0.693, 0, 0.693
- (C) 0, 0, 0
- (D) 1.386, 0.693, 0.693

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Mean $[0.5,0.5]$ has entropy $\log2=0.693$; each sample has entropy 0, so the expected entropy is 0 and the mutual information is $0.693-0=0.693$.

- (A) Wrong: that describes two samples that both say $[0.5,0.5]$.
- (C) Wrong: the mean is uncertain.
- (D) Wrong: entropies of a binary variable cannot exceed $\log2$.

</details>

**Q28 (multiple — select all that apply).** MC dropout is vectorized with `net(x.repeat(S, 1)).view(S, B, -1)`. Which statements are true?

- (A) Each of the $S$ copies receives an independent dropout mask.
- (B) Memory for activations grows linearly in $S$.
- (C) The `view(S, B, -1)` ordering matches `repeat`, which stacks whole copies of the batch.
- (D) All copies share one mask, so the result equals one forward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: dropout draws a mask per element of its input.
- (B) Right: the batch is $S$ times larger.
- (C) Right: `repeat(S, 1)` lays out copy 0, copy 1, ... (sample-major), so `view(S, B, ...)` recovers the sample axis.
- (D) Wrong: see (A); Exercise 30.8 shows matching statistics to the loop.

</details>

**Q29 (single).** Why does the MC-dropout mean prediction approximately equal the eval-mode prediction?

- (A) Because dropout is disabled in both.
- (B) Because inverted dropout scales kept activations by $1/(1-p)$ during training, so the expected activation equals the eval-mode activation (exactly for a linear layer, approximately after non-linearities).
- (C) Because PyTorch averages masks internally.
- (D) It never does; the two are unrelated.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathbb E[m_i a_i/(1-p)]=a_i$; non-linearities break exactness (Section 30.3 printed close but not identical values).

- (A) Wrong: MC dropout keeps dropout on.
- (C) Wrong: no internal averaging.
- (D) Wrong: they are close by construction.

</details>

**Q30 (single).** The BALD acquisition function for active learning selects the input with the largest

- (A) predictive entropy.
- (B) expected entropy of the members.
- (C) mutual information between the label and the parameters.
- (D) maximum softmax probability.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** BALD (Houlsby et al., 2011) maximizes $\mathbb I[y;\theta\mid x,\mathcal D]$: the points where the model's hypotheses disagree most.

- (A) Wrong: total entropy also picks inherently ambiguous points that more labels will not resolve.
- (B) Wrong: that is the aleatoric part.
- (D) Wrong: maximum probability would select the *most* confident point.

</details>

**Q31 (multiple — select all that apply).** Which are genuine limitations of MC dropout?

- (A) The dropout rate acts as a prior hyperparameter and strongly affects the predictive variance.
- (B) Its variance need not grow far from the training data for ReLU networks.
- (C) It requires a special training loss different from ordinary training with dropout and weight decay.
- (D) Prediction costs $S$ forward passes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: $p\to0$ collapses the predictive.
- (B) Right: Section 30.3's classifier was confident at a far-away point.
- (C) Wrong: the point of Gal & Ghahramani's result is that ordinary dropout training already performs the approximate inference.
- (D) Right: though they can be batched (Q28).

</details>

---

## Part D — Deep ensembles and vectorized ensembles (Q32–Q41)

**Q32 (single).** How should a classification ensemble combine its members?

- (A) Average the logits, then softmax.
- (B) Average the softmax probabilities.
- (C) Take the member with the highest confidence.
- (D) Majority vote only; probabilities cannot be combined.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The ensemble predictive is the mixture $\frac1M\sum_m p_m$.

- (A) Wrong: averaging logits gives a normalized geometric mean, which is sharper and not the mixture.
- (C) Wrong: picks the most overconfident member.
- (D) Wrong: voting discards the probabilities; averaging them is standard.

</details>

**Q33 (single).** What is wrong with this ensemble construction?

```python
# no-check
models = []
for m in range(5):
    torch.manual_seed(0)
    models.append(make_model())
```

- (A) Nothing; seeding is good practice.
- (B) All five models get identical initial weights, so (with identical data order) they stay identical and the ensemble variance is zero.
- (C) `torch.manual_seed` cannot be called inside a loop.
- (D) The models share parameters in memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Reseeding with the same value before each construction reproduces the same random numbers. Seed once before the loop (or use seed `m`).

- (A) Wrong: seeding is good, seeding *the same value per member* defeats the ensemble.
- (C) Wrong: it can be called anywhere.
- (D) Wrong: they are separate tensors with equal values.

</details>

**Q34 (multiple — select all that apply).** About `params, buffers = torch.func.stack_module_state(models)`:

- (A) Each entry of `params` stacks the corresponding parameter of all models along a new leading dimension.
- (B) The stacked parameters are leaf tensors with `requires_grad=True`, so an optimizer can update them.
- (C) All models must have the same architecture (same parameter names and shapes).
- (D) Training the stacked parameters also updates the original modules' parameters in place.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: e.g. `(M, 64, 1)` for `Linear(1, 64)` weights.
- (B) Right: we checked `is_leaf` and `requires_grad` are both `True`.
- (C) Right: stacking needs matching shapes per name.
- (D) Wrong: the stacked tensors are new copies; the original modules are untouched.

</details>

**Q35 (single).** Five members each start with `nn.Linear(1, 64)`. What is the shape of the stacked first-layer weight?

- (A) `(64, 5)`
- (B) `(5, 64, 1)`
- (C) `(5, 1, 64)`
- (D) `(320, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A `Linear(1, 64)` weight is `(out, in) = (64, 1)`; stacking adds a leading member dimension (Section 30.4 printed `(5, 64, 1)`).

- (A) Wrong: wrong order and missing a dimension.
- (C) Wrong: the weight is stored `(out, in)`, not transposed.
- (D) Wrong: stacking does not concatenate along an existing axis.

</details>

**Q36 (single).** In `vmap(f, in_dims=(0, 0, None))(params, buffers, x)`, what does `None` mean?

- (A) `x` is ignored.
- (B) `x` is not batched: the same `x` is passed to every member.
- (C) `x` is split along its first dimension among the members.
- (D) `x` must be `None`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `None` in `in_dims` means "do not map over this argument"; every vmapped call receives the full tensor.

- (A) Wrong: it is used, just not split.
- (C) Wrong: that would be `in_dims=0` for `x`, giving each member different data.
- (D) Wrong: it describes the mapping, not the value.

</details>

**Q37 (multiple — select all that apply).** The vectorized ensemble's loss sums the member losses. Which statements are true?

- (A) The gradient with respect to member $m$'s parameters equals the gradient of member $m$'s loss alone.
- (B) Using the mean over members instead would scale each member's gradient by $1/M$.
- (C) With Adam, that $1/M$ scaling has (almost) no effect on the updates.
- (D) With plain SGD, the mean is equivalent to dividing the learning rate by $M$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: members share no parameters.
- (B) Right: derivative of $\frac1M\sum_m\mathcal L_m$.
- (C) Right: Adam normalizes by the running RMS of the gradient, so a constant rescaling cancels (up to `eps`).
- (D) Right: SGD's step is proportional to the gradient.

</details>

**Q38 (multiple — select all that apply).** Which statements about deep ensembles are supported by the literature discussed in Section 30.4?

- (A) Random initialization plus data shuffling gives enough diversity; bagging often hurts.
- (B) A bootstrap resample contains about 63% of the unique training points.
- (C) Different members tend to land in different modes of the loss landscape.
- (D) An ensemble of five networks is an exact sample from the Bayesian posterior.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: Lakshminarayanan et al. (2017) found bagging unnecessary/harmful.
- (B) Right: $1-(1-1/N)^N\to1-e^{-1}\approx0.632$.
- (C) Right: Fort et al. (2019) showed functional diversity across modes.
- (D) Wrong: ensembles are not posterior samples; they are a practical approximation without a formal Bayesian guarantee.

</details>

**Q39 (single).** Why does Section 30.4 create `base = copy.deepcopy(models[0]).to("meta")`?

- (A) To move the model to a GPU.
- (B) To obtain a template with the right structure and shapes but no data, which `functional_call` fills with the stacked parameters.
- (C) To freeze the first member.
- (D) To speed up training by using half precision.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Meta tensors carry shape and dtype but allocate no memory.

- (A) Wrong: `meta` is not a GPU.
- (C) Wrong: nothing is frozen; the template's own parameters are never used.
- (D) Wrong: dtype is unchanged.

</details>

**Q40 (multiple — select all that apply).** An ensemble of heteroscedastic regressors predicts $(\mu_m,\sigma_m^2)$. Which are correct ways to report its uncertainty?

- (A) Total variance $\frac1M\sum_m\sigma_m^2+\frac1M\sum_m(\mu_m-\bar\mu)^2$.
- (B) Aleatoric part $\frac1M\sum_m\sigma_m^2$ and epistemic part $\operatorname{Var}_m[\mu_m]$ separately.
- (C) Only the largest $\sigma_m^2$.
- (D) The variance of the $\sigma_m^2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: law of total variance of the mixture.
- (B) Right: the decomposition is informative (Exercise 30.6).
- (C) Wrong: ignores disagreement between means.
- (D) Wrong: the spread of predicted variances is not a predictive variance.

</details>

**Q41 (multiple — select all that apply).** Which are cheaper relatives of deep ensembles?

- (A) Snapshot ensembles from a cyclic learning-rate schedule.
- (B) BatchEnsemble (shared weights with rank-1 per-member factors).
- (C) Multi-head ensembles sharing a trunk.
- (D) Averaging the predictions of one network over different test-batch orders.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: one training run, several checkpoints.
- (B) Right: about the cost of one network plus small factors.
- (C) Right: cheaper but less diverse.
- (D) Wrong: in eval mode a deterministic network's outputs do not depend on batch order.

</details>

---

## Part E — Variational inference and Bayes by Backprop (Q42–Q52)

**Q42 (single).** The evidence lower bound is

- (A) $\mathbb E_q[\log p(\mathcal D\mid\theta)]+\mathrm{KL}(q\|p)$
- (B) $\mathbb E_q[\log p(\mathcal D\mid\theta)]-\mathrm{KL}(q\|p)$
- (C) $\log p(\mathcal D\mid\theta^\ast)$
- (D) $-\mathrm{KL}(p\|q)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\log p(\mathcal D)=\mathrm{ELBO}+\mathrm{KL}(q\|p(\theta\mid\mathcal D))\ge\mathrm{ELBO}$.

- (A) Wrong sign on the KL.
- (C) Wrong: a maximum likelihood value, not a bound involving $q$.
- (D) Wrong: the reverse KL to the prior alone ignores the data.

</details>

**Q43 (single).** What is $\mathrm{KL}(\mathcal N(1,1^2)\,\|\,\mathcal N(0,1^2))$?

- (A) 0
- (B) 0.5
- (C) 1
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\log(1/1)+(1+1)/2-\tfrac12=0.5$; `torch.distributions.kl_divergence` returns `tensor(0.5000)`.

- (A) Wrong: the means differ.
- (C) Wrong: forgot the $-\tfrac12$ and $\sigma^2$ term balance.
- (D) Wrong: no factor of 2.

</details>

**Q44 (single).** With $N=10{,}000$ training points and minibatches of 100, the per-batch loss estimating $-\mathrm{ELBO}/N$ is

- (A) mean NLL over the batch $+\ \mathrm{KL}$
- (B) mean NLL over the batch $+\ \mathrm{KL}/100$
- (C) mean NLL over the batch $+\ \mathrm{KL}/10{,}000$
- (D) sum NLL over the batch $+\ \mathrm{KL}/10{,}000$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $-\mathrm{ELBO}/N=\frac1N\sum_i\text{NLL}_i+\mathrm{KL}/N$; the batch mean estimates the first term.

- (A) Wrong: the KL would be weighted $N$ times too strongly; the network underfits.
- (B) Wrong: divides by the batch size instead of $N$ (the classic bug).
- (D) Wrong: mixes a sum over 100 with a per-point KL; the scales disagree by a factor 100.

</details>

**Q45 (multiple — select all that apply).** About the reparameterization trick $\theta=\mu+\sigma\odot\varepsilon$, $\varepsilon\sim\mathcal N(0,I)$:

- (A) Randomness is moved into $\varepsilon$, which does not depend on the parameters.
- (B) Gradients flow to $\mu$ and $\sigma$ (via $\rho$) through ordinary backpropagation.
- (C) The resulting gradient estimator is unbiased.
- (D) It applies directly to discrete (categorical) distributions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right: this is what `Normal.rsample()` does.
- (D) Wrong: discrete sampling is not differentiable; use score-function estimators or relaxations (Gumbel-softmax). `Categorical.has_rsample` is `False`.

</details>

**Q46 (single).** In the local reparameterization trick for $b=\sum_iW_ia_i$ with independent $W_i\sim\mathcal N(\mu_i,\sigma_i^2)$, inputs $a=[1,2]$, $\mu=[0.5,0.5]$, $\sigma=[0.1,0.2]$, the pre-activation $b$ has mean and variance

- (A) 1.5 and 0.17
- (B) 1.5 and 0.05
- (C) 1.0 and 0.17
- (D) 1.5 and 0.25

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Mean $1\cdot0.5+2\cdot0.5=1.5$; variance $\sum a_i^2\sigma_i^2=1\cdot0.01+4\cdot0.04=0.17$.

- (B) Wrong: used $\sum\sigma_i^2$ without the $a_i^2$ factors.
- (C) Wrong mean.
- (D) Wrong: $(\sum_i a_i\sigma_i)^2=(0.1+0.4)^2=0.25$ treats the weights as perfectly correlated; for independent weights the variances add.

</details>

**Q47 (single).** What is the main practical advantage of local reparameterization over sampling the weight matrix once per minibatch?

- (A) It needs no KL term.
- (B) Each example effectively gets an independent weight sample, which lowers the variance of the gradient estimate at the cost of two matmuls.
- (C) It makes the posterior non-Gaussian.
- (D) It removes the need for the prior.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (D) Wrong: the ELBO and its KL to the prior are unchanged.
- (C) Wrong: the weight posterior stays Gaussian; only the sampling is done in activation space.

</details>

**Q48 (multiple — select all that apply).** A Bayes-by-Backprop network predicts an almost constant function. Plausible causes:

- (A) The KL term was not divided by $N$.
- (B) $\rho$ was initialized near 0, so $\sigma=\operatorname{softplus}(0)\approx0.69$ makes the initial network extremely noisy.
- (C) The prior standard deviation is very small, pulling all weights to zero.
- (D) $\sigma$ was parameterized with `softplus`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the prior dominates the data.
- (B) Right: large initial noise swamps the signal; we initialize $\rho=-5$.
- (C) Right: a tight prior forces small weights.
- (D) Wrong: `softplus` is the recommended parameterization.

</details>

**Q49 (single).** What is `F.softplus(torch.tensor(-5.0))` to 4 significant figures?

- (A) 0.006738
- (B) 0.006715
- (C) 0.0
- (D) 5.007

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\log(1+e^{-5})=0.006715$.

- (A) Wrong: that is $e^{-5}$ itself; for small $e^{z}$, softplus is slightly smaller than $e^z$.
- (C) Wrong: softplus is strictly positive.
- (D) Wrong: that is $\operatorname{softplus}(5)$.

</details>

**Q50 (single).** A "cold posterior" refers to

- (A) a posterior computed at low numerical precision.
- (B) the empirical finding that tempering the posterior, $p(\theta\mid\mathcal D)^{1/T}$ with $T<1$, often predicts better than the Bayes posterior ($T=1$).
- (C) the prior of a BNN at initialization.
- (D) a posterior that ignores the likelihood.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Wenzel et al. (2020); proposed explanations include data augmentation and data curation.

- (A), (C), (D) Wrong: unrelated meanings.

</details>

**Q51 (multiple — select all that apply).** Which statements about `torch.distributions` are true in PyTorch 2.x?

- (A) `Normal(mu, sigma).rsample()` is reparameterized, so gradients flow to `mu` and `sigma`.
- (B) `Normal(mu, sigma).sample()` returns a tensor detached from `mu` and `sigma`.
- (C) `kl_divergence(Normal(...), Normal(...))` uses the closed form.
- (D) `Categorical(logits=...).has_rsample` is `True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: `rsample` computes $\mu+\sigma\varepsilon$.
- (B) Right: `sample()` runs under no-grad semantics.
- (C) Right: registered analytic KL; Exercise 30.7 matches the hand formula.
- (D) Wrong: it is `False`; categorical sampling is not reparameterizable.

</details>

**Q52 (single).** Both the reparameterization and the score-function (REINFORCE) estimators of $\nabla_\mu\mathbb E_{\mathcal N(\mu,1)}[\theta^2]$ are unbiased. Which statement matches Exercise 30.14?

- (A) The score-function estimator has much lower variance.
- (B) The reparameterization estimator has much lower variance, because it differentiates $f$ directly.
- (C) Both have identical variance.
- (D) Only the score-function estimator is unbiased.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The exercise printed variances of about 0.04 vs 0.51.

- (A) Wrong: the opposite.
- (C) Wrong: see the numbers.
- (D) Wrong: both are unbiased (means 3.002 and 2.995 for a true value of 3).

</details>

---

## Part F — The Laplace approximation (Q53–Q62)

**Q53 (multiple — select all that apply).** The Laplace approximation of a posterior

- (A) is a Gaussian centred at the MAP estimate $\theta^\ast$.
- (B) has covariance equal to the inverse of the Hessian of the negative log posterior at $\theta^\ast$.
- (C) can be applied after ordinary training, without changing the training procedure.
- (D) requires sampling with MCMC.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Right: second-order Taylor expansion of $\log p(\theta\mid\mathcal D)$.
- (C) Right: its main practical appeal ("post hoc").
- (D) Wrong: it is a deterministic approximation.

</details>

**Q54 (single).** Why is the generalized Gauss–Newton (GGN) matrix preferred to the exact Hessian for Laplace approximations of neural networks?

- (A) It is always diagonal.
- (B) It is positive semi-definite, so (with a prior term) it gives a valid covariance.
- (C) It is cheaper to compute exactly than the gradient.
- (D) It equals the identity for cross-entropy losses.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The Hessian of a non-convex loss can be indefinite (Section 30.6 found an eigenvalue near $-12$); $\mathbf J^\top\boldsymbol\Lambda\mathbf J$ is PSD when $\boldsymbol\Lambda$ is.

- (A) Wrong: it is dense; diagonal or KFAC versions are further approximations.
- (C) Wrong: it costs far more than a gradient.
- (D) Wrong: $\boldsymbol\Lambda=\operatorname{diag}(p)-pp^\top$ for softmax cross-entropy.

</details>

**Q55 (multiple — select all that apply).** Which statements about the GGN $\mathbf G=\sum_i\mathbf J_i^\top\boldsymbol\Lambda_i\mathbf J_i$ are true?

- (A) $\mathbf J_i$ is the Jacobian of the network output with respect to the parameters.
- (B) For exponential-family likelihoods with canonical links (Gaussian, softmax cross-entropy) it coincides with the Fisher information.
- (C) It requires second derivatives of the network with respect to its parameters.
- (D) For a Gaussian likelihood with noise variance $\sigma^2$, $\boldsymbol\Lambda_i=1/\sigma^2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right: a standard identity.
- (C) Wrong: that is exactly what the GGN drops (the term with the network's second derivatives).
- (D) Right: the Hessian of $(y-f)^2/2\sigma^2$ with respect to $f$.

</details>

**Q56 (single).** With the probit approximation $\sigma\big(\mu/\sqrt{1+\pi s^2/8}\big)$, what predictive probability corresponds to a logit mean $\mu=2$ and variance $s^2=8/\pi$?

- (A) 0.8808
- (B) 0.8044
- (C) 0.7311
- (D) 0.5000

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $1+\pi(8/\pi)/8=2$, so $\sigma(2/\sqrt2)=\sigma(1.414)=0.8044$ (checked in PyTorch).

- (A) Wrong: $\sigma(2)$, the MAP probability, ignoring the variance.
- (C) Wrong: $\sigma(1)$, as if the logit were halved.
- (D) Wrong: only for $\mu=0$ or infinite variance.

</details>

**Q57 (single).** For a binary logistic last layer with features $\phi_i$, MAP weights $w$ and prior precision $\lambda$, the Laplace posterior precision is

- (A) $\sum_i\phi_i\phi_i^\top$
- (B) $\sum_ip_i(1-p_i)\phi_i\phi_i^\top+\lambda\mathbf I$, with $p_i=\sigma(w^\top\phi_i)$
- (C) $\lambda\mathbf I$
- (D) $\sum_i(y_i-p_i)^2\phi_i\phi_i^\top$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The Hessian of the logistic NLL is $\sum_ip_i(1-p_i)\phi_i\phi_i^\top$ (exactly the GGN here), plus the Gaussian prior's precision.

- (A) Wrong: that is the linear-Gaussian case with unit noise and no prior.
- (C) Wrong: the prior alone ignores the data.
- (D) Wrong: that is an empirical-Fisher-like outer product of gradients, a different (and worse) approximation.

</details>

**Q58 (multiple — select all that apply).** About the prior precision $\lambda$ in a Laplace approximation:

- (A) A larger $\lambda$ gives a smaller posterior variance.
- (B) It can be tuned after training by maximizing the Laplace estimate of the marginal likelihood.
- (C) It corresponds to an L2 penalty (weight decay) in the MAP objective.
- (D) It has no effect on predictions far from the data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: it is added to the precision matrix.
- (B) Right: Exercise 30.9 does it in closed form.
- (C) Right: $-\log p(\theta)=\frac\lambda2\|\theta\|^2+\text{const}$.
- (D) Wrong: far from the data the variance is dominated by directions the data do not constrain, i.e. by $1/\lambda$ — Section 30.6 showed confidences 0.9999 vs 0.93 at the same far point for $\lambda=1$ and $0.01$.

</details>

**Q59 (single).** In the linearized Laplace predictive for regression, the epistemic variance at $x_\ast$ is

- (A) $\mathbf J_\ast\boldsymbol\Sigma\mathbf J_\ast^\top$, with $\mathbf J_\ast=\partial f(x_\ast)/\partial\theta$ and $\boldsymbol\Sigma$ the posterior covariance.
- (B) $\operatorname{tr}\boldsymbol\Sigma$.
- (C) $\|\mathbf J_\ast\|^2$.
- (D) $\sigma^2$, the noise variance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** A Gaussian pushed through a linear map.

- (B) Wrong: independent of the input.
- (C) Wrong: ignores the posterior covariance (equals A only if $\boldsymbol\Sigma=\mathbf I$).
- (D) Wrong: that is the aleatoric part, added separately for the total.

</details>

**Q60 (single).** The exact Hessian of the negative log posterior at your trained weights has a negative eigenvalue. What follows?

- (A) Its inverse is not a valid covariance matrix, so the Laplace approximation must use the GGN (or a damped Hessian).
- (B) The network has a bug.
- (C) The prior precision is too large.
- (D) The Laplace approximation is exact in that direction.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Wrong: non-convex losses commonly have indefinite Hessians at points found by SGD (not exactly at a strict minimum).
- (C) Wrong: a *larger* prior precision would push eigenvalues up, not down.
- (D) Wrong: a negative curvature is where the Gaussian approximation fails.

</details>

**Q61 (multiple — select all that apply).** Which tools does Section 30.6 use to build a full Laplace approximation of a small network?

- (A) `torch.func.functional_call` with parameters built from a flat vector.
- (B) `torch.func.hessian` of the negative log posterior.
- (C) `torch.func.jacrev` for the output Jacobian $\mathbf J$.
- (D) `torch.nn.utils.prune` to remove small weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right: writing the network as a function of one flat vector makes `hessian` and `jacrev` return $P\times P$ and $N\times P$ matrices.
- (D) Wrong: pruning is unrelated (Chapter 26).

</details>

**Q62 (single).** Which call is the numerically safe way to get $\log\det\mathbf H$ for the marginal likelihood?

- (A) `torch.log(torch.det(H))`
- (B) `torch.linalg.slogdet(H).logabsdet` (or $2\sum_i\log L_{ii}$ from a Cholesky factor)
- (C) `torch.det(torch.log(H))`
- (D) `torch.trace(H).log()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `det` overflows or underflows for large matrices before the log is taken.
- (C) Wrong: elementwise log of a matrix is meaningless here (and undefined for negative entries).
- (D) Wrong: the trace is the sum of eigenvalues, not their product.

</details>

---

## Part G — SWA and SWAG (Q63–Q70)

**Q63 (multiple — select all that apply).** Why must `torch.optim.swa_utils.update_bn(loader, swa_model)` be called for a model with BatchNorm?

- (A) The averaged weights never produced the stored running statistics; they must be recomputed.
- (B) It performs one forward pass over the data in train mode to re-estimate the running mean and variance.
- (C) It updates the averaged weights with one extra epoch of SGD.
- (D) Without it, SWA can perform worse than the last SGD iterate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Right: it resets the BN buffers and accumulates fresh statistics.
- (C) Wrong: no gradients or optimizer steps are involved.
- (D) Right: stale statistics mismatch the averaged weights.

</details>

**Q64 (single).** By default, `AveragedModel(model).update_parameters(model)` maintains

- (A) an exponential moving average with decay 0.999.
- (B) the equal-weight running mean of all snapshots passed so far.
- (C) only the most recent snapshot.
- (D) the median of the snapshots.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** An EMA requires `multi_avg_fn=get_ema_multi_avg_fn(decay)` (or `avg_fn`).

- (A) Wrong: not the default.
- (C), (D) Wrong.

</details>

**Q65 (multiple — select all that apply).** A SWAG posterior consists of

- (A) a diagonal covariance from the first and second moments of the snapshots.
- (B) a low-rank covariance from the matrix of the last $C$ deviations from the mean.
- (C) samples $\bar\theta+\frac1{\sqrt2}\Sigma_{\text{diag}}^{1/2}z_1+\frac1{\sqrt{2(C-1)}}\mathbf Dz_2$.
- (D) the inverse Hessian at the SWA solution.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right: Maddox et al. (2019).
- (D) Wrong: SWAG uses no curvature; it uses the SGD trajectory's spread.

</details>

**Q66 (single).** Using `mean = mean + (v - mean) / n`, starting from the first snapshot, what is the running mean after the snapshots $1, 2, 6$?

- (A) 2
- (B) 3
- (C) 4
- (D) 4.5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $n=1$: mean 1. $n=2$: $1+(2-1)/2=1.5$. $n=3$: $1.5+(6-1.5)/3=3$. Equal to the plain mean $(1+2+6)/3$.

- (A) Wrong: the median.
- (C) Wrong: the mean of the last two.
- (D) Wrong: an EMA-like value.

</details>

**Q67 (multiple — select all that apply).** What do SWA's running average and SWAG need to avoid bugs?

- (A) Calling `update_bn` after averaging when the model has BatchNorm.
- (B) Using the same parameter order when flattening (e.g. `parameters_to_vector`) and unflattening.
- (C) Copying snapshots with `.detach()` (or under `no_grad`) so they do not keep autograd graphs alive.
- (D) Turning off momentum, since averaging is incompatible with it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right (Q63).
- (B) Right: `vector_to_parameters` assumes the same order as `parameters_to_vector`.
- (C) Right: otherwise memory grows with every snapshot.
- (D) Wrong: SWA is routinely used with momentum SGD (Section 30.7 does).

</details>

**Q68 (multiple — select all that apply).** About `torch.optim.swa_utils.SWALR`:

- (A) It anneals each parameter group's learning rate to `swa_lr`.
- (B) `anneal_epochs` sets how many `step()` calls the annealing takes.
- (C) `anneal_strategy` can be `"cos"` or `"linear"`.
- (D) It averages the weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: averaging is `AveragedModel`'s job; `SWALR` is only a scheduler.

</details>

**Q69 (single).** What mainly controls the width of the SWAG posterior?

- (A) The number of BatchNorm layers.
- (B) The learning rate (and batch size) used while collecting snapshots.
- (C) The random seed used for sampling $z$.
- (D) The prior precision.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The SGD stationary distribution's spread scales with the learning rate over batch size.

- (A), (C) Wrong: no direct effect on the width.
- (D) Wrong: SWAG has no explicit prior beyond weight decay's effect on the trajectory.

</details>

**Q70 (single).** MultiSWAG is

- (A) SWAG with more snapshots.
- (B) an ensemble of several SWAG posteriors from independent training runs.
- (C) SWAG applied to multiple tasks.
- (D) SWA with multiple learning rates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Wilson & Izmailov (2020): combine within-basin (SWAG) and between-basin (ensemble) uncertainty.

- (A), (C), (D) Wrong.

</details>

---

## Part H — Conformal prediction (Q71–Q84)

**Q71 (multiple — select all that apply).** The split-conformal coverage guarantee $\Pr(y\in C(x))\ge1-\alpha$ requires

- (A) calibration and test points to be exchangeable.
- (B) the calibration set to be disjoint from the data used to train the model.
- (C) the model to be well specified (e.g. Gaussian residuals).
- (D) a large calibration set (at least 1,000 points).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: the only distributional assumption.
- (B) Right: otherwise calibration scores are not exchangeable with the test score (training points fit better).
- (C) Wrong: the guarantee is distribution-free and holds for any model, good or bad (a bad model gives wide sets).
- (D) Wrong: the guarantee holds for any $n$ with $\lceil(n+1)(1-\alpha)\rceil\le n$; larger $n$ only reduces the fluctuation of realized coverage.

</details>

**Q72 (single).** With $n=19$ calibration scores and $\alpha=0.1$, which order statistic is $\hat q$?

- (A) The 17th smallest.
- (B) The 18th smallest.
- (C) The 19th smallest.
- (D) The median.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $k=\lceil20\times0.9\rceil=18$.

- (A) Wrong: $\lfloor19\times0.9\rfloor=17$, the uncorrected quantile; it can under-cover.
- (C) Wrong: the maximum is the threshold only when $\alpha\le1/20$; here it over-covers.
- (D) Wrong: corresponds to $\alpha\approx0.5$.

</details>

**Q73 (single).** Which PyTorch expression returns exactly the conformal threshold (the $k$-th smallest of the scores, $k=\lceil(n+1)(1-\alpha)\rceil\le n$)?

- (A) `torch.quantile(scores, 1 - alpha)`
- (B) `torch.kthvalue(scores, k).values`
- (C) `scores.mean() + scores.std()`
- (D) `torch.quantile(scores, k / n, interpolation="lower")` for all $n$ and $k$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no finite-sample correction and linear interpolation between scores.
- (B) Right: `kthvalue` is 1-based and returns the $k$-th smallest value.
- (C) Wrong: a Gaussian heuristic with no guarantee.
- (D) Wrong: `torch.quantile` places level $q$ at sorted position $(n-1)q$; for level $k/n$ that position lies between indices $k-1$ and $k$ (0-based), so neither `"lower"` nor `"higher"` is guaranteed to give the $k$-th smallest for every $n$ (Exercise 30.4 shows `"higher"` returning the 9th of 9 instead of the 8th).

</details>

**Q74 (multiple — select all that apply).** Which properties does split conformal prediction have?

- (A) Marginal coverage: averaged over test inputs and calibration sets.
- (B) Distribution-free: no assumption on the form of $p(y\mid x)$.
- (C) Coverage conditional on every input $x$.
- (D) Finite-sample validity (not only asymptotic).
- (E) It requires the model's uncertainty estimates to be correct.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: Section 30.8 showed 1.00 coverage near $x=0$ and 0.80 for $|x|>1.5$ with constant-width intervals.
- (E) Wrong: any score function works; better scores give smaller, more adaptive sets.

</details>

**Q75 (single).** If scores have no ties, the split-conformal coverage is also bounded above by

- (A) $1-\alpha$
- (B) $1-\alpha+1/(n+1)$
- (C) $1$
- (D) $1-\alpha/2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Coverage equals $k/(n+1)$ with $k=\lceil(n+1)(1-\alpha)\rceil<(n+1)(1-\alpha)+1$.

- (A) Wrong: that is the lower bound.
- (C) Wrong: trivially true but not the tight bound.
- (D) Wrong: unrelated to $n$.

</details>

**Q76 (single).** With only $n=4$ calibration points and $\alpha=0.1$, what is the conformal threshold?

- (A) The largest score.
- (B) The 4th smallest score.
- (C) Infinite: the prediction set must contain everything.
- (D) The mean score.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $k=\lceil5\times0.9\rceil=5>n=4$; no finite threshold guarantees 90% coverage with 4 points (the largest of 4 only gives $4/5=80\%$).

- (A), (B) Wrong: the same order statistic, which guarantees only 80%.
- (D) Wrong: no guarantee.

</details>

**Q77 (single).** In CQR with predicted quantiles $\hat q_{lo}=1$, $\hat q_{hi}=3$, what is the conformity score $s=\max(\hat q_{lo}-y,\;y-\hat q_{hi})$ for $y=2$?

- (A) $-1$
- (B) $0$
- (C) $1$
- (D) $2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\max(1-2,\,2-3)=\max(-1,-1)=-1$: negative scores mean the point is inside the band (by distance 1 to the nearest edge).

- (B) Wrong: scores are not clipped at zero.
- (C) Wrong: that is the score for $y=4$ or $y=0$.
- (D) Wrong.

</details>

**Q78 (multiple — select all that apply).** About the LAC score $s=1-\hat p_y(x)$ for classification:

- (A) The prediction set is $\{k:\hat p_k(x)\ge1-\hat q\}$.
- (B) Among valid methods, it gives the smallest average set size when the probabilities are correct.
- (C) It can under-cover hard classes even though overall coverage is $1-\alpha$.
- (D) Its set size adapts strongly to the difficulty of the input, more than APS.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Right (Sadinle et al., 2019).
- (C) Right: Exercise 30.11 showed 0.148 coverage for a hard class.
- (D) Wrong: APS is the adaptive one.

</details>

**Q79 (single).** Why does APS add a uniform random term $U\cdot\hat p_y$ to its score?

- (A) To make the sets smaller than LAC's.
- (B) To break the discreteness of cumulative sums so that coverage is close to exact instead of conservative.
- (C) To satisfy exchangeability.
- (D) To avoid sorting the probabilities.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Without it, including the class that crosses the threshold over-covers: on Section 30.8's problem a non-randomized version gave about 0.997 coverage at a 0.90 target.

- (A) Wrong: APS sets are typically larger than LAC's.
- (C) Wrong: exchangeability is a data assumption.
- (D) Wrong: APS still sorts.

</details>

**Q80 (multiple — select all that apply).** Which practices break or weaken the conformal guarantee?

- (A) Using the calibration points also for early stopping of the model.
- (B) Using linear interpolation between calibration scores at level $1-\alpha$.
- (C) Applying it to a time series with a trend.
- (D) Computing the threshold with `torch.kthvalue` and $k=\lceil(n+1)(1-\alpha)\rceil$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: model selection on those points breaks exchangeability.
- (B) Right: loses up to $1/n$ of coverage.
- (C) Right: not exchangeable.
- (D) Wrong: this is the exact recipe.

</details>

**Q81 (multiple — select all that apply).** Under covariate shift or temporal drift, which methods are designed to retain (approximate or long-run) coverage?

- (A) Weighted conformal prediction with likelihood-ratio weights.
- (B) Adaptive conformal inference (ACI).
- (C) A larger calibration set from the old distribution.
- (D) Temperature scaling before conformalizing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (C) Wrong: more old data does not represent the new distribution.
- (D) Wrong: calibrating the probabilities in the old distribution does not fix shift.

</details>

**Q82 (single).** The pinball loss $\rho_\tau(r)=\max(\tau r,(\tau-1)r)$ with $\tau=0.9$ and residual $r=y-\hat q=-2$ equals

- (A) 1.8
- (B) 0.2
- (C) $-1.8$
- (D) 2.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\max(0.9\cdot(-2),\,(-0.1)\cdot(-2))=\max(-1.8,0.2)=0.2$. Over-predicting the 0.9 quantile is cheap; under-predicting it ($r=+2$) costs $1.8$.

- (A) Wrong: that is the value for $r=+2$.
- (C) Wrong: the loss is never negative.
- (D) Wrong: that would be absolute error.

</details>

**Q83 (single).** Class-conditional (Mondrian) conformal classification

- (A) uses one threshold for all classes.
- (B) computes a separate threshold from the calibration points of each class, giving $1-\alpha$ coverage within each class.
- (C) needs no calibration data.
- (D) always gives smaller sets than marginal LAC.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is marginal conformal.
- (C) Wrong: it needs enough calibration points *per class*.
- (D) Wrong: Exercise 30.11 showed larger sets (1.16 vs 1.00).

</details>

**Q84 (multiple — select all that apply).** About adaptive conformal inference with $\alpha_t\leftarrow\alpha_t+\gamma(\alpha-\mathrm{err}_t)$:

- (A) After a miss ($\mathrm{err}_t=1$), $\alpha_t$ decreases, so the next interval is wider.
- (B) Its long-run miscoverage converges to $\alpha$ for any data sequence.
- (C) It requires exchangeability.
- (D) $\gamma$ trades adaptation speed against the stability of the interval width.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: $\alpha_t$ drops by $\gamma(1-\alpha)$, so the quantile level $1-\alpha_t$ rises.
- (B) Right: a deterministic guarantee (Gibbs & Candès, 2021); Exercise 30.13 printed 0.900.
- (C) Wrong: that is the point of ACI.
- (D) Right.

</details>

---

## Part I — Sampling (HMC, SGLD) and Gaussian processes (Q85–Q93)

**Q85 (single).** In HMC, a proposal $(\theta',r')$ from $(\theta,r)$ is accepted with probability

- (A) $\min\big(1,e^{H(\theta,r)-H(\theta',r')}\big)$
- (B) $\min\big(1,e^{H(\theta',r')-H(\theta,r)}\big)$
- (C) always 1, since leapfrog conserves energy
- (D) $\tfrac12$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Accept if the energy decreased; otherwise with probability $e^{-\Delta H}$.

- (B) Wrong sign: it would favour energy increases.
- (C) Wrong: leapfrog conserves a *shadow* Hamiltonian, not $H$ exactly.
- (D) Wrong.

</details>

**Q86 (multiple — select all that apply).** Properties of the leapfrog integrator used in HMC:

- (A) Volume preserving.
- (B) Time reversible.
- (C) Conserves the Hamiltonian exactly.
- (D) Symplectic (the same integrator as velocity Verlet in MD).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: the energy error is $O(\varepsilon^2)$ and bounded, which is why a Metropolis step is needed.

</details>

**Q87 (single).** In the SGLD update $\theta\leftarrow\theta-\frac\eta2\nabla\tilde U(\theta)+\xi$, the injected noise $\xi$ is

- (A) $\mathcal N(0,\eta^2I)$
- (B) $\mathcal N(0,\eta I)$
- (C) $\mathcal N(0,I)$
- (D) zero after burn-in

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Variance $\eta$, i.e. standard deviation $\sqrt\eta$ (our code: `torch.randn_like(w) * lr ** 0.5`). This matches the Langevin diffusion discretized with step $\eta/2$ for the drift.

- (A) Wrong: too little noise; SGLD would act like SGD.
- (C) Wrong: independent of the step size, far too much for small $\eta$.
- (D) Wrong: the noise is what makes it a sampler.

</details>

**Q88 (multiple — select all that apply).** In SGLD with minibatches of size $|\mathcal B|$ from $N$ points:

- (A) The minibatch log-likelihood must be scaled by $N/|\mathcal B|$.
- (B) Without that scaling, the samples come from a far too wide distribution.
- (C) Minibatch gradient noise is negligible compared with the injected noise as $\eta\to0$.
- (D) A Metropolis–Hastings correction is required at every step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Right: it estimates the full-data likelihood; without it the posterior corresponds to only $|\mathcal B|$ points.
- (C) Right: the injected noise scales as $\sqrt\eta$, the gradient noise as $\eta$ (Welling & Teh's argument).
- (D) Wrong: SGLD skips it (one source of its bias at finite step size, seen in Section 30.9).

</details>

**Q89 (multiple — select all that apply).** Which are sound ways to check whether an MCMC sampler has mixed?

- (A) Running several chains from different starting points and comparing them ($\hat R$).
- (B) Estimating the effective sample size.
- (C) Inspecting trace plots.
- (D) Observing an acceptance rate of 1.0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: high acceptance says nothing about exploration; Section 30.9 describes a fixed-path-length HMC run with acceptance 1.00 whose standard-deviation estimates were off by about 20%, because fixed-length trajectories nearly closed on themselves.

</details>

**Q90 (single).** The GP posterior predictive variance at $x_\ast$ (noise-free function value) is

- (A) $k(x_\ast,x_\ast)-\mathbf k_\ast^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}\mathbf k_\ast$
- (B) $k(x_\ast,x_\ast)+\mathbf k_\ast^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}\mathbf k_\ast$
- (C) $\mathbf k_\ast^\top\mathbf y$
- (D) $\sigma_n^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Prior variance minus the information gained from the data.

- (B) Wrong sign: data would increase uncertainty.
- (C) Wrong: that is not even a variance.
- (D) Wrong: the noise variance is added for noisy observations, not the function's posterior variance.

</details>

**Q91 (single).** Given a Cholesky factor $\mathbf L$ of $\mathbf K+\sigma_n^2\mathbf I$, $\log\det(\mathbf K+\sigma_n^2\mathbf I)$ equals

- (A) $\sum_i\log L_{ii}$
- (B) $2\sum_i\log L_{ii}$
- (C) $\log\sum_iL_{ii}$
- (D) $\big(\sum_iL_{ii}\big)^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\det(\mathbf L\mathbf L^\top)=(\prod_iL_{ii})^2$.

- (A) Wrong: half the value.
- (C), (D) Wrong: sums are not products.

</details>

**Q92 (multiple — select all that apply).** Good practice for exact GP regression in PyTorch:

- (A) Work in `float64`.
- (B) Add a small jitter to the diagonal if the Cholesky factorization fails.
- (C) Expect $O(N^3)$ time and $O(N^2)$ memory.
- (D) Fit length scale and noise by maximizing the log marginal likelihood.
- (E) Hyperparameters are unnecessary: a GP has none.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) Wrong: the kernel's length scale, signal variance and the noise are hyperparameters (Section 30.10 fitted all three).

</details>

**Q93 (multiple — select all that apply).** Far from all training inputs, an RBF-kernel GP's predictive distribution

- (A) has a mean that reverts to the prior mean (0 here).
- (B) has a standard deviation that approaches the prior signal standard deviation (plus noise).
- (C) becomes infinitely confident.
- (D) behaves like a ReLU network's softmax, saturating at 0 or 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** Section 30.10 printed a std of about 0.8 at $x=\pm3$ with signal std 0.89.

- (C), (D) Wrong: that is the failure mode of ReLU networks that GPs avoid.

</details>

---

## Part J — Evaluating uncertainty and active learning (Q94–Q100)

**Q94 (single).** An OOD detector's AUROC is

- (A) the accuracy at the best threshold.
- (B) the probability that a randomly chosen OOD input receives a higher uncertainty score than a randomly chosen in-distribution input.
- (C) the fraction of OOD inputs detected at 95% recall.
- (D) the area under the reliability diagram.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It equals the normalized Mann–Whitney $U$ statistic (computed from ranks in Section 30.11).

- (A) Wrong: AUROC is threshold-free.
- (C) Wrong: that describes FPR at 95% TPR, a different metric.
- (D) Wrong: unrelated.

</details>

**Q95 (single).** A detector scores OOD inputs by predictive entropy and gets AUROC 0.08. What does this mean?

- (A) The detector is nearly perfect.
- (B) OOD inputs get *lower* entropy (more confident predictions) than in-distribution inputs.
- (C) A bug: AUROC cannot be below 0.5.
- (D) The OOD set is too small.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 30.11's ReLU classifier was more confident on a far-away cluster than on its own data.

- (A) Wrong: flipping the score would give 0.92, but the method as designed fails.
- (C) Wrong: AUROC ranges from 0 to 1; below 0.5 means anti-correlated ranking.
- (D) Wrong: 2,000 OOD points are plenty.

</details>

**Q96 (multiple — select all that apply).** About selective prediction:

- (A) The risk–coverage curve plots the error on the retained inputs against the fraction retained.
- (B) The area under it (AURC) summarizes the quality of the confidence ranking.
- (C) A perfect confidence ranking puts all errors among the least confident inputs.
- (D) "Coverage" here means the same as conformal coverage of prediction sets.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: here coverage is the fraction of inputs on which the model answers; conformal coverage is the probability that the set contains the label.

</details>

**Q97 (multiple — select all that apply).** Which approaches are designed to make predictions less confident far from the training data?

- (A) Last-layer Laplace approximation (Kristiadi et al., 2020).
- (B) A Gaussian-process output layer on distance-preserving features.
- (C) Training longer with cross-entropy and no regularization.
- (D) Exact Gaussian processes with a stationary kernel.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: makes overconfidence worse (Q22).

</details>

**Q98 (single).** In Worked example 1 (active learning of a Morse potential), the next point to label is the candidate with

- (A) the lowest predicted energy.
- (B) the largest ensemble standard deviation.
- (C) the largest distance from the origin.
- (D) a random index.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Query where members disagree most (already labelled points are masked).

- (A) Wrong: that is optimization, not uncertainty sampling.
- (C) Wrong: unrelated to uncertainty.
- (D) Wrong: that is the baseline.

</details>

**Q99 (multiple — select all that apply).** Which are good practices when evaluating uncertainty?

- (A) Report both near-OOD and far-OOD results.
- (B) Add AUPR or FPR at 95% TPR when in- and out-of-distribution sets are imbalanced.
- (C) Tune the OOD threshold on the OOD test set.
- (D) Report in-distribution calibration (NLL, ECE) as well as OOD detection.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: that leaks test information; use a separate validation set (or a threshold-free metric).

</details>

**Q100 (single).** Under increasing input shift, a model's accuracy drops from 0.91 to 0.59 while its mean confidence stays about 0.90–0.94. What is the correct diagnosis?

- (A) The model is well calibrated under shift.
- (B) The model is increasingly overconfident under shift; in-distribution calibration does not transfer.
- (C) The shift is too small to matter.
- (D) Temperature scaling on the original validation set would fix it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** This is Section 30.11's last table and Ovadia et al.'s main finding.

- (A) Wrong: a 0.3–0.35 gap between confidence and accuracy.
- (C) Wrong: accuracy fell by 32 points.
- (D) Wrong: a temperature fitted in distribution cannot anticipate the shift.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can choose, implement and evaluate UQ methods for a research project. |
| 75–89 | Solid: revisit the parts where you lost points, especially conformal details and Laplace. |
| 60–74 | Working knowledge: redo the chapter's code blocks and Exercises 30.4, 30.6, 30.9. |
| below 60 | Reread [Chapter 30](../chapters/30-uncertainty-bayesian.md) section by section, running every block. |
