# Chapter 11 quiz — Initialization, normalization and regularization

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions covering every concept section of [Chapter 11](../chapters/11-init-norm-regularization.md). **Single** questions have exactly one correct option; **multiple** questions have one or more and you should select all of them. Work each question out (with pen and paper for the derivations) before opening the answer. Every answer explains why each option is right or wrong; outputs quoted in questions were checked with PyTorch 2.x.

## Part A — Signal propagation (Q1–Q8)

**Q1 (single).** In a deep network with i.i.d. zero-mean weights of variance $\sigma_w^2$ and width $n$, without normalization, how does the activation scale change with depth $L$ when $n\sigma_w^2c_\phi\neq1$?

- (A) Exponentially in $L$.
- (B) Linearly in $L$.
- (C) It does not change; only the gradients change.
- (D) Logarithmically in $L$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Each layer multiplies the second moment by the same factor, so after $L$ layers the scale is the factor to the power $L/2$.
- (B), (D) Wrong functional forms.
- (C) Wrong: both forward activations and backward gradients are affected.

</details>

**Q2 (single).** For $z_i=\sum_{j=1}^n W_{ij}h_j$ with $W_{ij}$ i.i.d., zero mean, variance $\sigma_w^2$, independent of $h$, what is $\operatorname{Var}(z_i)$?

- (A) $n^2\sigma_w^2\,\mathbb E[h_j^2]$
- (B) $n\sigma_w^2\,\mathbb E[h_j^2]$
- (C) $\sigma_w^2\operatorname{Var}(h_j)$
- (D) $n\sigma_w^2\operatorname{Var}(h_j)$ only if $h$ has zero mean, otherwise undefined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: $\operatorname{Var}(W h)=\mathbb E[W^2]\mathbb E[h^2]-(\mathbb E[W]\mathbb E[h])^2=\sigma_w^2\mathbb E[h^2]$ per term; $n$ independent terms add.

- (A) Wrong: the terms are uncorrelated, so variances add ($n$, not $n^2$).
- (C) Wrong: misses the factor $n$ and uses the variance instead of the second moment.
- (D) Wrong: the formula holds for any $h$ with the second moment; with zero-mean $h$ the second moment equals the variance.

</details>

**Q3 (multiple — select all that apply).** In the chapter's 30-layer experiment with width 256, which set-ups kept the RMS activation of order 1 at layer 30?

- (A) ReLU with $\sigma_w=\sqrt{2/n}$
- (B) ReLU with $\sigma_w=1/\sqrt n$
- (C) tanh with $\sigma_w=0.1\approx1.6/\sqrt n$
- (D) tanh with $\sigma_w=0.01$
- (E) tanh with $\sigma_w=\sqrt{2/n}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Printed 0.78 at layer 30: the Kaiming scale.
- (B) Wrong: decayed to $2.6\times10^{-5}$ (factor $1/\sqrt2$ per layer).
- (C) Correct: 0.63, close to the tanh gain $5/3$.
- (D) Wrong: collapsed to $10^{-24}$.
- (E) Correct: 0.55.

</details>

**Q4 (single).** Why is tanh more forgiving than ReLU of a slightly too large weight scale?

- (A) tanh outputs are always positive.
- (B) tanh is linear.
- (C) tanh is bounded and contracting for large inputs, so activations cannot explode; they settle at a fixed point.
- (D) tanh has a larger derivative.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: tanh is odd.
- (B) Wrong: only near 0.
- (C) $|\tanh z|\le\min(|z|,1)$: forward activations stay bounded (though too large a scale saturates units and kills gradients).
- (D) Wrong: $\tanh'(z)\le1$, equal to 1 only at 0.

</details>

**Q5 (multiple — select all that apply).** Which quantities appear in the per-layer factor for *gradient* propagation through $h=\phi(Wh_\text{prev})$?

- (A) The fan-out $n_\text{out}$ of the layer (the number of rows of $W$ that gradients are summed over).
- (B) $\sigma_w^2$.
- (C) $\mathbb E[\phi'(z)^2]$.
- (D) The learning rate.
- (E) The batch size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

$\partial\mathcal L/\partial h_\text{prev}=W^\top(\phi'(z)\odot\partial\mathcal L/\partial h)$: summing over the $n_\text{out}$ outputs gives the factor $n_\text{out}\sigma_w^2\mathbb E[\phi'^2]$.

- (D), (E) Wrong: they affect the update, not the propagation through the network at initialization.

</details>

**Q6 (single).** A network's activations are all saturated tanh units ($|h|\approx1$). Why can't Adam fix this quickly?

- (A) Adam has no momentum.
- (B) Adam does not support tanh.
- (C) Saturation only affects the forward pass.
- (D) The gradients through saturated units are nearly zero, so there is almost no signal for any optimizer to rescale; and Adam's per-parameter normalization divides noise by noise.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A) Wrong statements about Adam.
- (C) Wrong: saturation kills gradients in the backward pass.
- (D) $\tanh'(z)=1-\tanh^2(z)\approx0$; Adam can amplify tiny gradients, but their direction is dominated by noise.

</details>

**Q7 (single).** For ReLU, $\mathbb E[\mathrm{ReLU}(z)^2]$ for $z\sim\mathcal N(0,\sigma^2)$ equals:

- (A) $\sigma^2/2$
- (B) $2\sigma^2$
- (C) $\sigma^2/\pi$
- (D) $\sigma^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: by symmetry $\mathbb E[z^2\mathbb 1_{z>0}]=\tfrac12\mathbb E[z^2]$.

- (B) Wrong.
- (C) Wrong: $\sigma^2/(2\pi)$ is the squared *mean* of ReLU, $(\mathbb E[\mathrm{ReLU}(z)])^2$; this option is a distractor.
- (D) Wrong: that is the identity's value.

</details>

**Q8 (multiple — select all that apply).** Which architectural or training features reduce the sensitivity to initialization scale?

- (A) Normalization layers (BatchNorm, LayerNorm).
- (B) Residual connections with small initial branches.
- (C) Removing all biases.
- (D) Data-dependent initialization such as LSUV.
- (E) Using a deeper network.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Re-standardize activations whatever the weight scale.
- (B) Blocks start near the identity.
- (C) Wrong: biases are not the cause of the scale problem.
- (D) Calibrates scales on real data.
- (E) Wrong: depth amplifies the problem.

</details>

## Part B — Xavier/Glorot and fans (Q9–Q18)

**Q9 (single).** Xavier/Glorot initialization uses which variance?

- (A) $1/(n_\text{in}n_\text{out})$
- (B) $2/(n_\text{in}+n_\text{out})$
- (C) $1/n_\text{in}$
- (D) $2/n_\text{in}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (B) A compromise between the forward condition $n_\text{in}\sigma^2=1$ and the backward condition $n_\text{out}\sigma^2=1$.
- (C) Wrong: LeCun initialization (forward only).
- (D) Wrong: Kaiming for ReLU.

</details>

**Q10 (single).** What is the bound $a$ of `xavier_uniform_` with gain 1 for a `(400, 600)` weight?

- (A) $\sqrt{3/600}\approx0.0707$
- (B) $1/\sqrt{600}\approx0.0408$
- (C) $\sqrt{6/1000}\approx0.0775$
- (D) $\sqrt{2/1000}\approx0.0447$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: $U(-a,a)$ has variance $a^2/3$; setting it to $2/1000$ gives $a=\sqrt{6/1000}=0.0775$ (printed in the chapter).

- (A) Wrong: a Kaiming-like fan-in bound without gain.
- (B) Wrong: PyTorch's default `Linear` bound.
- (D) Wrong: that is the standard deviation, not the bound.

</details>

**Q11 (single).** What are fan-in and fan-out of a `Conv2d(16, 32, kernel_size=3)` weight?

- (A) 16 and 32
- (B) 48 and 96
- (C) 288 and 144
- (D) 144 and 288

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Working: weight shape `(32, 16, 3, 3)`; fan-in $=16\cdot9=144$, fan-out $=32\cdot9=288$ (verified with `_calculate_fan_in_and_fan_out`).

- (A) Wrong: ignores the kernel.
- (B) Wrong: multiplies by 3 instead of 9.
- (C) Wrong: swapped.

</details>

**Q12 (single).** For `Conv2d(16, 32, 3, groups=4)`, what is the fan-in?

- (A) 36
- (B) 576
- (C) 144
- (D) 16

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: weight shape `(32, 4, 3, 3)` (each group sees $16/4=4$ input channels); fan-in $=4\cdot9=36$.

- (C) Wrong: ignores groups.
- (D), (B) Wrong.

</details>

**Q13 (multiple — select all that apply).** Which values does `nn.init.calculate_gain` return?

- (A) `"relu"` → $\sqrt2$
- (B) `"tanh"` → $5/3$
- (C) `"sigmoid"` → 1
- (D) `"selu"` → $3/4$
- (E) `"leaky_relu", 0.2` → $\sqrt{2/1.2}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Verified (1.4142, 1.6667, 1, 0.75).
- (E) Wrong: the formula is $\sqrt{2/(1+a^2)}=\sqrt{2/1.04}=1.3868$; $a$ is squared.

</details>

**Q14 (single).** What is the fan-in of a `Conv1d(8, 4, kernel_size=5)` weight?

- (A) 20
- (B) 40
- (C) 8
- (D) 5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: weight `(4, 8, 5)`: $8\cdot5=40$; fan-out $4\cdot5=20$.

- (A) Wrong: that is the fan-out.
- (C), (D) Wrong.

</details>

**Q15 (multiple — select all that apply).** Which statements about `nn.init` functions are correct?

- (A) Their names end with `_` because they modify the tensor in place.
- (B) They can be applied to parameters with `requires_grad=True` because they run under `no_grad` internally.
- (C) They return a new tensor and leave the argument unchanged.
- (D) Applying them after the optimizer is created is fine; the optimizer references the same tensors.
- (E) They also reset the optimizer state.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) Wrong: they modify in place (and also return the tensor for convenience).
- (E) Wrong: optimizers are unaware of re-initialization.

</details>

**Q16 (single).** Why does Glorot's compromise use both fans?

- (A) To make the weights orthogonal.
- (B) Because PyTorch requires both.
- (C) To preserve variance in the forward pass and gradient variance in the backward pass as well as possible when $n_\text{in}\neq n_\text{out}$.
- (D) To account for the batch size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (B), (A), (D) Wrong.
- (C) The two conditions cannot both hold unless the fans are equal.

</details>

**Q17 (multiple — select all that apply).** For a tanh network initialized with `xavier_normal_(w, gain=5/3)`, which statements hold?

- (A) The standard deviation is $\frac53\sqrt{2/(n_\text{in}+n_\text{out})}$.
- (B) The gain compensates for tanh's contraction of the signal.
- (C) For a `(400, 600)` weight, the standard deviation is about 0.0745.
- (D) The gain makes tanh activations saturate.
- (E) The gain is the same as for ReLU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B) Correct.
- (C) Correct: $\frac53\times0.0447=0.0745$ (chapter printed 0.0746 empirically).
- (D) Wrong: it is chosen to avoid both decay and saturation.
- (E) Wrong: $5/3\neq\sqrt2$.

</details>

**Q18 (single).** A depthwise convolution `Conv2d(64, 64, 3, groups=64)` is initialized with Kaiming (ReLU, fan-in). What is the standard deviation?

- (A) $\sqrt{2/64}\approx0.177$
- (B) $\sqrt{2/585}\approx0.058$
- (C) $\sqrt{2/576}\approx0.059$
- (D) $\sqrt{2/9}\approx0.471$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Working: weight `(64, 1, 3, 3)`, fan-in $=1\cdot9=9$.

- (A) Wrong: ignores the kernel and groups.
- (B) Wrong: Xavier with both fans.
- (C) Wrong: uses the fan-out.

</details>

## Part C — Kaiming/He initialization and PyTorch defaults (Q19–Q28)

**Q19 (single).** Kaiming initialization for ReLU in fan-in mode uses variance:

- (A) $2/n_\text{in}$
- (B) $2/(n_\text{in}+n_\text{out})$
- (C) $1/(3n_\text{in})$
- (D) $1/n_\text{in}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Compensates ReLU's halving of the second moment.
- (D) LeCun; (B) Xavier; (C) PyTorch's `Linear` default.

</details>

**Q20 (single).** What distribution does `nn.Linear(n_in, n_out)` use for its weight by default?

- (A) $U(-\sqrt{6/(n_\text{in}+n_\text{out})},\sqrt{6/(n_\text{in}+n_\text{out})})$
- (B) $U(-1/\sqrt{n_\text{in}},1/\sqrt{n_\text{in}})$
- (C) $\mathcal N(0,2/n_\text{in})$
- (D) All zeros

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

`reset_parameters` calls `kaiming_uniform_(weight, a=math.sqrt(5))`, which simplifies to this interval (the chapter measured `max|w| = 0.03162` for $n=1000$).

- (A) Xavier uniform.
- (C) Kaiming normal (not the default).
- (D) Wrong.

</details>

**Q21 (single).** What is the variance of PyTorch's default `Linear` weight, relative to $1/n_\text{in}$?

- (A) 1/2
- (B) 2
- (C) 1/3
- (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: $U(-b,b)$ with $b=1/\sqrt n$ has variance $b^2/3=1/(3n)$ (measured 0.3332).

- (A), (D), (B) Wrong.

</details>

**Q22 (multiple — select all that apply).** What does `nn.init.kaiming_uniform_(w, a=math.sqrt(5))` imply?

- (A) The nonlinearity defaults to `"leaky_relu"` with slope $a=\sqrt5$.
- (B) The gain is $\sqrt{2/(1+5)}=1/\sqrt3$.
- (C) The bound is $g\sqrt{3/n_\text{in}}=1/\sqrt{n_\text{in}}$.
- (D) It is intended to be the optimal init for a leaky ReLU with slope $\sqrt5$.
- (E) It reproduces a historical default.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) The arithmetic.
- (D) Wrong: nobody uses slope $\sqrt5$; the value was chosen to reproduce the old interval.
- (E) Correct (the PyTorch source comment says so).

</details>

**Q23 (single).** What is the default bias initialization of `nn.Linear(n_in, n_out)`?

- (A) Ones.
- (B) Zeros.
- (C) $\mathcal N(0,1)$.
- (D) $U(-1/\sqrt{n_\text{in}},1/\sqrt{n_\text{in}})$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B) Common in custom inits, not the default.
- (C), (A) Wrong.
- (D) Same bound as the weight (printed `max|b| 0.03157` for $n=1000$).

</details>

**Q24 (multiple — select all that apply).** In the chapter's deep ReLU test (20 layers), what was observed with PyTorch's default initialization compared with Kaiming?

- (A) The RMS activation decreased by about 12× from layer 1 to layer 19.
- (B) The default biases kept a small signal alive in deep layers.
- (C) SGD barely reduced the loss in 300 steps (0.49 versus a target variance of about 0.5).
- (D) Kaiming reached a loss of about 0.0002.
- (E) Default initialization trained faster.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Printed results and their interpretation.
- (E) Wrong.

</details>

**Q25 (single).** When might you choose `mode="fan_out"` for Kaiming initialization?

- (A) To preserve the variance of gradients in the backward pass (common for convolutional layers in ResNets).
- (B) When the batch size is small.
- (C) When the network has no non-linearity.
- (D) Never; it is deprecated.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) torchvision's ResNets use `kaiming_normal_(mode="fan_out", nonlinearity="relu")`.
- (C), (B), (D) Wrong.

</details>

**Q26 (single).** For leaky ReLU with slope $a$, what is the Kaiming variance (fan-in)?

- (A) $2/n$
- (B) $2/((1+a^2)n)$
- (C) $2/((1+a)n)$
- (D) $(1+a^2)/(2n)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Working: $\mathbb E[\phi^2]=\frac{1+a^2}{2}\sigma_z^2$, so $n\sigma_w^2\frac{1+a^2}{2}=1$.

- (A) Wrong: only for $a=0$.
- (C) Wrong: $a$ must be squared.
- (D) Wrong: inverted.

</details>

**Q27 (multiple — select all that apply).** Which statements about initializing a *slice* such as `nn.init.kaiming_normal_(w[:500])` are correct?

- (A) It modifies `w` because the slice is a view.
- (B) Fans are computed from the slice's shape.
- (C) It raises because slices cannot be initialized.
- (D) The rest of `w` is unchanged.
- (E) It requires `w.contiguous()` first.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct (the chapter measured var × fan-out ≈ 2.004 on a `(500, 1000)` slice).
- (C), (E) Wrong: basic slicing gives a view that can be filled in place.

</details>

**Q28 (single).** Which one-line change made the chapter's 20-layer ReLU MLP trainable?

- (A) Using float64.
- (B) Increasing the learning rate.
- (C) Replacing the default init with `kaiming_normal_(nonlinearity="relu")` and zero biases.
- (D) Removing the last layer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (B) Larger LR does not fix vanishing activations and risks divergence.
- (C) That was the only difference between the two runs.
- (D), (A) Irrelevant.

</details>

## Part D — Beyond Xavier and Kaiming (Q29–Q38)

**Q29 (single).** What is the main property of orthogonal initialization for a deep *linear* network?

- (A) It guarantees zero training loss.
- (B) It makes the weights sparse.
- (C) It is equivalent to Xavier initialization.
- (D) All singular values of the input–output Jacobian equal 1 (dynamical isometry).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A) Wrong.
- (C) Wrong: Xavier preserves the expected squared norm, not every singular value (the Gaussian product had singular values from $2\times10^{-9}$ to 5).
- (D) A product of orthogonal matrices is orthogonal (the chapter printed singular values exactly 1 after 50 layers).

</details>

**Q30 (multiple — select all that apply).** For `w = torch.empty(3, 5)` and `nn.init.orthogonal_(w)`, which hold?

- (A) `w @ w.T` is the $3\times3$ identity (orthonormal rows).
- (B) `w.T @ w` is the $5\times5$ identity.
- (C) For a `(5, 3)` matrix, the columns are orthonormal.
- (D) The result is scaled by `gain` (default 1).
- (E) It raises because the matrix is not square.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C) Verified.
- (B) Wrong: a rank-3 matrix cannot give a $5\times5$ identity.
- (D) Correct.
- (E) Wrong: non-square shapes are supported.

</details>

**Q31 (single).** In a residual block $h\leftarrow h+F(h)$, why initialize the last layer of $F$ (or the last BatchNorm $\gamma$) to zero?

- (A) So each block starts as the identity, keeping the signal and gradient scales independent of depth at initialization.
- (B) To save memory.
- (C) Because zero is the optimum of weight decay.
- (D) To make the network linear forever.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) The chapter verified that blocks act as identities at init.
- (B), (C) Wrong motivations.
- (D) Wrong: gradients still flow into the zero layer (its gradient depends on the non-zero input to it), so it moves away from zero immediately.

</details>

**Q32 (single).** A binary classifier has 1 % positives. Setting the output bias to $\log(0.01/0.99)$ makes the initial loss approximately:

- (A) 1
- (B) The entropy of the labels, about 0.056–0.066
- (C) $\log2\approx0.693$
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

The initial prediction equals the prior, so the BCE equals the label entropy $-[\pi\log\pi+(1-\pi)\log(1-\pi)]=0.056$ for $\pi=0.01$ (the chapter's sample, with an empirical rate slightly above 1 %, gave 0.066).

- (C) Wrong: that is the loss of predicting 0.5.
- (D), (A) Wrong.

</details>

**Q33 (multiple — select all that apply).** A network has all weights *and* biases initialized to the same constant 0.5. Which statements are true?

- (A) All hidden units in a layer compute the same function.
- (B) All hidden units receive identical gradients, so they stay identical forever under gradient descent (symmetry is never broken).
- (C) Random initialization is needed to break this symmetry.
- (D) Dropout would also break the symmetry during training.
- (E) Adam breaks the symmetry automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A), (B) Verified: the gradient rows of the first layer are equal.
- (C) Correct: the standard remedy.
- (D) Correct: random masks make units receive different gradients (a slow and noisy way to break symmetry).
- (E) Wrong: Adam applies the same per-coordinate update to identical coordinates.

</details>

**Q34 (single).** With *all* weights and biases of `Linear(3,4) → Tanh → Linear(4,1)` set to zero, which parameters receive a non-zero gradient from `out.sum().backward()`?

- (A) All of them.
- (B) Only the first layer's weights.
- (C) Only the bias of the last layer.
- (D) None.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: hidden activations are $\tanh(0)=0$, so the last weight's gradient (∝ activations) is 0; the first layer's gradient is multiplied by the zero last weight; only the last bias gets $\partial\mathcal L/\partial b=$ batch size (verified: 10 for 10 inputs).

- (A), (B), (D) Wrong.

</details>

**Q35 (multiple — select all that apply).** Which statements about `model.apply(fn)` are correct?

- (A) It calls `fn` on every submodule recursively, including the root module.
- (B) A typical `fn` dispatches on `isinstance(m, nn.Linear)` etc.
- (C) It only visits parameters, not modules.
- (D) It returns the model, so it can be chained.
- (E) It must be called before moving the model to a device.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct ([Chapter 7](../chapters/07-nn-module.md)).
- (C) Wrong: it visits modules.
- (E) Wrong: in-place inits work on any device.

</details>

**Q36 (single).** What does LSUV do?

- (A) Normalizes the input data only.
- (B) Learns the initialization with gradient descent.
- (C) Initializes all weights to unit variance.
- (D) Initializes weights orthogonally, then rescales each layer so that its output variance on a real batch is 1, layer by layer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (C), (A) Wrong.
- (D) Layer-sequential unit-variance (Mishkin and Matas, 2016).

</details>

**Q37 (single).** What is the default initialization of `nn.Embedding` weights?

- (A) $\mathcal N(0,1)$
- (B) $U(-1/\sqrt d,1/\sqrt d)$
- (C) Zeros
- (D) Orthogonal

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Verified (empirical std 1.0); transformer code often re-initializes with `trunc_normal_(std=0.02)`.
- (B), (C), (D) Wrong.

</details>

**Q38 (multiple — select all that apply).** Why initialize the *output* layer of a regression network or a policy network with small weights?

- (A) Initial predictions are nearly constant, avoiding huge initial losses and gradients.
- (B) In RL, a near-uniform initial policy keeps exploration high.
- (C) It makes the network linear.
- (D) It prevents the earlier layers from receiving large, noisy gradients at the start.
- (E) It removes the need for a learning rate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C), (E) Wrong.

</details>

## Part E — Batch normalization (Q39–Q52)

**Q39 (single).** For an input of shape `(N, C, H, W)`, over which axes does `nn.BatchNorm2d` compute its statistics?

- (A) Over all axes at once.
- (B) Over `N`, `H` and `W`, separately for each channel.
- (C) Over `H` and `W`, separately for each example and channel.
- (D) Over `C`, separately for each example.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no such standard layer.
- (B) One mean and variance per channel, from $N\cdot H\cdot W$ values.
- (C) That is InstanceNorm.
- (D) That is closer to LayerNorm over channels.

</details>

**Q40 (multiple — select all that apply).** Which statements about PyTorch's BatchNorm running statistics are correct?

- (A) `running = (1 - momentum) * running + momentum * batch_stat`, with `momentum=0.1` by default.
- (B) The running variance is updated with the *unbiased* batch variance.
- (C) Normalization in train mode uses the *biased* batch variance.
- (D) `momentum` in BatchNorm has the same meaning as in SGD with momentum.
- (E) `momentum=None` gives a cumulative (equal-weight) average.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Verified in the chapter (our from-scratch version matched PyTorch exactly).
- (D) Wrong: BatchNorm's momentum is the weight of the *new* value; SGD's momentum is the weight of the *old* velocity.

</details>

**Q41 (single).** A `BatchNorm1d(1)` (running mean 0 initially) sees the same batch with mean 5 three times in train mode. What is `running_mean`?

- (A) 1.5
- (B) 5.0
- (C) 1.355
- (D) 0.5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: $\hat\mu_k=(1-0.9^k)\cdot5$; $k=3$: $(1-0.729)\cdot5=1.355$.

- (A) Wrong: $3\times0.5$ ignores the compounding.
- (B) Wrong: requires many steps.
- (D) Wrong: that is after one step.

</details>

**Q42 (single).** What happens when you call a `BatchNorm1d(4)` in train mode on an input of shape `(1, 4)`?

- (A) It returns the input unchanged.
- (B) It returns zeros.
- (C) It silently uses the running statistics.
- (D) `ValueError: Expected more than 1 value per channel when training ...`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (C), (A) Wrong. In eval mode the same call works (the chapter printed shape `(1, 4)`).
- (D) Verified: one value per channel has zero variance.

</details>

**Q43 (multiple — select all that apply).** Which are symptoms or causes of a BatchNorm train/eval discrepancy?

- (A) Validation loss in eval mode is much worse than when computed in train mode.
- (B) Very small or non-i.i.d. training batches.
- (C) Evaluating after very few training steps, before running statistics converge.
- (D) Using LayerNorm instead.
- (E) Distribution shift between training and test inputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) The signature symptom.
- (B), (C), (E) Causes (Exercise 11.13.3 shows running stats 35 % off after 10 steps).
- (D) Wrong: LayerNorm has no running statistics and therefore no such discrepancy.

</details>

**Q44 (single).** Why is the bias of a `Linear` or `Conv` layer that is immediately followed by BatchNorm redundant?

- (A) BatchNorm subtracts the per-channel mean, which removes any constant bias; its own $\beta$ provides the offset.
- (B) BatchNorm sets biases to zero during training.
- (C) It is not redundant.
- (D) Biases cannot be trained with BatchNorm.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Use `bias=False` to save parameters and computation.
- (B), (D), (C) Wrong.

</details>

**Q45 (multiple — select all that apply).** For $y=\mathrm{BN}(Wx)$ (train mode), which statements are true?

- (A) Scaling $W$ by any $\alpha>0$ leaves $y$ unchanged.
- (B) $\nabla_W\mathcal L$ is orthogonal to $W$.
- (C) $\|\nabla_W\mathcal L\|$ scales like $1/\|W\|$.
- (D) Weight decay on $W$ changes the function computed.
- (E) Without weight decay, SGD steps can only increase $\|W\|$ (up to second-order effects of the discrete steps, they increase it).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) Verified (cosine $\approx10^{-7}$).
- (C) Consequence of scale invariance.
- (D) Wrong: decay changes only $\|W\|$, i.e. the effective learning rate.
- (E) Correct: an orthogonal step increases the norm by Pythagoras (Exercise 11.13.14).

</details>

**Q46 (single).** In the BatchNorm backward formula, the input gradient of each channel is orthogonal to which vectors?

- (A) The running mean.
- (B) The constant vector and $\hat x$.
- (C) None.
- (D) The weights $\gamma$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) Output is invariant to shifting and scaling a channel's inputs, so the gradient has no component along $\mathbf 1$ or $\hat x$ (verified in Exercise 11.13.13 to $10^{-12}$).
- (D), (A), (C) Wrong.

</details>

**Q47 (single).** Folding BatchNorm (eval mode) into a preceding convolution gives which new weight for output channel $c$?

- (A) $W_c-\hat\mu_c$
- (B) $W_c\,\gamma_c$
- (C) $W_c\,\gamma_c/\sqrt{\hat\sigma^2_c+\epsilon}$
- (D) $W_c/\gamma_c$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

The bias becomes $s_c(b_c-\hat\mu_c)+\beta_c$ with $s_c=\gamma_c/\sqrt{\hat\sigma^2_c+\epsilon}$.

- (A), (D) Wrong.
- (B) Forgets the normalization.

</details>

**Q48 (multiple — select all that apply).** When fine-tuning a pretrained CNN with batch size 2, which BatchNorm strategies are sensible?

- (A) Keep BatchNorm layers in eval mode (frozen running statistics) while the rest trains.
- (B) Freeze BatchNorm's affine parameters too, or train them only.
- (C) Replace BatchNorm by GroupNorm and train from the pretrained weights as if nothing changed.
- (D) Use `nn.SyncBatchNorm` if several GPUs can pool their batches.
- (E) Set `momentum=1.0` so the running stats follow each tiny batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Standard practice for small-batch fine-tuning.
- (C) Wrong: GroupNorm computes different statistics, so the pretrained weights would see differently normalized activations.
- (D) Correct: statistics over the global batch.
- (E) Wrong: running stats would equal the last noisy batch.

</details>

**Q49 (single).** `nn.BatchNorm1d(3, track_running_stats=False)` is put in eval mode and applied to a batch. What statistics does it use?

- (A) None; it is the identity in eval mode.
- (B) It raises.
- (C) Running statistics initialized to 0 and 1.
- (D) The batch statistics, as in train mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (B) Wrong.
- (C) Wrong: there are no running buffers.
- (D) Verified: output columns have zero mean, and `running_mean` is `None`.

</details>

**Q50 (multiple — select all that apply).** What does `nn.BatchNorm2d(3).state_dict()` contain?

- (A) `weight`
- (B) `bias`
- (C) `running_mean` and `running_var`
- (D) `num_batches_tracked`
- (E) `momentum`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Verified; `num_batches_tracked` is an `int64` buffer.
- (E) Wrong: `momentum` is a Python attribute, not state.

</details>

**Q51 (single).** In the chapter's small-batch experiment, what happened with BatchNorm at batch size 4 compared with GroupNorm?

- (A) BatchNorm lost about 3–4 points of accuracy (0.934 vs 0.968); GroupNorm was unaffected by batch size.
- (B) GroupNorm's train-mode and eval-mode results differed.
- (C) Both failed completely.
- (D) BatchNorm was clearly better.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Printed results.
- (B) Wrong: GroupNorm has no batch dependence, so the two numbers were identical.
- (D), (C) Wrong.

</details>

**Q52 (multiple — select all that apply).** Which data-ordering choices corrupt BatchNorm training?

- (A) Batches sorted by class label.
- (B) Batches containing only one molecule size or one simulation temperature at a time.
- (C) Randomly shuffled batches.
- (D) Batches with all augmentations of a single image.
- (E) Stratified random batches.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Non-i.i.d. batches leak information through batch statistics and produce running statistics that differ from the batch statistics seen in training.
- (C), (E) Fine.

</details>

## Part F — LayerNorm, GroupNorm, InstanceNorm, RMSNorm (Q53–Q62)

**Q53 (single).** For an input of shape `(B, T, D)`, `nn.LayerNorm(D)` normalizes:

- (A) Over `B` for each `(T, D)` position.
- (B) Over `D` for each `(b, t)` position.
- (C) Over everything.
- (D) Over `T` and `D` for each `b`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is batch statistics.
- (B) `normalized_shape` refers to the trailing dimension(s).
- (C) Wrong.
- (D) That would be `LayerNorm([T, D])`.

</details>

**Q54 (single).** What happens with `nn.LayerNorm(6)` applied to an input of shape `(2, 6, 5, 5)`?

- (A) It broadcasts and works.
- (B) It normalizes over the channel axis.
- (C) `RuntimeError`: the last dimension (5) does not match `normalized_shape=[6]`.
- (D) It normalizes over the last axis of size 5.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (B), (D), (A) Wrong.
- (C) Verified: "expected input with shape [*, 6]". If the last dimension happened to be 6 it would silently normalize the wrong axis.

</details>

**Q55 (multiple — select all that apply).** Which equivalences hold (without affine parameters)?

- (A) `GroupNorm(1, C)` equals `LayerNorm([C, H, W])` on `(N, C, H, W)`.
- (B) `GroupNorm(C, C)` equals `InstanceNorm2d(C)`.
- (C) `GroupNorm(C, C)` equals `BatchNorm2d(C)` in train mode.
- (D) `LayerNorm(D)` equals `RMSNorm(D)` for zero-mean inputs (up to $\epsilon$).
- (E) `InstanceNorm2d` equals `BatchNorm2d` when the batch size is 1 (train mode, no affine).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B) Verified in the chapter.
- (C) Wrong: GroupNorm never uses the batch axis.
- (D) Correct: with zero mean, the RMS equals the standard deviation.
- (E) Correct: with $N=1$, per-channel statistics over $N\cdot H\cdot W$ are the instance statistics.

</details>

**Q56 (single).** What does RMSNorm omit compared with LayerNorm?

- (A) The division.
- (B) The learnable scale.
- (C) The epsilon.
- (D) The mean subtraction (and, in PyTorch's `nn.RMSNorm`, the bias).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (B), (A), (C) Wrong: those are kept.
- (D) $y=\gamma\odot x/\sqrt{\overline{x^2}+\epsilon}$; the chapter printed an output mean of 0.673 for RMSNorm versus 0.0 for LayerNorm.

</details>

**Q57 (multiple — select all that apply).** Which normalization layers behave identically in train and eval mode (by default)?

- (A) `nn.LayerNorm`
- (B) `nn.GroupNorm`
- (C) `nn.RMSNorm`
- (D) `nn.BatchNorm2d`
- (E) `nn.InstanceNorm2d` (default arguments)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) No running statistics.
- (D) Wrong.
- (E) Correct with defaults (`track_running_stats=False`).

</details>

**Q58 (single).** What does `nn.GroupNorm(4, 6)` do at construction?

- (A) Raises `ValueError` because 6 is not divisible by 4.
- (B) Creates 4 groups with sizes 2, 2, 1, 1.
- (C) Silently uses 3 groups.
- (D) Creates 6 groups.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Verified: "num_channels (6) must be divisible by num_groups (4)".
- (B), (C), (D) Wrong.

</details>

**Q59 (multiple — select all that apply).** Which statements about pre-norm and post-norm residual blocks are correct?

- (A) Pre-norm: $h\leftarrow h+F(\mathrm{LN}(h))$; post-norm: $h\leftarrow\mathrm{LN}(h+F(h))$.
- (B) Post-norm keeps the residual stream at unit RMS after every block.
- (C) In pre-norm the residual stream can grow with depth, so a final LayerNorm is usually placed before the output head.
- (D) Deep post-norm stacks typically need learning-rate warmup for stable training.
- (E) At initialization with small default weights, the chapter found that post-norm gradients reaching the first block were $10^{6}$ times smaller than in pre-norm.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct (the chapter measured RMS 1.00 for post-norm and growth from 1.0 to 1.4 for pre-norm).
- (E) Wrong: at initialization with small branches both delivered gradients of similar size; post-norm's problems appear as the branches grow during training.

</details>

**Q60 (single).** What are the defaults of `nn.InstanceNorm2d(C)`?

- (A) `affine=False`, `track_running_stats=True`
- (B) `affine=False`, `track_running_stats=False`
- (C) `affine=True`, `track_running_stats=True`
- (D) `affine=True`, `track_running_stats=False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) Verified; unlike BatchNorm, which defaults to `True, True`.
- (C), (D), (A) Wrong.

</details>

**Q61 (single).** Your 3D-CNN for simulation fields trains with batch size 2. Which normalization is the most natural default?

- (A) BatchNorm3d
- (B) Dropout
- (C) GroupNorm
- (D) No normalization ever

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Noisy statistics at batch size 2.
- (B) Not a normalization.
- (C) Independent of the batch size and works well for convolutional features.
- (D) Possible with careful init, but not the natural default.

</details>

**Q62 (multiple — select all that apply).** In `nn.LayerNorm(normalized_shape)`, which statements hold?

- (A) `weight` and `bias` have shape `normalized_shape`.
- (B) The variance used is the biased (population) variance.
- (C) `eps` defaults to `1e-5`.
- (D) It keeps running statistics.
- (E) Each normalized slice has mean 0 and (population) standard deviation $\approx1$ before the affine map.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Verified.
- (D) Wrong.

</details>

## Part G — Dropout (Q63–Q72)

**Q63 (single).** With `nn.Dropout(p=0.25)` in train mode, what is the value of a kept element whose input is 1?

- (A) 4.0
- (B) 1.0
- (C) 0.75
- (D) 1.333…

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Working: inverted dropout scales kept values by $1/(1-p)=1/0.75$.

- (A) $1/p$, wrong.
- (B) No scaling.
- (C) Would be "non-inverted" dropout scaled at test time.

</details>

**Q64 (multiple — select all that apply).** Which statements about inverted dropout are true?

- (A) $\mathbb E[y]=x$ in training.
- (B) In eval mode the layer is the identity.
- (C) The backward pass multiplies the gradient by the same mask and scale.
- (D) $\operatorname{Var}[y]=x^2p/(1-p)$ for a constant input $x$.
- (E) The mask is shared across all examples in the batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Shown in the chapter and Exercise 11.13.5.
- (E) Wrong: each element gets its own mask.

</details>

**Q65 (single).** Inside a custom module's `forward`, which call correctly disables dropout in eval mode?

- (A) `F.dropout(x, 0.1, training=self.training)`
- (B) `F.dropout(x, 0.1, inplace=True)`
- (C) `torch.dropout(x, 0.1, True)`
- (D) `F.dropout(x, 0.1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Ties the functional call to the module's mode.
- (C) Wrong: the third argument is `train=True`.
- (D), (B) Wrong: `training=True` by default (the chapter showed it still drops in "eval").

</details>

**Q66 (single).** What does `nn.Dropout(p=1.0)` return in train mode for `torch.ones(5)`?

- (A) An error.
- (B) All zeros.
- (C) All ones.
- (D) `inf` values.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) Verified; PyTorch special-cases $p=1$ to avoid dividing by zero.
- (D), (A), (C) Wrong.

</details>

**Q67 (multiple — select all that apply).** Why use `nn.Dropout2d` instead of `nn.Dropout` on convolutional feature maps?

- (A) Neighboring pixels are strongly correlated, so element-wise dropout is easily "filled in" and barely regularizes.
- (B) `Dropout2d` zeros entire channels per example.
- (C) `Dropout2d` is faster because it skips the backward pass.
- (D) It encourages independence between feature maps.
- (E) It does not rescale the kept channels.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) Wrong.
- (E) Wrong: kept channels are scaled by $1/(1-p)$.

</details>

**Q68 (single).** What does DropPath (stochastic depth) drop?

- (A) Individual activations.
- (B) Entire layers for all examples permanently.
- (C) The whole residual branch for a given example.
- (D) Individual weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Ordinary dropout.
- (B) Wrong: it is random per step and per example, and inactive in eval.
- (C) One Bernoulli draw per example per block, scaled by $1/(1-p)$; the example skips the block.
- (D) DropConnect.

</details>

**Q69 (multiple — select all that apply).** What is the "variance shift" problem of dropout before BatchNorm?

- (A) BatchNorm's running variance is estimated with dropout noise active.
- (B) In eval mode dropout is off, so the activations' variance differs from what BatchNorm expects.
- (C) It is solved by putting dropout after the last BatchNorm or using a small rate.
- (D) It affects LayerNorm in the same way.
- (E) It makes training diverge immediately.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Li et al. (2019).
- (D) Wrong: LayerNorm uses per-example statistics in both modes, so there is no running estimate to mismatch.
- (E) Wrong: it degrades eval performance, it does not cause divergence.

</details>

**Q70 (single).** For a linear model, dropout on the inputs is approximately equivalent to:

- (A) $L_1$ regularization.
- (B) No regularization.
- (C) Early stopping.
- (D) An $L_2$ penalty weighted by the per-feature variance (an adaptive ridge).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (C), (B) Wrong.
- (D) Wager, Wang and Liang (2013).

</details>

**Q71 (multiple — select all that apply).** Which statements about `nn.AlphaDropout` are correct?

- (A) It is designed for SELU networks.
- (B) It sets dropped units to the negative saturation value of SELU rather than to 0.
- (C) It preserves the mean and variance of the activations (self-normalizing property).
- (D) It is the recommended dropout for ReLU CNNs.
- (E) It is inactive in eval mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C), (E) Correct.
- (D) Wrong.

</details>

**Q72 (single).** Why is dropout's training loss not comparable with its validation loss?

- (A) The training loss is computed on a randomly perturbed (thinned) network, while validation uses the full network.
- (B) Validation uses a different loss function.
- (C) They are always comparable.
- (D) Dropout changes the labels.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Training loss with dropout is usually *higher* than the eval-mode loss on the same data.
- (D), (B), (C) Wrong.

</details>

## Part H — Weight decay (Q73–Q82)

**Q73 (single).** For plain SGD (no momentum), `weight_decay=λ` is equivalent to:

- (A) Clipping the weights to $[-\lambda,\lambda]$.
- (B) Adding $\frac\lambda2\|\theta\|^2$ to the loss.
- (C) Adding $\lambda\|\theta\|_1$ to the loss.
- (D) Dividing the learning rate by $1+\lambda$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

The update $\theta\leftarrow\theta-\eta(\nabla\mathcal L+\lambda\theta)$ is gradient descent on $\mathcal L+\frac\lambda2\|\theta\|^2$ (the chapter printed identical weights for both).

- (C) That is $L_1$.
- (D), (A) Wrong.

</details>

**Q74 (multiple — select all that apply).** Which statements about `torch.optim.Adam(weight_decay=λ)` versus `torch.optim.AdamW(weight_decay=λ)` are correct?

- (A) Adam adds $\lambda\theta$ to the gradient before the adaptive normalization (coupled $L_2$).
- (B) AdamW multiplies the parameters by $1-\eta\lambda$ separately from the adaptive step (decoupled).
- (C) Adam's default `weight_decay` is 0, AdamW's is 0.01.
- (D) They are identical when gradients are noisy.
- (E) With coupled decay, parameters with large gradient variance are regularized less.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) The definitions.
- (C) Verified.
- (D) Wrong: they differ precisely in how noise affects the decay.
- (E) Correct: $\lambda\theta$ is divided by a large $\sqrt{\hat v}$.

</details>

**Q75 (single).** With AdamW, `lr=0.01` and `weight_decay=0.1`, after 200 steps a parameter with zero data gradient has been multiplied by:

- (A) $e^{-20}$
- (B) $0.9^{200}$
- (C) $(1-0.001)^{200}\approx0.819$
- (D) 1 (unchanged)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: each step multiplies by $1-\eta\lambda=0.999$; $0.999^{200}=0.819$ (printed in the chapter).

- (A), (D) Wrong.
- (B) Uses $\lambda$ without $\eta$.

</details>

**Q76 (single).** In the chapter's two-coordinate experiment, why did Adam's coupled decay shrink the noise-free coordinate from 1 to 0.016 in 200 steps?

- (A) Adam multiplies by $1-\eta\lambda$.
- (B) Adam's epsilon is too large.
- (C) The noise in the other coordinate leaked into it.
- (D) Its only gradient was $\lambda w$, which Adam normalizes by $\sqrt{\hat v}\approx\lambda|w|$, so it moved at the full learning rate 0.01 per step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) That is AdamW.
- (B) Wrong.
- (C) Wrong: coordinates are independent in Adam.
- (D) Normalized steps of size ≈ η: 200 × 0.01 ≈ 2 is more than enough to reach ~0.

</details>

**Q77 (multiple — select all that apply).** Which parameters are commonly excluded from weight decay?

- (A) Biases.
- (B) LayerNorm/BatchNorm weights ($\gamma$) and biases ($\beta$).
- (C) Convolution kernels.
- (D) Linear weight matrices.
- (E) In some recipes, embeddings.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A), (B) The `dim() < 2` parameters.
- (C), (D) Wrong: these are what decay is for.
- (E) Correct: some recipes exclude them as well.

</details>

**Q78 (single).** What does this produce?

```python
# no-check
decay = [n for n, p in model.named_parameters() if p.dim() >= 2]
```

for `Sequential(Linear(16,64), LayerNorm(64), GELU(), Linear(64,64), BatchNorm1d(64), ReLU(), Linear(64,3))`?

- (A) `['0.weight', '3.weight', '6.weight']`
- (B) `['1.weight', '4.weight']`
- (C) All parameters.
- (D) `['0.weight', '1.weight', '3.weight', '4.weight', '6.weight']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Only the three linear weight matrices are 2-D (the chapter's version also included the embedding).
- (C), (B) Wrong.
- (D) Wrong: norm weights are 1-D.

</details>

**Q79 (multiple — select all that apply).** For weights followed by BatchNorm (scale-invariant), what does weight decay do?

- (A) It does not change the function computed by the network.
- (B) It reduces $\|W\|$, increasing the effective learning rate $\eta/\|W\|^2$.
- (C) It balances the norm growth caused by gradient steps, leading to an equilibrium effective learning rate.
- (D) It acts exactly like an $L_2$ penalty on the function.
- (E) It is useless and should always be turned off.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Exercise 11.13.14 simulates this.
- (D) Wrong: the function is invariant to $\|W\|$.
- (E) Wrong: it controls the training dynamics and matters in practice.

</details>

**Q80 (single).** On a least-squares problem, which optimizer configuration's *fixed point* is not the ridge solution with the same $\lambda$?

- (A) Adam with `weight_decay=λ` (coupled).
- (B) AdamW with `weight_decay=λ`.
- (C) SGD with `weight_decay=λ`.
- (D) SGD with an explicit $\frac\lambda2\|w\|^2$ penalty.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Its fixed point is where the total gradient (data + $\lambda w$) vanishes: the ridge solution, though reached along a different path.
- (B) AdamW's fixed point requires the normalized Adam step on the data gradient to balance $\lambda w$, a per-coordinate condition that differs from ridge (Exercise 11.13.9).
- (C), (D) Gradient descent on the ridge objective.

</details>

**Q81 (multiple — select all that apply).** Which statements about SGD with momentum and `weight_decay` in PyTorch are true?

- (A) The decay term $\lambda\theta$ is added to the gradient before the momentum buffer update.
- (B) The decay therefore also accumulates in the momentum buffer.
- (C) It is then not exactly the same as decoupled decay.
- (D) PyTorch applies decoupled decay for SGD.
- (E) The effective decay per step can exceed $\eta\lambda$ because of momentum.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C), (E) Correct; with momentum $\mu$ the steady-state decay rate is about $\eta\lambda/(1-\mu)$.
- (D) Wrong.

</details>

**Q82 (single).** A typical AdamW `weight_decay` value (e.g. 0.05–0.1) is much larger than typical $L_2$ coefficients (e.g. $10^{-4}$) used with SGD. Why?

- (A) It is a convention with no reason.
- (B) Adam gradients are larger.
- (C) AdamW multiplies the decay by the learning rate ($\theta\leftarrow(1-\eta\lambda)\theta$), and Adam learning rates are small, so $\lambda$ must be larger for the same per-step shrinkage.
- (D) AdamW ignores weight decay below 0.01.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (C) With $\eta=10^{-3}$, $\lambda=0.1$ gives $\eta\lambda=10^{-4}$ per step; SGD with $\eta=0.1$ and $\lambda=10^{-4}$ gives $10^{-5}$ per step plus momentum amplification — the same order of magnitude.
- (D), (B), (A) Wrong.

</details>

## Part I — Label smoothing and mixup (Q83–Q89)

**Q83 (single).** With $K$ classes and smoothing $\varepsilon$, what is the smoothed target probability of the true class?

- (A) $1-\varepsilon$
- (B) $\varepsilon/K$
- (C) $1-\varepsilon/K$
- (D) $1-\varepsilon+\varepsilon/K$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Forgets the uniform share of the true class.
- (B) Probability of each wrong class.
- (C) Wrong.
- (D) $q=(1-\varepsilon)e_y+\frac\varepsilon K\mathbf 1$.

</details>

**Q84 (multiple — select all that apply).** Which formulations give the same value as `nn.CrossEntropyLoss(label_smoothing=ε)(logits, y)`?

- (A) $(1-\varepsilon)\,\mathrm{CE}(\text{logits},y)+\varepsilon\cdot\mathrm{mean}_k(-\log p_k)$, averaged over the batch.
- (B) `nn.CrossEntropyLoss()(logits, q)` with the smoothed probability targets `q`.
- (C) `nn.CrossEntropyLoss()(logits, y) * (1 - ε)`.
- (D) KL divergence from `q` to the predictions plus the entropy of `q`.
- (E) `nn.NLLLoss()(logits, y)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Verified (all 1.899312 in the chapter).
- (C) Wrong: misses the uniform term.
- (D) Correct: $H(q,p)=\mathrm{KL}(q\|p)+H(q)$.
- (E) Wrong: NLL expects log-probabilities and does no smoothing.

</details>

**Q85 (single).** With $K=5$, $\varepsilon=0.1$, what is the optimal logit gap between the true class and any other class?

- (A) $\log(0.92/0.02)\approx3.83$
- (B) $\log(0.9/0.1)\approx2.20$
- (C) 0
- (D) $\infty$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Working: optimal $p=q$: $q_y=0.9+0.02=0.92$, $q_{k\ne y}=0.02$; gap $=\log(q_y/q_k)$ (the chapter's optimization converged to 3.8286).

- (B) Uses wrong probabilities.
- (C) Wrong.
- (D) That is without smoothing.

</details>

**Q86 (single).** What is the minimum achievable smoothed cross-entropy for one example?

- (A) $\varepsilon$
- (B) The entropy $H(q)$ of the smoothed target.
- (C) $\log K$
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (B) By Gibbs' inequality, attained at $p=q$ (0.3897 for $K=5$, $\varepsilon=0.1$).
- (C) The loss of a uniform prediction, not the minimum.
- (D) Only without smoothing, in the limit.

</details>

**Q87 (multiple — select all that apply).** Which statements about label smoothing are correct?

- (A) It prevents logits from growing without bound.
- (B) It often improves calibration of predictions.
- (C) It can hurt knowledge distillation by erasing information about similarities between wrong classes.
- (D) It should be applied to measured regression targets in physics surrogates.
- (E) The training loss plateaus at a positive value.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct (Müller et al., 2019).
- (D) Wrong: smoothing is a classification technique; do not perturb measured quantities.

</details>

**Q88 (single).** In mixup with $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$, the loss on the mixed input with soft labels $\lambda y_i+(1-\lambda)y_j$ equals:

- (A) $\lambda\,\mathrm{CE}(f(x_i),y_i)+(1-\lambda)\,\mathrm{CE}(f(x_j),y_j)$
- (B) $\mathrm{CE}(f(\tilde x),y_i)$
- (C) $\lambda\,\mathrm{CE}(f(\tilde x),y_i)+(1-\lambda)\,\mathrm{CE}(f(\tilde x),y_j)$
- (D) $\max$ of the two cross-entropies

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Cross-entropy is linear in the target distribution (verified: 1.339504 both ways).

- (A) Uses the unmixed inputs.
- (B) Ignores the second label.
- (D) Wrong.

</details>

**Q89 (multiple — select all that apply).** Which are valid ways to pass soft (probability) targets to PyTorch's cross-entropy?

- (A) `F.cross_entropy(logits, probs)` with `probs` a float tensor of shape `(N, K)` whose rows sum to 1.
- (B) `F.cross_entropy(logits, probs.argmax(1))`.
- (C) `-(probs * logits.log_softmax(1)).sum(1).mean()`.
- (D) `F.nll_loss(logits.log_softmax(1), probs)`.
- (E) `F.cross_entropy(logits, probs, label_smoothing=0.1)` (smoothing applied on top of the soft targets).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Supported since PyTorch 1.10.
- (B) Wrong: discards the soft information.
- (C) Correct: the explicit formula.
- (D) Wrong: `nll_loss` requires class indices.
- (E) Correct: smoothing also works with probability targets.

</details>

## Part J — Data augmentation (Q90–Q94)

**Q90 (single).** Which augmentation is *not* label-preserving for digit classification?

- (A) Small rotations (±10°).
- (B) Mild Gaussian noise.
- (C) Small translations.
- (D) Horizontal flips of a "6" or a "2".

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (C), (A), (B) Label-preserving for reasonable magnitudes.
- (D) Flips change some digits' identity or produce invalid digits.

</details>

**Q91 (multiple — select all that apply).** For an ML interatomic potential predicting energies and forces, which augmentations are correct?

- (A) Rotate positions and rotate the force vectors with the same rotation.
- (B) Rotate positions but keep forces unchanged.
- (C) Translate all positions by the same vector (forces unchanged).
- (D) Permute identical atoms together with their forces.
- (E) Scale all positions by 1.1 and keep the energy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Forces are vectors: they rotate with the structure (equivariance).
- (B) Wrong: inconsistent targets.
- (C) Translation invariance.
- (D) Permutation symmetry of identical atoms.
- (E) Wrong: changing interatomic distances changes the energy.

</details>

**Q92 (single).** In Worked example 11.12.4 (training orientations within ±20°, test orientations uniform), which model was most accurate?

- (A) Sorted pair distances (exactly invariant features).
- (B) All three were equally accurate.
- (C) Coordinates with rotation and permutation augmentation.
- (D) Coordinates without augmentation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Exact invariance beat learned invariance by about a factor of five.
- (B) Wrong.
- (C) Much better than (D), still worse than (A).
- (D) Failed catastrophically (error ~40× the energy spread).

</details>

**Q93 (multiple — select all that apply).** Which practices for augmentation are recommended in the chapter?

- (A) Apply augmentation on the fly in the data pipeline with seeded randomness.
- (B) Apply random augmentation to validation and test data too.
- (C) Precompute a 10× enlarged dataset and store it.
- (D) Compare models with clean validation metrics, not the augmented training loss.
- (E) Consider test-time augmentation as a cheap ensemble over the symmetry group.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D, E.**

- (A), (D), (E) Correct.
- (B) Wrong: evaluation data must not be randomly perturbed (TTA averages over deterministic or many random copies, which is different).
- (C) Wrong: wastes memory and fixes the augmentations.

</details>

**Q94 (single).** What is the advantage of building a symmetry into the architecture (an equivariant network) over learning it by augmentation?

- (A) There is no advantage.
- (B) The symmetry holds exactly for every input, with no data spent on learning it.
- (C) Equivariant networks need no training data.
- (D) Augmentation is incompatible with gradient descent.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (B) Exact constraints improve data efficiency and extrapolation.
- (C), (D), (A) Wrong.

</details>

## Part K — EMA and SWA (Q95–Q100)

**Q95 (single).** An EMA with $\beta=0.9999$ averages over roughly how many recent steps?

- (A) 100
- (B) 1,000
- (C) 10,000
- (D) 1,000,000

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Working: the effective window is about $1/(1-\beta)=10^4$.

- (A), (B), (D) Wrong by orders of magnitude.

</details>

**Q96 (multiple — select all that apply).** Which statements about `torch.optim.swa_utils.AveragedModel` are correct?

- (A) It deep-copies the model when constructed and keeps the copy in `.module`.
- (B) Its first `update_parameters` call copies the current weights instead of averaging.
- (C) Buffers such as BatchNorm statistics are averaged only if `use_buffers=True`.
- (D) It counts updates in `n_averaged`.
- (E) Its state-dict keys are identical to the original model's keys.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Verified in the chapter.
- (E) Wrong: keys get a `module.` prefix and there is an extra `n_averaged` entry.

</details>

**Q97 (single).** After SWA with `AveragedModel(model)` (default `use_buffers=False`) on a network with BatchNorm, what should you do before evaluating the averaged model?

- (A) Nothing.
- (B) Reset BatchNorm to train mode for evaluation.
- (C) Call `swa_model.eval()` only.
- (D) Call `torch.optim.swa_utils.update_bn(train_loader, swa_model)` to recompute BatchNorm statistics.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A), (C) Wrong: the mismatched statistics remain.
- (B) Wrong: evaluating with batch statistics is a different (and batch-dependent) model.
- (D) With `use_buffers=False` the averaged copy's BatchNorm buffers are copied from the live model, so they match the live weights, not the averaged ones; Exercise 11.13.12 shows the loss dropping from 0.091 to 0.081 after `update_bn`.

</details>

**Q98 (multiple — select all that apply).** Why use an EMA warmup such as $\beta_t=\min(\beta,(1+t)/(10+t))$?

- (A) Early in training a constant large $\beta$ keeps the EMA dominated by the random initial weights.
- (B) The warmup lets the EMA track the fast-changing early weights.
- (C) After enough steps the warmup decay reaches $\beta$ and the two schemes coincide.
- (D) It makes the EMA independent of the model.
- (E) It removes the need to store the EMA in checkpoints.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Shown in Exercise 11.13.11.
- (D), (E) Wrong.

</details>

**Q99 (single).** What does `update_bn` do internally?

- (A) Resets the running statistics and runs one pass over the loader in train mode with `momentum=None` (cumulative averaging), then restores the original momenta.
- (B) Freezes BatchNorm.
- (C) Removes BatchNorm layers.
- (D) Averages the BatchNorm weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) This yields the exact average of batch statistics over the pass.
- (D), (B), (C) Wrong.

</details>

**Q100 (multiple — select all that apply).** In which settings is a weight EMA standard practice?

- (A) Diffusion models.
- (B) BYOL-style self-supervised learning (target network).
- (C) Large-scale image classification training recipes.
- (D) Computing the BatchNorm running mean (an EMA of activations, not weights).
- (E) Replacing the optimizer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct (Chapters [20](../chapters/20-diffusion-flow-matching.md) and [21](../chapters/21-self-supervised-finetuning.md)).
- (D) Wrong as an answer to "weight EMA": it is an EMA of statistics, not of weights.
- (E) Wrong: EMA is a copy kept alongside the optimizer, not a replacement.

</details>

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can derive, implement and debug initialization, normalization and regularization in research code. |
| 75–89 | Solid: revisit the sections where you lost points (BatchNorm conventions and weight decay are the usual suspects). |
| 60–74 | Working knowledge: redo Exercises 11.13.3, 11.13.9, 11.13.12 and 11.13.13. |
| below 60 | Re-read [Chapter 11](../chapters/11-init-norm-regularization.md) and run every code block before retrying. |
