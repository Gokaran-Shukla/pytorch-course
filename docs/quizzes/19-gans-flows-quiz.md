# Chapter 19 quiz — GANs and normalizing flows

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions, grouped by the concept sections of [Chapter 19](../chapters/19-gans-flows.md). "Single" questions have exactly one correct option; "multiple" questions have one or more correct options and you should select all of them. Answer before opening each explanation; every option, right or wrong, is explained. Code snippets are for reasoning only; their outputs were checked with PyTorch 2.x on CPU.

## Part A — Generative modelling and toy benchmarks (Q1–Q8)

**Q1 (single).** Which family gives both one-pass sampling *and* the exact log-likelihood of a data point?

- (A) GAN
- (B) VAE
- (C) Normalizing flow
- (D) Diffusion model with an ancestral sampler

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) A GAN samples in one pass but its density is implicit; there is no $\log p_\theta(\mathbf{x})$ to evaluate.
- (B) A VAE gives only a lower bound (the ELBO) on $\log p_\theta(\mathbf{x})$.
- (C) Correct: a flow is a bijection with a tractable Jacobian, so the change-of-variables formula gives the exact log-density, and sampling is one inverse pass.
- (D) Diffusion sampling is iterative (many network evaluations), and exact likelihoods need an ODE solve with a trace integral.

</details>

**Q2 (single).** A GAN generator $G$ maps $\mathbf{z}\sim\mathcal{N}(0,I)$ to $\mathbf{x}=G(\mathbf{z})$. The distribution of $\mathbf{x}$ is called

- (A) the posterior of $\mathbf{z}$
- (B) the push-forward $G_\#p_z$
- (C) the discriminator's marginal
- (D) the variational distribution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The posterior $p(\mathbf{z}\mid\mathbf{x})$ is a distribution over latents; GANs never need it.
- (B) Correct: pushing a distribution through a map gives the push-forward measure, here $p_g=G_\#p_z$.
- (C) The discriminator outputs probabilities; it does not define the generator's distribution.
- (D) "Variational distribution" is VAE vocabulary for the encoder $q(\mathbf{z}\mid\mathbf{x})$.

</details>

**Q3 (multiple — select all that apply).** Why does the chapter use 2-D toy distributions such as the 8-Gaussian ring?

- (A) Models train in seconds on a CPU
- (B) The true mode locations are known, so mode coverage can be measured exactly
- (C) GANs cannot be trained on images
- (D) Failure modes (collapse, blur) are visible in a scatter plot
- (E) Exact reference quantities such as true densities are available

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: tiny MLPs on 2-D data run thousands of steps quickly.
- (B) Correct: with known centres we can count how many modes receive samples.
- (C) Wrong: GANs are mainly an image model (DCGAN, StyleGAN); toys are a teaching and debugging choice.
- (D) Correct: dropping a mode or blurring is obvious in 2-D.
- (E) Correct: for a Gaussian mixture we can evaluate the true density, which lets us check flows' likelihoods.

</details>

**Q4 (single).** On the 8-Gaussian ring with $\sigma=0.05$, a sample counts as "high quality" in the chapter's metric if

- (A) the discriminator gives it probability above 0.5
- (B) it lies within $3\sigma=0.15$ of some mode centre
- (C) it lies within $1$ of the origin
- (D) its nearest neighbour among real samples is closer than $\sigma$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The discriminator is a moving target and not a calibrated quality score.
- (B) Correct: the standard ring metric (Metz et al. 2017) counts samples within three standard deviations of a centre.
- (C) The modes lie at radius 2; points near the origin are bad samples.
- (D) That is closer to the $k$-NN precision metric of Section 19.7, not the high-quality fraction.

</details>

**Q5 (single).** A generator produces 2,000 samples on the ring: 1,990 fall within $3\sigma$ of mode 0 and 10 fall within $3\sigma$ of mode 5. With the "at least 1% of samples" rule, how many modes are covered and what is the high-quality fraction?

- (A) 2 modes, 1.0
- (B) 1 mode, 1.0
- (C) 1 mode, 0.995
- (D) 2 modes, 0.995

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Mode 5 has $10/2000=0.5\%$ of samples, below the 1% threshold ($20$ samples), so it does not count.
- (B) Correct: only mode 0 is covered; all $2000$ samples are within $3\sigma$ of some centre, so quality is $1.0$. This is textbook mode collapse with perfect "quality".
- (C) Quality counts samples near *any* centre, including the 10 near mode 5, so it is $1.0$.
- (D) Both numbers are off for the reasons above.

</details>

**Q6 (multiple — select all that apply).** Which statements about the `moons` sampler in the chapter are true?

- (A) It draws a new random batch each call, so a training loop should call it every step
- (B) It returns points with mean close to $(0.5,0.25)$
- (C) It returns integer labels for the two moons
- (D) Its noise level is controlled by a standard deviation added to both coordinates

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: drawing fresh samples every step avoids overfitting to one fixed batch.
- (B) Correct: the printed mean was `[0.480, 0.256]`, close to $(0.5,0.25)$ by symmetry of the construction.
- (C) Wrong: the function returns only the coordinates (`ring8` is the one that also returns mode indices).
- (D) Correct: `noise * torch.randn(n, 2)` adds isotropic Gaussian noise.

</details>

**Q7 (single).** Why is it a mistake to train a GAN with a `Tanh` output layer on a ring of radius 200?

- (A) `Tanh` is not differentiable
- (B) The generator's outputs are confined to $(-1,1)$, so it can never reach the data
- (C) The discriminator overflows
- (D) Adam does not support `Tanh`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `Tanh` is smooth and differentiable everywhere.
- (B) Correct: the output range must cover the data range; rescale the data to roughly unit scale (or drop the `Tanh`).
- (C) A linear discriminator on inputs of size 200 does not overflow in float32.
- (D) Optimizers are independent of activation functions.

</details>

**Q8 (multiple — select all that apply).** Which metrics would detect a generator that outputs only 4 of the 8 ring modes, each sample perfectly sharp?

- (A) Number of modes covered
- (B) High-quality fraction
- (C) Recall (coverage of real samples by the generated manifold)
- (D) Precision (fraction of generated samples on the real manifold)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct: only 4/8 modes would be covered.
- (B) Wrong: every sample is sharp, so the high-quality fraction is about 1.
- (C) Correct: half the real samples have no generated neighbours; in Section 19.7 recall dropped to `0.502`.
- (D) Wrong: precision stays high (`0.970` in the chapter) because each generated sample is realistic.

</details>

## Part B — The GAN objective, optimal discriminator and saturation (Q9–Q20)

**Q9 (single).** For fixed $G$, the optimal discriminator is

- (A) $D^*(\mathbf{x})=p_g(\mathbf{x})/(p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x}))$
- (B) $D^*(\mathbf{x})=p_{\text{data}}(\mathbf{x})/(p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x}))$
- (C) $D^*(\mathbf{x})=p_{\text{data}}(\mathbf{x})/p_g(\mathbf{x})$
- (D) $D^*(\mathbf{x})=1/2$ for every $G$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) This is the probability of "fake", i.e. $1-D^*$.
- (B) Correct: maximising $a\log y+b\log(1-y)$ pointwise gives $y=a/(a+b)$ with $a=p_{\text{data}}$, $b=p_g$.
- (C) The ratio itself is unbounded; $D$ is a probability. The ratio appears in the *logit*: $\log(D^*/(1-D^*))=\log(p_{\text{data}}/p_g)$.
- (D) Only at the equilibrium $p_g=p_{\text{data}}$.

</details>

**Q10 (single).** With an optimal discriminator, what does the minimax value $V(D^*,G)$ equal?

- (A) $\mathrm{KL}(p_{\text{data}}\|p_g)$
- (B) $-\log4+2\,\mathrm{JS}(p_{\text{data}}\|p_g)$
- (C) $W_1(p_{\text{data}},p_g)$
- (D) $\log 4-\mathrm{JS}(p_{\text{data}}\|p_g)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) KL would appear for other loss pairs, not for the original minimax value.
- (B) Correct: substituting $D^*$ and adding/subtracting $\log2$ gives two KLs to the mixture, i.e. $2\,\mathrm{JS}$, minus $\log4$. The chapter checked this numerically for Gaussians.
- (C) The Wasserstein distance appears in WGAN's dual objective, not here.
- (D) Wrong sign and factor; at equilibrium $V=-\log4$, not $\log 4$.

</details>

**Q11 (single).** Two 1-D Gaussians with equal variance are moved further and further apart. The Jensen–Shannon divergence between them

- (A) grows without bound
- (B) approaches $\log 2\approx0.693$
- (C) approaches $1$
- (D) stays at $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) JS is bounded; that boundedness is exactly the problem for disjoint supports.
- (B) Correct: in the chapter JS was `0.1114` at shift 1 and `0.5268` at shift 3, approaching $\log2=0.6931$. Once supports are effectively disjoint it saturates there.
- (C) With natural logarithms the bound is $\log2$; it is $1$ only if measured in bits.
- (D) JS is zero only for identical distributions.

</details>

**Q12 (multiple — select all that apply).** Which statements about the equilibrium $p_g=p_{\text{data}}$ of the original GAN game are true?

- (A) $D^*\equiv 1/2$
- (B) $V=-\log4\approx-1.386$
- (C) The discriminator's BCE loss $L_D=-V$ equals $\log 4\approx1.386$
- (D) The generator's non-saturating loss is $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: $p_{\text{data}}/(p_{\text{data}}+p_g)=1/2$.
- (B) Correct: $\log\tfrac12+\log\tfrac12=-\log4$.
- (C) Correct: the BCE of a classifier outputting $1/2$ on two batches is $2\log2$; this is why $L_D\approx1.39$ means "D cannot tell", not "broken".
- (D) Wrong: $-\log D=-\log\tfrac12=\log2\approx0.693$.

</details>

**Q13 (single).** Early in training $D(G(\mathbf{z}))\approx10^{-4}$. Why is the *saturating* generator loss $\log(1-D(G(\mathbf{z})))$ a poor choice?

- (A) It is undefined at $D=0$
- (B) Its gradient with respect to the discriminator logit is $-\sigma(\ell)\approx-10^{-4}$, nearly zero
- (C) It makes the discriminator stronger
- (D) It produces NaNs in float32

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) $\log(1-0)=0$ is defined; the problem is the gradient.
- (B) Correct: $\partial_\ell\log(1-\sigma(\ell))=-\sigma(\ell)$, which vanishes when $D$ confidently rejects fakes — exactly when $G$ needs a signal. The chapter printed `-3.4e-04` vs `-0.99966` for logit $-8$.
- (C) The generator loss does not change the discriminator's update.
- (D) With `log1p(-sigmoid)` or logits it is numerically fine; the issue is optimisation, not overflow.

</details>

**Q14 (single).** In PyTorch, which expression implements the non-saturating generator loss given discriminator logits `l` on fake samples?

- (A) `torch.log(1 - torch.sigmoid(l)).mean()`
- (B) `F.binary_cross_entropy_with_logits(l, torch.zeros_like(l))`
- (C) `F.binary_cross_entropy_with_logits(l, torch.ones_like(l))`
- (D) `-F.binary_cross_entropy_with_logits(l, torch.ones_like(l))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) That is the saturating minimax loss (and numerically unstable).
- (B) Target 0 trains the generator to make fakes look *fake*.
- (C) Correct: BCE with target 1 on fakes is $-\log\sigma(\ell)=-\log D(G(\mathbf{z}))$.
- (D) Negating it makes the generator maximise $-\log D$, i.e. minimise $D$ — the wrong direction.

</details>

**Q15 (multiple — select all that apply).** Which of these equal $-\log\sigma(\ell)$ for a logit $\ell$?

- (A) `F.softplus(-l)`
- (B) `-F.logsigmoid(l)`
- (C) `F.binary_cross_entropy_with_logits(l, torch.ones_like(l), reduction='none')`
- (D) `torch.log1p(torch.exp(l))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: $\mathrm{softplus}(-\ell)=\log(1+e^{-\ell})=-\log\sigma(\ell)$.
- (B) Correct by definition.
- (C) Correct: BCE with target 1 is $-\log\sigma(\ell)$ (Exercise 19.2 printed the same value for all three).
- (D) Wrong: $\log(1+e^{\ell})=-\log\sigma(-\ell)=-\log(1-\sigma(\ell))$, the loss for target 0.

</details>

**Q16 (single).** What does this print?

```python
# no-check
import torch, torch.nn as nn
p = torch.tensor([-200.], requires_grad=True)
loss = nn.BCELoss()(torch.sigmoid(p), torch.ones(1))
loss.backward()
print(loss.item(), p.grad.item())
```

- (A) `200.0 -1.0`
- (B) `100.0 -0.0`
- (C) `inf nan`
- (D) `0.0 0.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is what `BCEWithLogitsLoss` on the logit gives: loss 200, gradient $-1$.
- (B) Correct: `sigmoid(-200)` underflows to 0; `BCELoss` clamps $\log$ at $-100$, so the loss is 100 and the gradient is zero — the discriminator/generator silently receives no signal.
- (C) The clamp prevents `inf`.
- (D) The loss is clamped, not zero.

</details>

**Q17 (multiple — select all that apply).** Which loss pairs are described correctly?

- (A) Least-squares GAN relates to a Pearson $\chi^2$ divergence
- (B) Hinge loss: $L_D=\mathbb{E}[\mathrm{relu}(1-\ell_{\text{real}})]+\mathbb{E}[\mathrm{relu}(1+\ell_{\text{fake}})]$
- (C) WGAN's critic is trained with BCE on sigmoid outputs
- (D) f-GAN generalises GAN training to arbitrary f-divergences

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct (Mao et al. 2017).
- (B) Correct: the hinge discriminator loss with a margin of 1; the generator uses $-\mathbb{E}[\ell_{\text{fake}}]$.
- (C) Wrong: the critic has an unbounded real output and maximises a difference of means; no sigmoid, no BCE.
- (D) Correct (Nowozin et al. 2016).

</details>

**Q18 (single).** For $p_{\text{data}}=\mathcal{N}(0,1)$ and $p_g=\mathcal{N}(1,1)$, the optimal discriminator logit is

- (A) $x-\tfrac12$
- (B) $-x+\tfrac12$
- (C) $-x^2$
- (D) constant $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sign flipped: that would be $\log p_g-\log p_{\text{data}}$.
- (B) Correct: $\log p_{\text{data}}-\log p_g=-\tfrac12x^2+\tfrac12(x-1)^2=-x+\tfrac12$ (Exercise 19.1).
- (C) The quadratic terms cancel for equal variances.
- (D) Only for identical distributions.

</details>

**Q19 (multiple — select all that apply).** A well-trained binary classifier between data and generator samples is useful because

- (A) its logit estimates the log density ratio $\log p_{\text{data}}/p_g$
- (B) it can be used for likelihood-free inference in physics
- (C) its accuracy near 50% indicates the two sets are hard to distinguish
- (D) its loss value directly equals the FID

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: Exercise 19.11 recovered $-x+0.5$ from a logistic regression.
- (B) Correct: classifier-based ratio estimation (Cranmer et al. 2015).
- (C) Correct: a classifier two-sample test; AUC near 0.5 means indistinguishable to that classifier.
- (D) Wrong: FID is a Fréchet distance between Gaussian fits of features, unrelated to a BCE value.

</details>

**Q20 (single).** Arjovsky & Bottou (2017) argued that training the discriminator to optimality every step is harmful because

- (A) it overfits the real data
- (B) with (nearly) disjoint supports a perfect discriminator has (nearly) zero gradient almost everywhere
- (C) it doubles the memory usage
- (D) it makes the generator loss negative

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Overfitting is a concern, but not the argument here.
- (B) Correct: when $D$ is perfect on disjoint low-dimensional supports it is locally constant (0 or 1), so $G$ receives no useful gradient — motivating the Wasserstein distance.
- (C) Memory is unrelated.
- (D) Sign of the generator loss is not the issue.

</details>

## Part C — The GAN training loop (Q21–Q32)

**Q21 (single).** Why is `fake.detach()` used in the discriminator's loss?

- (A) To make the forward pass faster
- (B) To stop the discriminator loss from back-propagating into the generator
- (C) To move the tensor to the CPU
- (D) Because `BCEWithLogitsLoss` requires tensors without gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `detach` does not change the forward computation.
- (B) Correct: the D step should only update $D$; detaching cuts the graph into $G$, saves work and avoids polluting $G$'s gradients.
- (C) Device is unchanged by `detach`.
- (D) BCE accepts inputs that require grad.

</details>

**Q22 (single).** In the chapter's loop, `fake = G(z)` is computed once and reused in the generator step. Why does `loss_G.backward()` still work after `loss_D.backward()`?

- (A) Because `loss_D` used `fake.detach()`, so the graph from `z` to `fake` was not freed
- (B) Because PyTorch keeps every graph until the end of the epoch
- (C) Because `opt_D.step()` re-creates the graph
- (D) It does not work; `retain_graph=True` is required

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: the D backward only traversed $D$'s graph; the generator's part of the graph is untouched and still has its saved tensors.
- (B) Graphs are freed after the backward that traverses them (unless `retain_graph=True`).
- (C) Optimizer steps do not build graphs.
- (D) Not needed here precisely because of the detach.

</details>

**Q23 (single).** What error results from this (no detach in the D step, then a generator backward through the same `fake`)?

```python
# no-check
fake = G(z)
loss_D = bce(D(x), ones) + bce(D(fake), zeros)
loss_D.backward()
loss_G = bce(D(fake), ones)
loss_G.backward()
```

- (A) No error; both work
- (B) `RuntimeError: Trying to backward through the graph a second time ...`
- (C) `RuntimeError: grad can be implicitly created only for scalar outputs`
- (D) `ValueError: Target size must be the same as input size`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The first backward freed the saved tensors of $G$'s graph.
- (B) Correct: `loss_G.backward()` needs $G$'s graph again, which `loss_D.backward()` already freed.
- (C) Both losses are scalars.
- (D) Shapes match.

</details>

**Q24 (multiple — select all that apply).** Which of these are genuine GAN-loop bugs?

- (A) One optimizer over `list(G.parameters()) + list(D.parameters())`
- (B) Calling `opt_G.zero_grad()` before the D step only, with no detach in the D step
- (C) Using two separate Adam optimizers
- (D) Evaluating the generator loss with the *updated* discriminator
- (E) A `Sigmoid` final layer in $D$ combined with `BCEWithLogitsLoss`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Bug: one `step()` updates both players with mixed gradients.
- (B) Bug: the D loss's gradient leaks into $G$'s `.grad` and is applied by `opt_G.step()` (Worked example 19.1 showed the resulting wrong update).
- (C) Correct practice, not a bug.
- (D) Standard alternating practice, not a bug.
- (E) Bug: the sigmoid is applied twice, squashing logits into $(0,1)$ and crippling gradients.

</details>

**Q25 (single).** Worked example 19.1 found that after the buggy step the generator moved by `0.0153` instead of `0.0706`. Why smaller?

- (A) The learning rate was smaller
- (B) The leaked gradient of $L_D$ with respect to $G$ points against the gradient of $L_G$, partly cancelling it
- (C) SGD ignores accumulated gradients
- (D) The buggy step skipped the generator update

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Both used SGD with LR 0.1.
- (B) Correct: $L_D$ wants fakes to look fake while $L_G$ wants them to look real, so their generator gradients roughly oppose.
- (C) `.grad` accumulates and SGD applies whatever is in `.grad`.
- (D) The generator did step, in the wrong direction mix.

</details>

**Q26 (single).** Why do DCGAN-style GANs use Adam with $\beta_1=0.5$ instead of the default 0.9?

- (A) $\beta_1=0.9$ is not allowed for GANs
- (B) The game's gradient field rotates, and heavy momentum tends to overshoot and amplify oscillation
- (C) It reduces memory
- (D) It makes Adam equivalent to SGD

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is allowed; it just tends to work worse.
- (B) Correct: in rotational dynamics momentum carries iterates around and away from the equilibrium; less momentum damps this.
- (C) Adam's memory is the same for any $\beta_1$.
- (D) Adam with $\beta_1=0.5$ is still adaptive.

</details>

**Q27 (multiple — select all that apply).** In the chapter's ring-8 run the losses stayed in $L_D\approx1.15$–$1.25$, $L_G\approx0.84$–$0.97$ while samples changed completely. What do you conclude?

- (A) GAN losses are not a progress bar; use sample metrics
- (B) The run was broken because the losses did not decrease
- (C) $L_D$ near $\log4$ indicates a roughly balanced game
- (D) A collapsing $L_D\to0$ would be a warning sign

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: coverage went from 0 to 8 modes with flat losses.
- (B) Wrong: GAN losses do not decrease monotonically in a healthy run.
- (C) Correct: $\log4\approx1.386$ is the "cannot tell" value.
- (D) Correct: $D$ winning outright gives the generator uninformative gradients.

</details>

**Q28 (multiple — select all that apply).** Why does the chapter call `torch.set_num_threads(1)` in small 2-D experiments?

- (A) It is required for reproducibility
- (B) Tiny matrix multiplies gain nothing from many threads; the threading overhead dominates
- (C) One thread per job avoids contention when many jobs share a machine
- (D) Autograd only works single-threaded

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: seeds, not thread counts, control reproducibility of these CPU ops.
- (B) Correct: for $256\times64$ matrices there is too little work to split.
- (C) Correct: several processes each spawning many threads oversubscribe the cores and all run slower.
- (D) Wrong: autograd works with any thread count.

</details>

**Q29 (multiple — select all that apply).** A discriminator contains BatchNorm. Which statements are true?

- (A) Real and fake batches passed separately get different normalisation statistics
- (B) This can leak "is this the fake batch" information to $D$
- (C) BatchNorm is forbidden in all GANs
- (D) Alternatives include spectral normalization or no normalization in $D$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: each separate batch is normalised with its own mean/variance.
- (B) Correct: the per-batch statistics are themselves a feature distinguishing real from fake batches.
- (C) Wrong: DCGAN uses BatchNorm in $D$ (except at the input).
- (D) Correct: SN-GANs and many modern GANs avoid BN in $D$.

</details>

**Q30 (multiple — select all that apply).** Which logged signals indicate that $D$ is overpowering $G$?

- (A) The number of generator parameters
- (B) The mean of $\sigma(D)$ quickly reaching about 1 on real and about 0 on fake samples
- (C) $L_D$ collapsing towards 0
- (D) The gradient norm reaching $G$'s first layer shrinking towards zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: a static number says nothing about the dynamics.
- (B) Correct: a perfectly confident $D$ is winning.
- (C) Correct: the same symptom seen in the loss (the DCGAN run with equal LRs had $L_D\approx0.1$).
- (D) Correct: a saturated $D$ passes back little gradient.

</details>

**Q31 (single).** In a GAN loop the generator step calls `loss_G.backward()`, which also fills `.grad` for $D$'s parameters. What happens to those gradients?

- (A) They are applied to $D$ by `opt_G.step()`
- (B) They are wiped by `opt_D.zero_grad()` at the next D step, before being used
- (C) They raise an error
- (D) They are averaged into $D$'s Adam state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `opt_G` only holds $G$'s parameters.
- (B) Correct: they are wasted work but harmless, because `opt_D.zero_grad()` clears them before the next `opt_D.step()`. (To save compute you can set `requires_grad_(False)` on $D$ during the G step.)
- (C) Accumulating gradients is legal.
- (D) Adam state is updated only in `opt_D.step()`, after zeroing.

</details>

**Q32 (multiple — select all that apply).** Which choices make a GAN training script easier to debug?

- (A) A fixed noise batch for visualising samples over time
- (B) Logging the gradient norm reaching $G$'s first layer
- (C) A unit test that asserts $G$ has no gradient after the D step
- (D) Printing only the losses

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: oscillation and collapse are obvious when the same $\mathbf{z}$ is tracked.
- (B) Correct: vanishing gradients to $G$ reveal saturation.
- (C) Correct: catches the detach/zero_grad class of bugs (Worked example 19.1).
- (D) Wrong: losses alone are not informative for GANs.

</details>

## Part D — Training dynamics and mode collapse (Q33–Q41)

**Q33 (single).** In the Dirac-GAN, near the equilibrium the continuous-time gradient dynamics of $(\psi,\theta)$ are

- (A) a gradient flow converging to the equilibrium
- (B) a pure rotation that conserves $\psi^2+\theta^2$
- (C) an exponential divergence
- (D) a random walk

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) There is no damping term without regularisation.
- (B) Correct: $\dot\psi\propto-\theta$, $\dot\theta\propto\psi$ with the same positive factor, so the radius is conserved.
- (C) Divergence appears only after discretisation with simultaneous steps.
- (D) The dynamics are deterministic.

</details>

**Q34 (single).** With simultaneous gradient steps of size $\eta$ on a pure rotation with angular rate $\omega$, the radius after one step is multiplied by

- (A) $1$
- (B) $\sqrt{1+\eta^2\omega^2}>1$
- (C) $1-\eta\omega$
- (D) $e^{-\eta}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Only the continuous flow conserves the radius.
- (B) Correct: the explicit Euler step moves tangentially by $\eta\omega r$, so the new radius is $r\sqrt{1+\eta^2\omega^2}$; iterates spiral outwards (the chapter saw radius 1.414 → 3.225).
- (C) That would be damping, which explicit Euler does not provide here.
- (D) Same: no contraction.

</details>

**Q35 (multiple — select all that apply).** In the chapter's Dirac-GAN experiment, which outcomes were observed?

- (A) Simultaneous updates spiralled outwards
- (B) Alternating updates stayed on a roughly constant orbit
- (C) The $R_1$-regularised run converged to $(0,0)$
- (D) Alternating updates converged quickly to $(0,0)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: radius grew to 3.225.
- (B) Correct: radius 1.376, close to the start 1.414.
- (C) Correct: `psi=-0.000 theta=+0.000`.
- (D) Wrong: alternating updates are (locally) neutrally stable, not convergent.

</details>

**Q36 (single).** How does the $R_1$ penalty make the Dirac-GAN converge?

- (A) It increases the learning rate
- (B) It adds a damping term $-\gamma\psi$ to the discriminator's dynamics
- (C) It clips the generator's parameter
- (D) It removes the discriminator

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The learning rate is unchanged.
- (B) Correct: $\frac\gamma2\psi^2$ in $D$'s loss contributes $-\gamma\psi$ to $\dot\psi$, turning the rotation into an inward spiral.
- (C) No clipping is involved.
- (D) The discriminator remains.

</details>

**Q37 (single).** Mode collapse is commonly explained by saying alternating gradient training behaves more like

- (A) $\min_G\max_D V$
- (B) $\max_D\min_G V$, where the generator's best response to a fixed $D$ is to put all mass at $D$'s argmax
- (C) maximum likelihood
- (D) supervised regression

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the intended order, which yields the correct equilibrium.
- (B) Correct: with $D$ fixed, the generator's optimum is a point mass where $D$ is most fooled; $D$ then reacts, and the generator hops.
- (C) GANs do not maximise likelihood.
- (D) There is no regression target.

</details>

**Q38 (multiple — select all that apply).** Which are recognised remedies for mode collapse?

- (A) Minibatch standard-deviation features in $D$
- (B) Unrolled GANs
- (C) Gradient penalties and spectral normalization
- (D) Removing the noise input $\mathbf{z}$
- (E) Conditioning on labels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: lets $D$ detect low diversity.
- (B) Correct: $G$ anticipates $D$'s response.
- (C) Correct: smooth discriminators provide gradients towards all data.
- (D) Wrong: without noise the generator is deterministic and *must* collapse to one output.
- (E) Correct: splitting into easier conditional sub-problems; in Section 19.8 class accuracy reached 1.0.

</details>

**Q39 (single).** In the chapter's mode-dropping demo the generator received 1-D noise. Why does that provoke collapse on an 8-mode 2-D ring?

- (A) 1-D noise cannot be fed to a linear layer
- (B) The generator's output is a single continuous curve through the plane, which must connect modes and is easily pushed off some of them
- (C) 1-D noise has zero variance
- (D) It makes the discriminator linear

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `nn.Linear(1, 64)` accepts it.
- (B) Correct: a continuous map of $\mathbb{R}$ is a curve; covering 8 separated clusters requires the curve to pass through gaps, and modes are dropped as training proceeds (mode 2 went to 0%).
- (C) Standard normal noise has unit variance.
- (D) The discriminator architecture is independent of the noise dimension.

</details>

**Q40 (multiple — select all that apply).** Which logging practices reveal oscillation that losses hide?

- (A) Plotting samples from a fixed $\mathbf{z}$ over training
- (B) A per-mode histogram over time
- (C) Printing the learning rate
- (D) Tracking a diversity metric such as recall or FID

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the same $\mathbf{z}$ jumping between modes is oscillation.
- (B) Correct: shifting histograms showed mode hopping in the chapter.
- (C) Wrong: the LR is constant.
- (D) Correct: diversity metrics capture coverage directly.

</details>

**Q41 (single).** TTUR (two time-scale update rule) means

- (A) training $G$ twice per $D$ step
- (B) using a larger learning rate for $D$ than for $G$
- (C) alternating between two loss functions
- (D) using two random seeds

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is changing the update ratio, not TTUR.
- (B) Correct (Heusel et al. 2017), e.g. $4\times10^{-4}$ for $D$ vs $10^{-4}$ for $G$; the chapter's conditional GAN used 1e-3 vs 5e-4.
- (C) Unrelated.
- (D) Unrelated.

</details>

## Part E — DCGAN and transposed convolutions (Q42–Q51)

**Q42 (single).** What is the output spatial size of `nn.ConvTranspose2d(16, 8, kernel_size=3, stride=2, padding=1)` applied to a $5\times5$ input?

- (A) $10\times10$
- (B) $9\times9$
- (C) $11\times11$
- (D) $5\times5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) $10$ requires `output_padding=1`.
- (B) Correct: $(5-1)\cdot2-2\cdot1+1\cdot(3-1)+0+1=9$ (verified: `torch.Size([1, 8, 9, 9])`).
- (C) Off by two.
- (D) Stride 2 upsamples.

</details>

**Q43 (single).** A `ConvTranspose2d(k=4, s=2, p=1)` maps a $10\times10$ input to

- (A) $19\times19$
- (B) $20\times20$
- (C) $21\times21$
- (D) $22\times22$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the $k=3$ case without output padding.
- (B) Correct: $(10-1)\cdot2-2+3+1=20$; this configuration exactly doubles.
- (C) Off by one.
- (D) Off by two.

</details>

**Q44 (multiple — select all that apply).** Why does `ConvTranspose2d` have an `output_padding` argument?

- (A) A strided convolution maps several input sizes to the same output size, so its transpose needs a tie-breaker
- (B) It adds zero rows to the input
- (C) It only adds rows/columns on one side of the output
- (D) It changes the number of channels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct: e.g. 7 and 8 both map to 4 under `Conv2d(3, 2, 1)`.
- (B) Wrong: it affects the output shape, not the input.
- (C) Correct: the extra size is added to one side of the output.
- (D) Channels are set by `out_channels`.

</details>

**Q45 (single).** Which weight shape does `nn.ConvTranspose2d(64, 32, 4)` store?

- (A) `(32, 64, 4, 4)`
- (B) `(64, 32, 4, 4)`
- (C) `(4, 4, 64, 32)`
- (D) `(64, 4, 4, 32)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That would be a `Conv2d(64, 32, 4)` layout `(out, in, k, k)`.
- (B) Correct: `(in_channels, out_channels // groups, k, k)`, the same layout as the `Conv2d(32, 64, 4)` it is the adjoint of (Exercise 19.4).
- (C) PyTorch is channels-first in weight storage.
- (D) Not a PyTorch layout.

</details>

**Q46 (multiple — select all that apply).** Which belong to the DCGAN architecture guidelines?

- (A) Strided convolutions instead of pooling
- (B) BatchNorm in both networks except $G$'s output and $D$'s input layers
- (C) `Tanh` output in $G$; LeakyReLU in $D$
- (D) Weights initialised from $\mathcal{N}(0,0.02^2)$
- (E) Large fully connected hidden layers in $D$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: $D$ downsamples with strided `Conv2d`, $G$ upsamples with `ConvTranspose2d`.
- (B) Correct: normalising the raw input or the final output layer destabilised training in the original experiments.
- (C) Correct: `Tanh` matches images in $[-1,1]$; LeakyReLU keeps gradients flowing for negative inputs in $D$.
- (D) Correct: all conv weights from $\mathcal{N}(0,0.02^2)$ (Radford et al. 2016).
- (E) Wrong: DCGAN removes fully connected hidden layers.

</details>

**Q47 (multiple — select all that apply).** Why do convolutions followed by BatchNorm usually use `bias=False`?

- (A) BatchNorm cannot handle inputs produced with a bias
- (B) BatchNorm subtracts the per-channel mean, which cancels any constant bias
- (C) BatchNorm's own learnable shift $\beta$ provides the offset
- (D) `ConvTranspose2d` requires `bias=False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: it handles them; the bias is just redundant.
- (B) Correct: a per-channel constant disappears under mean subtraction.
- (C) Correct: so nothing is lost by dropping the conv bias.
- (D) Wrong: `bias=True` is the default and allowed.

</details>

**Q48 (single).** Checkerboard artifacts in transposed convolutions arise mainly when

- (A) the kernel size is not divisible by the stride
- (B) the stride is 1
- (C) BatchNorm is used
- (D) the input has odd size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct (Odena et al. 2016): uneven overlap gives pixels different numbers of contributions. Kernel 4 with stride 2 avoids it; upsample-then-convolve is the alternative.
- (B) Stride 1 has uniform overlap.
- (C) Normalization is not the cause.
- (D) Size parity is not the main cause.

</details>

**Q49 (single).** You train a DCGAN on images scaled to $[0,1]$ while $G$ ends with `Tanh`. What is the problem?

- (A) None
- (B) $G$ can output values in $(-1,0)$ that no real image has, making the discriminator's job easy and wasting half of $G$'s range
- (C) `Tanh` outputs are always positive
- (D) The loss will be NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) There is a mismatch.
- (B) Correct: scale data to $[-1,1]$ to match `Tanh`.
- (C) `Tanh` ranges over $(-1,1)$.
- (D) Nothing produces NaN here.

</details>

**Q50 (multiple — select all that apply).** In the chapter's DCGAN on $16\times16$ blobs, which statements are true?

- (A) Real blobs had concentration about 0.86, uniform noise about 0.10
- (B) With equal learning rates for both players, the small $D$ won quickly in the authors' runs
- (C) Giving $G$ the larger learning rate restored the balance and the concentration reached about 0.83
- (D) Sampling used `G.eval()`, so BatchNorm used running statistics

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: `0.862` and `0.100`.
- (B) Correct: $L_D$ fell to about 0.1 and concentration crawled to about 0.5.
- (C) Correct: 1e-3 for $G$ and 2e-4 for $D$ gave `0.828` at step 600.
- (D) Correct, and the loop switched back with `G.train()`.

</details>

**Q51 (single).** What shape does `nn.ConvTranspose2d(4, 4, kernel_size=5, stride=1, padding=0)` give for a $1\times1$ input?

- (A) $1\times1$
- (B) $4\times4$
- (C) $5\times5$
- (D) $6\times6$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Kernel size 5 with no padding expands the input.
- (B) That needs kernel 4.
- (C) Correct: $(1-1)\cdot1-0+(5-1)+1=5$; this is how DCGAN projects $\mathbf{z}$ (as a $1\times1$ map) to a $4\times4$ or $5\times5$ seed.
- (D) Off by one.

</details>

## Part F — Wasserstein GANs, gradient penalties and spectral normalization (Q52–Q63)

**Q52 (single).** For a point mass at $0$ (data) and a point mass at $\theta\neq0$ (generator), which distance gives a useful gradient with respect to $\theta$?

- (A) Jensen–Shannon, which equals $\log 2$
- (B) Wasserstein-1, which equals $|\theta|$
- (C) KL divergence, which is $+\infty$
- (D) Total variation, which equals 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Constant in $\theta$ for $\theta\ne0$: zero gradient.
- (B) Correct: $W_1=|\theta|$ decreases smoothly as the generator moves towards the data.
- (C) Infinite and non-differentiable for disjoint supports.
- (D) Also constant for $\theta\ne0$.

</details>

**Q53 (single).** The Kantorovich–Rubinstein duality expresses $W_1$ as a supremum over

- (A) all bounded functions
- (B) all 1-Lipschitz functions
- (C) all probability densities
- (D) all linear functions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Bounded functions give total variation, not $W_1$.
- (B) Correct: $W_1=\sup_{\|f\|_L\le1}\mathbb{E}_p f-\mathbb{E}_q f$.
- (C) The supremum is over test functions, not densities.
- (D) Linear functions only detect differences of means.

</details>

**Q54 (multiple — select all that apply).** How does a WGAN critic differ from a standard GAN discriminator?

- (A) No sigmoid; its output is an unbounded real number
- (B) It is trained to maximise $\mathbb{E}f(\mathbf{x})-\mathbb{E}f(G(\mathbf{z}))$
- (C) It must be (approximately) 1-Lipschitz
- (D) It is trained with BCE and label smoothing
- (E) It is usually updated several times per generator step

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: it is a scalar potential, not a probability.
- (B) Correct: the dual objective.
- (C) Correct: enforced by clipping, gradient penalty or spectral normalization.
- (D) Wrong: no BCE in WGAN.
- (E) Correct: `n_critic` (5 in the paper, 3 in the chapter).

</details>

**Q55 (single).** Why does the gradient penalty require `create_graph=True` in `torch.autograd.grad`?

- (A) To make the forward pass faster
- (B) So the returned input-gradient is itself differentiable, allowing the penalty to be backpropagated to the critic's parameters
- (C) To retain the graph for a second forward
- (D) Because `autograd.grad` otherwise returns `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It makes the call slower, not faster.
- (B) Correct: the penalty depends on $\nabla_{\hat x}f$; updating $\phi$ needs its derivative, a second-order quantity.
- (C) `retain_graph` is the flag for reusing a graph; `create_graph` builds a graph of the gradient computation (and implies retaining).
- (D) It returns a valid (constant) tensor; the bug is silent.

</details>

**Q56 (single).** What does this print?

```python
# no-check
import torch, torch.nn as nn
lin = nn.Linear(2, 1, bias=False)
lin.weight.data = torch.tensor([[3., 4.]])
xh = torch.randn(5, 2, requires_grad=True)
g, = torch.autograd.grad(lin(xh).sum(), xh, create_graph=True)
print(((g.norm(dim=1) - 1) ** 2).mean().item())
```

- (A) `0.0`
- (B) `4.0`
- (C) `16.0`
- (D) `25.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) That would require $\|\mathbf{w}\|=1$.
- (B) That is the chapter's example with $\|\mathbf{w}\|=3$.
- (C) Correct: the gradient is $\mathbf{w}=(3,4)$ for every sample, $\|\mathbf{w}\|=5$, penalty $(5-1)^2=16$.
- (D) $25$ is $\|\mathbf{w}\|^2$, not the penalty.

</details>

**Q57 (single).** What does `torch.autograd.grad(critic(x_hat), x_hat)` raise when `critic(x_hat)` has shape `(64, 1)`?

- (A) Nothing; it works
- (B) `RuntimeError: grad can be implicitly created only for scalar outputs`
- (C) `RuntimeError: Trying to backward through the graph a second time`
- (D) `TypeError: missing create_graph`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) A non-scalar output needs `grad_outputs` or a reduction.
- (B) Correct: use `.sum()` (or `grad_outputs=torch.ones_like(out)`); per-sample gradients survive because each output depends only on its own input.
- (C) Graph freeing is unrelated.
- (D) `create_graph` defaults to `False`; it is not required.

</details>

**Q58 (multiple — select all that apply).** Which statements about penalties are correct?

- (A) WGAN-GP penalises $(\|\nabla f(\hat{\mathbf{x}})\|-1)^2$ at random interpolates between real and fake samples
- (B) $R_1$ penalises $\|\nabla D(\mathbf{x})\|^2$ on real data only
- (C) StyleGAN2 applies $R_1$ lazily, e.g. every 16 minibatches
- (D) BatchNorm in the critic is recommended with WGAN-GP

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct (Gulrajani et al. 2017), with $\lambda=10$.
- (B) Correct (Mescheder et al. 2018).
- (C) Correct: lazy regularization with the weight scaled by the interval.
- (D) Wrong: the penalty is per sample, and BatchNorm couples samples; use LayerNorm or none.

</details>

**Q59 (single).** In Exercise 19.5 a WGAN-GP critic estimated $W_1$ between $\mathcal{N}(0,1)$ and $\mathcal{N}(2,1)$ as about 2.2, not 2. Why?

- (A) Sampling noise
- (B) With a soft penalty the optimal slope is $k=1+\Delta\mu/(2\lambda)=1.1$, so the estimate is $2k=2.2$
- (C) The true $W_1$ is 2.2
- (D) The critic was undertrained

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The bias is systematic, not noise (100,000 evaluation samples).
- (B) Correct: maximising $k\Delta\mu-\lambda(k-1)^2$ gives the slope; the printed slopes were about 1.1.
- (C) For a pure shift $W_1=|\Delta\mu|=2$.
- (D) An undertrained critic would give a *smaller* gap.

</details>

**Q60 (single).** After `layer = spectral_norm(nn.Linear(3, 3))` (from `torch.nn.utils.parametrizations`), which are the layer's *parameters*?

- (A) `weight`, `bias`
- (B) `bias`, `parametrizations.weight.original`
- (C) `bias`, `parametrizations.weight.original`, `_u`, `_v`
- (D) `weight_orig`, `weight_u`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `weight` is now a computed property, not a parameter.
- (B) Correct (verified). The raw matrix lives in `parametrizations.weight.original`.
- (C) `_u` and `_v` are buffers (`parametrizations.weight.0._u`, `..._v`), saved in the `state_dict` but not optimised.
- (D) These are the names of the old `torch.nn.utils.spectral_norm` hook API.

</details>

**Q61 (multiple — select all that apply).** Which statements about PyTorch's spectral normalization are true?

- (A) One power-iteration step runs per forward pass in training mode
- (B) In `eval()` mode no power iteration is performed
- (C) $\hat\sigma$ approaches $\sigma_{\max}$ from below, so early on $W/\hat\sigma$ can have norm above 1
- (D) It computes an exact SVD at every forward

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct (default `n_power_iterations=1`).
- (B) Correct: the stored $u,v$ are used as they are.
- (C) Correct: Exercise 19.6 showed $\hat\sigma=7.90$ vs true 9.51 after one iteration (norm 1.20).
- (D) Wrong: an SVD per step would be too expensive.

</details>

**Q62 (single).** You add a gradient penalty computed with `create_graph=False` to an otherwise normal critic loss and call `backward()`. What happens?

- (A) An error is raised
- (B) Training runs and the penalty value prints, but it has no effect on the critic's update
- (C) The penalty is applied with the wrong sign
- (D) The penalty is applied twice

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Only a penalty *alone* raises (Exercise 19.15); added to a loss with a graph it is silently treated as a constant.
- (B) Correct: the most dangerous form of the bug.
- (C) It contributes zero gradient, not a negative one.
- (D) It contributes nothing.

</details>

**Q63 (multiple — select all that apply).** Why is the WGAN critic's estimate $\hat W$ worth logging?

- (A) It tends to decrease as sample quality improves
- (B) It is an exact value of $W_1$
- (C) In the chapter it fell from 0.81 to 0.31 while mode coverage rose to 7/8
- (D) It can be compared across different critic architectures without caveats

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct: unlike BCE losses it correlates with progress.
- (B) Wrong: it is a biased, architecture-dependent estimate (see Q59).
- (C) Correct.
- (D) Wrong: different critics give different scales.

</details>

## Part G — Evaluating generative models (Q64–Q71)

**Q64 (single).** The Fréchet distance between $\mathcal{N}(0,1)$ and $\mathcal{N}(1,2^2)$ in 1-D is

- (A) $1$
- (B) $2$
- (C) $4$
- (D) $5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That counts only the mean term.
- (B) Correct: $(\mu_1-\mu_2)^2+(\sigma_1-\sigma_2)^2=1+1=2$.
- (C) $4$ is the variance of the second Gaussian, not a term of the distance.
- (D) $1+4$ would add the variance, not $(\sigma_1-\sigma_2)^2$.

</details>

**Q65 (multiple — select all that apply).** Which are known limitations of FID?

- (A) It only uses means and covariances of the features
- (B) It is biased and depends on the number of samples
- (C) It cannot detect memorization of training images
- (D) It is independent of the feature network
- (E) It barely changed for the blurry ring in Section 19.7 when computed on raw coordinates

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: a Gaussian fit.
- (B) Correct: compare only at the same $N$.
- (C) Correct: copying training data scores perfectly.
- (D) Wrong: the value depends on the embedding (Inception vs others).
- (E) Correct: 0.0043 vs 0.0030 for the identical distribution.

</details>

**Q66 (single).** In the chapter's precision/recall table, which candidate had high recall but low precision?

- (A) Same distribution
- (B) 4 of 8 modes
- (C) Blurry ($s=0.3$)
- (D) Shifted by 0.2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Both were about 0.97.
- (B) High precision (0.970), low recall (0.502).
- (C) Correct: precision 0.161, recall 0.969 — samples cover the modes but most lie off the thin real clusters.
- (D) Both were very low.

</details>

**Q67 (single).** The unbiased MMD² estimator returned `-0.0005` for two samples from the same distribution. This means

- (A) a bug: MMD² must be non-negative
- (B) normal behaviour: an unbiased estimator of a quantity that is zero fluctuates around zero, including below it
- (C) the kernel bandwidth is negative
- (D) the samples are identical

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The population MMD² is non-negative; the unbiased *estimate* need not be.
- (B) Correct: dropping the diagonal terms removes the positive bias.
- (C) The bandwidth enters squared.
- (D) They are independent draws.

</details>

**Q68 (multiple — select all that apply).** About `torch.cov`:

- (A) It expects variables in rows, i.e. shape `(features, samples)`
- (B) `torch.cov(x)` with `x` of shape `(100, 3)` returns a `(3, 3)` matrix
- (C) The chapter used `torch.cov(a.T)` for an `(N, 2)` sample
- (D) Passing samples in rows returns an `(N, N)` matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct, matching `numpy.cov`'s default.
- (B) Wrong: it returns `(100, 100)` (verified).
- (C) Correct.
- (D) Correct: and silently wrong.

</details>

**Q69 (single).** The $k$-NN precision metric of Kynkäänniemi et al. counts a generated sample as "on the manifold" when

- (A) its discriminator score is above 0.5
- (B) it lies inside at least one ball centred at a real sample with radius equal to that sample's $k$-th nearest-neighbour distance among real samples
- (C) its Inception class probability is high
- (D) it is closer to the mean of real data than one standard deviation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No discriminator is involved.
- (B) Correct: the real manifold is approximated by the union of $k$-NN balls.
- (C) That is closer to the Inception Score.
- (D) A Gaussian criterion, not this metric.

</details>

**Q70 (multiple — select all that apply).** `scipy.linalg.sqrtm(S1 @ S2)` in a Fréchet distance implementation:

- (A) may return tiny imaginary parts from round-off, so take `.real`
- (B) has the same trace as the symmetric form $(S_1^{1/2}S_2S_1^{1/2})^{1/2}$
- (C) can be stabilised by adding $\epsilon I$ to near-singular covariances
- (D) must be computed in float16 for speed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: $S_1S_2$ is similar to $S_1^{1/2}S_2S_1^{1/2}$, so the square roots have the same eigenvalues.
- (C) Correct.
- (D) Wrong: float16 would destroy the precision; use float64.

</details>

**Q71 (multiple — select all that apply).** A generator might be outputting near-copies of training images. Which checks expose this?

- (A) A low FID against the training set
- (B) Nearest-training-neighbour distances of generated samples
- (C) The discriminator loss
- (D) Comparing FID against the training set with FID against held-out real images

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.**

- (A) Wrong: copying makes FID look excellent; a low FID is not evidence either way.
- (B) Correct: near-zero distances reveal copying.
- (C) Wrong: a discriminator cannot tell copies from real images.
- (D) Correct: a memorizing model scores much better against the images it copied than against unseen real images.

</details>

## Part H — Conditional GANs and the stability toolkit (Q72–Q78)

**Q72 (single).** A projection discriminator computes

- (A) $D(\mathbf{x},y)=\psi(\phi(\mathbf{x}))+\mathbf{e}_y^\top\phi(\mathbf{x})$
- (B) $D(\mathbf{x},y)=\psi(\phi([\mathbf{x},y]))$ only
- (C) a softmax over classes
- (D) $D(\mathbf{x})$ ignoring $y$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct (Miyato & Koyama 2018): an inner product between the label embedding and the features.
- (B) That is plain concatenation, the simpler alternative.
- (C) That is AC-GAN's auxiliary classifier head.
- (D) An unconditional discriminator.

</details>

**Q73 (multiple — select all that apply).** One-sided label smoothing:

- (A) uses real target 0.9 instead of 1
- (B) also smooths the fake target to 0.1
- (C) discourages the discriminator from becoming over-confident
- (D) should not be applied to fake labels because that rewards the generator for staying where $D$ is uncertain

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct.
- (B) Wrong: that is two-sided smoothing, which Salimans et al. advised against.
- (C) Correct.
- (D) Correct.

</details>

**Q74 (single).** In the chapter's conditional GAN, how was the EMA generator created and updated?

- (A) `copy.deepcopy(G)` and `G_ema.load_state_dict(G.state_dict())` every step
- (B) `AveragedModel(G, multi_avg_fn=get_ema_multi_avg_fn(0.99))` and `G_ema.update_parameters(G)` each step
- (C) `torch.optim.SWA`
- (D) By averaging the generator's outputs, not its weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Copying every step gives no averaging.
- (B) Correct.
- (C) There is no `torch.optim.SWA` in core PyTorch.
- (D) EMA averages parameters.

</details>

**Q75 (multiple — select all that apply).** At step 1000 of the conditional GAN, the raw generator had 94.8% sharp samples and the EMA generator 99.3%. Which explanations are reasonable?

- (A) EMA averages out the oscillation of recent updates
- (B) EMA uses a different architecture
- (C) Published GAN results are usually reported for the EMA generator for this reason
- (D) The EMA generator saw more data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct.
- (B) Wrong: same architecture, averaged weights.
- (C) Correct (ProGAN, StyleGAN, BigGAN).
- (D) Wrong: it is never trained; it only averages.

</details>

**Q76 (single).** What does `AveragedModel` average by default?

- (A) Parameters and BatchNorm buffers
- (B) Parameters only (buffers are not averaged unless `use_buffers=True`)
- (C) Gradients
- (D) Optimizer states

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Buffers are averaged only with `use_buffers=True`; otherwise recompute BN statistics before evaluation.
- (B) Correct. (Its own `n_averaged` counter is a buffer of the wrapper.)
- (C) Gradients are not stored.
- (D) Optimizer state is separate.

</details>

**Q77 (multiple — select all that apply).** Which tricks are correctly matched with their effect?

- (A) Instance noise — makes real and fake supports overlap so $D$ is smoother
- (B) DiffAugment/ADA — applying the same differentiable augmentation to real and fake inputs of $D$ reduces discriminator overfitting with little data
- (C) Hinge loss — stops pushing logits once they pass the margin
- (D) TTUR — makes the generator faster than the discriminator

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct (Zhao et al. 2020; Karras et al. 2020).
- (C) Correct: Exercise 19.7 showed zero gradient for confident logits.
- (D) Wrong: TTUR gives the discriminator the larger learning rate.

</details>

**Q78 (single).** Why does conditioning usually *stabilise* GAN training on the ring?

- (A) It doubles the batch size
- (B) Each class is an easier, often unimodal, sub-problem; the label alone tells $G$ where to go
- (C) It removes the need for a discriminator
- (D) It makes the loss convex

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Batch size is unchanged.
- (B) Correct: class accuracy reached 1.0 by step 500.
- (C) A discriminator is still trained.
- (D) The game remains non-convex.

</details>

## Part I — Change of variables and coupling layers (Q79–Q88)

**Q79 (single).** For a bijection $\mathbf{z}=f(\mathbf{x})$ with base density $p_Z$,

- (A) $\log p_X(\mathbf{x})=\log p_Z(f(\mathbf{x}))-\log|\det J_f(\mathbf{x})|$
- (B) $\log p_X(\mathbf{x})=\log p_Z(f(\mathbf{x}))+\log|\det J_f(\mathbf{x})|$
- (C) $\log p_X(\mathbf{x})=\log p_Z(f(\mathbf{x}))$
- (D) $\log p_X(\mathbf{x})=\log|\det J_f(\mathbf{x})|$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sign error: the minus sign applies to the Jacobian of the *inverse* (sampling) direction.
- (B) Correct: mass conservation $p_X|d\mathbf{x}|=p_Z|d\mathbf{z}|$.
- (C) Ignores the volume change.
- (D) Ignores the base density.

</details>

**Q80 (single).** If $z\sim\mathcal{N}(0,1)$ and $x=e^z$, what is $\log p_X(1)$?

- (A) $0$
- (B) $-\tfrac12\log(2\pi)\approx-0.9189$
- (C) $-1$
- (D) $\log 2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not normalised correctly.
- (B) Correct: $z=\log1=0$, $\log p_Z(0)=-\tfrac12\log2\pi$, and $\log|f'(1)|=\log(1/1)=0$; the chapter printed `-0.918939`.
- (C) Not a result of the formula.
- (D) Not a result of the formula.

</details>

**Q81 (multiple — select all that apply).** Why is affine coupling cheap?

- (A) Its inverse only requires re-evaluating $\mathbf{s},\mathbf{t}$ on the copied half
- (B) Its Jacobian is triangular after permutation, so $\log|\det J|=\sum_i(1-m_i)s_i$
- (C) The $\mathbf{s},\mathbf{t}$ networks must be invertible
- (D) No $O(d^3)$ determinant is needed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the copied half is unchanged, so $\mathbf{s},\mathbf{t}$ are known.
- (B) Correct.
- (C) Wrong: $\mathbf{s},\mathbf{t}$ can be arbitrary networks; they are never inverted.
- (D) Correct.

</details>

**Q82 (single).** A coupling layer with mask `[1, 0, 0]` outputs `s = [[0.2, -0.5, 0.3]]` before masking. What is its log-determinant?

- (A) $0.0$
- (B) $-0.2$
- (C) $0.2$
- (D) $-0.5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sums all three entries, $0.2-0.5+0.3=0$, including the copied coordinate whose Jacobian entry is 1 (log 0).
- (B) Correct: the masked entry is dropped; $-0.5+0.3=-0.2$.
- (C) Sign error.
- (D) Ignores the third coordinate.

</details>

**Q83 (multiple — select all that apply).** Which practices are recommended for coupling layers?

- (A) Zero-initialise the last layer of the $\mathbf{s},\mathbf{t}$ network so the layer starts as the identity
- (B) Bound the scale, e.g. $\mathbf{s}=\tanh(\cdot)$
- (C) Store the mask as a buffer
- (D) Use the same mask in every layer

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: stable start (initial NLL equals the base density's, 2.500 in the chapter).
- (B) Correct: raw $e^{s}$ explodes.
- (C) Correct: moves with `.to()` and is saved in `state_dict`.
- (D) Wrong: alternate masks so every coordinate gets transformed.

</details>

**Q84 (single).** A flow's `log_prob` returns a tensor of shape `(batch,)`. A colleague sums the log-determinant over the batch dimension before adding it. What goes wrong?

- (A) Nothing
- (B) Every sample's log-likelihood gets the whole batch's log-determinant, which scales with batch size
- (C) The model becomes non-invertible
- (D) The gradient is zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is a real bug.
- (B) Correct: the log-determinant must be per sample, summed over features only.
- (C) Invertibility of the map is unchanged.
- (D) Gradients are wrong, not zero.

</details>

**Q85 (multiple — select all that apply).** NICE versus RealNVP:

- (A) NICE uses additive coupling ($\mathbf{s}=0$)
- (B) NICE layers are volume preserving
- (C) RealNVP adds a scale $e^{\mathbf{s}}$
- (D) NICE cannot be inverted

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: $\log|\det J|=0$ (NICE used a final diagonal scaling layer for volume change).
- (C) Correct.
- (D) Wrong: subtracting $\mathbf{t}$ inverts it.

</details>

**Q86 (single).** In the chapter's coupling check, the brute-force `slogdet` of the Jacobian and the layer's cheap log-determinant were

- (A) different by a factor of 2
- (B) equal to about seven digits ($-0.176824$)
- (C) of opposite sign
- (D) not comparable because the Jacobian was singular

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct.
- (C) No.
- (D) The Jacobian has positive diagonal $e^{s}$, so it is invertible.

</details>

**Q87 (multiple — select all that apply).** In a flow, `forward` maps data to latent. Which statements are true?

- (A) Density evaluation uses `forward`
- (B) Sampling draws $\mathbf{z}\sim\mathcal{N}(0,I)$ and applies the inverses in reverse order
- (C) If you instead define `forward` as latent → data, the sign of the log-determinant in `log_prob` flips
- (D) The direction convention does not matter for the code

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: `for layer in reversed(self.layers): z = layer.inverse(z)`.
- (C) Correct: as in the Boltzmann generator, where `log_q = log_pz - logdet`.
- (D) Wrong: mixing conventions is a classic sign bug.

</details>

**Q88 (single).** The off-diagonal entries of a coupling layer's Jacobian (derivatives of transformed outputs with respect to copied inputs) are generally non-zero. Why don't they enter the determinant?

- (A) PyTorch ignores them
- (B) The copied rows are rows of the identity, so expanding the determinant along them leaves only the product of the transformed diagonal entries
- (C) They are always tiny
- (D) They cancel in pairs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `slogdet` uses the full matrix.
- (B) Correct: block-triangular structure.
- (C) They can be large (0.229 in the chapter).
- (D) No pairing argument applies.

</details>

## Part J — Training flows, dequantization and advanced flows (Q89–Q95)

**Q89 (single).** A flow reports NLL $=1000$ nats on dequantized $28\times28$ 8-bit images scaled to $[0,1)$. Bits per dimension?

- (A) $1.84$
- (B) $9.84$
- (C) $8.00$
- (D) $5.92$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Forgets the $+8$ from the $1/256$ scaling.
- (B) Correct: $1000/(784\ln2)+8=1.840+8=9.840$.
- (C) That is the uniform baseline.
- (D) Not a result of the formula.

</details>

**Q90 (multiple — select all that apply).** About dequantization:

- (A) Adding $U[0,1)$ noise to integer pixels prevents a continuous density from putting infinite mass on discrete points
- (B) The continuous NLL then lower-bounds the discrete log-likelihood (upper-bounds the code length)
- (C) Variational dequantization learns the noise distribution
- (D) It is unnecessary for 8-bit images

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: Jensen's inequality.
- (C) Correct (Flow++).
- (D) Wrong: without it the likelihood is unbounded.

</details>

**Q91 (single).** Why can't a normalizing flow map a standard Gaussian *exactly* onto two disconnected moons?

- (A) Flows can only represent Gaussians
- (B) A diffeomorphism preserves connectedness, so some connected band of positive density must remain between the moons
- (C) The moons have zero density
- (D) The flow would need more than 2 dimensions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Flows are universal approximators in the limit.
- (B) Correct: the chapter's flow squeezed the gap to $\log p\approx-15.6$, at the cost of large local Jacobians.
- (C) The moons hold the data.
- (D) Augmenting dimensions helps but is not the reason.

</details>

**Q92 (multiple — select all that apply).** Glow's invertible $1\times1$ convolution:

- (A) generalises a fixed channel permutation
- (B) has $\log|\det|=HW\log|\det W|$
- (C) with the LU parametrisation $W=PL(U+\mathrm{diag}(\mathbf{s}))$ costs $O(C)$ for the log-determinant
- (D) has a log-determinant of 32 when $H=W=8$ and $\log|\det W|=0.5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct.
- (B) Correct: the same $C\times C$ map is applied at every pixel.
- (C) Correct: $\sum\log|s_i|$.
- (D) Correct: $64\times0.5=32$.

</details>

**Q93 (single).** MAF versus IAF:

- (A) MAF: fast density, slow sampling; IAF: fast sampling, slow density
- (B) MAF: fast sampling, slow density; IAF: fast density, slow sampling
- (C) Both are equally fast in both directions
- (D) Neither has a triangular Jacobian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: MAF computes all $\mu_i,\alpha_i$ from $\mathbf{x}$ in one masked pass, but inverting needs $d$ sequential passes (Exercise 19.12); IAF is the mirror image.
- (B) Reversed.
- (C) Autoregressive structure makes one direction sequential.
- (D) Both are triangular.

</details>

**Q94 (multiple — select all that apply).** Hutchinson's trace estimator:

- (A) $\operatorname{tr}A=\mathbb{E}[\boldsymbol\epsilon^\top A\boldsymbol\epsilon]$ for $\boldsymbol\epsilon$ with zero mean and identity covariance
- (B) needs only a vector–Jacobian product, never the full Jacobian
- (C) Rademacher noise usually has lower variance than Gaussian noise
- (D) a single estimate is exact

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: `autograd.grad(out, x, grad_outputs=eps)` gives $\boldsymbol\epsilon^\top J$.
- (C) Correct.
- (D) Wrong: one estimate had standard deviation 0.608 in the chapter; only the mean is unbiased.

</details>

**Q95 (single).** What does `F.pixel_unshuffle(torch.randn(1, 3, 8, 8), 2)` return, the "squeeze" operation of image flows?

- (A) `(1, 3, 4, 4)`
- (B) `(1, 12, 4, 4)`
- (C) `(1, 6, 4, 4)`
- (D) `(1, 12, 16, 16)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Loses three quarters of the values; the operation is a bijection.
- (B) Correct: $C\cdot r^2=12$ channels, spatial size halved (verified).
- (C) Wrong channel factor.
- (D) That would be upsampling.

</details>

## Part K — Boltzmann generators (Q96–Q100)

**Q96 (single).** A Boltzmann generator is trained without data by minimising

- (A) $\mathrm{KL}(p\|q_\theta)$ using MD samples only
- (B) $\mathbb{E}_{\mathbf{x}\sim q_\theta}[\log q_\theta(\mathbf{x})+U(\mathbf{x})/k_BT]$, the reverse KL up to $\log Z$
- (C) the BCE of a discriminator
- (D) the mean squared force error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Forward KL needs samples from $p$, which we do not have.
- (B) Correct: needs only the energy and samples from the flow.
- (C) No discriminator is used.
- (D) That is a loss for interatomic potentials ([Chapter 28](../chapters/28-ml-interatomic-potentials.md)).

</details>

**Q97 (single).** At convergence the reverse-KL loss approaches

- (A) $0$
- (B) $-\log Z$
- (C) $\log Z$
- (D) the mean energy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Only if $Z=1$.
- (B) Correct: $\mathrm{KL}\ge0$ and the loss is $\mathrm{KL}-\log Z$; the chapter reached $-1.023$ vs the bound $-1.030$.
- (C) Sign error.
- (D) The loss includes the entropy term too.

</details>

**Q98 (multiple — select all that apply).** Importance weights $w\propto e^{-U/k_BT}/q_\theta$ in a Boltzmann generator:

- (A) give unbiased (self-normalised, asymptotically) estimates of Boltzmann averages
- (B) give an estimate of $\log Z$
- (C) can recover a well that the flow never samples
- (D) have quality summarised by the effective sample size $(\sum w)^2/(N\sum w^2)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: $\log Z\approx\log\frac1N\sum e^{-U-\log q}$ (1.0333 vs 1.0303).
- (C) Wrong: Exercise 19.14 showed the reweighted fraction stayed at 1.0 when one well was missed.
- (D) Correct.

</details>

**Q99 (single).** Normalised importance weights $(3,1,0,0)$ (before normalisation) for $N=4$ samples give an ESS fraction of

- (A) $1.0$
- (B) $0.4$
- (C) $0.25$
- (D) $0.75$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That needs equal weights.
- (B) Correct: $(3+1)^2/(4\cdot(9+1))=16/40=0.4$.
- (C) That is the single-non-zero-weight case $(1,0,0,0)$.
- (D) Not the formula.

</details>

**Q100 (multiple — select all that apply).** In Exercise 19.14 an affine flow trained by reverse KL on a high-barrier double well sat entirely in the right-hand well with ESS 0.924. What follows?

- (A) A high ESS does not guarantee that all states are sampled
- (B) Reverse KL is mode-seeking
- (C) Mixing in forward-KL training on a few known configurations from each state is a standard remedy
- (D) The free energy difference between wells can be read off from the reweighted populations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: the ESS only measures quality inside the sampled region.
- (B) Correct: $\mathrm{KL}(q\|p)$ is cheap where $q\approx0$.
- (C) Correct (Noé et al. 2019).
- (D) Wrong: with no samples in the left well its population is estimated as zero, so the free-energy difference is wrong (the true populations are 0.5/0.5).

</details>

## Score guide

| Score | Level |
|---|---|
| 90–100 | Mastery: you can implement, debug and evaluate GANs and flows from scratch |
| 75–89 | Strong: revisit the sections behind your wrong answers |
| 60–74 | Working knowledge: redo the chapter's code blocks and Exercises 19.5–19.12 |
| below 60 | Re-read [Chapter 19](../chapters/19-gans-flows.md) with the code open, then retake the quiz |
