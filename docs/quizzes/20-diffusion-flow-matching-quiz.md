# Chapter 20 quiz — Diffusion models and flow matching

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions organised by the concept sections of [Chapter 20](../chapters/20-diffusion-flow-matching.md). "Single" questions have exactly one correct option; "multiple" questions may have several, and you should select all of them. Work out your answer first, then open the explanation: every option is discussed. Numerical claims were checked with PyTorch 2.x on CPU.

## Part A — The forward process and noise schedules (Q1–Q10)

**Q1 (single).** In the VP forward process, $q(\mathbf{x}_t\mid\mathbf{x}_0)$ equals

- (A) $\mathcal{N}(\bar\alpha_t\mathbf{x}_0,\ \bar\alpha_tI)$
- (B) $\mathcal{N}(\sqrt{\bar\alpha_t}\mathbf{x}_0,\ (1-\bar\alpha_t)I)$
- (C) $\mathcal{N}(\mathbf{x}_0,\ \beta_tI)$
- (D) $\mathcal{N}(\sqrt{1-\bar\alpha_t}\mathbf{x}_0,\ \bar\alpha_tI)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The mean scales with $\sqrt{\bar\alpha_t}$, and the variance is the *complement* $1-\bar\alpha_t$.
- (B) Correct: composing the one-step Gaussians gives this closed form, $\mathbf{x}_t=\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon$.
- (C) That is a single VE-style step, not the marginal after $t$ steps.
- (D) The roles of signal and noise coefficients are swapped.

</details>

**Q2 (single).** With constant $\beta_t=0.02$, what is $\bar\alpha_{100}$?

- (A) $0.98$
- (B) $0.1326$
- (C) $0.0200$
- (D) $2.0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is $\alpha_t$ for a single step.
- (B) Correct: $\bar\alpha_{100}=0.98^{100}=0.1326$ (approximately $e^{-2}=0.135$).
- (C) That is $\beta_t$.
- (D) $\bar\alpha$ is a product of numbers below 1, so it is below 1.

</details>

**Q3 (multiple — select all that apply).** Why is the closed form of $q(\mathbf{x}_t\mid\mathbf{x}_0)$ essential for training?

- (A) It lets us sample a noisy input at any $t$ in one line, without simulating the chain
- (B) It lets each minibatch mix many different $t$
- (C) It makes the reverse process exactly Gaussian for large steps
- (D) It is needed to compute the target $\boldsymbol\epsilon$, which is simply the noise we drew

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: no $t$-step simulation per training example.
- (B) Correct: each example gets its own random $t$.
- (C) Wrong: the reverse process is only approximately Gaussian for *small* steps; the closed form says nothing about it.
- (D) Correct: we draw $\boldsymbol\epsilon$, build $\mathbf{x}_t$, and regress on that $\boldsymbol\epsilon$.

</details>

**Q4 (single).** "Variance preserving" means

- (A) every $\beta_t$ is the same
- (B) if $\mathrm{Var}(\mathbf{x}_0)=1$ then $\mathrm{Var}(\mathbf{x}_t)=1$ for all $t$
- (C) the variance of the noise is zero
- (D) the data are whitened before training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Schedules vary $\beta_t$.
- (B) Correct: $\bar\alpha_t\cdot1+(1-\bar\alpha_t)=1$ (Exercise 20.2 measured variance ≈ 1 at all $t$).
- (C) Noise variance grows to 1.
- (D) Standardising data is advisable but is not what the term means.

</details>

**Q5 (single).** At which $\bar\alpha_t$ does the log-SNR equal zero?

- (A) $0$
- (B) $0.5$
- (C) $1$
- (D) $e^{-1}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) SNR $=0$, log-SNR $=-\infty$.
- (B) Correct: $\mathrm{SNR}=\bar\alpha/(1-\bar\alpha)=1$.
- (C) SNR is infinite.
- (D) Gives $\mathrm{SNR}=0.582$, log-SNR $\approx-0.54$.

</details>

**Q6 (multiple — select all that apply).** Compared with the linear schedule at $T=1000$, the cosine schedule

- (A) keeps more signal in the middle of the chain ($\bar\alpha\approx0.49$ at the half-way point vs $0.08$)
- (B) has log-SNR crossing zero near the middle
- (C) spends fewer steps at almost pure noise
- (D) has $\beta_t$ clipped at $0.999$ near the end
- (E) never reaches $\bar\alpha_T\approx0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: the chapter printed `0.4938` vs `0.0786`.
- (B) Correct: log-SNR $-0.02$ at $t=500$.
- (C) Correct: the linear schedule's last quarter is nearly pure noise.
- (D) Correct: otherwise the last $\beta$ approaches 1.
- (E) Wrong: it reaches log-SNR $\approx-19.8$.

</details>

**Q7 (single).** You keep the linear endpoints $\beta_1=10^{-4}$, $\beta_T=0.02$ but halve $T$ to 500. What happens?

- (A) Nothing changes
- (B) $\bar\alpha_T$ grows to about $6\times10^{-3}$, so about 8% of the signal survives at the end and $\mathcal{N}(0,I)$ is a biased start
- (C) $\bar\alpha_T$ becomes negative
- (D) Training becomes twice as fast with identical samples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) $\sum\beta_t$ halves, which matters.
- (B) Correct (Exercise 20.1): $\sqrt{\bar\alpha_T}\approx0.08$.
- (C) A product of positive numbers is positive.
- (D) Steps are fewer but the terminal mismatch biases samples.

</details>

**Q8 (multiple — select all that apply).** Which are correct about the terminal value $\bar\alpha_T$?

- (A) It should be close to zero so that $q(\mathbf{x}_T)\approx\mathcal{N}(0,I)$
- (B) Non-zero terminal SNR caused brightness bias in some image models
- (C) It is irrelevant because the network corrects any mismatch
- (D) A data set with standard deviation 50 would need a much longer chain (or rescaling) to be "destroyed"

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct (Lin et al. 2024).
- (C) Wrong: the network never sees the mismatched start during training.
- (D) Correct: the residual signal $\sqrt{\bar\alpha_T}\cdot50$ would be large; standardise data.

</details>

**Q9 (single).** In the Monte Carlo check of Section 20.1, iterating the chain 500 times from $x_0=1.5$ gave mean `0.4162` vs the closed form `0.4205`. Why is this acceptable?

- (A) The closed form is approximate
- (B) With 200,000 samples and variance ≈ 0.92, the standard error of the mean is ≈ 0.002, so a 0.004 deviation is about two standard errors
- (C) Float64 is inaccurate
- (D) The chain has a bias that vanishes only at $T\to\infty$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is exact.
- (B) Correct: the discrepancy is consistent with sampling noise.
- (C) Float64 round-off is negligible here.
- (D) The closed form is exact for any number of steps.

</details>

**Q10 (single).** Python array `abar` holds $\bar\alpha_1..\bar\alpha_T$ at indices `0..T-1`. Code computes $\bar\alpha_{t-1}$ as `abar[t-1]` and runs with `t=0`. What happens?

- (A) An IndexError
- (B) It silently returns the *last* element, $\bar\alpha_T\approx0$
- (C) It returns 1
- (D) It returns NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Negative indices are valid in PyTorch and Python.
- (B) Correct: `abar[-1]` is the last entry — a silent bug; handle the first step with $\bar\alpha_0:=1$ explicitly.
- (C) Only if you code that convention.
- (D) No arithmetic produces NaN here.

</details>

## Part B — Reverse process, ELBO and parameterizations (Q11–Q21)

**Q11 (single).** Why is $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)$ tractable while $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$ is not?

- (A) Conditioning on $\mathbf{x}_0$ makes everything jointly Gaussian; without it the data distribution enters
- (B) Both are tractable
- (C) $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$ is tractable and the other is not
- (D) Neither is Gaussian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: given $\mathbf{x}_0$, $(\mathbf{x}_{t-1},\mathbf{x}_t)$ is a linear-Gaussian system (the chapter checked the formula by Gaussian conditioning).
- (B) The unconditional reverse requires integrating over $p_{\text{data}}$.
- (C) Reversed.
- (D) The conditioned posterior is Gaussian.

</details>

**Q12 (multiple — select all that apply).** The posterior variance $\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$

- (A) is smaller than $\beta_t$
- (B) is one of two standard choices for the reverse variance $\sigma_t^2$ (the other is $\beta_t$)
- (C) depends on the data
- (D) is what DDIM with $\eta=1$ and consecutive steps uses

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the ratio $\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}<1$.
- (B) Correct.
- (C) Wrong: it depends only on the schedule.
- (D) Correct (Exercise 20.5).

</details>

**Q13 (single).** Substituting $\mathbf{x}_0=(\mathbf{x}_t-\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon)/\sqrt{\bar\alpha_t}$ into the posterior mean gives

- (A) $\tilde{\boldsymbol\mu}_t=\sqrt{\alpha_t}\,\mathbf{x}_t-\beta_t\boldsymbol\epsilon$
- (B) $\tilde{\boldsymbol\mu}_t=\frac{1}{\sqrt{\alpha_t}}\big(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon\big)$
- (C) $\tilde{\boldsymbol\mu}_t=\mathbf{x}_t-\boldsymbol\epsilon$
- (D) $\tilde{\boldsymbol\mu}_t=\frac{\mathbf{x}_t}{\sqrt{\bar\alpha_t}}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong scaling of both terms.
- (B) Correct: this is the mean of DDPM's ancestral step.
- (C) Removes all the noise in one step, ignoring the schedule.
- (D) That would be $\hat{\mathbf{x}}_0$ with $\boldsymbol\epsilon=0$, not the posterior mean.

</details>

**Q14 (single).** $L_{\text{simple}}$ differs from the ELBO's $\boldsymbol\epsilon$-loss by

- (A) using $\mathbf{x}_0$ as the target
- (B) dropping the time-dependent weights $\lambda_t$ (all weights 1)
- (C) adding a KL term
- (D) using only $t=T$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The target remains $\boldsymbol\epsilon$.
- (B) Correct: Ho et al. found the unweighted loss gives better samples.
- (C) No extra KL.
- (D) $t$ is sampled uniformly.

</details>

**Q15 (single).** For $\bar\alpha_t=0.64$, $\mathbf{x}_t=1.0$ and predicted $\boldsymbol\epsilon=0.5$ (1-D), what is $\hat{x}_0$?

- (A) $0.875$
- (B) $1.25$
- (C) $0.7$
- (D) $0.5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: $(1.0-0.6\cdot0.5)/0.8=0.875$, with $\sqrt{\bar\alpha}=0.8$, $\sqrt{1-\bar\alpha}=0.6$.
- (B) Forgets to subtract the noise: $1/0.8$.
- (C) Forgets to divide by $0.8$.
- (D) Confuses $\hat x_0$ with $\boldsymbol\epsilon$.

</details>

**Q16 (single).** Same numbers as Q15. What is the velocity target $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x_0$ (using $x_0=0.875$)?

- (A) $0.125$
- (B) $-0.125$
- (C) $0.925$
- (D) $0.4$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sign error.
- (B) Correct: $0.8\cdot0.5-0.6\cdot0.875=0.4-0.525=-0.125$.
- (C) Adds the terms.
- (D) Only the first term.

</details>

**Q17 (multiple — select all that apply).** About the three prediction targets:

- (A) Given $\mathbf{x}_t$ and $t$, any one of $\boldsymbol\epsilon$, $\mathbf{x}_0$, $\mathbf{v}$ determines the other two
- (B) An $\mathbf{x}_0$-loss equals the $\boldsymbol\epsilon$-loss times $1/\mathrm{SNR}$
- (C) A $\mathbf{v}$-loss equals the $\boldsymbol\epsilon$-loss times $1/\bar\alpha_t$
- (D) All three give identical training dynamics under uniform weighting

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: they are linear functions of each other given $\mathbf{x}_t$.
- (B) Correct: $\|\hat{\mathbf{x}}_0-\mathbf{x}_0\|^2=\frac{1-\bar\alpha}{\bar\alpha}\|\hat{\boldsymbol\epsilon}-\boldsymbol\epsilon\|^2$.
- (C) Correct.
- (D) Wrong: the implied weighting over $t$ differs.

</details>

**Q18 (single).** Why is $\mathbf{v}$-prediction popular?

- (A) It needs no time embedding
- (B) It stays well conditioned at both ends of the schedule (pure signal and pure noise)
- (C) It removes the need for a sampler
- (D) It makes the loss zero at convergence

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Time conditioning is still required.
- (B) Correct: $\boldsymbol\epsilon$-prediction is ill-posed near $t=0$ in terms of $\mathbf{x}_0$ error amplification, and $\mathbf{x}_0$-prediction is hard near pure noise; $\mathbf{v}$ interpolates.
- (C) A sampler is still needed.
- (D) The loss has an irreducible part.

</details>

**Q19 (multiple — select all that apply).** In Exercise 20.12 the true ELBO weights $\lambda_t$ for the linear schedule

- (A) are largest for the first few, almost noise-free steps
- (B) put a disproportionate share of weight on fine detail that dominates log-likelihood
- (C) are equal for all $t$
- (D) explain why $L_{\text{simple}}$ improves FID but worsens NLL

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: $\lambda_1\approx0.5$, falling to about 0.01.
- (B) Correct.
- (C) Wrong.
- (D) Correct: re-weighting towards larger $t$ emphasises global structure.

</details>

**Q20 (single).** For images, a common sampling stabiliser is

- (A) clipping $\boldsymbol\epsilon_\theta$ to $[-1,1]$
- (B) computing $\hat{\mathbf{x}}_0$, clamping it to $[-1,1]$, and forming the next iterate from it
- (C) clamping $\mathbf{x}_t$ to $[-1,1]$ at every step
- (D) adding extra noise at the last step

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) $\boldsymbol\epsilon$ is Gaussian and legitimately exceeds 1.
- (B) Correct: the data lie in $[-1,1]$, so the denoised estimate may be clipped.
- (C) Noisy iterates are not bounded.
- (D) The last step adds no noise.

</details>

**Q21 (single).** A KL divergence between two Gaussians with the *same fixed* variance $\sigma^2$ reduces to

- (A) the difference of log-variances
- (B) $\frac{1}{2\sigma^2}\|\boldsymbol\mu_1-\boldsymbol\mu_2\|^2$
- (C) $\|\boldsymbol\mu_1-\boldsymbol\mu_2\|$
- (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That term vanishes for equal variances.
- (B) Correct: this is why the ELBO terms become weighted squared errors.
- (C) Not squared, not scaled.
- (D) Only if the means agree.

</details>

## Part C — Implementing DDPM (Q22–Q31)

**Q22 (multiple — select all that apply).** Why feed the network a sinusoidal embedding of $t$ rather than the raw integer?

- (A) Raw integers up to 1000 blow up activations
- (B) PyTorch cannot handle integer inputs
- (C) Multi-frequency features let the network resolve both coarse and fine differences in $t$
- (D) It halves the number of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct: a feature of size 1000 dominates every pre-activation.
- (B) Wrong: it can, after a cast to float.
- (C) Correct: low frequencies encode coarse position in the chain, high frequencies fine differences.
- (D) Wrong: parameter count is not the motivation.

</details>

**Q23 (multiple — select all that apply).** Properties of the sinusoidal embedding $[\sin(t\omega_k),\cos(t\omega_k)]$:

- (A) every embedding has norm $\sqrt{d/2}$
- (B) the inner product of two embeddings depends only on the time difference
- (C) nearby times have cosine similarity close to 1
- (D) it is learned by gradient descent

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: each $(\sin,\cos)$ pair has unit length.
- (B) Correct: $\sum_k\cos(\omega_k\Delta t)$.
- (C) Correct (Exercise 20.3).
- (D) Wrong: it is fixed; an MLP after it is learned.

</details>

**Q24 (single).** In the chapter's DDPM on moons, the training loss hovered around 0.44–0.47. Why does it not go to zero?

- (A) The learning rate was too high
- (B) At large $t$ even the optimal denoiser cannot recover $\boldsymbol\epsilon$, so the averaged loss has an irreducible floor set by the schedule
- (C) The network was too small to fit anything
- (D) Because of the time embedding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) A lower LR would not remove the floor.
- (B) Correct: monitor per-time-bin losses or sample quality instead.
- (C) The samples were good (MMD² 0.0046 vs 0.048 for noise).
- (D) The embedding is not the cause.

</details>

**Q25 (multiple — select all that apply).** Which are correct about the DDPM sampler loop?

- (A) It should run under `torch.no_grad()`
- (B) No noise is added at the final step
- (C) It evaluates the network $T$ times
- (D) It must use the training batch size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: otherwise activations of all $T$ steps are stored.
- (B) Correct: the last step returns the mean.
- (C) Correct: one evaluation per step.
- (D) Wrong: any batch size works.

</details>

**Q26 (single).** A denoiser contains dropout. You sample without calling `net.eval()`. What happens?

- (A) Nothing; dropout is disabled automatically under `no_grad`
- (B) Dropout stays active, adding random perturbations to every one of the $T$ predictions
- (C) An error is raised
- (D) Sampling becomes deterministic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) `no_grad` does not change the module's mode.
- (B) Correct: call `net.eval()` before sampling.
- (C) No error.
- (D) It becomes *more* random.

</details>

**Q27 (single).** In the DDPM training step, which line builds the network input?

- (A) `xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps`
- (B) `xt = x0 + betas[t] * eps`
- (C) `xt = (x0 - eps) / abar[t]`
- (D) `xt = eps`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: the closed form, with `[:, None]` to broadcast per-sample coefficients over coordinates.
- (B) Wrong coefficients (one VE-like step).
- (C) That is an inversion, not a forward sample.
- (D) That is $t=T$ only.

</details>

**Q28 (multiple — select all that apply).** Why does the chapter evaluate generated moons with MMD² against fresh data, a second data sample and $\mathcal{N}(0,I)$?

- (A) The fresh-data value gives the noise floor
- (B) The Gaussian value shows what "bad" looks like on this scale
- (C) MMD² is the training loss
- (D) Absolute MMD values are hard to interpret without references

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: 0.00045 in the chapter.
- (B) Correct: 0.04768.
- (C) Wrong: training uses $L_{\text{simple}}$.
- (D) Correct.

</details>

**Q29 (single).** The DDPM in Section 20.3 used a cosine schedule with $T=100$ and printed $\bar\alpha_T=2.4\times10^{-7}$. What does that imply?

- (A) The sampler's start $\mathcal{N}(0,I)$ matches $q(\mathbf{x}_T)$ very well
- (B) The schedule is broken
- (C) The model will output pure noise
- (D) Training will diverge

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: essentially no signal remains at $t=T$.
- (B) It is the desired behaviour.
- (C) The reverse process turns noise into data.
- (D) Training is unaffected.

</details>

**Q30 (multiple — select all that apply).** Data preparation for diffusion:

- (A) standardise 2-D data to roughly unit scale
- (B) scale images to $[-1,1]$
- (C) leave data with standard deviation 50 as is
- (D) the moons were shifted and divided by 0.5 in the chapter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: the process would not destroy such data.
- (D) Correct.

</details>

**Q31 (single).** Ancestral sampling with $\sigma_t^2=\beta_t$ adds noise of standard deviation

- (A) $\beta_t$
- (B) $\sqrt{\beta_t}$
- (C) $\sqrt{1-\bar\alpha_t}$
- (D) $1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the variance.
- (B) Correct: `betas[t].sqrt() * torch.randn_like(x)`.
- (C) That is the total noise level of $\mathbf{x}_t$, not the per-step noise.
- (D) Far too much.

</details>

## Part D — Score matching, Tweedie and Langevin (Q32–Q41)

**Q32 (single).** The score $\nabla_{\mathbf{x}}\log p(\mathbf{x})$ does not depend on

- (A) $\mathbf{x}$
- (B) the normalising constant $Z$
- (C) the shape of $p$
- (D) the dimension

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is a function of $\mathbf{x}$.
- (B) Correct: $\nabla\log(\tilde p/Z)=\nabla\log\tilde p$.
- (C) It depends on the shape.
- (D) It is a vector of the data's dimension.

</details>

**Q33 (single).** With $\bar\alpha_t=0.64$ and $\boldsymbol\epsilon_\theta=0.5$ (1-D), the implied score is

- (A) $0.8333$
- (B) $-0.8333$
- (C) $-0.5$
- (D) $-0.625$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sign error: the score points opposite to the added noise.
- (B) Correct: $-\epsilon/\sqrt{1-\bar\alpha}=-0.5/0.6$.
- (C) Forgets the scaling.
- (D) Divides by $0.8$ instead of $0.6$.

</details>

**Q34 (multiple — select all that apply).** Denoising score matching:

- (A) regresses $\mathbf{s}_\theta(\tilde{\mathbf{x}})$ on $-(\tilde{\mathbf{x}}-\mathbf{x})/\sigma^2$
- (B) has the score of the *noised* data distribution as its minimiser
- (C) requires the normalised data density
- (D) is equivalent, up to scaling, to DDPM's $\boldsymbol\epsilon$-loss

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the score of the Gaussian noising kernel.
- (B) Correct (Vincent 2011).
- (C) Wrong: only samples are needed.
- (D) Correct: $\mathbf{s}=-\boldsymbol\epsilon/\sigma$.

</details>

**Q35 (single).** Tweedie's formula for the VP process says $\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]=$

- (A) $\mathbf{x}_t/\sqrt{\bar\alpha_t}$
- (B) $\big(\mathbf{x}_t+(1-\bar\alpha_t)\nabla\log p_t(\mathbf{x}_t)\big)/\sqrt{\bar\alpha_t}$
- (C) $\mathbf{x}_t+\nabla\log p_t(\mathbf{x}_t)$
- (D) $\sqrt{\bar\alpha_t}\,\mathbf{x}_t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Ignores the score correction.
- (B) Correct: verified against Gaussian conditioning in Exercise 20.4.
- (C) Missing the scale factors.
- (D) Wrong direction of scaling.

</details>

**Q36 (multiple — select all that apply).** In Section 20.4, plain Langevin with the clean score put `0.527` of samples in a mode of true weight 0.8. Why?

- (A) Particles fell into the nearer mode and could not cross the barrier in 600 steps
- (B) The score was computed incorrectly
- (C) The initial split of the broad starting cloud was frozen in
- (D) The score alone carries no information about mode weights in regions far from the modes' overlap

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: mixing between separated modes is exponentially slow.
- (B) Wrong: the autograd score matched finite differences.
- (C) Correct: about half started on each side.
- (D) Correct: near each mode the score looks like that of a single Gaussian.

</details>

**Q37 (single).** Annealed Langevin got `0.775` (true 0.8) because

- (A) it used more steps in total
- (B) at large noise levels the modes merge into one bump whose score reflects the weights, and the noise is reduced gradually
- (C) it used a different random seed
- (D) it clipped the samples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Step count is comparable; the schedule of noise levels matters.
- (B) Correct: the conceptual ancestor of diffusion sampling.
- (C) Seeds do not fix a systematic bias.
- (D) No clipping.

</details>

**Q38 (single).** The Langevin update is

- (A) $\mathbf{x}\leftarrow\mathbf{x}+\eta\,\mathbf{s}(\mathbf{x})$
- (B) $\mathbf{x}\leftarrow\mathbf{x}+\frac{\eta}{2}\mathbf{s}(\mathbf{x})+\sqrt{\eta}\,\mathbf{z}$
- (C) $\mathbf{x}\leftarrow\mathbf{x}-\eta\,\mathbf{s}(\mathbf{x})+\mathbf{z}$
- (D) $\mathbf{x}\leftarrow\mathbf{s}(\mathbf{x})$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Gradient ascent on $\log p$: converges to a mode, not a sample.
- (B) Correct.
- (C) Wrong sign and noise scale.
- (D) Not an update rule.

</details>

**Q39 (multiple — select all that apply).** The exact Gaussian-mixture test bed is useful because

- (A) the noised distribution $p_t$ is again a Gaussian mixture with analytic score
- (B) samplers can be tested without any training error
- (C) it replaces the need to train on real data
- (D) sampler bugs (signs, indices) show up immediately

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: components $\mathcal{N}(\sqrt{\bar\alpha}\boldsymbol\mu_k,(\bar\alpha s^2+1-\bar\alpha)I)$.
- (B) Correct.
- (C) Wrong: it is a test bed, not a model of real data.
- (D) Correct (Worked example 20.1).

</details>

**Q40 (single).** Which statement about signs is correct?

- (A) $\boldsymbol\epsilon_\theta$ and the score point in the same direction
- (B) $\boldsymbol\epsilon_\theta$ points away from the data; the score points towards it
- (C) both point towards the data
- (D) neither has a direction

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) They are opposite: $\mathbf{s}=-\boldsymbol\epsilon/\sqrt{1-\bar\alpha}$.
- (B) Correct.
- (C) The noise points away.
- (D) Both are vectors.

</details>

**Q41 (multiple — select all that apply).** Step size in Langevin dynamics:

- (A) must be small relative to the local variance for stability and accuracy
- (B) in annealed Langevin is scaled proportionally to $\sigma^2$
- (C) can be arbitrarily large if the score is exact
- (D) biases the stationary distribution if too large (without a Metropolis correction)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: as in the chapter's code.
- (C) Wrong: discretisation error remains.
- (D) Correct: MALA adds the correction.

</details>

## Part E — The SDE view and the probability-flow ODE (Q42–Q50)

**Q42 (single).** The only unknown in the reverse-time SDE is

- (A) the drift $\mathbf{f}$
- (B) the diffusion coefficient $g$
- (C) the score $\nabla\log p_t$ of the noised marginals
- (D) the data distribution at $t=1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) The forward drift is chosen by us.
- (B) Also chosen by us.
- (C) Correct: learned by denoising score matching.
- (D) At $t=1$ the marginal is approximately $\mathcal{N}(0,I)$.

</details>

**Q43 (multiple — select all that apply).** The probability-flow ODE

- (A) has the same marginals $p_t$ as the SDE
- (B) is deterministic and invertible
- (C) allows exact likelihoods via the instantaneous change of variables
- (D) produces the same individual trajectories as the SDE

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct (Exercise 20.14 checked moments).
- (B) Correct: round trip error `7e-06` in the chapter.
- (C) Correct.
- (D) Wrong: only the marginals agree.

</details>

**Q44 (single).** For the VP SDE, $\bar\alpha(t)=$

- (A) $\exp\big(-\int_0^t\beta(s)ds\big)$
- (B) $1-\int_0^t\beta(s)ds$
- (C) $\beta(t)$
- (D) $\exp\big(\int_0^t\beta(s)ds\big)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: the continuous limit of $\prod(1-\beta_t)$.
- (B) First-order approximation only, and can go negative.
- (C) That is the rate.
- (D) Would grow above 1.

</details>

**Q45 (single).** In Section 20.5 with 10 steps, which sampler was best?

- (A) Reverse SDE (Euler–Maruyama)
- (B) PF-ODE with Euler
- (C) PF-ODE with Heun
- (D) All equal

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Worst: `0.06364`.
- (B) `0.01110`.
- (C) Correct: `0.00848`; the second-order solver and determinism help at small step counts.
- (D) They differed by an order of magnitude.

</details>

**Q46 (multiple — select all that apply).** Why stop integration at $t=\epsilon$ (e.g. $10^{-3}$) instead of $t=0$?

- (A) The score of a nearly clean, thin distribution blows up as $t\to0$
- (B) The ODE is undefined for $t<1$
- (C) It avoids numerical instability at negligible cost in accuracy
- (D) It is required by `torch.linspace`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct.
- (B) Wrong: it is defined on $(0,1]$.
- (C) Correct.
- (D) Wrong.

</details>

**Q47 (single).** A VE process uses

- (A) $\mathbf{x}_t=\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon$
- (B) $\mathbf{x}_\sigma=\mathbf{x}_0+\sigma\boldsymbol\epsilon$ with $\sigma$ growing to $\sigma_{\max}$
- (C) $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\boldsymbol\epsilon$
- (D) no noise

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is VP.
- (B) Correct: NCSN/EDM; $\sigma_{\max}$ must dwarf the data scale.
- (C) That is the rectified-flow interpolant.
- (D) No.

</details>

**Q48 (single).** In Exercise 20.7 the VE sampler started from $\sigma_{\max}\,\mathcal{N}(0,I)$ with $\sigma_{\max}=10$. Why that start?

- (A) $p_{\sigma_{\max}}$ is approximately $\mathcal{N}(0,\sigma_{\max}^2I)$ when $\sigma_{\max}$ is much larger than the data's extent
- (B) $p_{\sigma_{\max}}$ is exactly $\mathcal{N}(0,I)$
- (C) VE processes always start at zero
- (D) It is arbitrary

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: radius-2 data blurred with $\sigma=10$ is nearly an isotropic Gaussian of that width.
- (B) Variance is $\sigma_{\max}^2+$ data variance, not 1.
- (C) No.
- (D) The start must match $p_{\sigma_{\max}}$.

</details>

**Q49 (multiple — select all that apply).** Stochastic versus deterministic samplers:

- (A) injected noise can "forget" earlier errors
- (B) deterministic samplers converge with fewer steps when paired with higher-order solvers
- (C) EDM's "churn" combines both
- (D) the SDE sampler is always better at any step count

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct (Karras et al. 2022).
- (D) Wrong: it was worst at 10 and 30 steps in the chapter.

</details>

**Q50 (single).** The density of a point transported by a velocity field changes according to

- (A) $\frac{d}{dt}\log p=+\nabla\cdot\mathbf{v}$
- (B) $\frac{d}{dt}\log p=-\nabla\cdot\mathbf{v}$
- (C) $\frac{d}{dt}\log p=\|\mathbf{v}\|^2$
- (D) $\frac{d}{dt}\log p=0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sign error: expansion (positive divergence) lowers density.
- (B) Correct: the instantaneous change of variables.
- (C) No.
- (D) Only for divergence-free fields.

</details>

## Part F — DDIM and fast samplers (Q51–Q59)

**Q51 (single).** DDIM's key observation is that $L_{\text{simple}}$

- (A) depends on the full Markov chain
- (B) depends only on the marginals $q(\mathbf{x}_t\mid\mathbf{x}_0)$, so other (non-Markovian) processes with the same marginals can be used for sampling
- (C) is a GAN loss
- (D) requires a new network for each step count

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Only marginals enter the loss.
- (B) Correct: hence the same trained network supports a family of samplers.
- (C) No.
- (D) The same network works with any subsequence of steps.

</details>

**Q52 (single).** For DDIM with $\eta=0$, the noise term $\sigma$ is

- (A) $\sqrt{\beta_t}$
- (B) $0$
- (C) $\sqrt{\tilde\beta_t}$
- (D) $1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is DDPM's $\sigma_t$ with the upper-bound choice.
- (B) Correct: the update is deterministic.
- (C) That is $\eta=1$ with consecutive steps.
- (D) No.

</details>

**Q53 (multiple — select all that apply).** In Section 20.6, with an exact denoiser:

- (A) at 10 steps DDIM $\eta=0$ scored `0.00254` and $\eta=1$ `0.00270`
- (B) by 50 steps both were at the noise floor
- (C) the differences measure pure discretisation error
- (D) $\eta=1$ was better at every step count

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: values around $\pm0.0003$ vs the fresh-data `-0.00046`.
- (C) Correct: there is no training error.
- (D) Wrong: $\eta=0$ was slightly better at 5, 10 and 20 steps.

</details>

**Q54 (single).** What does `torch.linspace(999, 0, 5).round().long()` return?

- (A) `[999, 749, 499, 249, 0]`
- (B) `[999, 749, 500, 250, 0]`
- (C) `[1000, 750, 500, 250, 0]`
- (D) `[999, 750, 500, 250, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That would be truncation (`.long()` without rounding) of 749.25, 499.5, 249.75 — giving 749, 499, 249.
- (B) Correct (verified): 749.25→749, 499.5→500 (round half to even), 249.75→250.
- (C) Index 1000 does not exist and the first value is 999.
- (D) The last value is exactly 0.

</details>

**Q55 (multiple — select all that apply).** Common DDIM-sampler bugs:

- (A) forgetting to return $\hat{\mathbf{x}}_0$ at the last step, leaving residual noise
- (B) plugging a skipped step into the *ancestral* formula with a single-step $\beta_t$
- (C) using the same network for all step counts
- (D) uniform time grids that waste evaluations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Bug.
- (B) Bug: use the DDIM formula or recompute the effective $\beta$.
- (C) Not a bug; that is the design.
- (D) A quality issue: EDM or log-SNR grids do better.

</details>

**Q56 (single).** With 18 Heun steps (last step Euler), how many network evaluations are needed, and how many with classifier-free guidance?

- (A) 18 and 36
- (B) 35 and 70
- (C) 36 and 72
- (D) 18 and 18

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Ignores the corrector evaluation.
- (B) Correct: $2\cdot18-1=35$; CFG doubles it (Exercise 20.10).
- (C) Counts the corrector on the last step, which EDM skips.
- (D) No.

</details>

**Q57 (single).** Why is DDIM with $\eta=0$ tolerant of large jumps?

- (A) It is a first-order discretisation of the probability-flow ODE in well-chosen variables
- (B) It adds extra noise
- (C) It retrains the network
- (D) It uses the true data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: in $(\mathbf{x}/\sqrt{\bar\alpha},\sqrt{1-\bar\alpha}/\sqrt{\bar\alpha})$ the ODE is nearly linear for many data distributions.
- (B) It adds none.
- (C) No retraining.
- (D) No.

</details>

**Q58 (multiple — select all that apply).** Which are higher-order or improved samplers for diffusion ODEs?

- (A) DPM-Solver / DPM-Solver++
- (B) UniPC
- (C) Heun (EDM)
- (D) Adam

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: an optimizer, not an ODE solver.

</details>

**Q59 (multiple — select all that apply).** Why do people report sampling cost as NFE (number of function evaluations) rather than steps?

- (A) Steps are hard to count
- (B) Different solvers use different numbers of network calls per step
- (C) Classifier-free guidance doubles the evaluations per step
- (D) NFE also includes the training cost

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: steps are easy to count; they just do not measure compute.
- (B) Correct: Heun needs two calls per step, Euler one.
- (C) Correct: conditional and unconditional predictions.
- (D) Wrong: NFE refers to sampling only.

</details>

## Part G — Conditioning and guidance (Q60–Q69)

**Q60 (single).** With $\boldsymbol\epsilon_c=1.0$, $\boldsymbol\epsilon_\varnothing=0.4$ and $w=2$, the CFG prediction $(1+w)\boldsymbol\epsilon_c-w\boldsymbol\epsilon_\varnothing$ is

- (A) $1.0$
- (B) $1.6$
- (C) $2.2$
- (D) $3.0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) That is $w=0$.
- (B) That is $w=1$: $2\cdot1-0.4$.
- (C) Correct: $3\cdot1.0-2\cdot0.4=2.2$.
- (D) Forgets the unconditional term.

</details>

**Q61 (multiple — select all that apply).** Training for classifier-free guidance requires

- (A) replacing the label with a null token with probability $p_{\text{uncond}}$ (0.1–0.2)
- (B) a separately trained noisy classifier
- (C) a null token that is not one of the real classes
- (D) the same network for conditional and unconditional predictions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct.
- (B) Wrong: that is classifier guidance.
- (C) Correct: index 2 in the chapter's two-class example.
- (D) Correct.

</details>

**Q62 (single).** CFG with weight $w$ approximately samples from

- (A) $p(\mathbf{x})$
- (B) $p(\mathbf{x}\mid c)\,p(c\mid\mathbf{x})^{w}$
- (C) $p(c\mid\mathbf{x})$
- (D) $p(\mathbf{x}\mid c)^{-w}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is unconditional sampling.
- (B) Correct: the identity checked in Exercise 20.8.
- (C) A distribution over classes, not samples.
- (D) Wrong sign and form.

</details>

**Q63 (multiple — select all that apply).** In Section 20.7, increasing $w$ from 0 to 3 for class 0

- (A) raised the fraction with $x_1<0$ from `0.853` to `1.000`
- (B) shrank the spread in $x_1$ from `0.982` to `0.544`
- (C) left the spread in $x_2$ nearly unchanged
- (D) increased diversity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct: the class information lives in $x_1$ only.
- (D) Wrong: guidance trades diversity for fidelity.

</details>

**Q64 (single).** Why does the chapter evaluate the conditional and null predictions in one call `net(torch.cat([x, x]), ..., torch.cat([c, null]))`?

- (A) It is required by `nn.Embedding`
- (B) Batching the two evaluations is faster than two separate calls
- (C) It averages the predictions
- (D) It halves the guidance weight

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No such requirement.
- (B) Correct: one forward of double batch size.
- (C) The outputs are split and combined with weights $(1+w)$ and $-w$.
- (D) No.

</details>

**Q65 (single).** A code base writes $\tilde{\boldsymbol\epsilon}=\boldsymbol\epsilon_\varnothing+\gamma(\boldsymbol\epsilon_c-\boldsymbol\epsilon_\varnothing)$. Which $\gamma$ corresponds to plain conditional sampling ($w=0$)?

- (A) $\gamma=0$
- (B) $\gamma=1$
- (C) $\gamma=7.5$
- (D) $\gamma=-1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) $\gamma=0$ is unconditional sampling.
- (B) Correct: $\gamma=1+w$.
- (C) A typical text-to-image setting ($w=6.5$).
- (D) Would push away from the condition.

</details>

**Q66 (multiple — select all that apply).** Risks of very large guidance weights:

- (A) over-saturated, low-diversity samples
- (B) samples pushed off the data manifold
- (C) mitigated by dynamic thresholding or guidance limited to a middle range of noise levels
- (D) more diverse samples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct (Saharia et al. 2022; Kynkäänniemi et al. 2024).
- (D) Wrong.

</details>

**Q67 (single).** In Worked example 20.3 the exact classifier-guided sampler at $w=1$ gave fraction `0.974`, while the tilted target $p(\mathbf{x}\mid c)p(c\mid\mathbf{x})^w$ at $t=0$ has `0.940`. Why the difference?

- (A) A bug in the sampler
- (B) Guiding each noised marginal step by step is not the same as sampling the tilted clean distribution; the sampler overshoots, more for larger $w$
- (C) Sampling noise
- (D) The classifier was trained badly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) At $w=0$ the sampler matched exactly (`0.840` vs `0.841`).
- (B) Correct.
- (C) 20,000 samples make the gap far larger than noise.
- (D) The classifier was exact.

</details>

**Q68 (single).** Classifier guidance adds to the score

- (A) $w\nabla_{\mathbf{x}}\log p_\phi(c\mid\mathbf{x}_t)$ from a classifier trained on noisy inputs
- (B) $w\nabla_\phi\log p_\phi(c\mid\mathbf{x})$
- (C) a constant
- (D) the classifier's loss

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct (Dhariwal & Nichol 2021).
- (B) The gradient is with respect to the input, not parameters.
- (C) No.
- (D) No.

</details>

**Q69 (multiple — select all that apply).** Which are consequences of forgetting label dropout during CFG training?

- (A) $\boldsymbol\epsilon_\theta(\cdot,\varnothing)$ is never learned
- (B) CFG combines a trained output with an untrained one
- (C) conditional sampling with $w=0$ still works
- (D) guidance with $w>0$ produces garbage-like samples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct.
- (B) Correct.
- (C) Correct: $w=0$ uses only the conditional branch.
- (D) Correct: the unconditional branch is meaningless.

</details>

## Part H — Flow matching (Q70–Q78)

**Q70 (single).** For the linear path with $\mathbf{x}_0=(0,0)$ (noise) and $\mathbf{x}_1=(1,2)$ (data), $\mathbf{x}_{0.25}$ and the target velocity are

- (A) $(0.25,0.5)$ and $(1,2)$
- (B) $(0.75,1.5)$ and $(1,2)$
- (C) $(0.25,0.5)$ and $(0.25,0.5)$
- (D) $(1,2)$ and $(0,0)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: $(1-t)\mathbf{x}_0+t\mathbf{x}_1$, and the velocity $\mathbf{x}_1-\mathbf{x}_0$ is constant along the path.
- (B) That is $t=0.75$.
- (C) The velocity does not scale with $t$.
- (D) No.

</details>

**Q71 (multiple — select all that apply).** Why can we regress on the *conditional* target $\mathbf{x}_1-\mathbf{x}_0$ instead of the unknown marginal velocity?

- (A) The conditional and marginal losses differ by a constant independent of $\theta$
- (B) The marginal velocity is $\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t]$, the minimiser of the conditional regression
- (C) The conditional target equals the marginal one at every point
- (D) It is the same argument as denoising score matching

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: least squares estimates a conditional mean.
- (C) Wrong: paths cross, so they differ pointwise.
- (D) Correct.

</details>

**Q72 (single).** In Section 20.8 the CFM loss stayed near 1.8. Why?

- (A) Bad initialisation
- (B) Crossing paths give different targets at the same $(\mathbf{x}_t,t)$; the minimum equals the conditional variance of $\mathbf{x}_1-\mathbf{x}_0$
- (C) The time input was not embedded
- (D) The learning rate was too small

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Initialisation does not create an irreducible floor.
- (B) Correct.
- (C) Raw $t\in[0,1]$ is already well scaled.
- (D) Samples were good, so training worked.

</details>

**Q73 (single).** A single Euler step of the first flow-matching model gave MMD² `0.62317` — worse than Gaussian noise. Why?

- (A) The model was untrained
- (B) The learned flow is curved; one straight jump lands samples near the centre of mass, between the moons
- (C) Euler is unstable for one step
- (D) The noise was not Gaussian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) 100 steps gave `0.00583`.
- (B) Correct: at $t=0$ the velocity is approximately $\mathbb{E}[\mathbf{x}_1]-\mathbf{x}_0$, pointing towards the mean of the data.
- (C) Not an instability, a bias.
- (D) It was.

</details>

**Q74 (multiple — select all that apply).** For 1-D flow matching from $\mathcal{N}(0,1)$ to $\mathcal{N}(m,s^2)$ with the linear path (Exercise 20.9):

- (A) the optimal velocity is linear in $x$
- (B) $u(x,t)=m+\frac{ts^2-(1-t)}{(1-t)^2+t^2s^2}(x-tm)$
- (C) Monte Carlo binning matched it to about two decimals
- (D) the optimal velocity is constant in $x$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: jointly Gaussian variables have linear conditional means.
- (B) Correct.
- (C) Correct: e.g. `3.1952` vs `3.2000`.
- (D) Wrong: the slope is non-zero unless $ts^2=1-t$.

</details>

**Q75 (single).** Which statement relates flow matching to diffusion?

- (A) They are unrelated
- (B) Gaussian probability paths recover the probability-flow ODE, and with the linear path $\mathbf{v}^*=\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}_t]-\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]$, a form of $\mathbf{v}$-prediction
- (C) Flow matching needs an SDE solver
- (D) Diffusion has no ODE

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) They are closely related.
- (B) Correct.
- (C) An ODE solver suffices.
- (D) The PF-ODE exists.

</details>

**Q76 (multiple — select all that apply).** Practical choices in flow matching:

- (A) which end is noise ($t=0$ or $t=1$) differs between papers and flips the sign of $\mathbf{v}$
- (B) logit-normal time sampling emphasises intermediate $t$ (SD3)
- (C) the loss must reach zero
- (D) samples are generated by integrating $\dot{\mathbf{x}}=\mathbf{v}_\theta$ from the noise end to the data end

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong.
- (D) Correct.

</details>

**Q77 (single).** In Worked example 20.2, how was the exact likelihood of the flow-matching model computed?

- (A) By the training loss
- (B) By integrating the ODE backwards from data to noise and accumulating the divergence of $\mathbf{v}_\theta$, computed exactly with autograd
- (C) By a GAN discriminator
- (D) It cannot be computed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The loss is not a likelihood.
- (B) Correct: $\log p_1=\log p_0-\int\nabla\cdot\mathbf{v}\,dt$; NLL `0.843` vs exact `0.810`.
- (C) No.
- (D) It can: the model is a continuous normalizing flow.

</details>

**Q78 (multiple — select all that apply).** In Worked example 20.2 (tilted double well):

- (A) the model's right-well population `0.902` matched the exact `0.903`
- (B) the divergence was never needed during training
- (C) the remaining KL divergence was about 0.03 nats
- (D) the model needed the energy function during training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: only for evaluation.
- (C) Correct: 0.843 − 0.810.
- (D) Wrong: it trained on samples only (contrast with the Boltzmann generator of [Chapter 19](../chapters/19-gans-flows.md)).

</details>

## Part I — Rectified flow, reflow and OT couplings (Q79–Q85)

**Q79 (single).** Reflow trains a second flow on

- (A) fresh independent noise–data pairs
- (B) coupled pairs $(\mathbf{z},\mathrm{ODE}_{\mathbf{v}^{(1)}}(\mathbf{z}))$ generated by the first flow
- (C) the first flow's training loss
- (D) adversarial examples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the first stage.
- (B) Correct.
- (C) No.
- (D) No.

</details>

**Q80 (multiple — select all that apply).** In Section 20.9, after one reflow:

- (A) straightness dropped from `1.1729` to `0.0054`
- (B) one Euler step gave MMD² `0.00811` instead of `0.62807`
- (C) quality at 100 steps was essentially unchanged
- (D) the reflowed model was better than the first at 100 steps by a factor of 10

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct (`0.00548` vs `0.00599`).
- (D) Wrong.

</details>

**Q81 (single).** The straightness $S(\mathbf{v})=\int_0^1\mathbb{E}\|\mathbf{v}(\mathbf{x}_t,t)-(\mathbf{x}_1-\mathbf{x}_0)\|^2dt$ is zero exactly when

- (A) the loss is zero
- (B) every trajectory is a straight line traversed at constant speed, so one Euler step is exact
- (C) the velocity is zero
- (D) the data are Gaussian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Different quantity (the CFM loss uses independent pairs).
- (B) Correct.
- (C) A zero field would not transport anything.
- (D) Not required.

</details>

**Q82 (multiple — select all that apply).** Why does reflow straighten the flow?

- (A) ODE trajectories never cross, so the coupled pairs are untangled
- (B) Straight lines between untangled pairs rarely cross, so conditional and marginal velocities nearly agree
- (C) It uses a bigger network
- (D) Each reflow does not increase transport cost (Liu et al.)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: same architecture.
- (D) Correct.

</details>

**Q83 (single).** A limitation of reflow:

- (A) It cannot be used with neural networks
- (B) It inherits the first flow's errors, e.g. a missed mode stays missed
- (C) It requires labelled data
- (D) It needs an SDE solver

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is used with networks.
- (B) Correct: the student learns the teacher's samples, not the data.
- (C) No labels.
- (D) An ODE solver generates the pairs.

</details>

**Q84 (multiple — select all that apply).** Minibatch OT coupling (Exercise 20.13):

- (A) pairs noise and data in each batch by solving an assignment problem
- (B) reduces the mean squared pairing distance
- (C) cut the number of crossing segment pairs from 6790 to 195 in the chapter's batch of 256
- (D) needs a second training run like reflow

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct (`scipy.optimize.linear_sum_assignment`).
- (B) Correct.
- (C) Correct: segments may still cross in space, but optimal-transport paths never meet at the same time, which is what the flow cares about.
- (D) Wrong: it works within a single training run.

</details>

**Q85 (single).** Why does a straight flow help distillation into a one-step generator?

- (A) The one-step map is then just one Euler step, which the student can match almost exactly
- (B) Straight flows need no training
- (C) Distillation requires labels
- (D) Straight flows have no velocity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B) They are trained.
- (C) No.
- (D) They have constant velocity along each path.

</details>

## Part J — Diffusion for images and practical choices (Q86–Q93)

**Q86 (multiple — select all that apply).** Standard ingredients of a diffusion U-Net:

- (A) residual blocks with GroupNorm and SiLU
- (B) time conditioning in every block (additive bias or FiLM scale/shift)
- (C) skip connections concatenating encoder features into the decoder
- (D) BatchNorm, because batches mix noise levels
- (E) self-attention at low resolution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: mixing noise levels makes batch statistics meaningless, which is why BatchNorm is avoided.
- (E) Correct.

</details>

**Q87 (single).** What does `nn.GroupNorm(8, 12)` do?

- (A) Normalises 12 channels in 8 groups
- (B) Raises `ValueError: num_channels (12) must be divisible by num_groups (8)`
- (C) Silently uses 4 groups
- (D) Normalises over the batch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) 12 is not divisible by 8.
- (B) Correct (verified).
- (C) No silent fallback.
- (D) GroupNorm never uses the batch dimension.

</details>

**Q88 (single).** In the FiLM block, the time embedding produces `scale, shift` and the features become

- (A) `h * scale + shift`
- (B) `h * (1 + scale) + shift`
- (C) `h + scale * shift`
- (D) `scale * shift`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Works, but with zero-initialised outputs it would zero the features; the `1 +` keeps the identity at initialisation.
- (B) Correct.
- (C) Not FiLM.
- (D) Discards the features.

</details>

**Q89 (multiple — select all that apply).** About EMA weights in diffusion training:

- (A) decay $\beta$ averages roughly the last $1/(1-\beta)$ steps
- (B) decay 0.9999 is useless for a 1,000-step run
- (C) in the chapter's 800-step bars run the EMA copy was slightly worse than the raw network
- (D) EMA weights are what large models use for sampling and evaluation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct.
- (B) Correct: it would still be dominated by initial weights.
- (C) Correct: `0.938` vs `0.954` valid.
- (D) Correct.

</details>

**Q90 (single).** Min-SNR-$\gamma$ weighting with $\gamma=5$ for $\boldsymbol\epsilon$-prediction

- (A) increases the weight of clean steps
- (B) down-weights steps with $\mathrm{SNR}>5$ by $5/\mathrm{SNR}$; noisier steps keep weight 1
- (C) removes all noisy steps
- (D) is only for flow matching

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The opposite.
- (B) Correct: for the cosine schedule, 73.9% of steps kept weight 1 (Exercise 20.6).
- (C) No.
- (D) It is for diffusion losses.

</details>

**Q91 (multiple — select all that apply).** Latent diffusion:

- (A) runs diffusion in the latent space of a pretrained autoencoder
- (B) reduces compute because latents are much smaller than pixels
- (C) leaves perceptual detail to the decoder
- (D) requires $\hat{\mathbf{x}}_0$ clipping to $[-1,1]$ in latent space

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: latents are unbounded, so clipping must be disabled.

</details>

**Q92 (single).** A U-Net with two downsampling stages receives a $7\times7$ input. What goes wrong?

- (A) Nothing
- (B) Skip connections fail to match shapes ($7\to4\to2\to4\to8$); pad or choose sizes divisible by $2^{\text{levels}}$
- (C) GroupNorm fails
- (D) The time embedding fails

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Concatenation needs equal spatial sizes.
- (B) Correct.
- (C) GroupNorm is size-agnostic.
- (D) The time embedding is independent of image size.

</details>

**Q93 (single).** EDM preconditioning scales network inputs and outputs by $c_{\text{in}},c_{\text{out}},c_{\text{skip}}$ in order to

- (A) save memory
- (B) keep the network's inputs and targets at unit variance for every noise level
- (C) remove the time embedding
- (D) make the sampler stochastic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct (Karras et al. 2022).
- (C) Noise level is still an input.
- (D) Unrelated.

</details>

## Part K — Inverse problems and science (Q94–Q100)

**Q94 (single).** For $\mathbf{y}=A\mathbf{x}+\mathbf{n}$ the posterior score splits as

- (A) $\nabla\log p_t(\mathbf{x}_t)+\nabla\log p_t(\mathbf{y}\mid\mathbf{x}_t)$
- (B) $\nabla\log p_t(\mathbf{x}_t)\cdot\nabla\log p_t(\mathbf{y}\mid\mathbf{x}_t)$
- (C) $\nabla\log p(\mathbf{y})$
- (D) $A^\top\mathbf{y}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: Bayes' rule, and $p(\mathbf{y})$ does not depend on $\mathbf{x}_t$.
- (B) Scores add, they do not multiply.
- (C) Independent of $\mathbf{x}_t$, so its gradient is zero.
- (D) Not a score.

</details>

**Q95 (multiple — select all that apply).** DPS (diffusion posterior sampling):

- (A) approximates $p(\mathbf{y}\mid\mathbf{x}_t)$ by $p(\mathbf{y}\mid\hat{\mathbf{x}}_0(\mathbf{x}_t))$
- (B) requires differentiating through the denoiser with autograd
- (C) is an exact posterior sampler
- (D) has a step size $\zeta$ that trades data fit against prior

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: it is biased (Section 20.11).
- (D) Correct.

</details>

**Q96 (single).** In Section 20.11, which $\zeta$ came closest to the exact posterior (mean $x_1=1.321$, std 0.044)?

- (A) $0$
- (B) $0.05$
- (C) $0.2$
- (D) $0.5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Prior sampling: mean 0.028, std 1.401.
- (B) Too weak: mean 1.412, std 0.141.
- (C) Correct: mean 1.317, std 0.031 — slightly over-confident.
- (D) Collapsed: std 0.002, fitting the noisy measurement exactly.

</details>

**Q97 (multiple — select all that apply).** Inside the DPS loop the chapter writes `x = x.detach().requires_grad_(True)` at every step. What does this achieve?

- (A) It moves `x` to the GPU
- (B) It starts a fresh graph each step, so memory does not grow across all $T$ steps
- (C) It makes `x` a leaf that requires grad, so `torch.autograd.grad(residual, x)` can be taken
- (D) It disables the guidance gradient

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: the device is unchanged.
- (B) Correct: without `detach` the graph would chain through every previous step.
- (C) Correct: the gradient with respect to the current iterate is exactly what guidance needs.
- (D) Wrong: it enables it.

</details>

**Q98 (multiple — select all that apply).** Inpainting by replacement (Exercise 20.15):

- (A) overwrites the known coordinates with a correctly noised version of the known values after every step
- (B) is the core idea of RePaint
- (C) is an exact conditional sampler
- (D) can be improved by resampling (jumping back and forth in $t$)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct (Lugmayr et al. 2022).
- (C) Wrong: the unknown part does not fully "see" the known part, causing harmonisation errors.
- (D) Correct.

</details>

**Q99 (single).** Why must a diffusion model for atomic coordinates of molecules be E(3)-equivariant (or trained with heavy augmentation)?

- (A) To reduce the number of atoms
- (B) The physical distribution is invariant under rotations and translations, so the score must rotate with the input
- (C) Because PyTorch requires it
- (D) To make sampling deterministic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct: an equivariant denoiser guarantees an invariant generated distribution ([Chapter 17](../chapters/17-graph-neural-networks.md)).
- (C) No.
- (D) Unrelated.

</details>

**Q100 (multiple — select all that apply).** Before trusting a diffusion-based inverse-problem solver on real scientific data, you should

- (A) test it on synthetic problems with an exact or known posterior
- (B) check calibration (coverage of credible intervals), not only point error
- (C) retune the guidance step when the measurement noise changes
- (D) assume its uncertainty is calibrated because the prior is learned

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct: the step implicitly encodes $\sigma_y$.
- (D) Wrong: DPS showed over-confidence at its best step size.

</details>

## Score guide

| Score | Level |
|---|---|
| 90–100 | Mastery: you can derive, implement and debug diffusion and flow-matching models |
| 75–89 | Strong: revisit the sections behind your wrong answers |
| 60–74 | Working knowledge: rerun the samplers with the exact denoiser and redo Exercises 20.5–20.11 |
| below 60 | Re-read [Chapter 20](../chapters/20-diffusion-flow-matching.md) with the code open, then retake the quiz |
