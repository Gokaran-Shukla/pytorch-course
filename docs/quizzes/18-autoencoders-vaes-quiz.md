# Chapter 18 quiz — Autoencoders and variational autoencoders

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 18](../chapters/18-autoencoders-vaes.md), organized by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more, and you must select all of them. Decide on your answer before opening each explanation; every option is discussed. Outputs quoted below were produced with PyTorch 2.x on CPU.

## Part A — Autoencoders and PCA (Q1–Q9)

**Q1 (single).** What makes an autoencoder "undercomplete"?

- (A) It is trained for fewer epochs than needed.
- (B) Its code dimension $k$ is smaller than the input dimension $D$.
- (C) Its decoder has fewer layers than its encoder.
- (D) It uses no biases.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: training length is unrelated to the term.
- (B) Right: the bottleneck forces compression.
- (C) Wrong: encoder and decoder depths are free design choices.
- (D) Wrong: biases have nothing to do with the bottleneck.

</details>

**Q2 (single).** A linear autoencoder with code size $k$ is trained to convergence on centered data with MSE. What does it learn?

- (A) The top-$k$ principal directions, exactly.
- (B) A basis of the top-$k$ principal subspace, not necessarily orthonormal or aligned with the principal directions.
- (C) A random subspace.
- (D) The bottom-$k$ principal subspace.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: $W_e\to MW_e$, $W_d\to W_dM^{-1}$ leaves reconstructions unchanged, so the directions are not identified.
- (B) Right: the chapter found cosines of principal angles all equal to 1, but decoder columns that were not orthonormal.
- (C) Wrong: Eckart–Young fixes the optimal subspace.
- (D) Wrong: that would maximize error.

</details>

**Q3 (multiple — select all that apply).** In the chapter's linear AE versus PCA experiment ($k=3$), which observations were made?

- (A) Both reached a reconstruction MSE of 0.009173.
- (B) The cosines of principal angles were all 1.0.
- (C) The decoder columns were orthonormal.
- (D) The first three principal components explained 79.5% of the variance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: Adam found the optimum that the SVD gives in closed form.
- (B) Right: the AE subspace coincides with the top-3 principal subspace.
- (C) Wrong: the check printed `False`.
- (D) Right: $\sum_{i\le3}\sigma_i^2/\sum_i\sigma_i^2=0.795$.

</details>

**Q4 (single).** How are principal angles between two subspaces with orthonormal bases $Q_1,Q_2$ computed?

- (A) From the eigenvalues of $Q_1+Q_2$.
- (B) From the singular values of $Q_1^\top Q_2$, which are the cosines of the angles.
- (C) From $\|Q_1-Q_2\|_F$.
- (D) From the determinant of $Q_1^\top Q_2$ only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a sum of bases has no geometric meaning for subspace angles.
- (B) Right: `torch.linalg.svdvals(Q1.T @ Q2)`.
- (C) Wrong: depends on the chosen bases, not only the subspaces.
- (D) Wrong: one number cannot give all angles.

</details>

**Q5 (multiple — select all that apply).** Which statements about the truncated SVD of a centered data matrix $X=U\Sigma V^\top$ are correct?

- (A) By the Eckart–Young theorem, keeping the top $k$ singular triplets gives the best rank-$k$ approximation in Frobenius norm.
- (B) The columns of $V_k$ are the top-$k$ principal directions.
- (C) The explained-variance fraction of the first $k$ components is $\sum_{i\le k}\sigma_i^2/\sum_i\sigma_i^2$.
- (D) The best rank-$k$ approximation is obtained by keeping the $k$ *smallest* singular values.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: this is why the optimal linear AE spans the PCA subspace.
- (B) Right: right singular vectors of the centered data are eigenvectors of its covariance.
- (C) Right: squared singular values are proportional to the variances along the principal directions (79.5% for $k=3$ in the chapter).
- (D) Wrong: discarding the largest singular values maximizes the error.

</details>

**Q6 (multiple — select all that apply).** Why did the deep AE with $k=3$ (test MSE 0.00036) beat 3-component PCA (0.00903) on the spectra?

- (A) The data lie on a curved 3-dimensional manifold that linear projections cannot follow.
- (B) Moving a narrow peak is a nonlinear operation on the samples.
- (C) PCA was computed incorrectly.
- (D) PCA needed about 12 components to reach a comparable error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: three factors generate the data, but nonlinearly.
- (B) Right: shifting a narrow Gaussian is not a linear combination of a few fixed spectra.
- (C) Wrong: the same SVD gives the expected decreasing errors with $k$.
- (D) Right: PCA with 12 components reached 0.00011.

</details>

**Q7 (single).** A linear AE *without* biases is trained on uncentered data. What is the consequence?

- (A) It cannot be trained.
- (B) It must spend capacity (a direction) representing the mean.
- (C) It recovers the PCA subspace of the centered data exactly.
- (D) Nothing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it trains normally; the issue is what it learns.
- (B) Right: center the data or use biases.
- (C) Wrong: the mean shifts the optimum.
- (D) Wrong: the mean must be represented somewhere when no bias can absorb it.

</details>

**Q8 (single).** Why is a learned latent representation generally not unique, even for a perfect autoencoder?

- (A) Because of random initialization only.
- (B) Any invertible transformation of the code can be undone by the decoder, giving the same reconstructions.
- (C) Because PyTorch is nondeterministic.
- (D) It is always unique.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: initialization picks one of many equivalent solutions; it is not the cause of the equivalence.
- (B) Right: non-identifiability.
- (C) Wrong: the equivalence holds for exact arithmetic on any hardware.
- (D) Wrong: invertible reparameterizations of the code leave reconstructions unchanged.

</details>

**Q9 (multiple — select all that apply).** Which are legitimate uses of an undercomplete autoencoder?

- (A) Learned nonlinear compression.
- (B) Denoising, by projection onto the learned manifold.
- (C) Anomaly detection by reconstruction error.
- (D) Sampling new data directly from random codes with guaranteed quality.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: a learned nonlinear map to a few numbers.
- (B) Right: even the plain AE reduced noisy-input MSE from 0.0100 to 0.0015.
- (C) Right: inputs far from the learned manifold reconstruct poorly.
- (D) Wrong: a plain AE has no prior over codes; that is what the VAE adds.

</details>

## Part B — Deep and convolutional autoencoders (Q10–Q19)

**Q10 (single).** What is the output size of `nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1)` applied to an 8×8 input?

- (A) 16×16
- (B) 15×15
- (C) 17×17
- (D) 8×8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: needs `output_padding=1`.
- (B) Right: $(8-1)\cdot2-2+2+1=15$.
- (C) Wrong: the formula gives 15, not 17.
- (D) Wrong: a stride-2 transposed convolution enlarges the input.

</details>

**Q11 (multiple — select all that apply).** Which configurations map an 8×8 input to 16×16 with `ConvTranspose2d`?

- (A) `kernel_size=3, stride=2, padding=1, output_padding=1`
- (B) `kernel_size=4, stride=2, padding=1`
- (C) `kernel_size=3, stride=2, padding=1`
- (D) `kernel_size=2, stride=2, padding=0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: 16.
- (B) Right: $14-2+3+1=16$.
- (C) Wrong: 15.
- (D) Right: $(8-1)\cdot2+1+1=16$.

</details>

**Q12 (single).** Why does `output_padding` exist?

- (A) To add zeros around the output image for display.
- (B) A strided convolution maps several input sizes to the same output size (e.g. 15 and 16 both give 8 with $k=3,s=2,p=1$), so the transposed convolution needs to be told which one to produce.
- (C) To speed up the computation.
- (D) To avoid checkerboard artifacts.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it adds rows/columns to one side of the computed output, not a display border.
- (B) Right: `Conv2d(1,1,3,2,1)` maps both 15×15 and 16×16 to 8×8.
- (C) Wrong: it changes the output size, not the speed.
- (D) Wrong: artifacts depend on kernel/stride overlap.

</details>

**Q13 (multiple — select all that apply).** What causes, and what avoids, checkerboard artifacts in transposed-convolution decoders?

- (A) Kernel size not divisible by the stride causes uneven overlap.
- (B) Kernel size 4 with stride 2 gives even overlap.
- (C) Nearest-neighbor upsampling followed by an ordinary convolution avoids them.
- (D) Using BCE instead of MSE removes them.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: some output pixels then receive more contributions than others.
- (B) Right: 4 is divisible by 2, so every output pixel gets the same number of contributions.
- (C) Right: upsampling has uniform overlap by construction.
- (D) Wrong: the loss does not change the architecture's overlap pattern.

</details>

**Q14 (single).** What is `F.binary_cross_entropy(torch.tensor([0.5]), torch.tensor([0.5]))`?

- (A) 0
- (B) $\ln2\approx0.6931$
- (C) 0.25
- (D) NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a perfect prediction of a soft target does not give zero BCE.
- (B) Right: $-0.5\ln0.5-0.5\ln0.5=\ln2$, the entropy of the target.
- (C) Wrong: that is a squared-error intuition.
- (D) Wrong: all arguments are well inside (0, 1).

</details>

**Q15 (multiple — select all that apply).** In the convolutional AE example, BCE after 300 steps was 0.0914 with a floor of 0.0735. Which statements are correct?

- (A) The floor is the BCE of a perfect reconstruction of the soft-edged targets.
- (B) A BCE of 0.0914 means 9% of pixels are wrong.
- (C) Pixel MSE (0.0039) is a useful complementary number.
- (D) BCE values should be compared with this floor, not with zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: the BCE between a soft target and itself is the target's entropy.
- (B) Wrong: BCE is not an error rate.
- (C) Right: MSE has a zero floor and is easy to interpret.
- (D) Right: the excess over the floor is what the model can still improve.

</details>

**Q16 (single).** Why use `binary_cross_entropy_with_logits` instead of `sigmoid` followed by `binary_cross_entropy`?

- (A) It is the only one that supports batches.
- (B) It fuses the sigmoid and log in a numerically stable way for large logits.
- (C) It gives a different minimum.
- (D) It is required for convolutional layers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: both functions accept batches.
- (B) Right: `sigmoid` saturates to exactly 0 or 1 and `log(0)` causes trouble.
- (C) Wrong: mathematically the same loss.
- (D) Wrong: the choice of loss is independent of the layer types.

</details>

**Q17 (single).** Which output/loss pairing corresponds to a Gaussian likelihood with fixed variance?

- (A) Sigmoid output with BCE.
- (B) Linear output with (scaled) squared error.
- (C) Softmax output with cross-entropy.
- (D) ReLU output with L1 loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is a Bernoulli likelihood.
- (B) Right: $-\log\mathcal N(x;\hat x,\sigma^2)=\frac{(x-\hat x)^2}{2\sigma^2}+\text{const}$.
- (C) Wrong: categorical.
- (D) Wrong: L1 corresponds to a Laplace likelihood.

</details>

**Q18 (multiple — select all that apply).** The convolutional encoder used `Conv2d(1,16,3,2,1)` then `Conv2d(16,32,3,2,1)` then `Flatten` and `Linear(512, 3)` on 16×16 inputs. Which are true?

- (A) The spatial size goes 16 → 8 → 4.
- (B) The flattened size is $32\times4\times4=512$.
- (C) The decoder must `Unflatten` back to `(32, 4, 4)` before transposed convolutions.
- (D) The code is 512-dimensional.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: each stride-2 convolution with padding 1 halves the size.
- (B) Right: channels × height × width.
- (C) Right: the transposed convolutions need a 4-D `(B, C, H, W)` tensor.
- (D) Wrong: the code is 3-dimensional; 512 is the flattened feature map.

</details>

**Q19 (single).** A deep AE with a 3-dimensional code reconstructs spectra 25 times better than 3-component PCA. What does this suggest about the data?

- (A) The data are linear.
- (B) Three latent factors suffice, related to the data nonlinearly.
- (C) The AE overfits.
- (D) PCA is never useful.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: then PCA would match.
- (B) Right: there are exactly 3 generative factors.
- (C) Wrong: the comparison was on test data.
- (D) Wrong: PCA is fast, unique and often a strong baseline.

</details>

## Part C — Regularized autoencoders (Q20–Q27)

**Q20 (single).** What is the training target of a denoising autoencoder?

- (A) The corrupted input.
- (B) The clean input, given the corrupted input.
- (C) The noise.
- (D) Zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that would learn the identity.
- (B) Right: reconstructing the clean signal forces the network to learn the data manifold.
- (C) Wrong: predicting the noise is an equivalent *parameterization* used by diffusion models, but the DAE as defined reconstructs the clean input.
- (D) Wrong: a zero target teaches nothing about the data.

</details>

**Q21 (multiple — select all that apply).** Which statements about denoising and scores are correct?

- (A) The optimal squared-error denoiser is the posterior mean $\mathbb E[\mathbf x\mid\tilde{\mathbf x}]$.
- (B) Tweedie's formula: $\mathbb E[\mathbf x\mid\tilde{\mathbf x}]=\tilde{\mathbf x}+\sigma^2\nabla\log p_\sigma(\tilde{\mathbf x})$.
- (C) Hence $(r(\tilde{\mathbf x})-\tilde{\mathbf x})/\sigma^2$ estimates the score of the noisy distribution.
- (D) Errors in $r$ are divided by $\sigma^2$, so small-$\sigma$ score estimates are noisy.
- (E) The score is the derivative of the density, not of its logarithm.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the minimizer of expected squared error is the conditional mean.
- (B) Right: this identity holds exactly for Gaussian corruption.
- (C) Right: rearranging Tweedie's formula; Exercise 18.13 recovered $-\tilde x/1.25$ for $\sigma=0.5$.
- (D) Right: dividing by $\sigma^2=0.25$ amplified errors fourfold in the exercise.
- (E) Wrong: the score is $\nabla\log p$.

</details>

**Q22 (single).** In 18.3, the plain AE applied to noisy inputs reduced the error from 0.01001 to 0.00154. Why could it denoise without being trained to?

- (A) It was secretly trained on noisy data.
- (B) Its low-dimensional bottleneck projects inputs onto the learned manifold, discarding most off-manifold noise.
- (C) MSE automatically removes noise.
- (D) The noise was zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it was trained only on clean spectra.
- (B) Right; the DAE, trained for it, did better still (0.00099).
- (C) Wrong: MSE by itself does not remove noise; the bottleneck does.
- (D) Wrong: $\sigma=0.1$.

</details>

**Q23 (single).** What does a contractive autoencoder penalize?

- (A) The L1 norm of the code.
- (B) The squared Frobenius norm of the encoder Jacobian $\partial f(\mathbf x)/\partial\mathbf x$.
- (C) The decoder weights.
- (D) The KL divergence to a prior.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is a sparse AE.
- (B) Right: $\lambda\|\partial f/\partial\mathbf x\|_F^2$ makes the code insensitive to input perturbations.
- (C) Wrong: that is weight decay.
- (D) Wrong: that is a VAE.

</details>

**Q24 (multiple — select all that apply).** How did the chapter compute per-example encoder Jacobians?

- (A) With `torch.func.jacrev` on a function of one example.
- (B) With `vmap` over the batch.
- (C) With `functional_call` to pass parameters explicitly.
- (D) By finite differences.
- (E) The resulting penalty is differentiable with respect to the encoder weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: `jacrev` differentiates a single-example function.
- (B) Right: `vmap` maps it over the batch, giving shape `(16, 4, 64)`.
- (C) Right: it lets the parameters be passed as a dictionary to the pure function.
- (D) Wrong: autograd computed exact Jacobians.
- (E) Right: the first layer received a gradient.

</details>

**Q25 (single).** What is the purpose of a sparsity penalty $\lambda\|\mathbf z\|_1$ in an overcomplete autoencoder?

- (A) To make the code dense.
- (B) To make each input use only a few active code units, preventing a trivial identity map and aiding interpretability.
- (C) To speed up training.
- (D) To normalize the code.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the L1 penalty pushes most code entries to zero, the opposite of dense.
- (B) Right: the same idea is used for sparse autoencoders on language-model activations.
- (C) Wrong: the penalty adds computation.
- (D) Wrong: normalization would be a separate layer such as LayerNorm.

</details>

**Q26 (multiple — select all that apply).** Which corruption processes are used for denoising autoencoders?

- (A) Additive Gaussian noise.
- (B) Masking (setting random inputs to zero).
- (C) Salt-and-pepper noise.
- (D) Replacing the target with the corrupted input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the most common choice, and the one linked to score estimation.
- (B) Right: it teaches the network to fill in missing inputs.
- (C) Right: impulsive noise of the extreme values.
- (D) Wrong: the target stays clean.

</details>

**Q27 (single).** Which later family of generative models grew directly out of the denoising-score connection?

- (A) GANs.
- (B) Score-based diffusion models.
- (C) Normalizing flows.
- (D) Autoregressive transformers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: GANs are trained adversarially, with no denoising objective.
- (B) Right: score-based diffusion models train denoisers at many noise levels (Chapter 20).
- (C) Wrong: flows are exact-likelihood invertible maps, not denoisers.
- (D) Wrong: autoregressive models factorize the likelihood token by token.

</details>

## Part D — The ELBO and the Gaussian KL (Q28–Q39)

**Q28 (single).** Which identity is correct for any $q(\mathbf z\mid\mathbf x)$?

- (A) $\log p(\mathbf x)=\text{ELBO}-D_{\mathrm{KL}}(q\|p(\mathbf z\mid\mathbf x))$
- (B) $\log p(\mathbf x)=\text{ELBO}+D_{\mathrm{KL}}(q(\mathbf z\mid\mathbf x)\|p(\mathbf z\mid\mathbf x))$
- (C) $\log p(\mathbf x)=\text{ELBO}\times D_{\mathrm{KL}}$
- (D) $\log p(\mathbf x)=D_{\mathrm{KL}}(q\|p(\mathbf z))$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong sign: the bound would then be an upper bound.
- (B) Right: the gap is the KL to the true posterior, which is $\ge0$.
- (C) Wrong: no product appears in the decomposition.
- (D) Wrong: that leaves out the reconstruction term entirely.

</details>

**Q29 (multiple — select all that apply).** Which statements about the ELBO are correct?

- (A) ELBO $=\mathbb E_q[\log p(\mathbf x\mid\mathbf z)]-D_{\mathrm{KL}}(q(\mathbf z\mid\mathbf x)\|p(\mathbf z))$.
- (B) Maximizing it over the encoder tightens the bound.
- (C) Maximizing it over the decoder increases a lower bound on the likelihood.
- (D) It equals $\log p(\mathbf x)$ when $q$ equals the true posterior.
- (E) It is an upper bound on $\log p(\mathbf x)$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the definition used throughout the chapter.
- (B) Right: it reduces $D_{\mathrm{KL}}(q\|p(\mathbf z\mid\mathbf x))$.
- (C) Right: the decoder raises $\log p_\theta(\mathbf x)$ through the bound.
- (D) Right: then the gap term vanishes.
- (E) Wrong: lower bound.

</details>

**Q30 (single).** What is $D_{\mathrm{KL}}(\mathcal N(\mu,\sigma^2)\|\mathcal N(0,1))$ for $\mu=1,\sigma=1$?

- (A) 0
- (B) 0.5
- (C) 1
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the means differ.
- (B) Right: $\tfrac12(1+1-0-1)=0.5$.
- (C) Wrong: $\tfrac12(1+1-0-1)$ is 0.5, not 1.
- (D) Wrong: the KL of a unit shift is only 0.5.

</details>

**Q31 (single).** What is the same KL for $\mu=0$, $\sigma^2=4$?

- (A) 0
- (B) $\tfrac12(4-\ln4-1)\approx0.807$
- (C) 1.5
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the variances differ.
- (B) Right: $\tfrac12(0+4-\ln4-1)=0.807$.
- (C) Wrong: forgets the $-\ln\sigma^2$ term.
- (D) Wrong: forgets the $-\ln\sigma^2$ and $-1$ terms.

</details>

**Q32 (multiple — select all that apply).** When is the diagonal-Gaussian KL to $\mathcal N(0,I)$ equal to zero?

- (A) When $\boldsymbol\mu=\mathbf 0$ and $\boldsymbol\sigma=\mathbf 1$.
- (B) When $\boldsymbol\sigma=\mathbf 0$.
- (C) Only then: each term $\mu^2+\sigma^2-\log\sigma^2-1\ge0$ with equality iff $\mu=0,\sigma=1$.
- (D) Whenever $\boldsymbol\mu=\mathbf 0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Right: every term then vanishes.
- (B) Wrong: $-\log\sigma^2\to\infty$.
- (C) Right: $s-\log s-1\ge0$ with equality at $s=1$.
- (D) Wrong: the variance term remains.

</details>

**Q33 (single).** Why do encoders usually output $\log\sigma^2$ rather than $\sigma$?

- (A) It is faster.
- (B) $\sigma^2=e^{\log\sigma^2}$ is positive for any network output, with no constraint needed.
- (C) $\log\sigma^2$ is always positive.
- (D) PyTorch requires it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: speed is the same either way.
- (B) Right; clamping it avoids overflow (Exercise 18.4).
- (C) Wrong: it is negative for $\sigma<1$.
- (D) Wrong: any positive parameterization works; log-variance is a convention.

</details>

**Q34 (multiple — select all that apply).** For `q = Independent(Normal(mu, std), 1)` with `mu` of shape `(4, 3)`, which are true?

- (A) `q.batch_shape` is `torch.Size([4])`.
- (B) `q.event_shape` is `torch.Size([3])`.
- (C) `q.log_prob(z)` for `z` of shape `(4, 3)` has shape `(4,)`.
- (D) Without `Independent`, `log_prob` would return shape `(4, 3)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the leading dimension of size 4 is a batch of distributions.
- (B) Right: the last dimension of size 3 forms one event.
- (C) Right: log-probabilities are summed over the event dimension.
- (D) Right: plain `Normal` treats every element as its own scalar distribution.

</details>

**Q35 (single).** The chapter estimated the KL by Monte Carlo with 200,000 samples and got 3.54007 against the exact 3.55181. What explains the difference?

- (A) A bug in the formula.
- (B) Sampling error of the Monte Carlo average.
- (C) float16 precision.
- (D) The prior was wrong.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `torch.distributions` agreed with the formula.
- (B) Right: the estimate is unbiased but noisy.
- (C) Wrong: float32 was used.
- (D) Wrong: the prior entered all three estimates in the same way.

</details>

**Q36 (single).** What is the KL divergence's symmetry property?

- (A) $D_{\mathrm{KL}}(p\|q)=D_{\mathrm{KL}}(q\|p)$ always.
- (B) It is asymmetric in general; Exercise 18.1 printed `False` for the swap.
- (C) It is symmetric for Gaussians.
- (D) It is always zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: swapping the arguments changes the value in general.
- (B) Right: Exercise 18.1 printed `False` for the swap.
- (C) Wrong: Gaussians with different variances give different values.
- (D) Wrong: it is zero only for identical distributions.

</details>

**Q37 (multiple — select all that apply).** Which interpretations of the two ELBO terms are standard?

- (A) The KL is the rate: information the code carries about $\mathbf x$ (an upper bound on the mutual information).
- (B) The negative reconstruction term is the distortion.
- (C) The KL regularizes posteriors toward the prior, so that sampling from the prior works.
- (D) The reconstruction term measures how close the prior is to the posterior.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the KL to the prior upper-bounds the information transmitted.
- (B) Right: the expected negative log-likelihood of reconstructions.
- (C) Right: without it, codes could occupy regions the prior never samples.
- (D) Wrong: that is the KL's role.

</details>

**Q38 (single).** What does $\log\mathcal N(0;0,1)$ evaluate to?

- (A) 0
- (B) $-\tfrac12\ln(2\pi)\approx-0.9189$
- (C) 1
- (D) $-\infty$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the density at 0 is $1/\sqrt{2\pi}\approx0.399$, not 1.
- (B) Right: `Normal(0., 1.).log_prob(torch.tensor(0.))` gives −0.9189.
- (C) Wrong: the density at 0 is 0.399, so its log is negative.
- (D) Wrong: the density is positive everywhere.

</details>

**Q39 (single).** In 18.6 the negative ELBO became negative (about −114 nats). Why is that possible?

- (A) A bug: negative log-likelihoods cannot be negative.
- (B) The Gaussian decoder has a density with $\sigma_x=0.05$, which can exceed 1, so log-densities can be positive.
- (C) The KL was negative.
- (D) The data were negative.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that holds for discrete probabilities, not densities.
- (B) Right: densities, unlike probabilities, can exceed 1.
- (C) Wrong: KL is non-negative (13.58 nats).
- (D) Wrong: the spectra are non-negative, and the sign of the data does not matter.

</details>

## Part E — The reparameterization trick (Q40–Q48)

**Q40 (single).** What is the reparameterized sample of $\mathcal N(\boldsymbol\mu,\mathrm{diag}\,\boldsymbol\sigma^2)$?

- (A) `torch.normal(mu, sigma)`
- (B) `mu + sigma * torch.randn_like(sigma)`
- (C) `mu * torch.randn_like(mu)`
- (D) `sigma + mu * torch.randn_like(mu)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `torch.normal` does not propagate gradients to `mu` and `sigma`.
- (B) Right: randomness enters through $\boldsymbol\epsilon$, which does not depend on the parameters.
- (C) Wrong: wrong distribution.
- (D) Wrong: this mixes the roles of mean and standard deviation.

</details>

**Q41 (multiple — select all that apply).** Which statements about `torch.distributions` are correct?

- (A) `Normal(...).rsample()` keeps gradients to the parameters.
- (B) `Normal(...).sample()` returns a tensor with `requires_grad=False`.
- (C) `Bernoulli(...).has_rsample` is `False`.
- (D) `RelaxedBernoulli(...).has_rsample` is `True`.
- (E) `Categorical(...).has_rsample` is `True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: reparameterized samples are differentiable functions of the parameters.
- (B) Right: `sample()` runs under no-grad semantics.
- (C) Right: discrete samples cannot be written as a differentiable function of the probabilities.
- (D) Right: the relaxed (concrete) distribution is continuous and reparameterizable.
- (E) Wrong: categorical sampling is not reparameterizable; use Gumbel-softmax relaxations.

</details>

**Q42 (single).** What is the score-function (REINFORCE) estimator of $\nabla_\phi\mathbb E_{q_\phi}[f(\mathbf z)]$?

- (A) $\mathbb E_q[\nabla_\phi f(\mathbf z)]$
- (B) $\mathbb E_q[f(\mathbf z)\nabla_\phi\log q_\phi(\mathbf z)]$
- (C) $\nabla_\phi f(\mathbb E_q[\mathbf z])$
- (D) $\mathbb E_q[\log f(\mathbf z)]$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: $f$ does not depend on $\phi$ directly; this is zero.
- (B) Right: the log-derivative trick.
- (C) Wrong: biased in general.
- (D) Wrong: the log of $f$ appears nowhere in the estimator.

</details>

**Q43 (single).** For $\nabla_\mu\mathbb E[z^2]$ with $z\sim\mathcal N(\mu,0.25)$, $\mu=1$, 1000 samples per estimate, the chapter measured standard deviations 0.0306 (pathwise) and 0.1509 (score function). What is the variance ratio?

- (A) About 5
- (B) About 24
- (C) About 1
- (D) About 1000

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the ratio of standard deviations.
- (B) Right: $(0.1509/0.0306)^2\approx24.3$.
- (C) Wrong: the score-function estimator was clearly noisier.
- (D) Wrong: far too large for these standard deviations.

</details>

**Q44 (multiple — select all that apply).** Which properties does the score-function estimator have?

- (A) Unbiased.
- (B) Works for discrete $\mathbf z$ and non-differentiable $f$.
- (C) Usually much higher variance than the pathwise estimator.
- (D) Requires $f$ to be differentiable.
- (E) Its variance is reduced by baselines (control variates).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: $\mathbb E_q[f\nabla\log q]$ equals the true gradient.
- (B) Right: only $\log q_\phi$ must be differentiable, not $f$ or the sampling path.
- (C) Right: the chapter measured a variance about 24 times larger.
- (D) Wrong: that is the pathwise estimator's requirement.
- (E) Right: subtracting a baseline $b$ from $f$ keeps the estimator unbiased and lowers its variance.

</details>

**Q45 (single).** A VAE's forward pass uses `z = Normal(mu, std).sample()`. What happens during training?

- (A) An error is raised.
- (B) The encoder gets gradients only from the KL term, posteriors collapse to the prior and reconstructions approach the data mean, silently.
- (C) Nothing changes.
- (D) Training becomes faster and better.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no error, which makes it dangerous.
- (B) Right: the decoder never sees how $\mathbf z$ depends on the encoder, so only the KL shapes the encoder.
- (C) Wrong: training changes completely, though silently.
- (D) Wrong: it removes the reconstruction signal from the encoder.

</details>

**Q46 (multiple — select all that apply).** In Gumbel-softmax (`RelaxedOneHotCategorical`) sampling, which are true?

- (A) The arg-max of a relaxed sample is an exact categorical sample.
- (B) Lower temperature makes samples closer to one-hot.
- (C) Gradients flow to the logits via `rsample`.
- (D) At $T=0.1$ the mean largest entry was about 0.95.
- (E) Higher temperature reduces gradient variance and makes samples more one-hot.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the Gumbel-max trick; frequencies came out as about 0.1, 0.2, 0.3, 0.4.
- (B) Right: dividing by a small temperature sharpens the softmax.
- (C) Right: `RelaxedOneHotCategorical` supports `rsample`.
- (D) Right: 0.951 was printed.
- (E) Wrong: higher temperature gives *smoother*, less one-hot samples.

</details>

**Q47 (single).** Why can the gradient move inside the expectation after reparameterization?

- (A) Because $\boldsymbol\epsilon$'s distribution does not depend on $\phi$, so $\nabla_\phi\mathbb E_{\boldsymbol\epsilon}[\cdot]=\mathbb E_{\boldsymbol\epsilon}[\nabla_\phi\cdot]$ under mild conditions.
- (B) Because the expectation is always zero.
- (C) Because $f$ is linear.
- (D) It cannot.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the parameters enter only through a deterministic, differentiable transformation.
- (B) Wrong: the expectation is a general function of the parameters.
- (C) Wrong: no linearity is required.
- (D) Wrong: it can, and this is the whole trick.

</details>

**Q48 (single).** Which estimator does a VAE with Gaussian latents normally use for the reconstruction term?

- (A) Score function.
- (B) Pathwise (reparameterization).
- (C) Finite differences.
- (D) Straight-through.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: possible but much noisier.
- (B) Right: Gaussian latents are reparameterizable and the pathwise estimator has low variance.
- (C) Wrong: finite differences over many parameters would be impractical.
- (D) Wrong: used for discrete VQ codes.

</details>

## Part F — Implementing a VAE (Q49–Q60)

**Q49 (multiple — select all that apply).** Which reductions give a correct negative ELBO for a Gaussian decoder?

- (A) Sum the squared errors over data dimensions, divided by $2\sigma_x^2$.
- (B) Sum the KL over latent dimensions.
- (C) Average over the batch.
- (D) Use `F.mse_loss(xhat, x)` with the default reduction and add the summed KL.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the Gaussian negative log-likelihood per example.
- (B) Right: one KL per latent dimension, added up.
- (C) Right: the per-example negative ELBO is averaged over the batch.
- (D) Wrong: the mean over all elements is an accidental $\beta$.

</details>

**Q50 (single).** With `F.mse_loss` (mean over $D=784$ elements) plus a summed KL, what is the effective $\beta$ relative to a Gaussian likelihood with $\sigma_x=0.1$?

- (A) 1
- (B) 784
- (C) 39,200
- (D) 0.02

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that ignores both $D$ and $\sigma_x$.
- (B) Wrong: forgets the $1/2\sigma_x^2=50$ factor.
- (C) Right: $D/(2\sigma_x^2)=784/0.02$; Exercise 18.3 measured 39,200.
- (D) Wrong: that is $2\sigma_x^2$, only one factor of the ratio.

</details>

**Q51 (single).** What does decreasing the fixed decoder standard deviation $\sigma_x$ do?

- (A) Weights the KL more.
- (B) Weights reconstruction more relative to the KL.
- (C) Has no effect.
- (D) Changes the prior.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a smaller $\sigma_x$ makes reconstruction *more* expensive relative to the KL.
- (B) Right: the squared error is divided by $2\sigma_x^2$.
- (C) Wrong: it rescales the reconstruction term.
- (D) Wrong: the prior is fixed at $\mathcal N(0,I)$.

</details>

**Q52 (multiple — select all that apply).** If $\log\sigma_x$ is learned, which statements are correct?

- (A) For a fixed decoder, the optimal $\sigma_x^2$ equals the mean squared reconstruction error.
- (B) The $D\log\sigma_x$ term prevents $\sigma_x\to\infty$.
- (C) It removes the need to hand-tune the reconstruction/KL balance.
- (D) A larger learning rate for the scalar can speed convergence.
- (E) It always drives $\sigma_x$ to zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: set the derivative with respect to $\sigma^2$ to zero; Exercise 18.5 found $8.7\times10^{-4}$ versus an MSE of $8.5\times10^{-4}$.
- (B) Right: the log term grows without bound as $\sigma_x$ increases.
- (C) Right: the learned variance sets the balance automatically.
- (D) Right: a parameter group gave the scalar a larger learning rate.
- (E) Wrong: the $\mathrm{SSE}/2\sigma_x^2$ term blows up as $\sigma_x\to0$.

</details>

**Q53 (multiple — select all that apply).** At step 0 of the 18.6 run, the negative ELBO was 770.78 nats and the KL only 0.02. Which explanations are correct?

- (A) The untrained encoder outputs means near 0 and log-variances near 0, i.e. posteriors close to the prior.
- (B) The untrained decoder outputs values near zero, so the squared errors are large compared with $2\sigma_x^2=0.005$.
- (C) The KL term was switched off at step 0.
- (D) Almost all of the initial loss is reconstruction.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: small random weights give small encoder outputs.
- (B) Right: each squared error is divided by 0.005, so even modest errors cost hundreds of nats.
- (C) Wrong: no annealing was used in that run; the KL is simply small.
- (D) Right: 770.77 of the 770.78 nats.

</details>

**Q54 (single).** How does a trained VAE generate a new sample?

- (A) Encode a random input.
- (B) Draw $\mathbf z\sim p(\mathbf z)=\mathcal N(0,I)$ and decode.
- (C) Average all training codes.
- (D) Run the encoder backward.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the encoder maps data to codes; it does not generate.
- (B) Right: the prior is the distribution of valid codes.
- (C) Wrong: one average code would give one blurry output.
- (D) Wrong: encoders are not invertible.

</details>

**Q55 (multiple — select all that apply).** The spectra sampled from the prior in 18.6 had peak maxima (0.174, 0.286, 0.359) below the smallest training amplitude (0.5). Which explanations fit?

- (A) The aggregated posterior does not match the prior, leaving "holes".
- (B) Decoding points in those regions gives blends not seen in training.
- (C) It proves the decoder is broken.
- (D) Learned priors or a second-stage model on $\mathbf z$ can reduce the effect.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the prior puts mass where the encoder never sends data.
- (B) Right: the decoder was never trained on those codes.
- (C) Wrong: reconstructions were excellent (MSE 0.00020); the issue is the prior mismatch.
- (D) Right: they make the sampling distribution match the codes the decoder knows.

</details>

**Q56 (single).** What is the decoder output for a Bernoulli VAE, and the matching loss?

- (A) Probabilities with MSE.
- (B) Logits with `binary_cross_entropy_with_logits(..., reduction="sum")` per example.
- (C) Logits with `cross_entropy`.
- (D) Probabilities with L1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is a Gaussian likelihood on probabilities.
- (B) Right: sum over pixels to get nats per image.
- (C) Wrong: categorical over pixels.
- (D) Wrong: L1 on probabilities is not a Bernoulli likelihood.

</details>

**Q57 (multiple — select all that apply).** Which belong in a VAE's `forward`?

- (A) Split the encoder output into `mu, logvar` with `chunk(2, dim=-1)`.
- (B) Reparameterized sampling of $\mathbf z$.
- (C) Decoding $\mathbf z$.
- (D) Calling `optimizer.step()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: one head produces both statistics.
- (B) Right: $\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon$.
- (C) Right: the decoder's output feeds the likelihood.
- (D) Wrong: the optimizer belongs to the training loop.

</details>

**Q58 (single).** At test time, what is a common choice for deterministic reconstructions?

- (A) Decode a random $\mathbf z$ from the prior.
- (B) Decode the posterior mean $\boldsymbol\mu(\mathbf x)$.
- (C) Decode zero.
- (D) Return the input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: random codes give random samples, not reconstructions.
- (B) Right: as in 18.6, reconstruction MSE 0.00020.
- (C) Wrong: zero is the prior mean, unrelated to the input.
- (D) Wrong: that is not a reconstruction.

</details>

**Q59 (multiple — select all that apply).** What is true of the term $\frac D2\log(2\pi\sigma_x^2)$ in the Gaussian negative log-likelihood?

- (A) For fixed $\sigma_x$ it is a constant: it shifts the ELBO but does not change gradients.
- (B) It matters when $\sigma_x$ is learned, because it prevents $\sigma_x\to\infty$.
- (C) It must be included when reporting likelihoods in nats, or numbers are not comparable across models.
- (D) It is the KL term.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: it has no parameters of the network inside it.
- (B) Right: without it the loss would decrease forever by inflating $\sigma_x$.
- (C) Right: comparisons of ELBOs between papers often fail on this constant.
- (D) Wrong: the KL is a separate term involving $\boldsymbol\mu$ and $\boldsymbol\sigma$ of the posterior.

</details>

**Q60 (single).** Why does `-ELBO = rec + KL` printed per spectrum in nats allow comparing reconstruction and KL directly?

- (A) Because both are probabilities.
- (B) Because both are log-likelihood-type quantities in the same units (nats per example).
- (C) Because they are always equal.
- (D) They cannot be compared.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: neither term is a probability; both are log-domain quantities.
- (B) Right; this is why the likelihood must be written out properly.
- (C) Wrong: they differ greatly (for example −127.6 versus 13.5 nats at the end of 18.6).
- (D) Wrong: they can, precisely because the units match.

</details>

## Part G — Posterior collapse and its remedies (Q61–Q68)

**Q61 (single).** What is posterior collapse?

- (A) The decoder outputs NaN.
- (B) $q(\mathbf z\mid\mathbf x)\approx p(\mathbf z)$ for some or all dimensions, so they carry no information about $\mathbf x$.
- (C) The encoder outputs huge variances only.
- (D) The loss diverges.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: NaNs are a numerical failure, not collapse.
- (B) Right: those dimensions are ignored by the decoder.
- (C) Wrong: collapsed posteriors have variance near 1, not huge variances.
- (D) Wrong: training is usually stable when collapse happens, which is what makes it insidious.

</details>

**Q62 (multiple — select all that apply).** Which conditions encourage posterior collapse?

- (A) A large $\beta$ or large decoder variance.
- (B) A decoder powerful enough to model $\mathbf x$ without $\mathbf z$ (e.g. autoregressive).
- (C) Using `sample()` instead of `rsample()`.
- (D) A very small decoder variance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: both make the KL relatively more expensive than reconstruction.
- (B) Right: such a decoder can explain $\mathbf x$ without consulting $\mathbf z$.
- (C) Right: the encoder then receives gradient only from the KL.
- (D) Wrong: a sharp likelihood rewards using the latents (all 8 units were active at $\sigma_x=0.02$).

</details>

**Q63 (single).** How is a latent dimension classified as "active"?

- (A) Its posterior variance exceeds 1.
- (B) The variance over the data of its posterior mean $\mathbb E_q[z_j\mid\mathbf x]$ exceeds a threshold such as 0.01.
- (C) Its weight norm is large.
- (D) Its KL is negative.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a collapsed dimension has posterior variance about 1, so this does not test activity.
- (B) Right: Burda et al. (2016).
- (C) Wrong: weights do not measure how codes vary across inputs.
- (D) Wrong: KL is never negative.

</details>

**Q64 (single).** In the $\sigma_x$ sweep, how many of 8 units were active at $\sigma_x=0.5$?

- (A) 8
- (B) 3
- (C) 2
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that was $\sigma_x=0.02$ (and 0.1 by the threshold).
- (B) Wrong: the model kept fewer dimensions than the 3 true factors.
- (C) Right: fewer than the 3 true factors; reconstruction MSE rose to 0.00586.
- (D) Wrong: two dimensions still carried 0.92 nats each.

</details>

**Q65 (multiple — select all that apply).** How does "free bits" work?

- (A) Each dimension's batch-averaged KL is replaced by $\max(\lambda,\mathrm{KL}_j)$.
- (B) Using up to $\lambda$ nats per dimension is free.
- (C) In the chapter it restored 8 active units at $\sigma_x=0.5$ and improved MSE to 0.00372.
- (D) It removes the KL term entirely.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the clamp is applied per dimension after averaging over the batch.
- (B) Right: below $\lambda$ the gradient of the clamped KL is zero.
- (C) Right: from 2 to 8 active units, MSE 0.00586 → 0.00372.
- (D) Wrong: above $\lambda$ the KL is penalized normally.

</details>

**Q66 (single).** What does KL annealing do?

- (A) Anneals the learning rate.
- (B) Multiplies the KL by a weight that rises from 0 to 1 early in training, so the decoder learns to use $\mathbf z$ first.
- (C) Removes the reconstruction term at the start.
- (D) Changes the prior during training.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it acts on the KL weight, not the learning rate.
- (B) Right: the decoder learns to use $\mathbf z$ before the KL penalty bites.
- (C) Wrong: the reconstruction term is always kept.
- (D) Wrong: the prior is unchanged.

</details>

**Q67 (multiple — select all that apply).** In a cyclical schedule with 4 cycles over 1000 steps and ramp ratio 0.5, what are the β values?

- (A) β = 0 at step 0.
- (B) β = 1 at step 125.
- (C) β = 0 at step 250.
- (D) β = 0.5 at step 999.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: each cycle starts at zero.
- (B) Right: the end of the 125-step ramp.
- (C) Right: the start of the second cycle.
- (D) Wrong: step 999 is late in the last cycle, β = 1.

</details>

**Q68 (single).** Is switching off unneeded latent dimensions always a failure?

- (A) Yes, always.
- (B) No: it is automatic relevance determination; it is a problem only when needed dimensions are switched off and reconstructions suffer.
- (C) Yes, unless β = 0.
- (D) No, collapse is impossible.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: unneeded dimensions may be switched off harmlessly.
- (B) Right: automatic relevance determination keeps only what is worth its KL cost.
- (C) Wrong: with β = 0 there is no KL at all and nothing to collapse toward.
- (D) Wrong: the chapter produced collapse at $\sigma_x=0.5$.

</details>

## Part H — β-VAE and rate–distortion (Q69–Q75)

**Q69 (single).** What does the $\beta$-VAE objective $D+\beta R$ trace out as $\beta$ varies?

- (A) A learning-rate schedule.
- (B) Points on the rate–distortion curve.
- (C) The prior.
- (D) The number of layers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: β is a loss weight, not a schedule.
- (B) Right: each β gives a different trade-off between $R$ and $D$.
- (C) Wrong: the prior is fixed.
- (D) Wrong: architecture is fixed across the sweep.

</details>

**Q70 (multiple — select all that apply).** In the chapter's β sweep (0.25, 1, 4), which trends were observed?

- (A) The rate fell from 16.33 to 4.12 nats.
- (B) The distortion rose from 3.45 to 14.08 nats.
- (C) $D+R$ was smallest at β = 1.
- (D) β = 4 produced a cleanly disentangled code.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: higher β makes information more expensive.
- (B) Right: less information in $\mathbf z$ means worse reconstructions.
- (C) Right: 15.38 versus 19.78 and 18.19.
- (D) Wrong: no run gave one factor per dimension; β = 4 kept only 2 active units.

</details>

**Q71 (single).** Why is $D+R$ minimal at $\beta=1$?

- (A) By coincidence.
- (B) Because $\beta=1$ is exactly the objective that minimizes $D+R=-\text{ELBO}$.
- (C) Because the prior is Gaussian.
- (D) It is not.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is guaranteed by the definition of the objective.
- (B) Right: minimizing $D+R$ is what β = 1 does.
- (C) Wrong: the result does not depend on the prior's form.
- (D) Wrong: the run confirmed it: 15.38 versus 19.78 and 18.19.

</details>

**Q72 (multiple — select all that apply).** What did Locatello et al. (2019) show about unsupervised disentanglement?

- (A) It is not identifiable in general without inductive biases or supervision.
- (B) Results depend strongly on random seeds and hyperparameters.
- (C) β-VAEs always disentangle.
- (D) Disentanglement metrics should be measured rather than assumed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: many latent rotations explain the data equally well.
- (B) Right: the same settings can give very different scores across seeds.
- (C) Wrong: the chapter's β = 4 run did not.
- (D) Right: claims of disentanglement need metrics.

</details>

**Q73 (single).** Why can two models with the same ELBO have very different usefulness of their latents?

- (A) Because the ELBO is random.
- (B) The same $D+R$ can be achieved at high rate with good reconstructions or at near-zero rate with an expressive decoder that ignores $\mathbf z$.
- (C) Because the KL is negative.
- (D) They cannot.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the ELBO is a deterministic function of the model (estimated with noise).
- (B) Right: Alemi et al. (2018); report $R$ and $D$ separately.
- (C) Wrong: KL is non-negative.
- (D) Wrong: Alemi et al. constructed such pairs explicitly.

</details>

**Q74 (single).** Why is the Pearson correlation between latent means and true factors only a rough disentanglement measure?

- (A) Correlation can be negative.
- (B) It captures only linear relationships; a latent can encode a factor non-monotonically (like the position traversal that jumped from 19 to 40).
- (C) It cannot be computed in PyTorch.
- (D) It is always 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: we take absolute values.
- (B) Right; mutual-information scores (MIG) address this.
- (C) Wrong: `torch.corrcoef` computes it.
- (D) Wrong: it was 0.21–0.88 in the chapter.

</details>

**Q75 (multiple — select all that apply).** Which statements about the rate $R=\mathbb E_{\mathbf x}D_{\mathrm{KL}}(q(\mathbf z\mid\mathbf x)\|p(\mathbf z))$ are correct?

- (A) It upper-bounds the mutual information between $\mathbf x$ and $\mathbf z$ under the encoder.
- (B) Zero rate means the code carries no information about $\mathbf x$.
- (C) It is measured in nats (or bits).
- (D) It can be negative.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $I(\mathbf x;\mathbf z)\le\mathbb E_{\mathbf x}D_{\mathrm{KL}}(q(\mathbf z\mid\mathbf x)\|p(\mathbf z))$.
- (B) Right: every posterior then equals the prior.
- (C) Right: like any KL, in nats with natural logs.
- (D) Wrong: KL is non-negative.

</details>

## Part I — Conditional VAEs (Q76–Q80)

**Q76 (single).** In a CVAE, which networks receive the condition $\mathbf c$?

- (A) Only the encoder.
- (B) Both encoder and decoder (and optionally the prior).
- (C) Only the prior.
- (D) Neither.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the decoder must also see $\mathbf c$ to generate class-specific outputs.
- (B) Right: both networks get the one-hot condition concatenated to their inputs.
- (C) Wrong: the prior alone cannot make the decoder respond to $\mathbf c$.
- (D) Wrong: then the model would be an ordinary VAE.

</details>

**Q77 (multiple — select all that apply).** In the chapter's CVAE (Gaussian vs Lorentzian peaks), decoding the same $\mathbf z$ with $c=0$ and $c=1$ gave what?

- (A) Shape factors 1.116 and 1.428, i.e. different line shapes.
- (B) Nearly the same peak positions (mean difference 0.64 grid points).
- (C) Identical spectra.
- (D) Evidence that $\mathbf z$ encodes the shared factors while $\mathbf c$ controls the class.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the condition switches the line shape.
- (B) Right: position is carried by $\mathbf z$, which was the same.
- (C) Wrong: the shapes differ.
- (D) Right: shared factors in $\mathbf z$, class in $\mathbf c$.

</details>

**Q78 (single).** Why does a CVAE's latent code need to carry less information than an unconditional VAE's?

- (A) Because it has fewer dimensions.
- (B) Because the information in $\mathbf c$ is given to the decoder for free, so $\mathbf z$ only encodes what $\mathbf c$ does not explain.
- (C) Because its KL is zero.
- (D) It needs more.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the latent dimension can be the same as in a VAE.
- (B) Right: information supplied by $\mathbf c$ need not be encoded.
- (C) Wrong: the KL is still positive.
- (D) Wrong: it needs less, not more.

</details>

**Q79 (single).** What is the ratio area / (height × FWHM) for a Gaussian line shape?

- (A) 1
- (B) $\sqrt{\pi/(4\ln2)}\approx1.064$
- (C) $\pi/2\approx1.571$
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that would be a rectangle.
- (B) Right; the data gave 1.073 on the discrete grid.
- (C) Wrong: that is the Lorentzian value (1.490 on the finite window).
- (D) Wrong: no common line shape has this ratio.

</details>

**Q80 (multiple — select all that apply).** Which are appropriate conditions for a CVAE in science?

- (A) Class labels (e.g. line-shape type).
- (B) Physical parameters such as temperature or composition.
- (C) Measurement settings such as instrument resolution.
- (D) The test-set reconstructions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the chapter's CVAE used the line-shape type.
- (B) Right: conditioning on known physical parameters is a common scientific use.
- (C) Right: known acquisition settings can be supplied to the decoder.
- (D) Wrong: conditions must be known inputs, not outputs to be predicted.

</details>

## Part J — Analyzing latent spaces (Q81–Q89)

**Q81 (single).** Two independent samples $\mathbf a,\mathbf b\sim\mathcal N(0,I_{512})$ have norms about 22–23. What is the norm of their linear midpoint?

- (A) About 22.6
- (B) About 16 ($\approx\sqrt{256}$)
- (C) About 0
- (D) About 45

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the slerp midpoint.
- (B) Right: $\|(\mathbf a+\mathbf b)/2\|\approx\sqrt{k/2}$; the chapter printed 16.3.
- (C) Wrong: the sum of two independent Gaussians is not close to zero.
- (D) Wrong: that would be the norm of $\mathbf a+\mathbf b$ without halving.

</details>

**Q82 (multiple — select all that apply).** Which statements about slerp are correct?

- (A) It keeps interpolants near the typical norm shell of a high-dimensional Gaussian.
- (B) Its formula divides by $\sin\Omega$, so nearly parallel vectors need a lerp fallback.
- (C) The cosine should be clamped to $[-1,1]$ before `arccos`.
- (D) It is identical to lerp for all inputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the slerp midpoint kept norm 22.6 versus 16.3 for lerp.
- (B) Right: $\sin\Omega\to0$ makes the formula $0/0$.
- (C) Right: rounding can push the cosine slightly outside $[-1,1]$, where `arccos` returns NaN.
- (D) Wrong: they differ whenever the vectors are not parallel.

</details>

**Q83 (single).** What does the importance-weighted bound $\mathcal L_K$ do as $K$ increases?

- (A) Decreases.
- (B) Increases monotonically toward $\log p(\mathbf x)$.
- (C) Stays equal to the ELBO.
- (D) Oscillates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: averaging more importance weights can only tighten the bound in expectation.
- (B) Right: 76.938, 77.501, 77.609, 77.666 for $K=1,10,100,1000$.
- (C) Wrong: only for $K=1$.
- (D) Wrong: the estimates increased steadily.

</details>

**Q84 (multiple — select all that apply).** Which implementation details of $\mathcal L_K$ are correct?

- (A) Log-weights are $\log p(\mathbf x\mid\mathbf z_k)+\log p(\mathbf z_k)-\log q(\mathbf z_k\mid\mathbf x)$.
- (B) Use `torch.logsumexp(log_w, 0) - log(K)` for stability.
- (C) $\mathcal L_1$ is the ELBO.
- (D) Averaging the weights without the log gives the same bound.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the importance weight is $p(\mathbf x,\mathbf z)/q(\mathbf z\mid\mathbf x)$.
- (B) Right: subtracting the maximum inside `logsumexp` prevents overflow.
- (C) Right: with one sample the bound reduces to the ELBO in expectation.
- (D) Wrong: the log of the average differs from the average of the log (Jensen), and naive exponentiation overflows.

</details>

**Q85 (single).** In 18.10, what was the approximate gap between the ELBO and $\mathcal L_{1000}$, and what does it measure?

- (A) 0; nothing.
- (B) About 0.7 nats; the average KL from the approximate to the true posterior.
- (C) About 77 nats; the likelihood.
- (D) About 13 nats; the rate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the bound was not tight.
- (B) Right: $77.666-76.938\approx0.73$.
- (C) Wrong: 77 nats is the bound itself, not the gap.
- (D) Wrong: 13 nats was the KL to the prior in another run, not the gap.

</details>

**Q86 (multiple — select all that apply).** Which are true about the aggregated posterior $q(\mathbf z)=\mathbb E_{\mathbf x}q(\mathbf z\mid\mathbf x)$?

- (A) Its variance per dimension is $\mathrm{Var}_{\mathbf x}(\boldsymbol\mu)+\mathbb E_{\mathbf x}[\boldsymbol\sigma^2]$.
- (B) It is the distribution the decoder was trained on.
- (C) In 18.10 its variances were 1.03, 1.66, 0.81, 1.42, not exactly 1.
- (D) It always equals the prior exactly.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: law of total variance: variance of the means plus the mean of the variances.
- (B) Right: the decoder only ever sees codes drawn from the encoder's posteriors.
- (C) Right: the printed values.
- (D) Wrong: the measured variances differed from 1.

</details>

**Q87 (multiple — select all that apply).** What can a latent traversal reveal?

- (A) Which property of the data a given latent coordinate controls.
- (B) Non-monotonic encodings, like the position traversal that moved the peak from grid point 21 to 19 and then jumped to 40–42.
- (C) Whether a dimension is inactive (decoded outputs do not change).
- (D) The exact log-likelihood of the data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: sweep one coordinate, keep the others fixed, decode.
- (B) Right: correlations alone would miss such jumps.
- (C) Right: a collapsed dimension is ignored by the decoder.
- (D) Wrong: likelihoods need estimators such as the importance-weighted bound.

</details>

**Q88 (single).** In Exercise 18.10, training with $K=8$ gave a better $\mathcal L_{200}$ but a worse ELBO than training with $K=1$. Why?

- (A) A bug.
- (B) The IWAE objective improves the generative model but weakens the pressure on $q$ to match the posterior, so the ELBO computed with that $q$ can be worse.
- (C) Because $K=8$ used fewer steps.
- (D) The ELBO is always better with IWAE.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the behavior is a known property of IWAE training.
- (B) Right: Rainforth et al. (2018).
- (C) Wrong: both runs used 800 steps.
- (D) Wrong: the ELBO got worse (73.565 vs 75.240).

</details>

**Q89 (multiple — select all that apply).** Which remedies address a mismatch between aggregated posterior and prior?

- (A) A learned mixture or VampPrior.
- (B) A second-stage model (flow, VAE or diffusion) on the latent codes.
- (C) Sampling from the aggregated posterior instead of the prior.
- (D) Increasing the learning rate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: a flexible prior can follow the aggregated posterior; Exercise 18.12 learned weights near 1/3.
- (B) Right: a second model learns the distribution of codes.
- (C) Right: e.g. fit a Gaussian mixture to the codes and sample from it.
- (D) Wrong: optimization speed does not change the mismatch.

</details>

## Part K — VQ-VAE (Q90–Q95)

**Q90 (single).** What does `z_q = z_e + (e - z_e).detach()` compute?

- (A) A value equal to $\mathbf z_e$ with gradients through $\mathbf e$.
- (B) A value equal to the code $\mathbf e$, with the gradient with respect to $\mathbf z_e$ equal to the identity (straight-through).
- (C) The average of $\mathbf z_e$ and $\mathbf e$.
- (D) Zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the value equals the code $\mathbf e$, not $\mathbf z_e$.
- (B) Right: the chapter checked that `z_q` equals its code and that the gradient reaching `z_e` is $2\mathbf z_q$ for the loss $\|\mathbf z_q\|^2$.
- (C) Wrong: no averaging occurs.
- (D) Wrong: the value is the selected code.

</details>

**Q91 (multiple — select all that apply).** Which losses are used in VQ-VAE training?

- (A) Reconstruction loss.
- (B) Codebook loss $\|\mathrm{sg}[\mathbf z_e]-\mathbf e\|^2$.
- (C) Commitment loss $\beta\|\mathbf z_e-\mathrm{sg}[\mathbf e]\|^2$.
- (D) A Gaussian KL to $\mathcal N(0,I)$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the decoder must rebuild the input.
- (B) Right: it moves codes toward the encoder outputs assigned to them.
- (C) Right: it keeps encoder outputs near their codes.
- (D) Wrong: with a uniform prior over codes the KL is a constant and is dropped.

</details>

**Q92 (single).** What is codebook collapse, and how is it monitored?

- (A) The codebook becomes NaN; monitor the loss.
- (B) Only a few codes are ever used; monitor the perplexity of code assignments.
- (C) The encoder outputs zero; monitor gradients.
- (D) Codes become orthogonal; monitor angles.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: collapse is about usage, not NaNs.
- (B) Right: the chapter's model used 31/32 codes with perplexity 25.0.
- (C) Wrong: the encoder still produces outputs; they just map to few codes.
- (D) Wrong: orthogonality is irrelevant to usage.

</details>

**Q93 (single).** Each spectrum in the chapter's VQ autoencoder was encoded as 4 indices into a codebook of 32. How many bits is that?

- (A) 4
- (B) 20
- (C) 32
- (D) 128

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that counts indices, not bits.
- (B) Right: $4\times\log_2 32=20$.
- (C) Wrong: that is the codebook size.
- (D) Wrong: that would be 4 floats of 32 bits.

</details>

**Q94 (multiple — select all that apply).** Which are remedies for codebook collapse?

- (A) Re-initializing dead codes from random encoder outputs.
- (B) Exponential-moving-average codebook updates.
- (C) Lower-dimensional or normalized codes.
- (D) Removing the commitment loss entirely.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: revives unused codes.
- (B) Right: smooths codebook updates and avoids dead codes.
- (C) Right: makes nearest-neighbor assignment better behaved.
- (D) Wrong: without it encoder outputs drift away from codes.

</details>

**Q95 (single).** Why are VQ-VAE codes a good fit for autoregressive priors such as GPTs?

- (A) They are continuous.
- (B) They are discrete token sequences, exactly what language models are built to model.
- (C) They are always 1-dimensional.
- (D) They require no training.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: they are discrete.
- (B) Right: the two-stage recipe behind many image and audio tokenizers.
- (C) Wrong: they can be grids (e.g. 8×8 for images).
- (D) Wrong: the VQ-VAE must be trained first.

</details>

## Part L — Applications in science (Q96–Q100)

**Q96 (single).** In the anomaly-detection example, how was the detection threshold chosen?

- (A) From the labeled anomalies.
- (B) As the 99th percentile of reconstruction errors on normal training data.
- (C) At 0.5.
- (D) By maximizing test accuracy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: labeled anomalies are rare or absent in practice, and none were used.
- (B) Right: false-alarm rate on new normal data was 0.4%.
- (C) Wrong: a fixed 0.5 has no meaning for reconstruction errors.
- (D) Wrong: tuning on the test set leaks the answer and overstates performance.

</details>

**Q97 (multiple — select all that apply).** Which results were reported for anomaly detection?

- (A) AE ROC-AUC 0.857.
- (B) PCA(3) ROC-AUC 0.594.
- (C) Maximum-intensity ROC-AUC 0.610.
- (D) A detection rate of 100%.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the autoencoder score.
- (B) Right: PCA cannot model normal spectra well, so it separates poorly.
- (C) Right: overlapping extra peaks barely change the maximum.
- (D) Wrong: 46.8% at the chosen threshold.

</details>

**Q98 (single).** Why can likelihood-based anomaly scores fail?

- (A) Likelihoods are always zero.
- (B) Deep generative models can assign higher likelihood to some out-of-distribution inputs than to training data (Nalisnick et al., 2019).
- (C) Because the KL is negative.
- (D) They never fail.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: they are positive for data the model fits.
- (B) Right: a typicality effect: the high-density region is not where samples lie.
- (C) Wrong: the KL is non-negative.
- (D) Wrong: documented failures exist.

</details>

**Q99 (multiple — select all that apply).** In Worked Example 18.3 (VAE prior for an inverse problem), which statements are correct?

- (A) The objective was data misfit $/(2\sigma_\eta^2)$ plus $\tfrac12\|\mathbf z\|^2$.
- (B) Several random restarts were used because the objective is non-convex in $\mathbf z$.
- (C) The MAP estimate beat linear interpolation (RMSE 0.0238 vs 0.0350).
- (D) The decoder weights were updated during the latent optimization.
- (E) The prior can hallucinate a single peak when the true signal has two.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: a Gaussian likelihood on the observed points plus a standard normal prior on $\mathbf z$.
- (B) Right: 8 restarts per spectrum, keeping the best objective.
- (C) Right: 0.0238 versus 0.0350.
- (D) Wrong: the decoder was frozen with `requires_grad_(False)`; only $\mathbf z$ was optimized.
- (E) Right: the prior only knows single peaks.

</details>

**Q100 (single).** Exercise 18.11 trained a linear VAE with a learned noise variance on data from a PPCA model with $\sigma^2=0.09$. What did it find?

- (A) $\sigma^2$ far from the closed form.
- (B) $\sigma^2=0.0917$ against the closed-form PPCA value 0.0908, and the decoder spanning the top-2 eigenvector subspace.
- (C) A subspace orthogonal to the principal one.
- (D) The VAE could not be trained.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: 0.0917 versus 0.0908.
- (B) Right: cosines of the principal angles were 1.0 and 1.0; a linear VAE is probabilistic PCA.
- (C) Wrong: the cosines were 1.0, so the subspaces coincide.
- (D) Wrong: it trained without problems.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can derive, implement, debug and analyze autoencoders and VAEs. |
| 75–89 | Strong: revisit the sections behind your misses, especially reductions, reparameterization and collapse. |
| 60–74 | Working knowledge: redo 18.6–18.8 and Exercises 18.3, 18.5 and 18.10. |
| below 60 | Re-read [Chapter 18](../chapters/18-autoencoders-vaes.md) and run every block yourself. |
