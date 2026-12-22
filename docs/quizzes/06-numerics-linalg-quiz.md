# Chapter 6 quiz — Numerics in PyTorch: precision, stability, linear algebra, FFT, randomness and sparsity

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 6](../chapters/06-numerics-linalg.md), grouped by concept. "Single" questions have exactly one correct option; "multiple — select all that apply" questions have one or more. Commit to an answer before opening the explanation; every option is discussed. All printed values quoted in the answers were obtained by running the code with PyTorch 2.x on CPU.

---

## Part A — Floating-point formats (Q1–Q14)

**Q1 (single).** What is machine epsilon $\varepsilon$ for float32?

- (A) $2^{-52}\approx2.2\times10^{-16}$
- (B) $2^{-23}\approx1.19\times10^{-7}$
- (C) $2^{-10}\approx9.8\times10^{-4}$
- (D) $2^{-7}\approx7.8\times10^{-3}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) float64.
* (B) float32 has 23 fraction bits (`torch.finfo(torch.float32).eps = 1.1920928955078125e-07`).
* (C) float16.
* (D) bfloat16.

</details>

**Q2 (multiple — select all that apply).** Which statements about bfloat16 are true?

- (A) It has the same number of exponent bits (8) as float32.
- (B) Its largest finite value is about $3.4\times10^{38}$.
- (C) It has more fraction bits than float16.
- (D) In bfloat16, `256 + 1 == 256`.
- (E) It usually needs loss scaling to avoid gradient underflow.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B) True: same exponent range as float32.
* (C) False: 7 fraction bits versus float16's 10.
* (D) True (verified): the spacing at 256 is 2.
* (E) False: its wide range makes loss scaling usually unnecessary; float16 is the format that needs it.

</details>

**Q3 (single).** `torch.tensor(65504.0, dtype=torch.float16) * 2` gives:

- (A) `131008.`
- (B) `65504.` (saturates)
- (C) `inf`
- (D) an OverflowError

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) Not representable: 65504 is float16's maximum.
* (B) IEEE arithmetic does not saturate; it overflows to infinity.
* (C) Verified.
* (D) Tensor arithmetic never raises on overflow.

</details>

**Q4 (single).** `torch.tensor(1e-8, dtype=torch.float16).item()` returns:

- (A) `1e-08`
- (B) `0.0`
- (C) `5.96e-08`
- (D) `6.1e-05`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Not representable.
* (B) Verified: below half the smallest subnormal ($5.96\times10^{-8}$), it rounds to zero (underflow).
* (C) That is the smallest positive subnormal, to which values between about $3\times10^{-8}$ and $9\times10^{-8}$ round (e.g. `3e-8` gives `5.96e-08`).
* (D) `finfo(float16).tiny`, the smallest *normal* number.

</details>

**Q5 (multiple — select all that apply).** Which are consequences of floating-point non-associativity?

- (A) CPU and GPU sums of the same tensor may differ in the last bits.
- (B) Results can change with the number of threads.
- (C) `(1e8 + 1.0) - 1e8` and `(1e8 - 1e8) + 1.0` give different float32 results.
- (D) Integer tensor sums can differ between runs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) Different reduction orders round differently.
* (C) Verified: `0.0` versus `1.0`.
* (D) Integer addition is associative (barring overflow wrap-around, which is order-independent too).

</details>

**Q6 (single).** A float16 counter incremented by 1 three thousand times ends at:

- (A) 3000
- (B) 2048
- (C) 65504
- (D) `inf`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Integers above 2048 are not all representable in float16.
* (B) Verified: at 2048 the spacing is 2, so $2048+1$ rounds back to 2048 (round-half-to-even), and the counter stagnates.
* (C), (D) It never gets that far.

</details>

**Q7 (single).** `torch.ones(10**6, dtype=torch.float16).sum()` returns:

- (A) `1000000.`
- (B) `65504.`
- (C) `inf`
- (D) `2048.`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) Not representable in float16 (max 65504).
* (B) No saturation.
* (C) Verified: the internal accumulation is wider, but the result $10^6$ overflows the float16 output type. Use `sum(dtype=torch.float32)`.
* (D) That would be a naive sequential float16 loop's stagnation, which `torch.sum` avoids.

</details>

**Q8 (multiple — select all that apply).** Which reduce the error of summing $10^6$ float32 numbers?

- (A) Pairwise/blocked summation (as `torch.sum` does).
- (B) Kahan compensated summation.
- (C) Accumulating in float64.
- (D) Summing left to right in a Python loop.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Error bound $O(\log n\,u)$; the chapter measured `2.5e-08` versus `1.1e-05` for sequential summation.
* (B) Error bound independent of $n$.
* (C) More bits per partial sum.
* (D) Sequential summation is the worst case.

</details>

**Q9 (single).** In float32, is `1e8 + 1 == 1e8`?

- (A) No, float32 has 7 significant digits so the sum is exact.
- (B) Yes: the spacing between float32 numbers near $10^8$ is 8, so adding 1 is absorbed.
- (C) Only on GPUs.
- (D) It raises.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) 7 digits is exactly why it is *not* exact: $10^8+1$ needs 9 digits.
* (B) Verified `True`; $10^8\in[2^{26},2^{27})$, spacing $2^{26}\varepsilon=8$.
* (C), (D) Same on every device; no exception.

</details>

**Q10 (multiple — select all that apply).** Good reasons to use float64 in a PyTorch program:

- (A) `gradcheck`.
- (B) Ill-conditioned linear algebra.
- (C) Molecular dynamics energy conservation studies.
- (D) Maximizing training throughput of a large transformer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Precision matters more than speed there.
* (D) float64 is much slower on GPUs (often 2–64×); throughput calls for bfloat16/float16 mixed precision.

</details>

**Q11 (single).** What does `torch.set_float32_matmul_precision("high")` permit on supporting NVIDIA GPUs?

- (A) float64 matmuls.
- (B) TF32 (or bfloat16-based) internal computation for float32 matmuls, trading precision for speed.
- (C) Exact float32 matmuls only.
- (D) It changes the default dtype.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No.
* (B) Correct; `"highest"` (the default) keeps full float32, `"medium"` allows even lower internal precision.
* (C) That is `"highest"`.
* (D) The default dtype is changed by `torch.set_default_dtype`.

</details>

**Q12 (single).** In float64, `0.1 + 0.2` prints as:

- (A) `0.3`
- (B) `0.30000000000000004`
- (C) `0.29999999999999999`
- (D) `0.30000001`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) 0.1 and 0.2 are not exactly representable, and their rounded sum is not the double nearest 0.3.
* (B) Verified. (In float32 the comparison `0.1 + 0.2 == 0.3` happens to be `True` — rounding luck, not exactness.)
* (C) Python prints the shortest round-tripping representation, which is (B).
* (D) Not a float64 output.

</details>

**Q13 (multiple — select all that apply).** `torch.finfo(dtype)` gives:

- (A) `eps`
- (B) `max`
- (C) `tiny` (smallest positive normal number)
- (D) the number of non-zeros in a tensor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Plus `bits`, `min`, `resolution`, `smallest_normal`.
* (D) Unrelated; for integers use `torch.iinfo`.

</details>

**Q14 (single).** Which value of $u$ (unit roundoff) appears in $\operatorname{fl}(a\circ b)=(a\circ b)(1+\delta)$, $|\delta|\le u$, for round-to-nearest?

- (A) $u=\varepsilon$
- (B) $u=\varepsilon/2$
- (C) $u=2\varepsilon$
- (D) $u=\sqrt\varepsilon$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) $\varepsilon$ is the gap between 1 and the next number; rounding to nearest errs by at most half a gap.
* (B) Correct.
* (C) Too large.
* (D) $\sqrt\varepsilon$ is the typical optimal relative step for one-sided finite differences, not the rounding unit.

</details>

---

## Part B — Numerical stability (Q15–Q30)

**Q15 (single).** For `z = torch.tensor([1000., 1001., 1002.])`, `torch.log(torch.exp(z).sum())` gives:

- (A) `1002.4076`
- (B) `inf`
- (C) `nan`
- (D) `1002.`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is `torch.logsumexp(z, 0)`.
* (B) $e^{1000}$ overflows float32 (whose `exp` overflows above about 88.7: `exp(88) = 1.65e38`, `exp(89) = inf`); the sum is `inf` and its log `inf`.
* (C) NaN appears for the naive **softmax** ($\infty/\infty$).
* (D) Not computed.

</details>

**Q16 (multiple — select all that apply).** Which identities make log-sum-exp and softmax stable?

- (A) $\operatorname{LSE}(\mathbf z)=m+\operatorname{LSE}(\mathbf z-m)$ for any constant $m$.
- (B) $\operatorname{softmax}(\mathbf z)=\operatorname{softmax}(\mathbf z-m)$.
- (C) $\operatorname{softmax}(\mathbf z)=\operatorname{softmax}(m\mathbf z)$.
- (D) Choosing $m=\max_iz_i$ keeps every exponent $\le0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B) Shift invariance (verified: adding 100 to all logits leaves the softmax unchanged).
* (C) Scaling changes the "temperature" and the result.
* (D) True, and the largest term is $e^0=1$, so the sum is at least 1.

</details>

**Q17 (single).** Logits `[[0., -200., 50.]]`. Which is the correct log-probability of class 1?

- (A) `-inf` (from `torch.log(torch.softmax(...))`)
- (B) `-250.` (from `torch.log_softmax(...)`)
- (C) `-200.`
- (D) `0.`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The softmax underflows to 0 and its log is `-inf` — numerically wrong.
* (B) $z_1-\operatorname{LSE}(\mathbf z)=-200-50=-250$ (LSE ≈ 50 since 50 dominates).
* (C) Forgets the normalization.
* (D) That is class 2.

</details>

**Q18 (multiple — select all that apply).** Why does `F.cross_entropy` take logits rather than probabilities?

- (A) It can compute `log_softmax` stably in one fused step.
- (B) Probabilities may underflow to 0, making `log` infinite.
- (C) The gradient $\operatorname{softmax}(\mathbf z)-\mathbf y$ is computed accurately.
- (D) Logits use less memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) The point of the fused, stable formulation.
* (D) Same shape and dtype; memory is not the reason.

</details>

**Q19 (single).** For $x=10^{-10}$ in float32, `torch.log(1 + x)` and `torch.log1p(x)` give:

- (A) both `1e-10`
- (B) `0.0` and `1e-10`
- (C) both `0.0`
- (D) `1e-10` and `0.0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) $1+10^{-10}$ rounds to 1 in float32, so the naive version loses everything.
* (B) Verified (`log1p` gives `1.000000013351432e-10`, the float32 nearest to $10^{-10}$).
* (C), (D) `log1p` is accurate for small arguments.

</details>

**Q20 (multiple — select all that apply).** Which functions are designed for accuracy at small or extreme arguments?

- (A) `torch.expm1`
- (B) `torch.log1p`
- (C) `torch.nn.functional.softplus`
- (D) `torch.special.xlogy`
- (E) `torch.exp`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A) $e^x-1$ without cancellation.
* (B) $\log(1+x)$ without rounding $1+x$.
* (C) $\log(1+e^z)$ without overflow (it switches to $z$ for large $z$).
* (D) $x\log y$ with value 0 at $x=0$ (verified `xlogy(0, 0) = 0`).
* (E) An ordinary function; it overflows above about 88.7 in float32.

</details>

**Q21 (single).** The stable form of BCE with logit $z$ and label $y$ is:

- (A) $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$ computed directly
- (B) $\operatorname{softplus}(z)-yz$
- (C) $\log(1+e^{z})+yz$
- (D) $\sigma(z)-y$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Mathematically equal but unstable: `log(0)` when $\sigma$ saturates (verified `inf` at $z=\pm120$).
* (B) Correct; implemented as $\max(z,0)-yz+\log(1+e^{-|z|})$.
* (C) Wrong sign.
* (D) That is the gradient with respect to $z$.

</details>

**Q22 (single).** What does `F.binary_cross_entropy_with_logits(torch.tensor([-120.]), torch.tensor([1.]))` return, and what is its gradient?

- (A) `inf`, NaN
- (B) `120.`, gradient `-1.`
- (C) `0.`, gradient `0.`
- (D) `120.`, gradient `0.`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is the naive formula's failure.
* (B) Verified: loss 120, gradient $\sigma(-120)-1\approx-1$.
* (C) A confidently wrong prediction has a large loss.
* (D) The gradient is bounded by 1 in magnitude but not zero here.

</details>

**Q23 (multiple — select all that apply).** Why is `(x**2).mean() - x.mean()**2` a poor variance estimator in float32 for data with mean $10^4$ and variance 1?

- (A) It subtracts two numbers of size about $10^8$ to obtain one of size 1.
- (B) float32 resolves numbers near $10^8$ only to about 8 units.
- (C) The chapter's run returned `0.0` (and an online version returned `16.0`).
- (D) The formula is mathematically wrong.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B) Catastrophic cancellation.
* (C) Verified outputs.
* (D) It is mathematically correct; the problem is numerical.

</details>

**Q24 (single).** Which fixes the one-pass variance without changing the algorithm otherwise?

- (A) Shifting the data by any sample value before computing.
- (B) Squaring in float16.
- (C) Dividing by $n-1$ instead of $n$.
- (D) Using `torch.mean` twice.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Variance is shift-invariant; after shifting the mean is small, so no cancellation (verified `1.0024769...`).
* (B) Worse precision.
* (C) That is the unbiased correction, unrelated to cancellation.
* (D) That is the formula itself.

</details>

**Q25 (multiple — select all that apply).** `torch.var(torch.tensor([1., 2., 3., 4.]))` and `torch.var(..., unbiased=False)`:

- (A) give `1.6667` and `1.25`;
- (B) differ by the factor $n/(n-1)$;
- (C) are both computed with a numerically stable algorithm;
- (D) give `1.25` and `1.6667`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Verified: the default is the unbiased (Bessel-corrected) estimator.
* (B) $1.25\times4/3=1.6667$.
* (C) True.
* (D) Swapped.

</details>

**Q26 (single).** `torch.linalg.vector_norm(torch.tensor([2e38, 2e38]))` in float32 returns:

- (A) `2.8284e+38`
- (B) `inf`
- (C) `nan`
- (D) `4e+38`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is the true value, representable in float32, but `vector_norm` squares the entries without rescaling and $(2\times10^{38})^2$ overflows (verified `inf`).
* (B) Correct. Rescale first: `m * vector_norm(x / m)` with `m = x.abs().max()` gives `2.8284e+38`.
* (C) No NaN arises.
* (D) That is the 1-norm.

</details>

**Q27 (multiple — select all that apply).** Which produce `-inf` or `nan` in float32?

- (A) `torch.log(torch.sigmoid(torch.tensor(-100.)))`
- (B) `F.logsigmoid(torch.tensor(-100.))`
- (C) `torch.logsumexp(torch.tensor([-float("inf"), -float("inf")]), 0)`
- (D) `torch.tensor(0.) * torch.log(torch.tensor(0.))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A) `-inf` (verified, Exercise 6.2).
* (B) `-100.` exactly.
* (C) `-inf` (verified): the log of an empty probability mass — legitimate, as in fully masked attention rows, but it causes NaN downstream (e.g. in softmax). Guard such rows.
* (D) $0\cdot(-\infty)=$ `nan`; use `xlogy`.

</details>

**Q28 (single).** In float32, `torch.exp(torch.tensor(89.))` returns:

- (A) about `4.5e38`
- (B) `inf`
- (C) `1.65e38`
- (D) an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Exceeds float32's max $3.4\times10^{38}$.
* (B) Verified (whereas `exp(88.)` is `1.6516e+38`).
* (C) That is `exp(88)`.
* (D) No exception.

</details>

**Q29 (multiple — select all that apply).** Good practices for NaN/Inf hygiene:

- (A) Check `torch.isfinite(loss)` before an optimizer step in fragile setups.
- (B) Use anomaly detection to locate the first NaN-producing op.
- (C) Replace every NaN with zero by `nan_to_num` without investigating.
- (D) Prefer stable fused functions over hand-written formulas.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Recommended ([Chapter 12](../chapters/12-debugging-profiling.md)).
* (C) Masks the bug; the NaN usually signals a real instability.

</details>

**Q30 (single).** `torch.tensor(float("nan")) == torch.tensor(float("nan"))` evaluates to:

- (A) `tensor(True)`
- (B) `tensor(False)`
- (C) an error
- (D) `nan`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) IEEE: NaN compares unequal to everything, itself included (verified).
* (B) Correct; use `torch.isnan`.
* (C), (D) Comparisons return booleans.

</details>

---

## Part C — Linear algebra with `torch.linalg` (Q31–Q48)

**Q31 (single).** The best way to solve $A\mathbf x=\mathbf b$ for a general square $A$ is:

- (A) `torch.linalg.inv(A) @ b`
- (B) `torch.linalg.solve(A, b)`
- (C) `torch.linalg.pinv(A) @ b`
- (D) `b / A`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Slower and less accurate (the chapter's Hilbert example: residual up to $10^{15}$ times larger).
* (B) LU with partial pivoting, backward stable.
* (C) SVD-based, much more expensive; for rank-deficient least squares.
* (D) Elementwise division, not a solve.

</details>

**Q32 (multiple — select all that apply).** For the $12\times12$ Hilbert matrix in float64 ($\kappa\approx1.6\times10^{16}$), which are true?

- (A) No algorithm can give a solution with many correct digits.
- (B) `solve` still gives a residual near machine precision.
- (C) `inv(A) @ b` gave a much larger residual.
- (D) Switching to float32 would help.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A) Error $\approx\kappa u\approx3$: no correct digits.
* (B) Verified `5.1e-16`.
* (C) Verified `1.1e-01`.
* (D) Much worse precision.

</details>

**Q33 (single).** The condition number $\kappa_2(A)$ equals:

- (A) $\sigma_{\max}/\sigma_{\min}$
- (B) $|\lambda_{\max}|$
- (C) $\det A$
- (D) $\operatorname{tr}A$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Verified: `Sv[0] / Sv[-1]` equals `torch.linalg.cond(B)`.
* (B) The spectral radius, not a condition number.
* (C) The determinant says nothing about conditioning (a well-conditioned $0.1I_{400}$ has `det` underflowing to `0.`).
* (D) Unrelated.

</details>

**Q34 (multiple — select all that apply).** Uses of the Cholesky factor $\Sigma=LL^\top$:

- (A) $\log\det\Sigma=2\sum_i\log L_{ii}$
- (B) Sampling $\boldsymbol\mu+L\mathbf z$ with $\mathbf z\sim\mathcal N(0,I)$
- (C) Solving $\Sigma\mathbf a=\mathbf y$ by two triangular solves (`cholesky_solve`)
- (D) Computing eigenvectors of $\Sigma$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) All used in the chapter and Exercise 6.7.
* (D) Cholesky does not give eigenvectors.

</details>

**Q35 (single).** Why did `torch.linalg.cholesky_ex(K).info` return 11 for the RBF kernel matrix?

- (A) The matrix has 11 rows.
- (B) Round-off made the matrix numerically indefinite (min eigenvalue $-10^{-15}$); the factorization failed at pivot 11.
- (C) The kernel is not symmetric.
- (D) `info` counts iterations.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It has 50.
* (B) Correct; adding jitter $10^{-8}I$ fixed it (`info` 0).
* (C) It is symmetric.
* (D) `info` is the failing pivot index, or 0 on success.

</details>

**Q36 (multiple — select all that apply).** Least-squares polynomial fit with a degree-12 Vandermonde matrix ($\kappa(V)\approx7\times10^8$):

- (A) The normal equations have $\kappa(V^\top V)\approx\kappa(V)^2$.
- (B) `lstsq` and QR recovered the coefficients to about 8 digits.
- (C) The normal equations gave coefficient errors of order 10.
- (D) An orthogonal polynomial basis (Chebyshev) would improve conditioning.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A) Printed `2.7e+17`.
* (B) Errors `3.9e-08` and `1.3e-08`.
* (C) `1.5e+01`.
* (D) True.

</details>

**Q37 (single).** `torch.linalg.eigh` returns eigenvalues:

- (A) in descending order, complex dtype
- (B) in ascending order, real dtype, eigenvectors as columns
- (C) unordered, eigenvectors as rows
- (D) as a single matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That describes neither function (`svd` is descending; `eig` is complex).
* (B) Correct; `A @ V == V * w`.
* (C), (D) No.

</details>

**Q38 (single).** `torch.linalg.eigvalsh(torch.tensor([[1., 5.], [0., 2.]]))` returns:

- (A) `[1., 2.]` — it reads only the lower triangle, treating the matrix as `[[1, 0], [0, 2]]`
- (B) `[-3.52, 6.52]`
- (C) an error because the input is not symmetric
- (D) complex eigenvalues

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Verified: `UPLO="L"` by default; the 5 in the upper triangle is ignored.
* (B) That is what `UPLO="U"` gives (symmetrizing with the upper triangle).
* (C) No symmetry check is made — a silent trap.
* (D) `eigvalsh` always returns real values.

</details>

**Q39 (multiple — select all that apply).** About `torch.linalg.svd(A, full_matrices=False)`:

- (A) It returns `U, S, Vh` with `A = U @ diag(S) @ Vh`.
- (B) `S` is sorted in descending order.
- (C) The third output is $V$, not $V^{\mathsf H}$.
- (D) `full_matrices=False` gives the economy (thin) SVD.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Verified.
* (C) It is `Vh` = $V^{\mathsf H}$ — a classic source of bugs when porting from libraries that return $V$.

</details>

**Q40 (single).** `torch.linalg.eig` applied to a real non-symmetric matrix returns eigenvalues of dtype:

- (A) float32
- (B) complex64 (complex128 for float64 input)
- (C) int64
- (D) same as input

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A), (D) Real matrices can have complex eigenvalues, so the output is always complex.
* (B) Verified (`complex128` for a float64 input in the chapter).
* (C) No.

</details>

**Q41 (multiple — select all that apply).** Gradients of decompositions:

- (A) Eigenvector gradients involve $1/(\lambda_i-\lambda_j)$ and are undefined at degeneracies.
- (B) PyTorch returned NaN for an eigenvector gradient of `diag(1, 1, 2)`.
- (C) The gradient of $\sum_i\lambda_i$ was the identity matrix.
- (D) Eigenvalue gradients are always undefined.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Verified in the chapter.
* (D) Eigenvalue-only quantities are well behaved (for simple eigenvalues, $\partial\lambda_i/\partial A=\mathbf v_i\mathbf v_i^\top$).

</details>

**Q42 (single).** For a $400\times400$ matrix $0.1I$, `torch.linalg.det` returns:

- (A) `1e-400`
- (B) `0.` (underflow)
- (C) `nan`
- (D) `-inf`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Not representable in float32 (or float64).
* (B) Verified; use `slogdet`, which returns `logabsdet = 400 log 0.1`.
* (C), (D) Not produced by `det`.

</details>

**Q43 (single).** `torch.linalg.slogdet(torch.tensor([[0., 1.], [1., 0.]]))` returns:

- (A) `sign=1, logabsdet=0`
- (B) `sign=-1, logabsdet=0`
- (C) `sign=0, logabsdet=-inf`
- (D) `sign=-1, logabsdet=1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The permutation matrix swapping two rows has determinant $-1$.
* (B) Verified: $|\det|=1$, $\log1=0$, sign $-1$.
* (C) That is a singular matrix.
* (D) $\log1=0$.

</details>

**Q44 (multiple — select all that apply).** Batching in `torch.linalg`:

- (A) A `(10, 3, 3)` tensor is treated as ten $3\times3$ matrices.
- (B) `eigvalsh` on it returns shape `(10, 3)`.
- (C) A Python loop is needed for batches.
- (D) Batching also works on GPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B) Verified.
* (C) No loop needed.
* (D) True.

</details>

**Q45 (single).** `torch.linalg.matrix_rank(torch.tensor([[1., 2.], [2., 4.]]))` returns:

- (A) `2`
- (B) `1`
- (C) `0`
- (D) `4`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The rows are proportional.
* (B) Verified (singular values above a tolerance are counted).
* (C), (D) No.

</details>

**Q46 (multiple — select all that apply).** `torch.linalg.inv(torch.ones(2, 2))`:

- (A) raises `torch.linalg.LinAlgError` (a singular matrix);
- (B) returns a matrix of `inf`;
- (C) can be avoided by checking `cond` or using `solve_ex`/`inv_ex`, which report errors via `info`;
- (D) returns the pseudo-inverse.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

* (A) Verified (`_LinAlgError ... the inversion could not be completed`).
* (B) It raises rather than returning infinities.
* (C) The `_ex` variants return an `info` tensor instead of raising.
* (D) That is `pinv`.

</details>

**Q47 (single).** Why are normal equations popular despite squaring the condition number?

- (A) They are more accurate.
- (B) They reduce an $m\times n$ problem to an $n\times n$ SPD system, cheap for $m\gg n$ and well-conditioned $A$.
- (C) They avoid floating point.
- (D) `lstsq` does not support batching.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) They are less accurate.
* (B) Correct; acceptable only when $\kappa(A)^2u\ll1$.
* (C) No.
* (D) `lstsq` batches.

</details>

**Q48 (multiple — select all that apply).** In Exercise 6.8 (Hilbert $8\times8$), which are true?

- (A) $\kappa\approx1.5\times10^{10}$.
- (B) A perturbation of $\mathbf b$ along the left singular vector of $\sigma_{\min}$ was amplified by about $1.3\times10^{10}$.
- (C) The bound $\|\delta\mathbf x\|/\|\mathbf x\|\le\kappa\|\delta\mathbf b\|/\|\mathbf b\|$ was violated.
- (D) The best of 200 random perturbations was amplified by about $1.1\times10^{10}$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Printed values.
* (C) The bound holds; the observed values are below $\kappa=1.53\times10^{10}$.

</details>

---

## Part D — Complex tensors (Q49–Q58)

**Q49 (single).** `torch.tensor([1 + 2j])` has dtype:

- (A) `torch.complex128`
- (B) `torch.complex64`
- (C) `torch.float32`
- (D) `torch.cfloat16`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That would need `dtype=torch.complex128` or a float64 default dtype.
* (B) The complex counterpart of the default float32.
* (C) Python complex numbers give complex tensors.
* (D) Not a dtype name.

</details>

**Q50 (multiple — select all that apply).** Which are views sharing memory with complex `z`?

- (A) `z.real`
- (B) `z.imag`
- (C) `torch.view_as_real(z)`
- (D) `z.abs()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Views (the chapter changed `z` by writing into the `view_as_real` view).
* (D) A new real tensor of magnitudes.

</details>

**Q51 (single).** What does `z.conj()` cost for a large complex tensor?

- (A) A full copy.
- (B) Almost nothing: it sets a lazy conjugate bit on a view; the conjugation is resolved when needed.
- (C) An FFT.
- (D) It raises for complex64.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is `conj_physical()`.
* (B) Verified `is_conj()` True, same `data_ptr`.
* (C), (D) No.

</details>

**Q52 (single).** For a real loss $L(z)$, $z=x+iy$, PyTorch's `z.grad` equals:

- (A) $\partial L/\partial x-i\,\partial L/\partial y$
- (B) $\partial L/\partial x+i\,\partial L/\partial y=2\,\partial L/\partial z^\*$
- (C) $\partial L/\partial z$ (holomorphic derivative)
- (D) $|{\nabla L}|$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The conjugate; it would make gradient descent go the wrong way in $y$.
* (B) Verified: `|z|^2` at $1+2i$ gives `2+4j`.
* (C) A real function of $z$ is not holomorphic (unless constant).
* (D) Not a direction.

</details>

**Q53 (multiple — select all that apply).** At $z=1+2i$, which gradients does PyTorch report?

- (A) `Re z` → `1+0j`
- (B) `Im z` → `0+1j`
- (C) `|z|^2` → `2+4j`
- (D) `|z|^2` → `2-4j`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Verified in the chapter.
* (D) Conjugate convention, not PyTorch's.

</details>

**Q54 (single).** `(z * z).backward()` with complex `z` requiring grad raises:

- (A) nothing
- (B) "grad can be implicitly created only for real scalar outputs"
- (C) "complex not supported"
- (D) a NaN gradient

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) A complex scalar is not a valid loss for implicit seeding.
* (B) Verified; take `.real`, `.abs()` or a norm.
* (C) Complex autograd is supported.
* (D) It raises before computing.

</details>

**Q55 (multiple — select all that apply).** Which operations are not defined for complex tensors?

- (A) `torch.sort`
- (B) `<` comparison
- (C) `torch.max` (reduction by value)
- (D) `torch.abs`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Complex numbers have no total order (verified: `<` raises `NotImplementedError`).
* (D) `abs` returns real magnitudes (`|3+4j| = 5`).

</details>

**Q56 (single).** Minimizing $|z^2+1|^2$ by gradient descent from $1+1i$ converges to:

- (A) $-i$
- (B) $+i$
- (C) $1$
- (D) $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That root attracts starts in the lower half-plane.
* (B) Verified (Exercise 6.9), residual `4.9e-32`.
* (C), (D) Not roots of $z^2+1$.

</details>

**Q57 (multiple — select all that apply).** In the graphene example (`(nk, 2, 2)` complex Hermitian matrices):

- (A) one batched `eigvalsh` call diagonalised all $\mathbf k$ points;
- (B) the eigenvalues came out as float64;
- (C) the gap at $K$ was zero to round-off;
- (D) eigenvectors at $K$ have well-defined gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A), (B), (C) Verified (`gap at K  : 2.4e-15`).
* (D) $K$ is a degeneracy: eigenvector gradients are undefined there.

</details>

**Q58 (single).** `torch.view_as_complex(t)` requires that `t`:

- (A) has a last dimension of size 2 (with stride 1)
- (B) is complex
- (C) is 1-D
- (D) requires grad

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) Verified (otherwise: "Tensor must have a last dimension of size 2").
* (B) Its input is real.
* (C), (D) Any leading shape; gradients irrelevant.

</details>

---

## Part E — The FFT (Q59–Q72)

**Q59 (single).** For a real input of length 8, `torch.fft.rfft` returns how many complex values?

- (A) 8
- (B) 4
- (C) 5
- (D) 9

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) That is `fft`.
* (B) Misses the Nyquist bin.
* (C) $N/2+1=5$ (verified).
* (D) No.

</details>

**Q60 (single).** `torch.fft.fftfreq(5)` is:

- (A) `[0, 0.2, 0.4, 0.6, 0.8]`
- (B) `[0, 0.2, 0.4, -0.4, -0.2]`
- (C) `[-0.4, -0.2, 0, 0.2, 0.4]`
- (D) `[0, 1, 2, 3, 4]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Frequencies above Nyquist are aliased to negative ones.
* (B) Verified: non-negative first, then negative.
* (C) That is the `fftshift`ed order.
* (D) Those are indices, not frequencies (with `d=1`).

</details>

**Q61 (multiple — select all that apply).** About normalization modes:

- (A) `"backward"` (default): no scaling forward, $1/N$ on the inverse.
- (B) `"ortho"`: $1/\sqrt N$ both ways, unitary (Parseval holds).
- (C) `"forward"`: $1/N$ on the forward transform.
- (D) Mixing `"ortho"` forward with `"backward"` inverse recovers the input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) As documented (verified Parseval with `"ortho"`).
* (D) The scales do not cancel: the `"ortho"` forward divides by $\sqrt N$ and the `"backward"` inverse by $N$ (the unscaled inverse sum contributes a factor $N$), so you get $\mathbf x/\sqrt N$. Always pair modes.

</details>

**Q62 (single).** Why must you pass `n=` to `irfft` for odd-length signals?

- (A) Otherwise it raises.
- (B) `rfft` of lengths 7 and 6 both give 4 bins, so `irfft` assumes the even length $2(4-1)=6$ unless told otherwise.
- (C) For speed.
- (D) It is never needed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It silently returns the wrong length (verified: 6 instead of 7).
* (B) Correct.
* (C), (D) It is about correctness.

</details>

**Q63 (single).** The FFT of a float32 tensor has dtype:

- (A) float32
- (B) complex64
- (C) complex128
- (D) float64

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A), (D) Outputs are complex.
* (B) Verified (complex128 for float64 input).
* (C) Only for float64 input.

</details>

**Q64 (multiple — select all that apply).** In the spectral-derivative example, which are true?

- (A) Differentiation is multiplication by $ik$ in Fourier space.
- (B) With 64 points the spectral derivative of $e^{\sin x}$ was accurate to `1.2e-14`.
- (C) With float32 wavenumbers (the default dtype of `rfftfreq`) the error was stuck at `1.1e-08`.
- (D) Second-order finite differences were as accurate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Verified.
* (D) Finite differences gave `6.5e-03`.

</details>

**Q65 (single).** The product of two spectra followed by an inverse FFT computes:

- (A) linear convolution
- (B) circular convolution
- (C) cross-correlation
- (D) elementwise product in real space

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Only after zero-padding to length $\ge N_a+N_b-1$ (Exercise 6.10).
* (B) The DFT diagonalises circular convolution.
* (C) Needs a conjugate on one spectrum.
* (D) That would be convolution of spectra.

</details>

**Q66 (multiple — select all that apply).** `F.conv1d` versus the FFT convolution theorem:

- (A) `F.conv1d` computes cross-correlation (no kernel flip).
- (B) FFT convolution costs $O(N\log N)$.
- (C) For small kernels, direct convolution is usually faster.
- (D) FFT convolution is always circular unless padded.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A) Deep-learning "convolution" is cross-correlation ([Chapter 13](../chapters/13-cnns.md)).
* (B)–(D) True.

</details>

**Q67 (single).** With `norm="forward"`, the zero-frequency coefficient $X_0$ equals:

- (A) the sum of the samples
- (B) the mean of the samples
- (C) the sum divided by $\sqrt N$
- (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That is the default `"backward"` normalization.
* (B) $1/N$ on the forward transform (verified up to float32 round-off).
* (C) `"ortho"`.
* (D) Only for zero-mean data.

</details>

**Q68 (multiple — select all that apply).** Autograd through `torch.fft`:

- (A) is supported for `fft`, `rfft`, `irfft`, `fftn`, etc.;
- (B) passed `gradcheck` for `rfft(s).abs().sum()`;
- (C) the VJP of a DFT is (up to scaling) an inverse DFT;
- (D) requires custom Functions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) True.
* (D) Built in.

</details>

**Q69 (single).** Gradient descent on the energy in frequencies $\ge8$ of a signal:

- (A) amplifies high frequencies
- (B) removes the high frequencies and leaves low ones untouched (the energy fell from 170.55 to `1.71e-30`)
- (C) zeroes the signal
- (D) does nothing because `abs` is non-differentiable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) The opposite.
* (B) The gradient lives only in the penalized frequencies.
* (C) Low frequencies are not penalized.
* (D) `abs` of a complex number is differentiable away from zero.

</details>

**Q70 (single).** For `rfft2` of a `(64, 64)` real array, the output shape is:

- (A) `(64, 64)`
- (B) `(33, 64)`
- (C) `(64, 33)`
- (D) `(33, 33)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

* (A) That is `fft2`'s shape.
* (B) The halving happens on the last dimension, not the first.
* (C) Correct: only the **last** dimension becomes $N/2+1=33$ (verified). Pair `fftfreq` (first axis) with `rfftfreq` (last axis).
* (D) Only one dimension carries the Hermitian redundancy that is dropped.

</details>

**Q71 (multiple — select all that apply).** In the 2D spectral Poisson solver:

- (A) $\hat u=-\hat f/(k_x^2+k_y^2)$.
- (B) The $k=0$ mode is set to zero, selecting the zero-mean solution.
- (C) A source with non-zero mean has no periodic solution.
- (D) The error was about `1.1e-15`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* (A), (B), (D) As in the worked example.
* (C) Integrating $\nabla^2u=f$ over the periodic domain gives $\int f=0$.

</details>

**Q72 (single).** To find the frequencies in Hz of `rfft` bins for a signal sampled at `fs`:

- (A) `torch.fft.rfftfreq(N, d=1/fs)`
- (B) `torch.fft.rfftfreq(N, d=fs)`
- (C) `torch.arange(N) * fs`
- (D) `torch.fft.fftfreq(N)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* (A) `d` is the sample spacing in seconds (Exercise 6.4 found 50 Hz and 120 Hz).
* (B) Wrong units.
* (C) Wrong scale and length.
* (D) Cycles per sample, for the full FFT.

</details>

---

## Part F — Randomness and reproducibility (Q73–Q88)

**Q73 (single).** `torch.manual_seed(0)` seeds:

- (A) only the CPU generator
- (B) the CPU generator and all CUDA generators
- (C) Python's `random` and NumPy too
- (D) only the current CUDA device

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) It also seeds CUDA.
* (B) Correct (it returns the default `Generator`).
* (C) Those need `random.seed` and `np.random.seed`.
* (D) All devices.

</details>

**Q74 (multiple — select all that apply).** Why use a local `torch.Generator`?

- (A) Its stream is unaffected by other random calls in the program.
- (B) It can be passed to `randperm`, `randn`, `DataLoader`, samplers.
- (C) It makes the program deterministic on GPUs automatically.
- (D) Two generators with the same seed produce the same stream.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Verified in the chapter and Exercise 6.3.
* (C) GPU kernel non-determinism is a separate issue.

</details>

**Q75 (single).** After `torch.manual_seed(0)`, the global `torch.rand(1)` and `torch.rand(1, generator=torch.Generator().manual_seed(0))` give:

- (A) different numbers
- (B) the same number (`0.4963`), because both are CPU generators with seed 0
- (C) an error
- (D) the same only on GPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Same algorithm, same seed, same stream (verified `0.49625658988952637` for both).
* (B) Correct.
* (C), (D) No.

</details>

**Q76 (single).** What does `torch.random.fork_rng()` do?

- (A) Creates a new process.
- (B) Saves the global RNG state on entry and restores it on exit, so random calls inside do not shift the outer stream.
- (C) Makes random numbers different per thread.
- (D) Seeds with the current time.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) No process is created; it only saves and restores generator states.
* (B) Correct. Verified: after the block, `torch.rand(3)` equaled the numbers drawn right after `manual_seed(0)`.
* (C) Generators are not per thread.
* (D) It does not reseed.

</details>

**Q77 (multiple — select all that apply).** For bit-for-bit reproducible GPU training you typically need:

- (A) seeding Python, NumPy and PyTorch;
- (B) `torch.use_deterministic_algorithms(True)`;
- (C) `torch.backends.cudnn.benchmark = False`;
- (D) `CUBLAS_WORKSPACE_CONFIG` set before CUDA initialization;
- (E) seeded `DataLoader` generator and worker seeding.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.**

* (A) Covers every library that draws random numbers.
* (B) Forces deterministic kernels (or raises).
* (C) Autotuning may pick different algorithms in different runs.
* (D) Required for deterministic cuBLAS.
* (E) Shuffling and worker augmentation must be seeded too ([Chapter 9](../chapters/09-data-pipelines.md)).

Even then, reproducibility holds only for the same hardware, software versions and parallel configuration.

</details>

**Q78 (single).** Under `torch.use_deterministic_algorithms(True)`, an operation with no deterministic implementation:

- (A) silently runs non-deterministically
- (B) raises a RuntimeError
- (C) falls back to CPU
- (D) returns zeros

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) That would defeat the purpose (a separate "warn only" mode exists).
* (B) Correct.
* (C), (D) No.

</details>

**Q79 (multiple — select all that apply).** `sample()` versus `rsample()`:

- (A) `rsample` is a differentiable function of the distribution parameters (reparameterization).
- (B) `sample` returns tensors with `requires_grad=False`.
- (C) `Categorical` supports `rsample`.
- (D) `Normal`, `Uniform`, `Beta` and `MultivariateNormal` have `has_rsample=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Verified.
* (C) `has_rsample` is `False` for `Categorical` (and `Bernoulli`).

</details>

**Q80 (single).** `Normal(1.0, 0.5).log_prob(torch.tensor(1.0))` equals:

- (A) $0$
- (B) $-\log(0.5\sqrt{2\pi})\approx-0.2258$
- (C) $\log(0.5)$
- (D) $-0.5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* At the mean the exponent vanishes, leaving $-\log\sigma-\tfrac12\log2\pi$ (verified `-0.2258`). Others ignore the normalization or the variance.

</details>

**Q81 (single).** $\mathrm{KL}(\mathcal N(1,0.5^2)\,\|\,\mathcal N(0,1))$ is about:

- (A) 0
- (B) 0.8181
- (C) 1.5
- (D) negative

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* $\log\frac{1}{0.5}+\frac{0.25+1}{2}-\frac12=0.6931+0.625-0.5=0.8181$ (verified). KL is never negative and is zero only for identical distributions.

</details>

**Q82 (multiple — select all that apply).** For gradients through discrete sampling (e.g. `Categorical`), one can use:

- (A) the score-function (REINFORCE) estimator;
- (B) Gumbel-softmax relaxations;
- (C) `rsample`;
- (D) straight-through estimators.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A) Unbiased, high variance ([Chapter 22](../chapters/22-reinforcement-learning.md)).
* (B), (D) Biased but low-variance alternatives.
* (C) Not available for discrete distributions.

</details>

**Q83 (single).** The pathwise Monte Carlo estimate of $\partial_\mu\mathbb E[x^2]$ for $x\sim\mathcal N(\mu,\sigma^2)$ converges to:

- (A) $2\mu$
- (B) $\mu^2+\sigma^2$
- (C) $2\sigma$
- (D) $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* $\mathbb E[x^2]=\mu^2+\sigma^2$ (that is (B), the value, not the derivative); its $\mu$-derivative is $2\mu=2$ (printed `2.0`). (C) is the $\sigma$-derivative; (D) is wrong.

</details>

**Q84 (multiple — select all that apply).** Quasi-Monte Carlo with Sobol sequences:

- (A) fills space more uniformly than pseudo-random points;
- (B) converges roughly like $O((\log N)^d/N)$ in $d$ dimensions;
- (C) gave an error `5.5e-07` versus `6.2e-04` for plain MC with 4096 points in 2D;
- (D) is always better than MC in 1000 dimensions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) True.
* (D) The $(\log N)^d$ factor makes QMC's advantage fade in very high dimensions (unless the integrand has low effective dimension).

</details>

**Q85 (single).** `torch.get_rng_state()` returns:

- (A) the seed
- (B) a `ByteTensor` holding the full state of the default CPU generator
- (C) the number of random numbers drawn
- (D) a Python `random` state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (B) Restoring it with `set_rng_state` replays the same numbers (verified). The seed alone (A) cannot restore a mid-stream state.

</details>

**Q86 (multiple — select all that apply).** Why can results differ across machines even with identical seeds?

- (A) Different hardware or library versions may use different kernels.
- (B) Different numbers of threads change reduction order.
- (C) The Philox/Mersenne algorithms are random by design.
- (D) GPU atomic additions accumulate in a non-deterministic order.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) Floating-point non-associativity plus implementation differences.
* (C) PRNGs are deterministic given their state.

</details>

**Q87 (single).** `torch.multinomial(torch.tensor([0., 1., 0.]), 1)` returns:

- (A) `tensor([0])`
- (B) `tensor([1])` (always)
- (C) a random index from 0–2
- (D) an error because weights are not normalized

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* All mass is on index 1 (verified). Weights need not sum to 1, only be non-negative with positive sum.

</details>

**Q88 (single).** The recommended goal for reproducibility in published research is:

- (A) bitwise identical results on every machine
- (B) statistical reproducibility: report means and spreads over several seeds, plus exact configurations
- (C) one lucky seed
- (D) no seeds at all

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Infeasible across hardware/software.
* (B) Correct ([Chapter 31](../chapters/31-research-engineering.md)).
* (C) Cherry-picking.
* (D) Makes debugging impossible.

</details>

---

## Part G — Sparse tensors (Q89–Q100)

**Q89 (single).** A COO tensor with indices `[[0,1,1,0],[2,0,2,2]]` and values `[3,4,5,1]` after `coalesce()` has values:

- (A) `[3, 4, 5, 1]`
- (B) `[4, 4, 5]`
- (C) `[3, 4, 5]`
- (D) `[1, 4, 5]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* The duplicate entry $(0,2)$ appears with values 3 and 1, which are **summed** to 4 (verified). Coalescing never keeps only the first (C) or last (D) duplicate.

</details>

**Q90 (multiple — select all that apply).** About COO and CSR:

- (A) COO stores an index tensor of shape `(ndim, nnz)` and values `(nnz,)`.
- (B) CSR stores `crow_indices` of length $n_{\text{rows}}+1$.
- (C) For the coalesced matrix of Q89, `crow_indices` is `[0, 1, 3]`.
- (D) CSR allows duplicate entries freely.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Verified.
* (D) CSR is a compressed, sorted format.

</details>

**Q91 (single).** `torch.sparse.mm(S, D).sum()` with `S` values requiring grad gives `vals.grad` for a non-zero at $(i,j)$ equal to:

- (A) the sum of row $i$ of `D`
- (B) the sum of row $j$ of `D`
- (C) 1
- (D) the value itself

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* $S_{ij}$ multiplies row $j$ of `D` in every output column; the summed loss gives $\sum_cD_{jc}$ (verified `[11., 3., 11.]`).

</details>

**Q92 (multiple — select all that apply).** When are sparse tensors worthwhile?

- (A) Graph Laplacians and lattice Hamiltonians with few non-zeros per row.
- (B) Matrices with density around 50%.
- (C) Very large matrices whose dense form does not fit in memory.
- (D) Finite-difference operators.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

* (A), (C), (D) Low density.
* (B) At moderate density dense matmul is usually faster (often even at a few percent on GPUs).

</details>

**Q93 (single).** For the $2000\times2000$ tridiagonal matrix, COO storage needed about:

- (A) 30.5 MiB
- (B) 140.6 KiB
- (C) 16 KiB
- (D) 1 GiB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* 5998 non-zeros × (8 bytes value + 2 × 8 bytes indices) ≈ 140.6 KiB, versus 30.5 MiB dense (A).

</details>

**Q94 (multiple — select all that apply).** In the sparse eigenvalue example, `torch.lobpcg`:

- (A) used only matrix products, so a sparse matrix sufficed;
- (B) returned the three lowest eigenvalues to within 1–3%;
- (C) raised an error because it had not reached high accuracy;
- (D) illustrates that a small residual need not imply accurate clustered eigenvalues.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

* (A), (B), (D) As discussed.
* (C) It returned silently — the danger.

</details>

**Q95 (single).** The graph Laplacian $L=D-A$ always satisfies:

- (A) $L\mathbf 1=\mathbf 0$
- (B) $L=I$
- (C) $\det L>0$
- (D) $L$ has no zero eigenvalue

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

* Row sums vanish (verified `L @ 1 == 0: True`), so (C) and (D) fail: $\det L=0$ and $0$ is an eigenvalue. (B) is unrelated.

</details>

**Q96 (multiple — select all that apply).** Building a Laplacian from an undirected edge list with COO:

- (A) add each edge in both directions;
- (B) `coalesce` merges repeated edges into weighted ones;
- (C) remove self-loops if they are not wanted;
- (D) `torch.sparse.sum(A, dim=1)` gives the degrees.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

* All used in Exercise 6.11.

</details>

**Q97 (single).** `to_dense()` on an **uncoalesced** COO tensor with duplicate indices:

- (A) keeps the last value
- (B) sums duplicates
- (C) raises
- (D) keeps the first value

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* Verified: two entries at $(0,1)$ with values 1 and 2 give 3. Duplicates always mean summation in PyTorch's sparse semantics.

</details>

**Q98 (multiple — select all that apply).** Which layouts and conversions exist?

- (A) `t.to_sparse()` (COO)
- (B) `t.to_sparse_csr()`
- (C) `torch.sparse_csc`, `torch.sparse_bsr` layouts
- (D) `t.to_sparse_dict()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

* (A)–(C) Exist (verified layouts `torch.sparse_coo`, `torch.sparse_csr`).
* (D) Not a PyTorch method.

</details>

**Q99 (single).** For message passing in GNNs, the idiomatic PyTorch approach is usually:

- (A) dense $n\times n$ adjacency matmuls
- (B) index-based gather/scatter (`index_add_`, `scatter_reduce`) on edge lists
- (C) Python loops over nodes
- (D) FFTs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

* (A) Quadratic memory.
* (B) Linear in the number of edges, well supported by autograd ([Chapter 17](../chapters/17-graph-neural-networks.md)).
* (C) Far too slow.
* (D) Only for regular grids.

</details>

**Q100 (multiple — select all that apply).** Summarizing Chapter 6, which are sound practices?

- (A) Use float64 for scientific linear algebra and check conditioning.
- (B) Compute losses from logits with fused, stable functions.
- (C) Invert matrices explicitly to solve systems.
- (D) Pass `dtype=torch.float64` to `fftfreq` in float64 spectral codes.
- (E) Report results over several seeds.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

* (A), (B), (D), (E) All recommended in the chapter.
* (C) Use `solve`/factorizations instead.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can predict where precision is lost and write numerically robust PyTorch code. |
| 75–89 | Solid: revisit the parts you missed, especially Parts B and C. |
| 55–74 | Working knowledge: rerun the chapter's examples in different dtypes and redo Exercises 6.5–6.10. |
| below 55 | Re-read [Chapter 6](../chapters/06-numerics-linalg.md) section by section and retake the quiz. |
