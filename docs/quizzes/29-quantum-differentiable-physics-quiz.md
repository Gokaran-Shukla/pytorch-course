# Chapter 29 quiz — Neural quantum states and differentiable physics

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 29](../chapters/29-quantum-differentiable-physics.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options — select all that apply. Answer before opening the explanation; each explanation discusses every option. Numbers quoted come from the chapter's code run with PyTorch 2.x on a CPU.

---

## Part A — Differentiable physics: the common idea (Q1–Q6)

**Q1 (single).** What makes gradient-based inverse design with thousands of parameters feasible in PyTorch?

- (A) Finite differences with one simulation per parameter.
- (B) Reverse-mode differentiation: the gradient of a scalar objective with respect to all parameters costs a small multiple of one forward evaluation.
- (C) Random search.
- (D) Symbolic differentiation of the source code.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Costs one simulation per parameter — prohibitive for thousands.
- (C) Does not use gradients and scales badly with dimension.
- (D) PyTorch records operations at run time; it does not differentiate source code symbolically.

</details>

**Q2 (multiple — select all that apply).** Which computations in this chapter are differentiated end to end?

- (A) A variational energy of a neural wavefunction.
- (B) Eigenvalues of Bloch Hamiltonians with respect to hopping parameters.
- (C) Transmission through a stack of barriers via transfer matrices.
- (D) The output of a random-number generator with respect to its seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Sections 29.3–29.6.
- (B) Section 29.9.
- (C) Section 29.10.
- (D) Wrong: integer seeds are not differentiable inputs.

</details>

**Q3 (single).** In the "discretize-then-differentiate" approach to an ODE inverse problem, what is differentiated?

- (A) The continuous ODE symbolically.
- (B) The unrolled numerical integrator (e.g. every RK4 step), recorded by autograd.
- (C) A neural network that replaces the ODE.
- (D) Only the final time step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 29.10(b).

- (A) That would be "differentiate-then-discretize" (adjoint ODE).
- (C) The physics stays exact; no surrogate is used.
- (D) The final state depends on every step.

</details>

**Q4 (multiple — select all that apply).** Compared with a PINN for the same inverse problem, a differentiable solver:

- (A) Keeps the physics exact; only physical parameters are unknown.
- (B) Is usually better conditioned.
- (C) Needs memory for the graph of every step unless checkpointing or adjoints are used.
- (D) Never suffers from exploding gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: chaotic dynamics over long horizons can make gradients explode.

</details>

**Q5 (single).** Which family does a variational neural wavefunction belong to?

- (A) Differentiable models of observables.
- (B) Variational quantum methods: minimize $\langle\psi_\theta|\hat H|\psi_\theta\rangle/\langle\psi_\theta|\psi_\theta\rangle$.
- (C) Differentiable simulation of classical dynamics.
- (D) Supervised regression on labelled data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Tight-binding observables are the second family.
- (C) Simulation is the third family.
- (D) No labels: the Hamiltonian defines the objective.

</details>

**Q6 (single).** Which PyTorch function makes quantum optimal control differentiable in Exercise 29.13?

- (A) `torch.linalg.eigvalsh`.
- (B) `torch.linalg.matrix_exp`.
- (C) `torch.fft.fft`.
- (D) `torch.cdist`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The propagator is a product of $e^{-i\Delta tH_j}$.

- (A) Eigenvalues alone do not propagate states.
- (C, D) Not used there.

</details>

---

## Part B — Exact diagonalization and spin models (Q7–Q18)

**Q7 (single).** In the chapter's convention, what does `idx ^ (1 << i)` do to a basis-state index?

- (A) Measures spin $i$.
- (B) Flips spin $i$ (the action of $\sigma^x_i$ on basis states).
- (C) Multiplies the amplitude by $-1$.
- (D) Counts up spins.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** XOR toggles bit $i$.

- (A) Measurement is reading the bit.
- (C) That would be $\sigma^z$ on a down spin.
- (D) Counting uses popcount.

</details>

**Q8 (multiple — select all that apply).** For the TFIM $\hat H=-J\sum\sigma^z_i\sigma^z_{i+1}-h\sum\sigma^x_i$:

- (A) The quantum critical point is at $h=J$.
- (B) For $h<J$ the ground state is ferromagnetically ordered (in the thermodynamic limit).
- (C) For $h>J$ it is paramagnetic.
- (D) It cannot be solved exactly.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: Jordan–Wigner maps it to free fermions.

</details>

**Q9 (single).** For $N=10$, $h=1$, ED gave $E_0/N=-1.27849064$. The free-fermion formula with antiperiodic momenta gave:

- (A) A different value by 1%.
- (B) The same value to all printed digits.
- (C) A value only valid for $N\to\infty$.
- (D) A positive value.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) They agree exactly.
- (C) The finite-$N$ formula with the right momenta is exact for the ring.
- (D) The energy is negative.

</details>

**Q10 (single).** Why are the momenta $k=\pm\pi/N,\pm3\pi/N,\dots$ (antiperiodic) in the free-fermion formula for the ground state?

- (A) The ground state lies in the even-fermion-parity sector, where Jordan–Wigner fermions obey antiperiodic boundary conditions on a periodic spin chain.
- (B) A random choice.
- (C) Because $N$ is even.
- (D) Because $h=1$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) It follows from the boundary term of the Jordan–Wigner transformation.
- (C, D) Not the reason (the sector choice holds for any $N$ and $h$).

</details>

**Q11 (multiple — select all that apply).** The ED gaps were 0.0003 ($h=0.5$), 0.1574 ($h=1$), 2.0006 ($h=2$). Which interpretations are correct?

- (A) In the ordered phase the gap is the exponentially small splitting of the two symmetry-broken states.
- (B) At criticality the gap closes as $1/N$.
- (C) In the paramagnet the gap is about $2(h-J)$.
- (D) The gap is independent of $N$ at criticality.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it scales as $1/N$.

</details>

**Q12 (single).** How much memory does a dense float64 Hamiltonian of 18 spins need?

- (A) 8 MB.
- (B) 128 MB.
- (C) About 550 GB.
- (D) 1 GB.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $(2^{18})^2\times8$ bytes $=2^{39}$ bytes $\approx550$ GB. (Section 29.2 lists 8 MB at $N=10$ and 128 MB at $N=12$.)

- (A) $N=10$.
- (B) $N=12$.
- (D) $N\approx13.5$.

</details>

**Q13 (single).** In Exercise 29.1, why is the list of Kronecker factors reversed?

- (A) So that site 0 is the least significant bit, matching `idx >> i & 1`, because `torch.kron(A, B)`'s last factor acts on the least significant bit.
- (B) To make the Hamiltonian symmetric.
- (C) For speed.
- (D) It is not needed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Symmetry does not depend on the order.
- (C) No speed difference.
- (D) Without it the matrix elements for non-translation-invariant terms would be wrong.

</details>

**Q14 (multiple — select all that apply).** In the Heisenberg Hamiltonian $J\sum\mathbf{S}_i\cdot\mathbf{S}_{i+1}$ in the $S^z$ basis:

- (A) $S^z_iS^z_{i+1}$ is diagonal.
- (B) $\tfrac12(S^+_iS^-_{i+1}+S^-_iS^+_{i+1})$ flips antiparallel pairs.
- (C) The flip-flop matrix element is $+J/2$.
- (D) Total $S^z$ is conserved.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Diagonal in the computational basis.
- (B) Acts only on $\uparrow\downarrow$ or $\downarrow\uparrow$.
- (C) Positive off-diagonal elements: non-stoquastic.
- (D) The Hamiltonian commutes with $\sum S^z_i$; the chapter restricted to $S^z=0$.

</details>

**Q15 (single).** The Bethe-ansatz ground-state energy per site of the infinite antiferromagnetic Heisenberg chain is:

- (A) $-0.25J$.
- (B) $\tfrac14-\ln2\approx-0.4431J$.
- (C) $-0.5J$.
- (D) $-\ln2J$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The classical Néel energy.
- (C) Too low.
- (D) Missing the $\tfrac14$.

</details>

**Q16 (single).** The 10-site Heisenberg ring has $E_0/N=-0.45154$, lower than the infinite-chain value $-0.44315$. Why?

- (A) Finite-size effects on a small periodic ring.
- (B) ED is inaccurate.
- (C) The ring is frustrated.
- (D) Numerical noise.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) ED is exact.
- (C) An even ring is bipartite, not frustrated.
- (D) Not noise.

</details>

**Q17 (multiple — select all that apply).** How many states are in the $S^z=0$ sector?

- (A) 252 for $N=10$.
- (B) 70 for $N=8$.
- (C) $\binom{N}{N/2}$ in general.
- (D) $2^{N-1}$ in general.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: $2^9=512\ne252$.

</details>

**Q18 (single).** For $N\gtrsim16$, how should exact diagonalization be done?

- (A) Dense `eigvalsh` always.
- (B) Sparse matrices with Lanczos (e.g. `scipy.sparse.linalg.eigsh`) and symmetry sectors.
- (C) It is impossible.
- (D) Random sampling of eigenvalues.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Memory and $O(D^3)$ cost explode.
- (C) Lanczos reaches $N\approx40$ with symmetries.
- (D) Not a method.

</details>

---

## Part C — Neural quantum states and the RBM (Q19–Q30)

**Q19 (single).** The RBM log-amplitude after tracing out hidden units is:

- (A) $\log\psi=\mathbf{a}\cdot\mathbf{s}+\sum_j\log\cosh(b_j+\mathbf{W}_j\cdot\mathbf{s})$ (up to a constant).
- (B) $\log\psi=\sum_j\mathrm{ReLU}(\mathbf{W}_j\cdot\mathbf{s})$.
- (C) $\log\psi=\mathbf{s}^\top W\mathbf{s}$.
- (D) $\psi=\mathrm{softmax}(W\mathbf{s})$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\sum_{h=\pm1}e^{h\theta}=2\cosh\theta$ for each hidden unit.

- (B) Not an RBM.
- (C) A Jastrow-like pair form, not the RBM.
- (D) Softmax gives a probability vector over classes, not amplitudes.

</details>

**Q20 (multiple — select all that apply).** Why work with $\log\psi$ rather than $\psi$?

- (A) Amplitudes of many-body states span hundreds of orders of magnitude.
- (B) Ratios $\psi(\mathbf{s}')/\psi(\mathbf{s})$ become differences of logs.
- (C) Products over hidden units become sums.
- (D) $\log\psi$ is always real for complex networks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: for complex $\psi$, $\mathrm{Im}\log\psi$ is the phase.

</details>

**Q21 (single).** What does `torch.log(torch.cosh(torch.tensor(800.0, dtype=torch.float64)))` return?

- (A) 799.3069.
- (B) `inf`.
- (C) `nan`.
- (D) 800.0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\cosh800$ overflows float64 (max $\approx e^{709.8}$); Exercise 29.2 printed `inf`.

- (A) The stable formula's value.
- (C) Overflow gives `inf`, then `log(inf)=inf`.
- (D) Ignores the $-\log2$.

</details>

**Q22 (single).** The stable form of $\log\cosh x$ used in the chapter is:

- (A) $|x|+\log(1+e^{-2|x|})-\log2$.
- (B) $x^2/2$.
- (C) $\log(e^x+e^{-x})$.
- (D) $|x|$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Exact for all $x$, and uses `log1p` of a number in $(0,1]$.

- (B) Only the small-$x$ approximation.
- (C) Overflows for large $|x|$ and lacks $-\log2$.
- (D) Only the large-$x$ asymptote (up to $\log2$).

</details>

**Q23 (multiple — select all that apply).** Why may a *real* RBM (positive amplitudes) represent the TFIM ground state?

- (A) All off-diagonal matrix elements $-h$ are non-positive (a stoquastic Hamiltonian).
- (B) Perron–Frobenius guarantees a ground state with non-negative amplitudes.
- (C) The TFIM has no ground-state degeneracy for any $h$.
- (D) For such Hamiltonians quantum Monte Carlo has no sign problem either.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: in the ordered phase the ground state is quasi-degenerate (gap 0.0003 at $h=0.5$).

</details>

**Q24 (single).** For $N=10$ with $\alpha=1$, how many RBM parameters are there?

- (A) 100.
- (B) 110.
- (C) 120.
- (D) 1024.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $N+M+MN=10+10+100$.

- (A) Only the weights.
- (B) Misses one bias vector.
- (D) The Hilbert-space dimension.

</details>

**Q25 (multiple — select all that apply).** About `psi = torch.exp(logpsi - logpsi.max())` before computing the Rayleigh quotient:

- (A) It prevents overflow when exponentiating large log-amplitudes.
- (B) It does not change the variational energy, which is invariant to the overall scale of $\psi$.
- (C) It normalizes $\psi$ to unit norm.
- (D) Gradients of the scale-invariant quotient are unaffected by the shift.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) The largest amplitude becomes 1.
- (B) Numerator and denominator scale identically.
- (C) Wrong: the norm is not 1; the quotient divides by $\psi^\top\psi$.
- (D) The quotient's gradient with respect to the scale is zero.

</details>

**Q26 (multiple — select all that apply).** In Section 29.3 the RBM reached a relative energy error of $7.3\times10^{-5}$ and fidelity 0.999894. Which statements are correct?

- (A) The energy is an upper bound on $E_0$.
- (B) Fidelity is a more demanding measure than energy.
- (C) The error was largest at the start because the initial state is nearly the $\sigma^x$-polarized product state ($E/N\approx-1$).
- (D) A fidelity of 0.999894 means the energy must be exact.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the energy error is small but non-zero.

</details>

**Q27 (single).** Exact enumeration over all $2^N$ configurations is useful mainly because:

- (A) It scales to $N=100$.
- (B) It gives deterministic energies and gradients for debugging architectures and optimizers without Monte Carlo noise.
- (C) It avoids the need for a Hamiltonian.
- (D) It is required for SR.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is limited to $N\lesssim20$.
- (C) The Hamiltonian is still needed.
- (D) SR also works with samples.

</details>

**Q28 (multiple — select all that apply).** In Worked example 29.1 (TFIM across the transition), the RBM:

- (A) Matched $\langle m_z^2\rangle$ and $\langle\sigma^x\rangle$ to a few parts in $10^3$.
- (B) Had its largest relative energy error in the ordered phase ($h=0.5$).
- (C) Gave $\langle m_z\rangle\ne0$ in the finite chain.
- (D) Reproduced the decrease of $\langle m_z^2\rangle$ across $h=1$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: $\langle m_z\rangle=0$ by symmetry in a finite chain; that is why $\langle m_z^2\rangle$ is used.

</details>

**Q29 (single).** How is $\langle\sigma^x\rangle$ obtained in Worked example 29.1?

- (A) $-\langle\hat H_x\rangle/N$ with $\hat H_x=-\sum_i\sigma^x_i$, equivalently $-\frac1N\partial E/\partial h$ by Hellmann–Feynman.
- (B) From the diagonal of $H$.
- (C) From $\langle m_z^2\rangle$.
- (D) It cannot be computed from $\psi$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) $\sigma^x$ is off-diagonal in the $z$ basis.
- (C) Unrelated observables.
- (D) It is an ordinary expectation value.

</details>

**Q30 (single).** Why is the relative energy error of the RBM largest at $h=0.5$?

- (A) The true ground state is a cat-like superposition of two ferromagnetic states, which a small, nearly symmetric RBM represents less easily.
- (B) The Hamiltonian is not stoquastic there.
- (C) The gap is large.
- (D) ED is inaccurate there.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Stoquastic for all $h>0$.
- (C) The gap is tiny there.
- (D) ED is exact.

</details>

---

## Part D — Variational Monte Carlo (Q31–Q44)

**Q31 (single).** The local energy is defined as:

- (A) $E_\text{loc}(\mathbf{s})=\sum_{\mathbf{s}'}H_{\mathbf{s}\mathbf{s}'}\psi(\mathbf{s}')/\psi(\mathbf{s})$.
- (B) $\langle\psi|\hat H|\psi\rangle$.
- (C) $H_{\mathbf{s}\mathbf{s}}$ only.
- (D) $|\psi(\mathbf{s})|^2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) The total energy, an average of $E_\text{loc}$.
- (C) Misses off-diagonal terms.
- (D) The (unnormalized) Born weight.

</details>

**Q32 (multiple — select all that apply).** The zero-variance property says:

- (A) If $\psi$ is an exact eigenstate, $E_\text{loc}(\mathbf{s})=E$ for every $\mathbf{s}$.
- (B) The variance of $E_\text{loc}$ measures the distance to an eigenstate.
- (C) In Section 29.4 the spread of $E_\text{loc}/N$ fell from 0.224 to 0.027 during training.
- (D) The variance is zero for any state.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: only for eigenstates.

</details>

**Q33 (single).** For the TFIM, how many terms does the sum over $\mathbf{s}'$ in $E_\text{loc}$ have per sample?

- (A) $2^N$.
- (B) $N+1$ (the diagonal term and $N$ single spin flips).
- (C) $N^2$.
- (D) 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Only for a dense $H$; $\hat H$ is sparse.
- (C) Too many.
- (D) Misses the flips.

</details>

**Q34 (single).** What is the VMC gradient estimator (real parameters, real $\psi$)?

- (A) $\partial_kE=2\mathbb{E}_p[(E_\text{loc}-E)O_k]$ with $O_k=\partial_k\log\psi$.
- (B) $\partial_kE=\mathbb{E}_p[E_\text{loc}]$.
- (C) $\partial_kE=\mathbb{E}_p[O_k]$.
- (D) $\partial_kE=0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) That is the energy.
- (C) Missing the energy weighting.
- (D) Only at a stationary point.

</details>

**Q35 (multiple — select all that apply).** About the surrogate loss `loss = 2 * ((El - E_mean) * model(s)).mean()`:

- (A) Its gradient equals the VMC estimator when `El` is computed without gradient and samples come from $|\psi|^2$.
- (B) Its value is meaningless; only its gradient matters.
- (C) It is analogous to REINFORCE.
- (D) Gradients must flow through `El`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: letting gradients flow through $E_\text{loc}$ gives a different (biased) gradient.

</details>

**Q36 (single).** Why subtract the mean $\bar E$ in the surrogate?

- (A) It changes the expected gradient.
- (B) It is a baseline: it leaves the expected gradient unchanged (since $\mathbb{E}_p[O_k]\bar E$ is cancelled in the covariance form) and greatly reduces variance.
- (C) It normalizes $\psi$.
- (D) It is required for detailed balance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The covariance estimator is the correct gradient.
- (C, D) Unrelated.

</details>

**Q37 (multiple — select all that apply).** The Metropolis test is written `torch.rand(C).log() < logp_new - logp` with `logp = 2 * log psi`. Which statements are correct?

- (A) It accepts with probability $\min(1,|\psi(\mathbf{s}')/\psi(\mathbf{s})|^2)$.
- (B) Working in log space never overflows, even for astronomically large or small ratios.
- (C) It requires a normalized wavefunction.
- (D) It changes the stationary distribution compared with the test in linear space.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (C) Wrong: only ratios enter.
- (D) Wrong: the two tests are equivalent.

</details>

**Q38 (multiple — select all that apply).** Which statements about the batched Metropolis sampler are correct?

- (A) Hundreds of independent chains run in parallel as a batch.
- (B) The wavefunction need not be normalized.
- (C) One sweep is $N$ proposals per chain.
- (D) Samples from consecutive sweeps of the same chain are independent.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: they are autocorrelated.

</details>

**Q39 (single).** The VMC run for $N=20$ at $h=1$ ended at $E/N=-1.27272$ versus the exact $-1.27455$. The difference is dominated by:

- (A) Statistical noise.
- (B) The variational (bias) error of a not-yet-converged state after 300 steps.
- (C) A bug.
- (D) Float32 round-off.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The naive error bar was only 0.00018, much smaller than the 0.0018 gap.

- (A) Too small to explain it.
- (C) No bug: the energy is above the exact one, as variationally expected.
- (D) float64 was used.

</details>

**Q40 (multiple — select all that apply).** Why is the quoted VMC error bar of 0.00018 "naive"?

- (A) It ignores correlations between successive iterations.
- (B) It ignores the residual optimization drift.
- (C) It uses the standard deviation of means over the last 50 iterations divided by $\sqrt{50}$.
- (D) It overestimates the error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: neglected correlations usually make it an underestimate.

</details>

**Q41 (single).** Why is the free-fermion formula valuable for testing VMC at $N=20$?

- (A) ED is impossible at $N=20$.
- (B) It gives the exact ground-state energy of a system whose Hilbert space ($2^{20}\approx10^6$) is too large for dense ED in a light block.
- (C) VMC is exact at $N=20$.
- (D) It is approximate but fast.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sparse ED is possible, just not cheap in a course block.
- (C) VMC is variational.
- (D) It is exact.

</details>

**Q42 (single).** How does the code evaluate $\log\psi$ at all single-flip neighbours of all samples efficiently?

- (A) A Python loop over samples.
- (B) Build a `(C, N, N)` tensor of flipped configurations and evaluate it in one batched forward pass.
- (C) Use `torch.autograd`.
- (D) It does not; it uses only diagonal terms.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Slow.
- (C) Not needed for amplitudes.
- (D) Off-diagonal terms are essential.

</details>

**Q43 (multiple — select all that apply).** Remedies for single-flip Metropolis trapping in ordered phases:

- (A) Global moves (flip all spins, a symmetry of the TFIM).
- (B) Symmetric ansätze.
- (C) Autoregressive models with exact independent sampling.
- (D) Smaller learning rates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the learning rate does not affect the sampler's ergodicity.

</details>

**Q44 (single).** In Exercise 29.6 the sampler matched the exact Born distribution with total variation distance 0.015, but with larger random weights it exceeded 0.1. Why?

- (A) A rugged, multimodal distribution traps single-flip chains.
- (B) Larger weights violate detailed balance.
- (C) A bug in `bincount`.
- (D) Too many chains.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Detailed balance holds for any weights; mixing is slow.
- (C) No bug.
- (D) More chains reduce noise, not bias.

</details>

---

## Part E — Stochastic reconfiguration (Q45–Q52)

**Q45 (single).** The SR update is:

- (A) $\theta\leftarrow\theta-\eta F$.
- (B) $\theta\leftarrow\theta-\eta(S+\lambda I)^{-1}F$ with the quantum geometric tensor $S$.
- (C) $\theta\leftarrow\theta-\eta S F$.
- (D) $\theta\leftarrow S^{-1}\theta$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Plain gradient descent.
- (C) Multiplies instead of solving.
- (D) Not an update rule.

</details>

**Q46 (multiple — select all that apply).** Interpretations of SR:

- (A) Natural gradient with the Fubini–Study metric.
- (B) Projected imaginary-time evolution $e^{-\tau\hat H}$ on the variational manifold.
- (C) A second-order Newton method using the Hessian of $E$.
- (D) Introduced for quantum Monte Carlo by Sorella (1998).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: $S$ is a metric (covariance of $O_k$), not the Hessian of the energy.

</details>

**Q47 (single).** $S_{kl}=\mathbb{E}[O_kO_l]-\mathbb{E}[O_k]\mathbb{E}[O_l]$ (real case) is:

- (A) The covariance matrix of the log-derivatives under $|\psi|^2$.
- (B) The Hessian of $\log\psi$.
- (C) Always diagonal.
- (D) Always invertible.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Different object.
- (C) Generally dense.
- (D) Often singular — hence the diagonal shift $\lambda$.

</details>

**Q48 (single).** Which `torch.func` expression gives the per-sample Jacobian of $\log\psi$ with respect to the parameters?

- (A) `vmap(jacrev(logpsi_one), in_dims=(None, 0))(params, S)` with `functional_call`.
- (B) `torch.autograd.grad(model(S).sum(), model.parameters())`.
- (C) `model.parameters().grad`.
- (D) `hessian(model)(S)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Gives the gradient of the *sum*, not per-sample rows.
- (C) Not an API.
- (D) Second derivatives with respect to inputs.

</details>

**Q49 (multiple — select all that apply).** In Section 29.5, after 150 iterations on the critical TFIM ($N=10$):

- (A) Adam reached a relative error of about $2.2\times10^{-3}$.
- (B) SR reached about $3.6\times10^{-5}$.
- (C) SR was ahead by about two orders of magnitude at equal iteration count.
- (D) Each SR step was cheaper than an Adam step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: SR needs per-sample Jacobians and a $P\times P$ linear solve.

</details>

**Q50 (multiple — select all that apply).** Why add a diagonal shift $\lambda I$ to $S$ in SR?

- (A) $S$ is often singular or ill-conditioned (redundant parameters, finite samples).
- (B) It interpolates between natural gradient ($\lambda\to0$) and plain gradient descent (large $\lambda$, with step $\eta/\lambda$).
- (C) It changes the variational energy.
- (D) `torch.linalg.solve` requires it for every matrix.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (C) Wrong: it only changes the update direction.
- (D) Wrong: `solve` works for any non-singular matrix.

</details>

**Q51 (multiple — select all that apply).** How do large-scale NQS codes make SR affordable?

- (A) Iterative linear solvers (conjugate gradient) using matrix-free products.
- (B) "MinSR", solving in sample space when the number of samples is much smaller than the number of parameters.
- (C) Kernel tricks.
- (D) Dropping the force vector $F$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: $F$ is the gradient information.

</details>

**Q52 (single).** In the SR code, why are parameters updated inside `torch.no_grad()`?

- (A) In-place updates of leaf tensors that require grad must not be recorded by autograd.
- (B) To speed up `functional_call`.
- (C) Because `solve` returns detached tensors.
- (D) It is optional.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** PyTorch forbids in-place modification of a leaf requiring grad outside `no_grad`.

- (B) Unrelated.
- (C) Not the reason.
- (D) Without it an error is raised.

</details>

---

## Part F — The sign problem (Q53–Q62)

**Q53 (single).** The best *positive* RBM for the Heisenberg ring reached exactly $E/N=-0.25$. What state is that?

- (A) The exact ground state.
- (B) The classical Néel energy $-\tfrac14$ per bond: without signs, quantum fluctuations that lower the energy cannot be represented.
- (C) The ferromagnetic state.
- (D) A numerical error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Exact is $-0.45154$.
- (C) The ferromagnet has $+\tfrac14$ per bond.
- (D) The value is exactly $-1/4$, a physical limit.

</details>

**Q54 (multiple — select all that apply).** Marshall's sign rule for a bipartite lattice:

- (A) $\psi_0(\mathbf{s})=(-1)^{N^B_\uparrow(\mathbf{s})}|\psi_0(\mathbf{s})|$.
- (B) Equivalent to a $\pi$ rotation about $z$ of every other spin, which makes the Hamiltonian stoquastic.
- (C) Holds for frustrated lattices such as the triangular lattice.
- (D) Was verified on the 8-site ring in Exercise 29.7.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: frustrated lattices are not bipartite; there is no such rule.

</details>

**Q55 (single).** With the Marshall sign, the RBM reached:

- (A) $-0.25$.
- (B) $-0.45152$, a relative error of $5.8\times10^{-5}$.
- (C) $-0.44315$.
- (D) $-0.5$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Positive RBM.
- (C) Bethe ansatz for $N\to\infty$.
- (D) Below the exact energy, impossible variationally.

</details>

**Q56 (single).** How is the Marshall sign added to a real log-amplitude in the code?

- (A) `logpsi + torch.log(sign.to(torch.complex128))`, using $\log(-1)=i\pi$.
- (B) Multiplying `logpsi` by the sign.
- (C) Taking the absolute value.
- (D) Adding the sign as a real number.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** A sign becomes a phase $0$ or $\pi$.

- (B) Would flip the sign of the log, changing magnitudes.
- (C) Removes the sign.
- (D) Adds $\pm1$ to the log-magnitude.

</details>

**Q57 (multiple — select all that apply).** About the complex RBM of Section 29.6:

- (A) Its parameters are complex; $\mathrm{Im}\log\psi$ is the phase.
- (B) PyTorch optimizers handle complex parameters; autograd uses Wirtinger calculus.
- (C) With purely real initial parameters it stayed on the real manifold at $E/N=-0.25$.
- (D) With random real and imaginary initialization it reached $-0.44996$ (error $3.5\times10^{-3}$).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Definition of the ansatz.
- (B) No special handling was needed.
- (C) The first version of the block did exactly this: imaginary gradients vanish at the symmetric real point.
- (D) The printed result.

</details>

**Q58 (single).** Why is the energy $\mathrm{Re}\langle\psi|\hat H|\psi\rangle/\langle\psi|\psi\rangle$ a valid loss for complex parameters?

- (A) It is real-valued; PyTorch computes gradients of real losses with respect to complex parameters (conjugate Wirtinger derivative), which Adam can use.
- (B) Complex losses are always allowed.
- (C) The imaginary part is the gradient.
- (D) It is not valid.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) `backward` on a complex scalar requires explicit `grad_outputs`; losses should be real.
- (C) No.
- (D) It is valid.

</details>

**Q59 (single).** Restricting to the $S^z=0$ sector for the Heisenberg ring:

- (A) Reduces the space from 1024 to 252 states and contains the ground state for even $N$.
- (B) Changes the ground-state energy.
- (C) Is only valid for the TFIM.
- (D) Increases the cost.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $[\hat H,S^z_\text{tot}]=0$.

- (B) Same energy.
- (C) The TFIM does not conserve $S^z$.
- (D) Reduces it.

</details>

**Q60 (multiple — select all that apply).** Which Hamiltonians are stoquastic in the $\sigma^z$ basis?

- (A) TFIM with $J,h>0$.
- (B) The ferromagnetic Heisenberg model ($J<0$).
- (C) The antiferromagnetic Heisenberg chain before the Marshall rotation.
- (D) The antiferromagnetic Heisenberg chain after rotating every other spin by $\pi$ about $z$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: flip-flop elements are $+J/2>0$.

</details>

**Q61 (single).** Which modern architectures provide exact independent samples without Markov chains?

- (A) RBMs.
- (B) Autoregressive NQS (masked networks or transformers outputting $p(s_i|s_{<i})$).
- (C) Jastrow factors.
- (D) Any network with tanh.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, C, D) Need Metropolis sampling.

</details>

**Q62 (multiple — select all that apply).** For fermions in continuous space, neural wavefunctions such as FermiNet and PauliNet:

- (A) Use determinants of neural orbitals to enforce antisymmetry.
- (B) Are optimized by VMC.
- (C) Work on a lattice of spins only.
- (D) Are among the research frontiers listed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: they operate on continuous electron coordinates.

</details>

---

## Part G — Differentiable tight-binding (Q63–Q72)

**Q63 (single).** For graphene with nearest-neighbour hopping $t$, the bands at $\Gamma$, $M$ and $K$ are:

- (A) $\pm3t$, $\pm t$, $0$.
- (B) $\pm t$, $\pm3t$, $0$.
- (C) $0$, $\pm t$, $\pm3t$.
- (D) $\pm2t$ everywhere.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $|f(\Gamma)|=3$, $|f(M)|=1$, $f(K)=0$.

- (B, C) Swapped.
- (D) Not the honeycomb dispersion.

</details>

**Q64 (multiple — select all that apply).** In the Haldane model with $t_2=0.1$, $\phi=\pi/2$:

- (A) With $M=0$ the gaps at $K$ and $K'$ are both $2\cdot3\sqrt3t_2\approx1.0392$.
- (B) With $M=0.2$ the gaps are $0.6392$ at $K$ and $1.4392$ at $K'$.
- (C) A sublattice mass alone ($t_2=0$) opens equal gaps $2M$.
- (D) The model preserves time-reversal symmetry for $\phi=\pi/2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: complex NNN hoppings with $\phi\ne0,\pi$ break time-reversal symmetry.

</details>

**Q65 (single).** The Haldane model is a Chern insulator when:

- (A) $|M|>3\sqrt3t_2|\sin\phi|$.
- (B) $|M|<3\sqrt3t_2|\sin\phi|$: the Dirac masses at $K$ and $K'$ have opposite signs.
- (C) $M=0$ only.
- (D) $\phi=0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Trivial region.
- (C) Too restrictive.
- (D) Time-reversal symmetric; gapless at $M=0$ and trivial otherwise.

</details>

**Q66 (multiple — select all that apply).** The Bloch Hamiltonian was built out of place with `torch.stack` instead of assigning into a preallocated `H[..., 0, 1]`. Which statements are correct?

- (A) In-place writes into a non-batched buffer fail under `torch.vmap` ("inplace arithmetic ... is not possible").
- (B) Index assignment is still differentiable with ordinary autograd (no `vmap`).
- (C) The out-of-place version works with `vmap(jacrev(...))`.
- (D) `torch.stack` is the only way to create complex tensors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: complex tensors can be created in many ways.

</details>

**Q67 (multiple — select all that apply).** About `torch.linalg.eigvalsh` in TB calculations:

- (A) It accepts batches of Hermitian matrices `(..., n, n)`.
- (B) It returns sorted real eigenvalues.
- (C) It is differentiable, with Hellmann–Feynman gradients.
- (D) It returns eigenvectors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: use `eigh` for eigenvectors.

</details>

**Q68 (single).** The Fermi velocity of graphene from autograd at $q=10^{-4}$ from $K$ was 4.05 for $t=2.7$, $a=1$. This equals:

- (A) $3ta/2$.
- (B) $ta$.
- (C) $\sqrt3ta$.
- (D) $2ta$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $1.5\times2.7=4.05$.

- (B) 2.7.
- (C) 4.68.
- (D) 5.4.

</details>

**Q69 (single).** Why evaluate the slope at $q=10^{-4}$ rather than exactly at $K$?

- (A) $|f|$ is not differentiable at the cone apex; autograd of `abs` at 0 gives only a subgradient.
- (B) $K$ is outside the Brillouin zone.
- (C) To avoid float32 errors.
- (D) No reason.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) $K$ is a zone corner.
- (C) float64 was used.
- (D) There is a reason.

</details>

**Q70 (multiple — select all that apply).** About dtypes when assembling $H(\mathbf{k})$ with complex hoppings:

- (A) The Hamiltonian must be complex (`complex128` for float64 precision).
- (B) `torch.stack([real_float64, complex128])` promotes the result to `complex128`.
- (C) `torch.stack` raises an error for mixed real and complex inputs.
- (D) `eigvalsh` returns real eigenvalues even for complex Hermitian input.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Complex hoppings (and $e^{i\mathbf{k}\cdot\boldsymbol\delta}$) make $H$ complex.
- (B) PyTorch 2.x applies type promotion in `stack` (we checked); the chapter still casts explicitly for clarity.
- (C) Wrong: no error, the result is promoted.
- (D) Hermitian matrices have real eigenvalues; the output dtype is float64.

</details>

**Q71 (single).** The Haldane identity term $2t_2\cos\phi\sum_i\cos(\mathbf{k}\cdot\mathbf{b}_i)\mathbb{1}$:

- (A) Shifts both bands equally at each $\mathbf{k}$ without changing the eigenvectors, so it cannot change the Chern number.
- (B) Determines the Chern number.
- (C) Breaks inversion symmetry.
- (D) Is the sublattice mass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** It was dropped in Worked example 29.2.

- (B) The $\sigma_z$ terms determine it.
- (C) It is proportional to the identity.
- (D) The mass is $M\sigma_z$.

</details>

**Q72 (single).** In graphene's Bloch Hamiltonian, which sum encodes the nearest-neighbour hopping?

- (A) $f(\mathbf{k})=\sum_{j=1}^3e^{i\mathbf{k}\cdot\boldsymbol\delta_j}$ over A→B vectors.
- (B) $\sum_i\cos(\mathbf{k}\cdot\mathbf{b}_i)$.
- (C) $e^{i\mathbf{k}\cdot\mathbf{a}_1}$ only.
- (D) $|\mathbf{k}|^2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Next-nearest neighbours.
- (C) Incomplete.
- (D) A continuum approximation, not TB.

</details>

---

## Part H — Berry curvature and Chern numbers (Q73–Q84)

**Q73 (single).** The Chern number of band $n$ is:

- (A) $C_n=\frac1{2\pi}\int_\text{BZ}\Omega_n\,d^2k$, an integer.
- (B) The number of bands below the Fermi level.
- (C) The Berry phase along a single straight line in $k$-space.
- (D) $\int E_n\,d^2k$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Band counting is unrelated to topology.
- (C) A 1D Berry phase (Zak phase) is a different invariant.
- (D) An energy integral.

</details>

**Q74 (multiple — select all that apply).** About the Kubo (sum-over-states) formula for $\Omega_n$:

- (A) It needs velocity operators $\partial_{k_\alpha}H$, which autograd provides.
- (B) It is gauge invariant and local in $\mathbf{k}$.
- (C) It has energy denominators $(E_n-E_m)^2$ that diverge at degeneracies.
- (D) It requires fixing the phase of every eigenvector.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: each matrix element pair $\langle n|\cdot|m\rangle\langle m|\cdot|n\rangle$ is gauge invariant.

</details>

**Q75 (single).** Why does the code differentiate `torch.view_as_real(H)` with `jacrev`?

- (A) `jacrev` needs real outputs; the complex derivative is reassembled from real and imaginary parts.
- (B) `view_as_real` makes $H$ Hermitian.
- (C) To save memory.
- (D) Because $H$ is real.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) It only reinterprets storage.
- (C) Not the reason.
- (D) $H$ is complex.

</details>

**Q76 (multiple — select all that apply).** In the Fukui–Hatsugai–Suzuki method:

- (A) Link variables $U_\mu=\langle u(\mathbf{k})|u(\mathbf{k}+\hat\mu)\rangle/|\cdot|$ are formed on a grid.
- (B) The plaquette flux is the principal argument of the product of four links, in $(-\pi,\pi]$.
- (C) No gauge fixing is needed because every eigenvector phase cancels around a closed plaquette.
- (D) The sum is an integer only on very fine grids.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it is an integer on coarse grids as long as no plaquette carries flux larger than $\pi$ (24×24 sufficed).

</details>

**Q77 (single).** With $t_2=0.1$, $\phi=\pi/2$, the Haldane Chern number changed between $M=0.5$ and $M=0.55$. The transition is at:

- (A) $M=0.1$.
- (B) $M=3\sqrt3t_2\approx0.520$.
- (C) $M=1$.
- (D) $M=0.55$ exactly.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The gap at $K$ closes there.

- (A, C) Wrong scale.
- (D) Only a grid point beyond the transition.

</details>

**Q78 (single).** The Berry curvature at $K$ was $-4.167$. Which formula reproduces it?

- (A) Massive Dirac: $\Omega(K)=-v^2/(2m^2)$ with $v=3t/2$ and $m=3\sqrt3t_2$.
- (B) $\Omega=1/m$.
- (C) $\Omega=v/m$.
- (D) $\Omega=0$ for a Chern insulator.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $-2.25/(2\times0.27)=-4.167$.

- (B, C) Wrong dimensions or values.
- (D) Curvature is maximal near $K$.

</details>

**Q79 (multiple — select all that apply).** Why did the Kubo integral need a $90\times90$ grid while FHS worked with $24\times24$?

- (A) The curvature is sharply peaked near $K$ and the integral must resolve the peak.
- (B) FHS sums plaquette fluxes that are exactly quantized in total.
- (C) The Kubo formula is wrong on coarse grids.
- (D) A midpoint grid was used for the Kubo integral.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: the formula is exact at each $\mathbf{k}$; only the quadrature is coarse.

</details>

**Q80 (single).** The sign of the computed Chern number depends on:

- (A) Nothing; it is unique.
- (B) Conventions: the sign of $\phi$, orientation of $\mathbf{b}_i$, which band; physical statements concern $|C|$ and changes across transitions.
- (C) The random seed.
- (D) The grid size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Conventions matter.
- (C) The calculation is deterministic.
- (D) Not as long as the grid is adequate.

</details>

**Q81 (multiple — select all that apply).** In Worked example 29.2 (Haldane phase diagram):

- (A) $C=\pm1$ inside $|M|<3\sqrt3t_2|\sin\phi|$, with the sign set by the sign of $\phi$.
- (B) At $\phi=\pm\pi/2$ the topological region extends to $|M/t_2|=4$ but not 6.
- (C) $\phi=0,\pi$ were excluded because the model is gapless at $M=0$ there.
- (D) $C=2$ appears for large $|M|$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: large $|M|$ is trivial ($C=0$).

</details>

**Q82 (single).** The Berry phase of a spin-1/2 transported around a cone of opening angle $\theta$ is:

- (A) $-\pi(1-\cos\theta)$, minus half the solid angle (mod $2\pi$).
- (B) $\theta$.
- (C) $2\pi$.
- (D) 0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Exercise 29.8: $-0.42084$ at $\theta=\pi/6$ versus $-0.42089$.

- (B, C, D) Wrong.

</details>

**Q83 (multiple — select all that apply).** For the Qi–Wu–Zhang model $H=\sin k_x\sigma_x+\sin k_y\sigma_y+(m+\cos k_x+\cos k_y)\sigma_z$:

- (A) The gap closes at $m=0$ and $m=\pm2$.
- (B) $C=0$ for $|m|>2$.
- (C) $|C|=1$ for $0<|m|<2$, with opposite signs for $m<0$ and $m>0$.
- (D) $C$ is independent of $m$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong.

</details>

**Q84 (single).** The SSH Zak phase is $\pi$ in which regime?

- (A) $v>w$ (intra-cell hopping stronger).
- (B) $v<w$ (inter-cell hopping stronger), the topological phase with end states.
- (C) Only at $v=w$.
- (D) Never.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 29.10.

- (A) Trivial, Zak phase 0.
- (C) Gapless; undefined.
- (D) Wrong.

</details>

---

## Part I — Fitting TB models and gradients through eigensolvers (Q85–Q92)

**Q85 (single).** In Section 29.9, fitting four hopping parameters to noisy graphene bands converged to an RMS band error of 5.0 meV. Why not lower?

- (A) The target bands contain 5 meV of noise; the fit reached the noise floor.
- (B) Adam cannot go lower.
- (C) A bug.
- (D) The eigensolver is inaccurate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Parameters converged to `[2.7, 0.1999, 0.2501, 0.0997]`.

- (B, C, D) No.

</details>

**Q86 (multiple — select all that apply).** Identifiability issues when fitting TB models to eigenvalues:

- (A) The gauge $c_B\to-c_B$ maps $(t_1,t_3)\to(-t_1,-t_3)$ with identical bands.
- (B) Eigenvalues alone can admit unphysical models when bands entangle.
- (C) Orbital character (eigenvector information) helps, via gauge-invariant quantities such as projectors.
- (D) Every parameter is always uniquely determined by bands along one path.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong.

</details>

**Q87 (single).** Eigenvalue gradients from `eigvalsh` are given by:

- (A) Hellmann–Feynman: $\partial E_n/\partial\lambda=\langle n|\partial H/\partial\lambda|n\rangle$.
- (B) Finite differences internally.
- (C) Second-order perturbation theory.
- (D) Random estimates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Exercise 29.5 matched all six to six digits.

- (B, C, D) No.

</details>

**Q88 (multiple — select all that apply).** For $H=x\sigma_z+y\sigma_x$ at $x=y=10^{-6}$ (gap $2.8\times10^{-6}$):

- (A) The eigenvalue gradient stayed well behaved (`[0.7071, 0.7071]`).
- (B) The derivative of an eigenvector observable was about $1.8\times10^5$.
- (C) The blow-up comes from factors $1/(E_n-E_m)$ in eigenvector derivatives.
- (D) The blow-up is caused by float32 overflow.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: float64 was used; the large value is mathematically correct.

</details>

**Q89 (multiple — select all that apply).** At the exact degeneracy $x=y=0$:

- (A) The eigenvalue gradient was an arbitrary subgradient (`[-1.0, 0.0]`).
- (B) The eigenvector-observable gradient was `nan`.
- (C) No error was raised.
- (D) The eigenvector gradient was exactly zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it was NaN.

</details>

**Q90 (single).** What happens when you backpropagate `V[1, 0].imag` from `torch.linalg.eigh` of a complex Hermitian matrix?

- (A) A normal gradient.
- (B) `RuntimeError: linalg_eigh_backward: The eigenvectors in the complex case are specified up to multiplication by e^{i phi}...`
- (C) A warning only.
- (D) Zero gradient.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The loss depends on an arbitrary phase, so PyTorch refuses.

- (A, C, D) Not what PyTorch does.

</details>

**Q91 (multiple — select all that apply).** Gauge-invariant objectives safe to differentiate:

- (A) Eigenvalues.
- (B) Projectors $|u\rangle\langle u|$.
- (C) Wilson loops / Berry phases of closed loops.
- (D) The real part of the first component of an eigenvector.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it depends on the arbitrary phase.

</details>

**Q92 (single).** In the TB fitting printout, why were the parameters at "it 0" already `[2.02, 0.02, 0.02, 0.02]` instead of the initial `[2.0, 0, 0, 0]`?

- (A) The print happens after the first Adam step, whose size is about the learning rate 0.02 per parameter.
- (B) Initialization noise.
- (C) A bug.
- (D) Rounding.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Adam's first step has magnitude close to the learning rate.

- (B) No noise was added to the parameters.
- (C, D) No.

</details>

---

## Part J — Differentiable simulation and inverse design (Q93–Q100)

**Q93 (single).** For identical leads, the transmission through a stack described by the transfer matrix $M$ (mapping outgoing amplitudes to incoming ones) is:

- (A) $T=1/|M_{11}|^2$.
- (B) $T=|M_{12}|^2$.
- (C) $T=\det M$.
- (D) $T=\mathrm{tr}M$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** With no incoming wave from the right, $A_\text{in}=M_{11}A_\text{out}$.

- (B, C, D) Not the transmission.

</details>

**Q94 (multiple — select all that apply).** About $k_j=\sqrt{E-V_j}$ computed with `torch.sqrt` of a complex tensor:

- (A) For $E<V_j$ the principal branch gives $k=i\kappa$ with $\kappa>0$ (evanescent waves).
- (B) It is differentiable.
- (C) It requires a manual branch choice.
- (D) The single-barrier transmission matched the textbook formula (0.629290).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: the principal branch does the right thing automatically.

</details>

**Q95 (single).** The band-pass filter design ended with average transmission 0.969 in the pass band and 0.053 in the stop bands. Why were barrier heights parameterized as $1.5\,\mathrm{sigmoid}(\text{raw})$?

- (A) To constrain them to the physical range $[0,1.5]$ while keeping the optimization unconstrained.
- (B) Because negative barriers are impossible to simulate.
- (C) To speed up the solve.
- (D) To make $T$ linear.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Wells are simulable; the constraint is a design choice.
- (C, D) No.

</details>

**Q96 (multiple — select all that apply).** In the resonant-tunnelling example, the well width $w$:

- (A) Enters the interface positions of the transfer matrix, so gradients flow through geometry.
- (B) Was optimized to 2.6234 to place the resonance at $E=0.40$ with $T=1$.
- (C) Must be an integer.
- (D) Gives a resonance below the finite-square-well estimate (0.428) because the barriers have finite width.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: it is a continuous parameter.

</details>

**Q97 (single).** Why maximize $\log T(E^\star)$ instead of $T(E^\star)$?

- (A) $\log T$ has large gradients far from resonance where $T$ is tiny.
- (B) $T$ is not differentiable.
- (C) $\log T$ is bounded.
- (D) It is required by Adam.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) $T$ is differentiable.
- (C) $\log T\le0$ but unbounded below; boundedness is not the reason.
- (D) No.

</details>

**Q98 (multiple — select all that apply).** In the pendulum inverse problem (Section 29.10b):

- (A) Gradients were obtained by backpropagating through 120 RK4 steps.
- (B) $\omega^2$ and $\gamma$ converged to 4.0016 and 0.3007.
- (C) The final loss approached the noise variance $4\times10^{-4}$.
- (D) The parameters were constrained positive through $\exp$ of log-parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) `simulate` unrolls RK4.
- (B) Printed values.
- (C) Final loss `4.15e-04`.
- (D) `log_w2.exp()`, `log_g.exp()`.

</details>

**Q99 (single).** What does the adjoint sensitivity method offer for long integrations?

- (A) Gradients with $O(1)$ memory in the number of time steps, by integrating an auxiliary ODE backwards.
- (B) Exact gradients without any extra computation.
- (C) Faster forward passes.
- (D) Immunity to chaos.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) It costs a backward integration.
- (C) The forward pass is unchanged.
- (D) Chaotic sensitivity remains.

</details>

**Q100 (multiple — select all that apply).** In the GRAPE-style control exercise:

- (A) The final state is $\prod_je^{-i\Delta tH_j}|0\rangle$ computed with `torch.linalg.matrix_exp`.
- (B) The fidelity reached about 0.999997.
- (C) The pulse area differed from $\pi/2$ because the detuning tilts the rotation axis.
- (D) The negative sign of the pulse area makes the solution wrong.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the sign of the field only changes an unobservable phase of the target.

</details>

---

## Score guide

| Score | Level |
|---|---|
| 90–100 | Mastery: you can build and validate NQS, topological TB calculations and differentiable simulations. |
| 75–89 | Solid: revisit the sections behind your mistakes. |
| 60–74 | Working knowledge: redo the worked examples and ★★ exercises. |
| below 60 | Re-read the chapter and retake the quiz later. |

Back to [Chapter 29](../chapters/29-quantum-differentiable-physics.md).
