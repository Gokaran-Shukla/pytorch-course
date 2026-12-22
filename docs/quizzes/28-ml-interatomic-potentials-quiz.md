# Chapter 28 quiz — Machine-learned interatomic potentials

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 28](../chapters/28-ml-interatomic-potentials.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options — select all that apply. Answer before opening the explanation; every explanation discusses each option. Numbers quoted come from the chapter's code run with PyTorch 2.x on a CPU, in Lennard-Jones reduced units.

---

## Part A — The potential-energy surface and physical requirements (Q1–Q10)

**Q1 (single).** In the Born–Oppenheimer approximation, the potential-energy surface is:

- (A) The kinetic energy of the nuclei as a function of their velocities.
- (B) The electronic ground-state energy as a function of nuclear positions and species.
- (C) The free energy at finite temperature.
- (D) The energy of the electrons in an external field only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Nuclei move on $E(\mathbf{r}_1,\dots,\mathbf{r}_N;Z_1,\dots,Z_N)$.

- (A) Kinetic energy is separate from the PES.
- (C) Free energies include entropy; the PES is a zero-temperature electronic energy.
- (D) The PES includes nuclear–nuclear repulsion and depends on nuclear positions.

</details>

**Q2 (multiple — select all that apply).** Which quantities are derivatives of the energy that autograd can provide?

- (A) Forces $\mathbf{F}_i=-\partial E/\partial\mathbf{r}_i$.
- (B) Stress $\sigma=V^{-1}\partial E/\partial\varepsilon$.
- (C) The Hessian (force constants) for phonons.
- (D) The temperature of an MD run.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) One reverse pass.
- (B) Strain derivative (Section 28.3).
- (C) Second derivatives, e.g. `jacrev(jacrev(...))`.
- (D) Wrong: temperature is a statistical property of velocities, not a derivative of $E$.

</details>

**Q3 (multiple — select all that apply).** Which symmetries must a model of $E$ satisfy exactly?

- (A) Translation invariance.
- (B) Rotation and reflection invariance.
- (C) Permutation invariance among atoms of the same species.
- (D) Invariance under exchanging atoms of different species.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: swapping a carbon and an oxygen changes the system.

</details>

**Q4 (single).** What does locality mean for an MLIP?

- (A) $E$ depends only on the nearest neighbour of each atom.
- (B) $E=\sum_iE_i$ with each $E_i$ depending only on atoms within a cutoff $r_c$ (or within $Tr_c$ after $T$ message-passing layers).
- (C) The model runs on one CPU.
- (D) Long-range electrostatics are included exactly.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Too restrictive; typically dozens of neighbours.
- (C) Unrelated.
- (D) The opposite: locality excludes long-range terms, which must be added explicitly.

</details>

**Q5 (single).** Why must activations in an MLIP be smooth (SiLU, tanh) rather than ReLU?

- (A) ReLU is slower.
- (B) Forces are derivatives of $E$; ReLU makes forces piecewise constant and force constants zero.
- (C) ReLU cannot be used with float64.
- (D) Smooth activations make the model linear.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Speed is not the issue.
- (C) ReLU works in any dtype.
- (D) They remain nonlinear.

</details>

**Q6 (single).** Why are MD forces from `-torch.autograd.grad(E, pos)` guaranteed to conserve energy (up to integrator error)?

- (A) Because autograd is fast.
- (B) Because they are exactly the gradient of a scalar energy, i.e. a conservative force field.
- (C) Because the network is trained on forces.
- (D) Because of the cutoff function.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 28.9: the learned potential conserved its own energy as well as the reference.

- (A) Speed is irrelevant.
- (C) Direct force-prediction models (forces as outputs) are not conservative even if trained on forces.
- (D) The cutoff provides smoothness, not conservativeness.

</details>

**Q7 (multiple — select all that apply).** Extensivity of $E=\sum_iE_i$ means:

- (A) Two far-apart copies of a system have twice the energy.
- (B) The model can be applied to systems larger than those in training.
- (C) Energies per atom must be constant.
- (D) Total energies scale linearly with system size for homogeneous systems.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: per-atom energies depend on environments.

</details>

**Q8 (single).** In Lennard-Jones reduced units for argon, $\varepsilon/k_B\approx120$ K and $\sigma\approx3.4$ Å. A force of $1\,\varepsilon/\sigma$ is roughly:

- (A) 3 meV/Å.
- (B) 30 meV/Å.
- (C) 0.3 eV/Å.
- (D) 3 eV/Å.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\varepsilon\approx10.3$ meV, so $10.3/3.4\approx3.0$ meV/Å.

- (B, C, D) Off by one or more orders of magnitude.

</details>

**Q9 (multiple — select all that apply).** Training on forces requires:

- (A) `create_graph=True` when computing predicted forces.
- (B) A second-order (double) backward pass in `loss.backward()`.
- (C) Detaching the predicted forces.
- (D) More memory than energy-only training.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: detached forces give no weight gradient (Exercise 28.9).

</details>

**Q10 (single).** Why does DFT not suffice for long MD of large systems?

- (A) DFT forces are not conservative.
- (B) Its cost grows roughly as $O(N^3)$ in the number of electrons, limiting it to hundreds of atoms and picoseconds.
- (C) DFT cannot compute forces.
- (D) DFT has no periodic boundary conditions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, C, D) DFT computes conservative Hellmann–Feynman forces and supports periodic cells.

</details>

---

## Part B — Reference data and sampling (Q11–Q20)

**Q11 (single).** Where is the Lennard-Jones pair minimum and what is its depth?

- (A) $r=\sigma$, depth $-\varepsilon$.
- (B) $r=2^{1/6}\sigma\approx1.1225\sigma$, depth $-\varepsilon$.
- (C) $r=2^{1/6}\sigma$, depth $-4\varepsilon$.
- (D) $r=1.5\sigma$, depth $-\varepsilon/2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\phi'(r)=0\Rightarrow r^6=2$; $\phi=4(\tfrac14-\tfrac12)=-1$ (Exercise 28.1).

- (A) At $r=\sigma$ the energy is zero.
- (C) The prefactor 4 is cancelled.
- (D) Wrong position.

</details>

**Q12 (single).** A regular tetrahedron with all edges at $2^{1/6}\sigma$ has LJ energy:

- (A) $-4\varepsilon$.
- (B) $-6\varepsilon$.
- (C) $-12\varepsilon$.
- (D) $-1\varepsilon$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Six bonds at $-\varepsilon$; printed `-6.0`.

- (A) Counts four bonds.
- (C) Double counts pairs.
- (D) One bond.

</details>

**Q13 (multiple — select all that apply).** About `i, j = torch.triu_indices(N, N, offset=1)` used in the pair sums:

- (A) It gives the $N(N-1)/2$ unique pairs with $i<j$.
- (B) It excludes the diagonal $i=j$, so no zero-length vector enters a norm.
- (C) It returns a random subset of pairs.
- (D) `pos[:, i] - pos[:, j]` then gives all pair vectors of a batch in one vectorized operation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) `offset=1` starts one above the diagonal.
- (B) This is also why the energy is safe to differentiate twice.
- (C) Wrong: the indices are deterministic.
- (D) Advanced indexing gathers the pair vectors for every structure.

</details>

**Q14 (multiple — select all that apply).** About the Metropolis Monte Carlo sampler of Section 28.2:

- (A) A move is accepted with probability $\min(1,e^{-\Delta E/k_BT})$.
- (B) 64 independent chains are advanced in parallel as a batch.
- (C) Moves within one chain may be applied in parallel.
- (D) A spherical container rejects moves that would let an atom evaporate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: within a chain, moves are sequential to satisfy detailed balance.

</details>

**Q15 (single).** The acceptance rate was 0.38. What does that indicate?

- (A) A broken sampler.
- (B) A reasonable step size (0.2–0.5 is considered efficient for single-particle moves).
- (C) The temperature is zero.
- (D) All moves are rejected.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, C, D) Inconsistent with 38% acceptance.

</details>

**Q16 (multiple — select all that apply).** Pitfalls in generating MLIP training data:

- (A) Consecutive snapshots are correlated; test errors are optimistic if train and test frames are interleaved.
- (B) The repulsive wall is rarely sampled at low temperature.
- (C) Hot and compressed configurations should be included.
- (D) More snapshots from one short trajectory always cover the configuration space.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: correlated frames add little new information.

</details>

**Q17 (single).** Why was the reference LJ potential multiplied by a smooth switching function between $r_\text{on}=2.5$ and $r_c=3.0$?

- (A) To make it attractive.
- (B) To make the reference strictly local with the same cutoff as the models, so the models can be exact in principle.
- (C) To speed up Monte Carlo.
- (D) LJ diverges at large $r$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) LJ is already attractive at long range.
- (C) The cost is unchanged for 8-atom clusters.
- (D) LJ decays as $r^{-6}$.

</details>

**Q18 (multiple — select all that apply).** For the Morse potential $D[(1-e^{-a(r-r_0)})^2-1]$:

- (A) The minimum is $-D$ at $r=r_0$.
- (B) $a$ controls the width of the well (larger $a$ = narrower, stiffer well).
- (C) The energy goes to 0 as $r\to\infty$.
- (D) The energy diverges like $r^{-12}$ as $r\to0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) At $r_0$ the bracket is $0-1$.
- (B) The curvature at the minimum is $2Da^2$.
- (C) $(1-0)^2-1=0$.
- (D) Wrong: Morse stays finite at $r=0$; the $r^{-12}$ wall is Lennard-Jones.

</details>

**Q19 (single).** The data set's force components had an RMS of about 4.6 $\varepsilon/\sigma$. Why so large compared with energies per atom of order 0.2 in spread?

- (A) A units bug.
- (B) Thermal configurations sample the steep repulsive wall, where forces change rapidly with distance.
- (C) Forces are always 20 times energies.
- (D) The container adds large forces.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The shortest distance in the first snapshot was 1.034, on the wall.

- (A) No bug.
- (C) No fixed ratio exists.
- (D) The container only rejects moves; it exerts no force.

</details>

**Q20 (multiple — select all that apply).** Why are real materials not well described by pair potentials?

- (A) Bond angles and coordination dependence matter.
- (B) Many-body electronic effects (e.g. metallic bonding) are not pairwise.
- (C) Pair potentials cannot be differentiated.
- (D) This is why descriptor- and graph-based MLIPs exist.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: pair potentials are perfectly differentiable.

</details>

---

## Part C — Forces, stress and the NaN trap (Q21–Q32)

**Q21 (single).** For the 7-atom cluster, autograd and analytic LJ forces agreed to:

- (A) $10^{-3}$.
- (B) $10^{-8}$.
- (C) $3.6\times10^{-15}$.
- (D) They disagreed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Round-off level in float64.

- (A, B) Far worse than observed.
- (D) They agreed.

</details>

**Q22 (multiple — select all that apply).** Consequences of exact symmetries for an isolated cluster:

- (A) Translation invariance implies $\sum_i\mathbf{F}_i=0$.
- (B) Rotation invariance implies zero total torque $\sum_i\mathbf{r}_i\times\mathbf{F}_i=0$.
- (C) Permutation invariance implies all forces are equal.
- (D) These hold to round-off for any invariant learned energy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: it implies that permuting atoms permutes forces.

</details>

**Q23 (single).** In the strain-derivative definition of stress, which quantities are kept fixed under the deformation $\mathbf{h}\to\mathbf{h}(I+\varepsilon)$?

- (A) Cartesian positions.
- (B) Fractional coordinates.
- (C) Interatomic distances.
- (D) The cell volume.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Cartesian positions transform with the cell.

- (A) They change.
- (C) Distances change under strain.
- (D) Volume changes unless the strain is traceless.

</details>

**Q24 (single).** At $a=1.56\sigma$ the fcc LJ crystal had stress diagonal $+0.23414$ and pressure $-0.23414$. What does the negative pressure mean?

- (A) The crystal is compressed and pushes outwards.
- (B) The lattice is slightly expanded relative to equilibrium and pulls inwards (tensile).
- (C) A sign error.
- (D) The crystal is unstable.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Equilibrium is $a_0=1.558$; at $1.56$ the crystal wants to shrink. With ASE's convention, positive stress is tensile and $P=-\tfrac13\mathrm{tr}\,\sigma$.

- (A) The opposite situation.
- (C) The sign follows the convention consistently.
- (D) Small tension does not mean instability.

</details>

**Q25 (multiple — select all that apply).** Advantages of computing stress via `autograd.grad(E(cell @ (I + eps)), eps)` rather than a virial formula:

- (A) It works for any model, not just pair potentials.
- (B) It needs no model-specific virial code.
- (C) It works for non-orthogonal (sheared) cells.
- (D) It is the only way to get the off-diagonal components.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Exercise 28.11 matched the virial for a sheared cell to $1.3\times10^{-15}$.

- (D) Wrong: the virial formula also gives off-diagonal components for pair potentials.

</details>

**Q26 (single).** What does this print?

```python
# no-check
x = torch.zeros(3, requires_grad=True)
g, = torch.autograd.grad(x.norm(), x, create_graph=True)
h, = torch.autograd.grad(g.sum(), x)
print(g, h)
```

- (A) `tensor([0., 0., 0.])` and `tensor([0., 0., 0.])`.
- (B) `tensor([0., 0., 0.])` and `tensor([nan, nan, nan])`.
- (C) `tensor([nan, nan, nan])` twice.
- (D) A `RuntimeError`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The first-derivative rule of `norm` returns 0 at the origin, but the double backward is NaN (Section 28.3 warning).

- (A) The second derivative is not zero.
- (C) The first derivative is defined as zero.
- (D) No error is raised; the NaN appears silently.

</details>

**Q27 (multiple — select all that apply).** Ways to avoid NaN gradients from zero-length distance vectors:

- (A) Select the $i<j$ pairs before computing norms.
- (B) Use the safe norm $\sqrt{|\mathbf{d}|^2+\delta_{ij}}$ and mask the diagonal.
- (C) Build an explicit edge list with $i\ne j$.
- (D) Compute the full matrix with `.norm(dim=-1)` and multiply the diagonal by zero afterwards.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: $0\times\text{NaN}=\text{NaN}$; masking after the norm does not stop NaN gradients from flowing through the diagonal.

</details>

**Q28 (single).** The first version of the lattice-constant Newton iteration produced `nan`. At which derivative order did the NaN appear?

- (A) The energy.
- (B) The first derivative $dE/da$.
- (C) The second derivative $d^2E/da^2$, from the double backward of `norm` at zero vectors.
- (D) In the update step only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Printed $g=109.4$ but $h=$ NaN at the first iteration.

- (A, B) Finite.
- (D) The update inherited the NaN from $h$.

</details>

**Q29 (single).** The equilibrium nearest-neighbour distance of the fcc LJ crystal (shifted-force cutoff 2.5) was 1.10167, shorter than the pair minimum 1.1225. Why?

- (A) The cutoff pushes atoms apart.
- (B) Attractive tails of the many neighbours within the cutoff pull the crystal together.
- (C) Numerical error.
- (D) The minimum image convention.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** 78 neighbours within $r_c$ contribute attraction.

- (A) The cutoff removes attraction, slightly expanding the lattice relative to the uncut potential.
- (C, D) Not the reason.

</details>

**Q30 (multiple — select all that apply).** About the minimum-image convention `d - torch.round(d)` in fractional coordinates:

- (A) It is valid only if $r_c$ is less than half the smallest perpendicular cell width.
- (B) It is always exact for skewed cells.
- (C) Production codes use neighbour lists with explicit image shifts instead.
- (D) It is differentiable with respect to positions and cell.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (B) Wrong: for strongly skewed cells the simple wrap can miss the true nearest image (Exercise 28.2).

</details>

**Q31 (single).** In Exercise 28.2, atoms at $(0.1,5,9.8)$ and $(9.9,5,0.3)$ in a cubic box of side 10 have minimum-image distance:

- (A) 13.6488.
- (B) 0.5385.
- (C) 0.2.
- (D) 9.5.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The wrapped displacement is $(0.2,0,-0.5)$, length $\sqrt{0.29}$.

- (A) The naive distance.
- (C) Only the $x$ component.
- (D) Not a wrapped value.

</details>

**Q32 (multiple — select all that apply).** With ASE's sign convention, $\sigma=V^{-1}\partial E/\partial\varepsilon$. Which statements hold?

- (A) The static pressure is $P=-\tfrac13\mathrm{tr}\,\sigma$.
- (B) Positive stress is tensile.
- (C) A crystal at its equilibrium volume has zero pressure.
- (D) The pressure is $\det\sigma$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A, B) The convention used in Section 28.3.
- (C) $dE/dV=0$ at $V_0$, so the isotropic stress vanishes.
- (D) Wrong: the determinant is not a pressure.

</details>

---

## Part D — Descriptors: atom-centred symmetry functions (Q33–Q44)

**Q33 (single).** The Behler cosine cutoff $f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]$ satisfies at $r=r_c$:

- (A) $f_c=0$, $f_c'=0$, $f_c''=0$.
- (B) $f_c=0$, $f_c'=0$, $f_c''\ne0$.
- (C) $f_c=1$.
- (D) $f_c=0$ but $f_c'\ne0$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 28.3 printed $f''(r_c)=0.548=\pi^2/(2r_c^2)$ for $r_c=3$.

- (A) That is the quintic polynomial cutoff.
- (C) $f_c(0)=1$, not at $r_c$.
- (D) The slope vanishes.

</details>

**Q34 (multiple — select all that apply).** Which invariances do ACSFs (radial $G^2$ and angular $G^4$) have by construction?

- (A) Translation.
- (B) Rotation.
- (C) Permutation of neighbours.
- (D) Distinguishing mirror images (chirality).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Section 28.4: rotation + translation changed descriptors by $4.4\times10^{-16}$, permutation by $2.2\times10^{-16}$.

- (D) Wrong: ACSFs are also reflection invariant (change `0.0e+00`), so they cannot tell enantiomers apart.

</details>

**Q35 (single).** With 4 values of $\eta$ and 3 values of $R_s$ for $G^2$ plus $2\zeta\times2\lambda$ angular functions, the descriptor length per atom is:

- (A) 12.
- (B) 16.
- (C) 7.
- (D) 24.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $12+4=16$; printed shape `(6, 16)`.

- (A) Only radial.
- (C) Adds counts instead of multiplying.
- (D) Not the product used.

</details>

**Q36 (single).** Why does `(1 + lam * cos).clamp(min=0)` appear in the angular functions?

- (A) To guard against tiny negative values from round-off when $\cos\theta=\mp1$, which would give NaN for non-integer $\zeta$.
- (B) To make the functions periodic.
- (C) To enforce the cutoff.
- (D) To normalize the descriptor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B, C, D) Not what clamping does here.

</details>

**Q37 (multiple — select all that apply).** Descriptor design pitfalls:

- (A) A Gaussian grid that starts at $R_s=1.0$ cannot describe compressed configurations below about 0.9.
- (B) Two- and three-body descriptors are not complete: distinct environments can share the same ACSFs.
- (C) Raw ACSFs should be standardized before entering the network.
- (D) The cosine cutoff gives discontinuous energies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the energy and forces are continuous; only force constants jump.

</details>

**Q38 (single).** The derivative of an atom's descriptor with respect to a neighbour just inside $r_c$ was $-9.4\times10^{-7}$. This shows:

- (A) A bug.
- (B) Atoms entering or leaving the cutoff sphere create no force discontinuity.
- (C) Descriptors are independent of positions.
- (D) The cutoff is too small.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is the expected near-zero slope.
- (C) They depend on positions inside the cutoff.
- (D) The value is unrelated to the cutoff size.

</details>

**Q39 (single).** What is the computational cost scaling of the angular functions per atom?

- (A) $O(n_\text{nb})$.
- (B) $O(n_\text{nb}^2)$.
- (C) $O(1)$.
- (D) $O(N^3)$ always.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Pairs of neighbours.

- (A) Radial functions.
- (C) No.
- (D) Only our batched all-triples demo; neighbour lists give $O(Nn_\text{nb}^2)$.

</details>

**Q40 (multiple — select all that apply).** In `radial_acsf`, the "safe norm" `torch.sqrt((d**2).sum(-1) + eye)`:

- (A) Adds 1 on the diagonal so the square root is never evaluated at zero.
- (B) Keeps all derivatives finite.
- (C) Must be combined with a mask `fc * (~eye)` to remove self-terms.
- (D) Changes the off-diagonal distances.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: `eye` is zero off the diagonal.

</details>

**Q41 (single).** Which statement about ACSFs and reflections is correct?

- (A) ACSFs change sign under reflection.
- (B) ACSFs are reflection invariant, so they cannot distinguish chiral structures.
- (C) ACSFs are undefined for reflected structures.
- (D) Reflection invariance violates physics.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) They depend only on distances and angles.
- (C) Defined everywhere.
- (D) The energy of mirror images is indeed equal without external fields; but tensorial or chiral properties need more.

</details>

**Q42 (multiple — select all that apply).** Higher body-order or more complete representations mentioned in the chapter:

- (A) SOAP power spectrum.
- (B) Atomic cluster expansion (ACE).
- (C) Message passing.
- (D) One-hot encoding of atom indices.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: atom indices are not physical and break permutation invariance.

</details>

**Q43 (single).** Why are polynomial cutoffs with vanishing second derivative preferred for phonon calculations?

- (A) They are faster.
- (B) Force constants (second derivatives) stay continuous when neighbours cross $r_c$.
- (C) They extend the cutoff.
- (D) They make descriptors complete.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, C, D) Not the reason.

</details>

**Q44 (single).** In `acsf`, how is the zero-length diagonal handled?

- (A) `r[off] = d[off].norm(dim=-1)` fills only off-diagonal distances.
- (B) The diagonal is set to infinity.
- (C) It is not handled; NaNs appear.
- (D) `torch.cdist` is used.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Infinity would break the Gaussians' gradients.
- (C) It is handled.
- (D) `cdist` was not used (and has its own zero-distance gradient subtleties).

</details>

---

## Part E — The Behler–Parrinello network and force training (Q45–Q58)

**Q45 (single).** The high-dimensional neural network potential is:

- (A) One network that takes all coordinates as input.
- (B) $E=\sum_i\mathrm{NN}_{Z_i}(\mathbf{G}_i)$, one atomic network per element shared by all atoms of that element.
- (C) A Gaussian process.
- (D) A pair potential.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not invariant, not extensive (Exercise 28.7).
- (C) That is GAP.
- (D) The atomic networks are many-body through the descriptors.

</details>

**Q46 (multiple — select all that apply).** In the BP force $\mathbf{F}_i=-\sum_j(\partial\mathrm{NN}_{Z_j}/\partial\mathbf{G}_j)\cdot(\partial\mathbf{G}_j/\partial\mathbf{r}_i)$:

- (A) Atom $i$'s force receives contributions from its neighbours' atomic energies.
- (B) Autograd evaluates the chain rule automatically.
- (C) Only $j=i$ contributes.
- (D) The derivative $\partial\mathbf{G}_j/\partial\mathbf{r}_i$ vanishes beyond the cutoff.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: neighbours' descriptors depend on $\mathbf{r}_i$.

</details>

**Q47 (multiple — select all that apply).** Why is the energy term of the loss normalized per atom, $\big((E^\text{pred}-E^\text{ref})/N_b\big)^2$?

- (A) So that large and small structures count equally.
- (B) Because total-energy errors grow with system size even at constant per-atom accuracy.
- (C) To make energies positive.
- (D) Because per-atom errors are what is usually reported and compared.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: normalization does not change sign.

</details>

**Q48 (single).** What does `create_graph=self.training` achieve in the model's force computation?

- (A) Double backward during training; cheaper, graph-free forces at evaluation.
- (B) It disables forces at evaluation.
- (C) It enables dropout.
- (D) It switches to float32.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) Forces are still computed.
- (C, D) Unrelated.

</details>

**Q49 (single).** In Exercise 28.9, computing forces with `create_graph=False` and training on a force loss gave a first-layer weight gradient of:

- (A) The same as with `create_graph=True` (0.0087).
- (B) 0.0000 — the force loss silently contributed nothing.
- (C) NaN.
- (D) A RuntimeError.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The forces had `requires_grad=False`; only the zero-weighted energy term reached the weights.

- (A) That was the correct version.
- (C, D) Nothing was raised because the loss still had a graph through the energy term.

</details>

**Q50 (multiple — select all that apply).** Why do `register_buffer("mu")` and `register_buffer("sd")` appear in `BPPotential`?

- (A) The descriptor standardization is saved in the `state_dict`.
- (B) It is applied identically at inference.
- (C) Buffers are updated by the optimizer.
- (D) They move with `.to(device)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: buffers are not trained.

</details>

**Q51 (single).** Why initialize the output bias at the mean energy per atom?

- (A) It removes the large constant offset from the first training steps.
- (B) It makes forces exact.
- (C) It is required by PyTorch.
- (D) It fixes the cutoff.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The bias does not affect forces at all.

- (B) Forces are independent of a constant.
- (C, D) No.

</details>

**Q52 (single).** In the chapter's runs, what did a full-batch L-BFGS polish do to the BP network's force MAE after Adam?

- (A) Increased it.
- (B) Reduced it from 0.699 to 0.391 $\varepsilon/\sigma$.
- (C) Made it exactly zero.
- (D) No change.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Energy error fell from 0.0135 to 0.0087.

- (A) It decreased.
- (C) A finite network on noisy-free but finite data does not reach zero error.
- (D) The reduction was substantial.

</details>

**Q53 (multiple — select all that apply).** Why do small energy–force networks benefit from second-order or quasi-Newton optimizers?

- (A) Energy–force losses are ill-conditioned.
- (B) First-order methods converge slowly on them.
- (C) RuNNer uses a Kalman filter for this reason.
- (D) Adam cannot handle double backward.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: Adam works fine with double backward; it is just slow here.

</details>

**Q54 (single).** In the chapter, adding four angular functions to the 22 radial ones for the pairwise LJ data:

- (A) Halved the error.
- (B) Left accuracy unchanged at about three times the cost.
- (C) Caused NaNs.
- (D) Was required for convergence.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The reference is pairwise, so radial information suffices.

- (A, C, D) Not observed.

</details>

**Q55 (multiple — select all that apply).** Practical pitfalls of BP training:

- (A) Large DFT total energies must be offset by per-element reference energies.
- (B) Force training costs 2–3 times the memory and time of energy-only training.
- (C) ReLU gives useless force constants.
- (D) Per-atom energy normalization never matters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it changes the effective weighting of structures; report what you used.

</details>

**Q56 (single).** A typical force-loss weight ratio $w_F/w_E$ depends mainly on:

- (A) The batch size.
- (B) The units and scales of energies and forces.
- (C) The number of layers.
- (D) The random seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter quotes a typical range of 0.01–100.

- (A, C, D) Second-order effects.

</details>

**Q57 (single).** At evaluation time, is `torch.no_grad()` appropriate around a model that returns autograd forces?

- (A) Yes, always.
- (B) No: forces need the graph from positions to energy; just do not create a graph of the gradient.
- (C) Yes, if positions require grad.
- (D) Only on GPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Under `no_grad` the energy has no graph and `autograd.grad` fails.

- (A, C, D) Wrong.

</details>

**Q58 (multiple — select all that apply).** For argon units ($\varepsilon\approx10.3$ meV, $\sigma\approx3.4$ Å), the BP errors 0.0087 $\varepsilon$/atom and 0.391 $\varepsilon/\sigma$ correspond to about:

- (A) 0.09 meV/atom.
- (B) 1.2 meV/Å.
- (C) 90 meV/atom.
- (D) 12 meV/Å.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** $0.0087\times10.3\approx0.09$; $0.391\times10.3/3.4\approx1.2$.

- (C, D) Off by factors of 1000 and 10.

</details>

---

## Part F — Linear models in a complete basis (Q59–Q68)

**Q59 (single).** Why can a linear model $E=\mathbf{w}\cdot\sum_i\mathbf{B}_i+Nb$ be fitted to energies **and** forces by linear least squares?

- (A) Forces are derivatives of $E$, hence also linear in $(\mathbf{w},b)$.
- (B) Forces are independent of $\mathbf{w}$.
- (C) Least squares can fit any nonlinear model.
- (D) The descriptors are orthogonal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\mathbf{F}_k=-\mathbf{w}\cdot\sum_i\partial\mathbf{B}_i/\partial\mathbf{r}_k$.

- (B) Forces depend linearly on $\mathbf{w}$.
- (C) Only for models linear in the parameters.
- (D) The Gaussians are far from orthogonal (condition number $3.1\times10^7$).

</details>

**Q60 (multiple — select all that apply).** Which families are linear in their parameters?

- (A) SNAP (bispectrum).
- (B) Moment tensor potentials (MTP).
- (C) Linear ACE.
- (D) SchNet.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: SchNet is a nonlinear message-passing network.

</details>

**Q61 (single).** The design matrix had 12500 rows for 500 structures of 8 atoms. Where do they come from?

- (A) 500 energy rows plus $500\times8\times3=12000$ force rows.
- (B) 12500 descriptors.
- (C) 25 bootstrap copies.
- (D) Pairs of atoms.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) There are 23 columns.
- (C, D) No.

</details>

**Q62 (multiple — select all that apply).** The design matrix had a condition number of about $3\times10^7$. Which practices are sound?

- (A) Solve with an SVD- or QR-based solver such as `torch.linalg.lstsq`.
- (B) Avoid the normal equations, which square the condition number to about $10^{15}$.
- (C) Add ridge regularization when many basis functions are nearly collinear.
- (D) Invert $A$ directly.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: $A$ is $12500\times23$, not square.

</details>

**Q63 (multiple — select all that apply).** The linear radial model reached a force MAE of 0.0164 versus 0.391 for the BP network. Why?

- (A) For a pair potential, the atomic energy is exactly linear in radial densities if $\phi$ lies in the span of the basis.
- (B) The least-squares solver finds the optimum directly; the network must discover a near-linear map by gradient descent.
- (C) Linear models are always better than neural networks.
- (D) The network was optimization-limited in the available training budget.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: networks earn their keep for strongly many-body systems.

</details>

**Q64 (single).** The reconstructed pair potential was offset from LJ by an almost constant $+0.009$. Why is this not an error?

- (A) Nearly every 8-atom cluster has all 28 pairs inside the cutoff, so a constant shift of $\phi$ is indistinguishable from changing the per-atom reference energy $b$.
- (B) The cutoff adds 0.009.
- (C) Noise in the data.
- (D) The switching function.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** A gauge freedom: the data determine only what they constrain.

- (B, C, D) None produces a constant shift that is invisible to the data.

</details>

**Q65 (multiple — select all that apply).** In Exercise 28.10 (force-only fit):

- (A) Forces determined the model up to a constant energy.
- (B) The mean energy offset was huge (thousands of $\varepsilon$) because of an almost-null direction.
- (C) After adding the constant, the energy RMSE was about $8\times10^{-3}$.
- (D) Force-only fitting is therefore useless.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: include some energies or fit per-element reference energies to fix the constant.

</details>

**Q66 (single).** What is Δ-learning?

- (A) Training on forces only.
- (B) Fitting a cheap baseline first and training a network on the residual $E^\text{ref}-E^\text{baseline}$.
- (C) Learning the derivative of the loss.
- (D) A thermostat.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, C, D) Unrelated.

</details>

**Q67 (single).** How do you add ridge regularization to `torch.linalg.lstsq`?

- (A) Append $\sqrt\lambda I$ rows (and zero targets) to the design matrix.
- (B) Multiply the targets by $\lambda$.
- (C) Divide the design matrix by $\lambda$.
- (D) It is impossible.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** This minimizes $\lVert Aw-y\rVert^2+\lambda\lVert w\rVert^2$.

- (B, C) Rescale the problem without regularizing.
- (D) It is easy.

</details>

**Q68 (multiple — select all that apply).** Worked example 28.3 (data efficiency) showed:

- (A) With 5 structures, energy-only fitting gave a useless force MAE of 2.80.
- (B) Adding forces of the same 5 structures reduced the force MAE to 0.127.
- (C) With 20 structures, energy-only was still about seven times worse on forces.
- (D) With 100 structures, energy-only was slightly better on energies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** Each structure gives one energy but $3N$ force components.

- (A) Underdetermined: 5 equations, 23 unknowns.
- (B) 120 extra equations.
- (C) `1.03e-01` versus `1.41e-02`.
- (D) `2.66e-04` versus `4.26e-04`; energy-only puts all weight on energies.

</details>

---

## Part G — Message passing and equivariance (Q69–Q80)

**Q69 (single).** In SchNet's continuous-filter convolution $\mathbf{m}_i=\sum_jW(e(r_{ij}))\odot L\mathbf{h}_j$, what is $e(r)$?

- (A) The edge index.
- (B) A radial basis expansion of the distance, multiplied by a cutoff.
- (C) The atomic number.
- (D) A learned embedding of $j$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Indices select atoms; they are not features.
- (C, D) Those enter through $\mathbf{h}_j$.

</details>

**Q70 (multiple — select all that apply).** Graph batching of structures with different sizes:

- (A) Concatenates atoms and offsets edge indices by the number of atoms in previous structures.
- (B) Uses `h[src]` to gather sender features per edge.
- (C) Uses `index_add(0, dst, msg)` to sum messages into receivers.
- (D) Requires padding every structure to the same size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: no padding is needed.

</details>

**Q71 (single).** What does this compute?

```python
# no-check
E = torch.zeros(B).index_add(0, batch, e_atom)
```

- (A) The maximum atomic energy per structure.
- (B) The sum of atomic energies per structure.
- (C) The mean atomic energy over all atoms.
- (D) A sorted list of energies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 28.4 verified it against a loop.

- (A) That would be a scatter-max.
- (C) No division.
- (D) No sorting.

</details>

**Q72 (single).** After $T$ message-passing layers with cutoff $r_c$, an atom's features depend on atoms within:

- (A) $r_c$.
- (B) $Tr_c$.
- (C) $r_c/T$.
- (D) The whole system always.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Only after one layer.
- (C) No.
- (D) Only if $Tr_c$ exceeds the system size.

</details>

**Q73 (multiple — select all that apply).** The SchNet-style model of Section 28.7:

- (A) Had 10593 parameters.
- (B) Reached a force MAE of 0.475 after 600 Adam steps.
- (C) Was exactly invariant to rotation, translation and permutation (errors $\sim10^{-14}$).
- (D) Beat the linear model on this pairwise data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the linear model reached 0.0164.

</details>

**Q74 (single).** Why does the model build edges only for $i\ne j$?

- (A) To save memory only.
- (B) So that no zero-length vector is ever normed (avoiding NaN second derivatives) and no self-interaction is included.
- (C) Because `index_add` forbids self-loops.
- (D) Because the cutoff excludes $i=j$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) A side benefit.
- (C) `index_add` accepts any indices.
- (D) $r_{ii}=0<r_c$, so the cutoff would include it.

</details>

**Q75 (single).** An equivariant vector feature satisfies:

- (A) $\mathbf{v}(Q\mathbf{R})=\mathbf{v}(\mathbf{R})$.
- (B) $\mathbf{v}(Q\mathbf{R})=Q\,\mathbf{v}(\mathbf{R})$.
- (C) $\mathbf{v}(Q\mathbf{R})=-\mathbf{v}(\mathbf{R})$.
- (D) $\mathbf{v}$ is always zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 28.7 verified it to $8.9\times10^{-16}$.

- (A) That is invariance; the vectors changed by 5.10 under rotation.
- (C, D) No.

</details>

**Q76 (multiple — select all that apply).** For $\mathbf{v}_a=\sum_j\phi_a(r_{ij})\hat{\mathbf{r}}_{ij}$, the dot products $\mathbf{v}_a\cdot\mathbf{v}_b$:

- (A) Are rotation invariant.
- (B) Equal $\sum_{jk}\phi_a(r_{ij})\phi_b(r_{ik})\cos\theta_{jik}$, i.e. three-body features.
- (C) Cost $O(n_\text{nb})$ to build via the vectors rather than $O(n_\text{nb}^2)$.
- (D) Are equivariant vectors.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: they are scalars.

</details>

**Q77 (single).** What do NequIP and MACE use to carry features of higher angular momentum?

- (A) Fourier transforms in time.
- (B) Spherical harmonics $Y_\ell^m(\hat{\mathbf{r}})$ and Clebsch–Gordan tensor products.
- (C) Gaussian processes.
- (D) Random features.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, C, D) Not their mechanism.

</details>

**Q78 (multiple — select all that apply).** Which statements about MACE are correct?

- (A) It builds high body order (4–5) in a single layer.
- (B) It needs few message-passing layers.
- (C) It is implemented with e3nn-style equivariant operations.
- (D) It uses only distances.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it uses spherical-harmonic features of directions.

</details>

**Q79 (single).** In the ASE calculator wrapper, the model is called and results are stored as:

- (A) `self.results = {"energy": E.item(), "forces": F[0].detach().numpy()}`.
- (B) `return E`.
- (C) `self.energy = E`.
- (D) `atoms.set_forces(F)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** ASE reads `results` with plain Python/NumPy values.

- (B, C, D) Not the ASE calculator protocol.

</details>

**Q80 (single).** Why do invariant (distance-only) MPNNs sometimes need many layers?

- (A) To encode angular information indirectly.
- (B) To increase the cutoff only.
- (C) Because distances are not invariant.
- (D) To reduce memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Equivariant features provide angles directly.

- (B) A side effect, not the motivation.
- (C) Distances are invariant.
- (D) More layers use more memory.

</details>

---

## Part H — Molecular dynamics (Q81–Q92)

**Q81 (single).** Velocity Verlet consists of:

- (A) Drift, kick, drift with forces from the previous step only.
- (B) Half kick $\mathbf{v}\leftarrow\mathbf{v}+\tfrac{\Delta t}{2m}\mathbf{F}$, drift $\mathbf{r}\leftarrow\mathbf{r}+\Delta t\,\mathbf{v}$, recompute forces, half kick.
- (C) An explicit Euler step.
- (D) A fourth-order Runge–Kutta step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Position Verlet is a different (also symplectic) splitting, not this algorithm.
- (C) Euler is neither symplectic nor time-reversible.
- (D) RK4 is not symplectic.

</details>

**Q82 (multiple — select all that apply).** Properties of velocity Verlet:

- (A) Time-reversible.
- (B) Symplectic: it conserves a shadow Hamiltonian $H+O(\Delta t^2)$.
- (C) The energy error fluctuates with amplitude $\propto\Delta t^2$ without systematic drift.
- (D) Exactly energy conserving for any $\Delta t$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: only the shadow Hamiltonian is conserved.

</details>

**Q83 (single).** The maximal energy deviations were $1.66\times10^{-4}$, $4.15\times10^{-5}$, $1.06\times10^{-5}$ for $\Delta t=0.004,0.002,0.001$. The ratio per halving is about:

- (A) 2.
- (B) 4.
- (C) 8.
- (D) 16.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\Delta t^2$ scaling (4.0 and 3.9).

- (A) First order.
- (C, D) Third/fourth order.

</details>

**Q84 (single).** A systematic energy drift in NVE MD with a learned potential most likely indicates:

- (A) Correct behavior.
- (B) Non-conservative forces (e.g. forces not computed as $-\nabla E$) or discontinuities at the cutoff, or a time step that is too large.
- (C) A thermostat is active.
- (D) The potential is too accurate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Verlet should not drift systematically.
- (C) NVE has no thermostat.
- (D) Accuracy does not cause drift.

</details>

**Q85 (multiple — select all that apply).** In the reversibility test of Exercise 28.8, returning to the start after 100, 500, 2000 steps gave errors of $7\times10^{-18}$, $2\times10^{-15}$, $2\times10^{-12}$. Which statements are correct?

- (A) In exact arithmetic the error would be zero.
- (B) Round-off is amplified exponentially by chaotic dynamics.
- (C) Velocity Verlet is not time-reversible.
- (D) The same chaos separates reference and learned trajectories.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: the algorithm is time-reversible.

</details>

**Q86 (multiple — select all that apply).** Why remove the centre-of-mass momentum (`vel0 -= vel0.mean(1, keepdim=True)`) from the initial velocities?

- (A) Otherwise the whole cluster drifts through space.
- (B) The centre-of-mass kinetic energy would otherwise be counted as thermal energy.
- (C) It changes the potential energy surface.
- (D) It is needed for autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (C) Wrong: the potential depends only on relative positions.
- (D) Wrong: autograd is unaffected.

</details>

**Q87 (multiple — select all that apply).** In Section 28.9, comparing MD with the learned and the reference potential:

- (A) Both conserved their own energy equally well ($\sim7\times10^{-5}$ per atom).
- (B) Average potential energies and nearest-neighbour distances agreed closely.
- (C) Final positions differed by 0.86 $\sigma$ on average.
- (D) The difference in (C) shows that the learned potential is wrong.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: chaotic dynamics separates trajectories for any tiny force difference; validate statistical observables.

</details>

**Q88 (single).** In BAOAB Langevin dynamics, the O step is:

- (A) $\mathbf{v}\leftarrow c_1\mathbf{v}+\sqrt{(1-c_1^2)k_BT/m}\,\boldsymbol\xi$ with $c_1=e^{-\gamma\Delta t}$.
- (B) A force evaluation.
- (C) A position update.
- (D) Velocity rescaling to the target temperature.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The exact Ornstein–Uhlenbeck update.

- (B) B steps use forces.
- (C) A steps move positions.
- (D) Rescaling does not sample the canonical ensemble.

</details>

**Q89 (single).** When measuring the kinetic temperature of an isolated cluster of $N$ atoms after removing the centre-of-mass motion, the number of degrees of freedom is:

- (A) $3N$.
- (B) $3N-3$.
- (C) $3N-6$ always.
- (D) $N$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 28.13 used $3N-3$ and measured 0.1026 and 0.1985 for targets 0.1 and 0.2.

- (A) Counts the removed centre-of-mass motion.
- (C) Would also remove rotations, which Langevin dynamics does not conserve.
- (D) Ignores dimensions.

</details>

**Q90 (multiple — select all that apply).** About the cost of MD with an MLIP in PyTorch:

- (A) Each step needs one force evaluation, i.e. one reverse pass.
- (B) `create_graph` should be off during MD.
- (C) `torch.no_grad()` around the force function is required for speed.
- (D) The force evaluation dominates the cost.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: forces need the energy graph; `no_grad` would break them.

</details>

**Q91 (single).** The typical stable time step for LJ liquids in reduced units is about:

- (A) $0.5\tau$.
- (B) $0.005\tau$.
- (C) $10^{-6}\tau$.
- (D) $5\tau$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A, D) Far too large.
- (C) Wastefully small.

</details>

**Q92 (single).** In Worked example 28.2, the six smallest Hessian eigenvalues of the relaxed LJ$_8$ cluster were zero to within $10^{-6}$. They correspond to:

- (A) Six soft vibrations.
- (B) Three translations and three rotations.
- (C) Numerical noise only.
- (D) Imaginary modes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) True vibrations have non-zero frequencies (lowest 3.977).
- (C) They are zero because of symmetry, not noise.
- (D) Imaginary modes would be clearly negative.

</details>

---

## Part I — Validation, uncertainty and production (Q93–Q100)

**Q93 (multiple — select all that apply).** Worked example 28.1 computed for fcc LJ (shifted-force cutoff 2.5):

- (A) $V_0=0.94546\sigma^3$/atom.
- (B) $B_0=61.76\,\varepsilon/\sigma^3$ from $V\,d^2E/dV^2$ by autograd.
- (C) $B_0'=8.17$ from the third derivative.
- (D) A quadratic fit gave exactly the same $B_0$ as autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the fit gave 61.94, contaminated by anharmonic terms.

</details>

**Q94 (single).** Why is `jacrev(jacrev(f))` preferred to `torch.func.hessian` in the chapter's code?

- (A) It is the only correct method.
- (B) `hessian` uses forward-over-reverse, which in the installed PyTorch emitted TorchScript deprecation warnings from its decompositions; reverse-over-reverse avoids them.
- (C) `hessian` does not exist.
- (D) `jacrev` is always faster.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both give the same matrix (`114.2929` for the dimer stretch eigenvalue).

- (A) Both are correct.
- (C) It exists.
- (D) Not always; forward-over-reverse is often faster.

</details>

**Q95 (single).** In Exercise 28.5 the dimer Hessian eigenvalue of the stretching mode is $2k=114.29$ with $k=\phi''(r_\text{min})=57.15$. Why the factor 2?

- (A) Two atoms of unit mass: the reduced mass is $\mu=1/2$, and the eigenvalue of the unit-mass Hessian is $k/\mu$.
- (B) Double counting.
- (C) Periodic images.
- (D) The cutoff.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\omega=\sqrt{2k}=10.69$.

- (B, C, D) Not applicable.

</details>

**Q96 (multiple — select all that apply).** A committee (ensemble) of models:

- (A) Has a spread that grows when extrapolating (Exercise 28.12: $1.5\times10^{-3}$ to $2.6\times10^{-2}$ $\varepsilon$/atom under 8% compression).
- (B) Gives a calibrated error bar by construction.
- (C) Is the trigger of on-the-fly active learning.
- (D) Can be built from bootstrap resamples.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (B) Wrong: the spread is a flag, not a calibrated uncertainty.

</details>

**Q97 (single).** The active-learning loop is:

- (A) Train once on random data.
- (B) Run MD with the model, flag high-uncertainty configurations, compute them with DFT, add to training, retrain, repeat.
- (C) Remove data with high error.
- (D) Increase the cutoff until errors vanish.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not adaptive.
- (C) Discards exactly the informative data.
- (D) Does not address coverage.

</details>

**Q98 (multiple — select all that apply).** Steps of the validation ladder in Section 28.10:

- (A) Parity plots on held-out structures split by trajectory, temperature and phase.
- (B) Static properties: lattice constants, equations of state, elastic constants.
- (C) Phonons from the Hessian, checking for imaginary modes.
- (D) Comparing individual MD trajectories atom by atom.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: trajectories diverge chaotically; compare statistics.

</details>

**Q99 (multiple — select all that apply).** Production extensions mentioned in Section 28.11:

- (A) One embedding or atomic network per element.
- (B) Explicit long-range electrostatics (Ewald with learned charges) and dispersion.
- (C) Exporting models to LAMMPS or ASE.
- (D) Fine-tuning pre-trained foundation potentials (e.g. MACE-MP-0, CHGNet).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Multi-element systems.
- (B) Locality misses long-range physics.
- (C) Via TorchScript/`torch.export` or a calculator.
- (D) A few hundred system-specific calculations often suffice.

</details>

**Q100 (single).** Which item is listed in the chapter's research frontier as "beyond energies"?

- (A) Learning electronic structure: equivariant prediction of Hamiltonians and Wannier tight-binding models.
- (B) Replacing autograd with finite differences.
- (C) Removing cutoffs.
- (D) Using ReLU networks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** (DeepH, PhiSNet, MACE-H.)

- (B, C, D) Not research directions; each is a step backwards.

</details>

---

## Score guide

| Score | Level |
|---|---|
| 90–100 | Mastery: you can build, train, validate and deploy an MLIP. |
| 75–89 | Solid: revisit the sections behind your mistakes. |
| 60–74 | Working knowledge: redo the worked examples and the ★★ exercises. |
| below 60 | Re-read the chapter and retake the quiz later. |

Back to [Chapter 28](../chapters/28-ml-interatomic-potentials.md).
