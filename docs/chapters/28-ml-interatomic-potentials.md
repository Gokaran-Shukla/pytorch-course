# Chapter 28 — Machine-learned interatomic potentials

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. State the physical requirements on an interatomic potential — invariance under translations, rotations, reflections and permutations of like atoms, locality, extensivity, smoothness — and explain how each is built into a model.
    2. Generate reference data in PyTorch (Lennard-Jones and Morse clusters, periodic crystals, Metropolis Monte Carlo sampling) and compute energies with batched pair sums and the minimum-image convention.
    3. Obtain forces $\mathbf{F}=-\nabla E$ and the stress tensor $\sigma=V^{-1}\partial E/\partial\varepsilon$ by automatic differentiation, verify them against analytic, finite-difference and virial results, and avoid the NaN traps of differentiating distances.
    4. Implement Behler–Parrinello atom-centred symmetry functions and a high-dimensional neural network potential, and train it on energies **and** forces with `create_graph=True`.
    5. Fit linear models in a complete descriptor basis (the SNAP/ACE/MTP family) in closed form, and explain the role of the null space and of force data.
    6. Implement a SchNet-style message-passing potential with `index_add`-based scatter sums and graph batching; build equivariant vector features and explain how E(3)-equivariant networks (NequIP, MACE) generalize them.
    7. Run velocity-Verlet and Langevin molecular dynamics with a learned potential, check energy conservation and its $\Delta t^2$ scaling, and validate structural, vibrational and elastic properties against the reference.
    8. Use committees and data-efficiency studies to judge when a potential can be trusted, and outline an active-learning loop.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) and [Chapter 5](05-autograd-advanced.md) (higher-order gradients, `torch.func`), [Chapter 7](07-nn-module.md), [Chapter 8](08-losses-optimizers.md), and [Chapter 17](17-graph-neural-networks.md) for message passing. Basic statistical mechanics (Boltzmann distribution, equipartition) and the Born–Oppenheimer approximation are assumed.

---

## 28.1 The potential-energy surface and what a model must respect

In the Born–Oppenheimer approximation the nuclei move on a **potential-energy surface** (PES) $E(\mathbf{r}_1,\dots,\mathbf{r}_N;Z_1,\dots,Z_N)$, the electronic ground-state energy for fixed nuclear positions $\mathbf{r}_i$ and species $Z_i$. Everything an atomistic simulation needs follows from it:
$$
\mathbf{F}_i = -\frac{\partial E}{\partial\mathbf{r}_i},\qquad \sigma_{\alpha\beta}=\frac{1}{V}\frac{\partial E}{\partial\varepsilon_{\alpha\beta}}\Big|_{\varepsilon=0},\qquad \Phi_{i\alpha,j\beta}=\frac{\partial^2E}{\partial r_{i\alpha}\partial r_{j\beta}},
$$
forces for molecular dynamics and relaxations, the stress tensor for variable-cell simulations and equations of state, the Hessian (force-constant matrix) for phonons. Density-functional theory (DFT) evaluates $E$ to useful accuracy at a cost that scales roughly as $O(N^3)$ in the number of electrons, which limits it to a few hundred atoms and picoseconds. Classical force fields are fast but have a fixed functional form. A **machine-learned interatomic potential** (MLIP) is a flexible function fitted to DFT (or higher-level) energies and forces that is nearly as accurate as its reference and nearly as fast as a classical force field, with linear scaling in $N$.

A valid model must respect the physics exactly, not approximately:

| Requirement | Meaning | How it is built in |
|---|---|---|
| Translation invariance | $E(\mathbf{r}_i+\mathbf{t})=E(\mathbf{r}_i)$ | use only relative vectors $\mathbf{r}_{ij}=\mathbf{r}_j-\mathbf{r}_i$ |
| Rotation/reflection invariance | $E(Q\mathbf{r}_i)=E(\mathbf{r}_i)$ for orthogonal $Q$ | use distances and angles, or equivariant features contracted to scalars |
| Permutation invariance | swapping two atoms of the same species leaves $E$ unchanged | sum over neighbours, sum over atoms |
| Locality | $E=\sum_iE_i$ with $E_i$ depending only on neighbours within a cutoff $r_c$ | atom-centred descriptors or message passing on a radius graph |
| Extensivity | $E$ of two far-apart copies is twice the energy of one | follows from the sum over atoms |
| Smoothness | $E$ is (at least) twice continuously differentiable | smooth cutoff functions, smooth activations (SiLU, tanh — never ReLU) |
| Energy conservation | forces are exactly $-\nabla E$ | compute forces by autograd from a scalar energy |

Two consequences for the PyTorch implementation recur throughout the chapter. First, **forces come from autograd** — `-torch.autograd.grad(E, pos)` — which guarantees that the force field is conservative and that MD conserves energy. Second, **training on forces requires differentiating the forces with respect to the weights**: the force is itself a gradient, so the force loss needs a second-order (double) backward pass with `create_graph=True`.

!!! note "Units"
    All examples use Lennard-Jones reduced units: energies in $\varepsilon$, lengths in $\sigma$, masses $m=1$, time in $\tau=\sigma\sqrt{m/\varepsilon}$. For argon $\varepsilon/k_B\approx120$ K, $\sigma\approx3.4$ Å and $\tau\approx2.2$ ps. Production DFT data come in eV and Å; keep units consistent in the loss, and remember that forces in eV/Å and energies in eV per atom have different natural scales.

---

## 28.2 Reference data: pair potentials, clusters and Monte Carlo sampling

To learn without downloading anything we generate reference data from classic analytic potentials. The **Lennard-Jones** (LJ) and **Morse** pair potentials are
$$
\phi_\text{LJ}(r)=4\varepsilon\Big[\Big(\frac{\sigma}{r}\Big)^{12}-\Big(\frac{\sigma}{r}\Big)^6\Big],\qquad \phi_\text{M}(r)=D\big[(1-e^{-a(r-r_0)})^2-1\big],
$$
with total energy $E=\sum_{i<j}\phi(r_{ij})$. The LJ minimum is $-\varepsilon$ at $r=2^{1/6}\sigma$; the Morse minimum is $-D$ at $r_0$. Real materials are not pairwise (bond angles, coordination dependence, many-body electronic effects), which is exactly why descriptor- and graph-based models exist, but pair potentials have analytic forces, so every claim below can be verified exactly.

The batched pair sum uses `torch.triu_indices(N, N, offset=1)` to enumerate the $N(N-1)/2$ unique pairs once:

```python
import torch
torch.set_default_dtype(torch.float64)

def lj_pair(r, eps=1.0, sigma=1.0):
    """Lennard-Jones pair energy 4 eps [(sigma/r)^12 - (sigma/r)^6]."""
    s6 = (sigma / r)**6
    return 4 * eps * (s6**2 - s6)

def morse_pair(r, D=1.0, a=1.5, r0=1.1):
    """Morse pair energy D [(1 - exp(-a (r - r0)))^2 - 1]; minimum -D at r = r0."""
    return D * ((1 - torch.exp(-a * (r - r0)))**2 - 1)

def total_energy(pos, pair=lj_pair):
    """pos: (N, 3) -> scalar. Sum over unique pairs i < j."""
    i, j = torch.triu_indices(len(pos), len(pos), offset=1)
    r = (pos[i] - pos[j]).norm(dim=-1)
    return pair(r).sum()

r = torch.linspace(0.95, 2.5, 3000)
for name, pair in (("Lennard-Jones", lj_pair), ("Morse", morse_pair)):
    e = pair(r); k = e.argmin()
    print(f"{name:13s}: minimum E = {e[k].item():.4f} at r = {r[k].item():.4f}")
print("2^(1/6) =", round(2 ** (1 / 6), 4))

# A regular tetrahedron at the LJ pair minimum: 6 bonds, E = -6 eps
a = 2 ** (1 / 6)
tet = a / (2 * 2**0.5) * torch.tensor([[1., 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])  # edge 2 sqrt(2) -> a
print("tetrahedron edge lengths:", torch.pdist(tet).unique(sorted=True).round(decimals=4).tolist())
print("tetrahedron LJ energy   :", round(total_energy(tet).item(), 6))
```

**What you should see.** On a fine grid the LJ minimum is `-1.0000` at `r = 1.1226` (close to $2^{1/6}=1.1225$ rounded) and the Morse minimum `-1.0000` at `1.0999`. A regular tetrahedron with all six edges at the LJ minimum has energy exactly `-6.0` — six bonds at $-\varepsilon$ each.

**Sampling configurations.** An MLIP is only as good as the configurations it was trained on. A robust recipe is to sample from the Boltzmann distribution $p(\mathbf{R})\propto e^{-E(\mathbf{R})/k_BT}$ at and somewhat above the temperatures of interest, with **Metropolis Monte Carlo** (MC) or MD. The block below runs 64 independent MC chains of an 8-atom cluster in parallel — a single random atom of each chain is displaced, and the move is accepted with probability $\min(1,e^{-\Delta E/k_BT})$. A loose spherical "container" rejects moves that would let an atom evaporate. We use an LJ potential multiplied by a smooth switching function that takes it to zero between $r_\text{on}=2.5$ and $r_c=3.0$, so the reference is strictly local with the same cutoff our models will use.

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps


X, acc = sample_clusters()
print(f"{len(X)} configurations sampled, Metropolis acceptance rate {acc:.2f}")
E_ref, F_ref = lj_energy(X), lj_forces(X)
print(f"E/atom: mean {E_ref.mean().item() / 8:.3f}, std {E_ref.std().item() / 8:.3f};  "
      f"force component RMS {F_ref.pow(2).mean().sqrt().item():.2f}")
r = torch.pdist(X[0]); print(f"shortest distance in the first snapshot: {r.min().item():.3f}")
```

**What you should see.** `6400 configurations sampled` with an acceptance rate of `0.38` (in the 0.2–0.5 range considered efficient for single-particle moves). The mean energy is `-1.852` $\varepsilon$/atom with a standard deviation of `0.194`; force components have an RMS of `4.61` $\varepsilon/\sigma$, and the shortest interatomic distance in the first snapshot is `1.034`, on the repulsive wall. These are thermally disordered, liquid-like clusters ($k_BT=0.3\varepsilon$ is above the melting range of small LJ clusters).

!!! warning "Pitfalls in data generation"
    * **Correlated snapshots.** Consecutive MC or MD frames are nearly identical. Subsample (here every 25 steps) and split train/test by *trajectory* or by well-separated times when possible, otherwise the test error is optimistic.
    * **Coverage of the repulsive wall.** Close contacts are rare at low temperature but appear in MD at higher temperature or under compression; a model never trained there can predict attractive forces at short range, and the simulation collapses. Include hot and compressed configurations (Exercise 28.12).
    * **Vectorized MC** is valid because the chains are independent; within one chain the moves must remain sequential.

---

## 28.3 Forces and stress from autograd

**Forces.** Given any differentiable energy $E(\mathbf{R})$ — analytic, neural or anything in between — the forces are one reverse pass away. We verify the autograd forces against the analytic LJ forces $\mathbf{F}_i=\sum_{j\ne i}\big(48r_{ij}^{-14}-24r_{ij}^{-8}\big)(\mathbf{r}_i-\mathbf{r}_j)$ and against finite differences, and check two consequences of symmetry: translation invariance implies $\sum_i\mathbf{F}_i=0$ (Newton's third law), rotation invariance implies a zero total torque $\sum_i\mathbf{r}_i\times\mathbf{F}_i=0$.

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

def lj_energy(pos):
    i, j = torch.triu_indices(len(pos), len(pos), offset=1)
    s6 = 1.0 / ((pos[i] - pos[j])**2).sum(-1)**3
    return (4 * (s6**2 - s6)).sum()

def lj_forces_analytic(pos):
    d = pos[:, None, :] - pos[None, :, :]                  # r_i - r_j, (N, N, 3)
    r2 = (d**2).sum(-1) + torch.eye(len(pos))              # avoid 0 on the diagonal
    s6 = 1.0 / r2**3
    coef = (48 * s6**2 - 24 * s6) / r2                     # -dV/dr / r
    coef.fill_diagonal_(0.0)
    return (coef[..., None] * d).sum(1)                    # F_i = sum_j coef_ij (r_i - r_j)

# 7 atoms near a compact cluster (no two atoms too close)
pos = torch.tensor([[0, 0, 0], [1.1, 0, 0], [0.55, 0.95, 0], [0.55, 0.32, 0.9],
                    [-0.55, 0.95, 0], [1.65, 0.95, 0], [0.55, -0.95, 0]]) + 0.05 * torch.randn(7, 3)

# Forces as minus the gradient of the energy with respect to positions
p = pos.clone().requires_grad_(True)
E = lj_energy(p)
F = -torch.autograd.grad(E, p)[0]
print("E =", round(E.item(), 6))
print("max |F_autograd - F_analytic| =", f"{(F - lj_forces_analytic(pos)).abs().max().item():.1e}")

# Central finite differences on one coordinate
h = 1e-5; dp = torch.zeros_like(pos); dp[3, 2] = h
fd = -(lj_energy(pos + dp) - lj_energy(pos - dp)) / (2 * h)
print(f"F[3,z]: autograd {F[3, 2].item():.8f}  finite difference {fd.item():.8f}")
# Translation invariance of E  =>  forces sum to zero (Newton's third law)
print("sum of forces:", [f"{v:.1e}" for v in F.sum(0).tolist()])
# Rotation invariance  =>  total torque is zero
print("total torque :", [f"{v:.1e}" for v in torch.cross(pos, F, dim=1).sum(0).tolist()])
```

**What you should see.** The cluster energy is `-11.892206`; autograd and analytic forces agree to `3.6e-15`; the finite difference `-5.38185536` agrees with the autograd value `-5.38185537` to eight digits; and both the total force and the total torque vanish to round-off (`~1e-16`). For a learned *invariant* energy these two conservation laws hold automatically, to round-off, which is a useful unit test for any MLIP implementation.

**Stress.** For a periodic system with cell matrix $\mathbf{h}$ (lattice vectors as rows) apply a homogeneous strain $\varepsilon$: every Cartesian vector transforms as $\mathbf{r}\to\mathbf{r}(I+\varepsilon)$, the cell as $\mathbf{h}\to\mathbf{h}(I+\varepsilon)$, while *fractional* coordinates stay fixed. The stress tensor is
$$
\sigma_{\alpha\beta}=\frac1V\frac{\partial E}{\partial\varepsilon_{\alpha\beta}}\Big|_{\varepsilon=0}=\frac1V\sum_{i<j}\phi'(r_{ij})\frac{r_{ij,\alpha}r_{ij,\beta}}{r_{ij}}\quad\text{(pair potentials, the virial form)},
$$
and the static pressure is $P=-\tfrac13\mathrm{tr}\,\sigma$ (ASE's sign convention: positive stress is tensile). In PyTorch the cleanest implementation is literally the definition: introduce a zero strain tensor with `requires_grad=True`, deform the cell, and differentiate. This works for *any* model, with no model-specific virial code. We use an fcc LJ crystal of 256 atoms with a shifted-force cutoff at $r_c=2.5\sigma$, which makes the energy and the forces continuous at the cutoff.

```python
import torch
torch.set_default_dtype(torch.float64)
rc = 2.5

def phi(r):                                   # LJ pair energy
    s6 = r**-6
    return 4 * (s6**2 - s6)
def dphi(r):
    return -48 * r**-13 + 24 * r**-7
def phi_sf(r):                                # shifted-force LJ: phi and phi' continuous at rc
    return torch.where(r < rc, phi(r) - phi(torch.tensor(rc)) - (r - rc) * dphi(torch.tensor(rc)),
                       torch.zeros_like(r))

def fcc(a, n):
    basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    g = torch.stack(torch.meshgrid(*[torch.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    frac = ((g + basis) / n).reshape(-1, 3)                # fractional coordinates
    return frac, a * n * torch.eye(3)                      # (N, 3), cell with lattice vectors as rows

def energy(frac, cell):
    """Periodic energy with the minimum-image convention (valid while rc < half the box width)."""
    i, j = torch.triu_indices(len(frac), len(frac), offset=1)
    d = frac[i] - frac[j]                                  # select pairs BEFORE taking norms (see warning)
    d = d - torch.round(d)                                 # minimum image in fractional space
    r = (d @ cell).norm(dim=-1)
    return phi_sf(r).sum()

frac, cell = fcc(1.56, 4)                                  # 256 atoms
N, V = len(frac), torch.det(cell)
# Stress = (1/V) dE/d(strain): deform the cell by (I + eps); fractional coordinates are unchanged
eps = torch.zeros(3, 3, requires_grad=True)
E = energy(frac, cell @ (torch.eye(3) + eps))
stress = torch.autograd.grad(E, eps)[0] / V
stress = 0.5 * (stress + stress.T)
print(f"E/N = {E.item() / N:.5f}")
print("stress (autograd, diagonal):", [round(v, 5) for v in torch.diagonal(stress).tolist()])
print(f"max |off-diagonal| = {(stress - torch.diag(torch.diagonal(stress))).abs().max().item():.1e}")

# Virial check: sigma_ab = (1/V) sum_{i<j} phi'(r) r_a r_b / r
d = frac[:, None, :] - frac[None, :, :]; d = (d - torch.round(d)) @ cell
i, j = torch.triu_indices(N, N, offset=1)
rv = d[i, j]; r = rv.norm(dim=-1); m = r < rc
dphi_sf = (dphi(r) - dphi(torch.tensor(rc)))[m]
virial = (dphi_sf[:, None, None] * rv[m][:, :, None] * rv[m][:, None, :] / r[m][:, None, None]).sum(0) / V
print(f"max |stress_autograd - stress_virial| = {(stress - virial).abs().max().item():.1e}")
print(f"pressure P = -tr(sigma)/3 = {-torch.trace(stress).item() / 3:.5f}")

# The lattice parameter is just another differentiable input: find the zero-pressure lattice constant
a = torch.tensor(1.56, requires_grad=True)
for it in range(6):                                        # Newton iterations on dE/da = 0
    E_a = energy(frac, a * 4 * torch.eye(3))
    g, = torch.autograd.grad(E_a, a, create_graph=True)
    h, = torch.autograd.grad(g, a)
    with torch.no_grad():
        a -= g / h
print(f"equilibrium a = {a.item():.5f}   nearest-neighbour distance = {a.item() / 2**0.5:.5f}")
```

**What you should see.** At $a=1.56\sigma$ the energy is `-6.65365` $\varepsilon$/atom, the stress is isotropic (`0.23414` on the diagonal, off-diagonal elements of order $10^{-17}$ or below — `3.6e-18` in our run) and matches the virial formula to `1.4e-15`. The pressure is `-0.23414`: the lattice is slightly expanded and pulls inwards. Treating the lattice parameter itself as a differentiable input, six Newton iterations on $dE/da=0$ (with the second derivative from a double backward) find $a_0=1.55800\sigma$, a nearest-neighbour distance of `1.10167` — shorter than the pair minimum $2^{1/6}=1.1225$ because the attractive tails of the 78 neighbours within the cutoff pull the crystal together.

!!! warning "The NaN trap: never take the norm of a zero vector"
    The first version of this block computed the full $N\times N$ distance matrix with `.norm(dim=-1)` and then selected the $i<j$ pairs. Energies and first derivatives were fine, but the **second derivative was NaN**. The reason: $\partial|\mathbf{d}|/\partial\mathbf{d}=\mathbf{d}/|\mathbf{d}|$ is undefined at $\mathbf{d}=0$. PyTorch's first-derivative rule for `norm` returns 0 at the origin, but the double-backward is `nan`, and $0\times\text{nan}=\text{nan}$ contaminates every gradient even though the diagonal entries are never used. Try it: `x = torch.zeros(3, requires_grad=True)`, take `g = grad(x.norm(), x, create_graph=True)` (all zeros), then `grad(g.sum(), x)` gives `tensor([nan, nan, nan])`. Fixes: (i) select pairs *before* computing norms (as here), (ii) the "safe norm" $\sqrt{|\mathbf{d}|^2+\delta_{ij}}$ used in Section 28.5, or (iii) build an explicit edge list with $i\ne j$ (Section 28.7). Since force training always needs the second derivative, this bug bites every MLIP author once.

!!! tip "Minimum image and neighbour lists"
    `d - torch.round(d)` in fractional coordinates is the minimum-image convention; it is valid only if $r_c$ is less than half the smallest perpendicular width of the cell, otherwise an atom can interact with several images of a neighbour. Production codes build **neighbour lists** with explicit periodic image shifts (cell lists, $O(N)$), which also handle small cells; in PyTorch the edge list plus integer shift vectors $\mathbf{S}$ gives $\mathbf{r}_{ij}=\mathbf{r}_j-\mathbf{r}_i+\mathbf{S}\mathbf{h}$, which remains differentiable with respect to both positions and cell.

---

## 28.4 Descriptors: Behler–Parrinello symmetry functions

Behler and Parrinello (2007) made MLIPs practical with two ideas: (1) write $E=\sum_iE_i$, with an **atomic energy** $E_i$ produced by a neural network of species $Z_i$; (2) feed that network a fixed-length **descriptor** of atom $i$'s environment that is invariant by construction. Their **atom-centred symmetry functions** (ACSFs) use a smooth cutoff
$$
f_c(r)=\tfrac12\big[\cos(\pi r/r_c)+1\big]\ \ (r<r_c),\qquad f_c(r)=0\ \ (r\ge r_c),
$$
radial functions
$$
G^{2}_i=\sum_{j\ne i}e^{-\eta(r_{ij}-R_s)^2}f_c(r_{ij}),
$$
and angular functions
$$
G^{4}_i=2^{1-\zeta}\sum_{j,k\ne i}\big(1+\lambda\cos\theta_{ijk}\big)^\zeta e^{-\eta(r_{ij}^2+r_{ik}^2+r_{jk}^2)}f_c(r_{ij})f_c(r_{ik})f_c(r_{jk}),
$$
with $\lambda=\pm1$ and $\zeta\ge1$ selecting angular resolution. Each choice of $(\eta,R_s)$ or $(\eta,\zeta,\lambda)$ gives one component of the descriptor vector. Sums over neighbours make $G$ permutation invariant; distances and angles make it rotation/translation/reflection invariant; $f_c$ makes it local and smooth.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc = 3.0

def fcut(r):                                   # Behler cosine cutoff: smooth, f(rc) = f'(rc) = 0
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))

def acsf(pos, etas=(0.5, 1.0, 2.0, 4.0), rs=(1.0, 1.5, 2.0), zetas=(1.0, 4.0), lambdas=(-1.0, 1.0), eta_a=0.5):
    """Behler-Parrinello atom-centred symmetry functions for one structure. pos: (N, 3) -> (N, D)."""
    N = len(pos)
    d = pos[:, None, :] - pos[None, :, :]
    off = ~torch.eye(N, dtype=torch.bool)
    r = torch.zeros(N, N)
    r[off] = d[off].norm(dim=-1)                # never take the norm of the zero diagonal vectors
    fc = fcut(r) * off
    # radial G2_i = sum_j exp(-eta (r_ij - Rs)^2) fc(r_ij)
    eta = torch.tensor(etas)[:, None]; Rs = torch.tensor(rs)[None, :]
    G2 = (torch.exp(-eta.reshape(1, 1, -1, 1) * (r[..., None, None] - Rs.reshape(1, 1, 1, -1))**2)
          * fc[..., None, None]).sum(1).reshape(N, -1)
    # angular G4_i = 2^(1-zeta) sum_{j,k != i} (1 + lam cos th_ijk)^zeta exp(-eta (r_ij^2 + r_ik^2 + r_jk^2)) fc fc fc
    rinv = torch.where(off, 1.0 / torch.where(off, r, torch.ones_like(r)), torch.zeros_like(r))
    u = d * rinv[..., None]                                   # unit vectors i -> j (sign irrelevant for cos)
    cos = torch.einsum("ijx,ikx->ijk", u, u)                  # cos theta_jik
    rad = torch.exp(-eta_a * (r[:, :, None]**2 + r[:, None, :]**2 + r[None, :, :]**2)) \
        * fc[:, :, None] * fc[:, None, :] * fc[None, :, :]
    mask = off[:, :, None] & off[:, None, :] & off[None, :, :]   # j != i, k != i, j != k
    feats = []
    for z in zetas:
        for lam in lambdas:
            term = (1 + lam * cos).clamp(min=0)**z * rad * mask
            feats.append(2**(1 - z) * term.sum((1, 2)))
    return torch.cat([G2, torch.stack(feats, 1)], 1)

pos = torch.randn(6, 3)
G = acsf(pos)
print("descriptor shape:", tuple(G.shape))
Q, _ = torch.linalg.qr(torch.randn(3, 3))                     # random orthogonal matrix
perm = torch.randperm(6)
print(f"rotation + translation: max change {(acsf(pos @ Q.T + torch.tensor([1., -2, 3])) - G).abs().max().item():.1e}")
print(f"permutation           : max change {(acsf(pos[perm]) - G[perm]).abs().max().item():.1e}")
print(f"reflection (det = -1) : max change {(acsf(pos * torch.tensor([-1., 1, 1])) - G).abs().max().item():.1e}")
# Smoothness: the descriptor of atom 0 as atom 1 crosses the cutoff
p = torch.tensor([[0., 0, 0], [rc - 1e-6, 0, 0]], requires_grad=True)
g = torch.autograd.grad(acsf(p)[0].sum(), p)[0]
print(f"d(G of atom 0)/d(position of atom 1) just inside rc: {g[1, 0].item():.1e}")
```

**What you should see.** Twelve radial ($4\eta\times3R_s$) and four angular functions per atom, shape `(6, 16)`. A random rotation plus translation changes the descriptors by `4.4e-16`; permuting the atoms permutes the descriptor rows (`2.2e-16`); a reflection changes nothing (`0.0e+00`) — ACSFs cannot distinguish mirror images, which matters for chiral structures. The derivative of an atom's descriptor with respect to a neighbour sitting just inside the cutoff is `-9.4e-07`: the cosine cutoff has zero slope at $r_c$, so atoms entering or leaving the sphere do not create force discontinuities.

**Implementation notes.**

* `r[off] = d[off].norm(dim=-1)` fills only off-diagonal distances, avoiding the zero-vector norm.
* `cos = einsum("ijx,ikx->ijk", u, u)` computes all angles $\cos\theta_{jik}$ at once from unit vectors; the mask removes $j=i$, $k=i$ and $j=k$.
* `(1 + lam * cos).clamp(min=0)` guards against tiny negative values from round-off when $\cos\theta=\mp1$, which would give NaN for non-integer $\zeta$.
* The cost is $O(N\,n_\text{nb}^2)$ for the angular part. In our batched form all $N^3$ triples are evaluated, fine for clusters but not for large systems, where neighbour lists are essential.

!!! warning "Descriptor design pitfalls"
    * The cosine cutoff has a *non-zero second derivative* at $r_c$ (Exercise 28.3), so the force constants jump slightly when a neighbour crosses the cutoff; polynomial cutoffs with vanishing first and second derivatives are preferable for phonons.
    * Radial and angular functions must cover the distances actually present. A Gaussian grid that starts at $R_s=1.0$ cannot describe compressed configurations below $r\approx0.9$.
    * Two- and three-body descriptors are *not complete*: distinct environments can have identical ACSFs (Pozdnyakov et al. 2020). Higher body-order descriptors (SOAP power spectrum, ACE) or message passing reduce this problem.
    * Standardize descriptors (subtract the mean, divide by the standard deviation over the training set) before the network; raw ACSFs differ by orders of magnitude.

---

## 28.5 The Behler–Parrinello network: training on energies and forces

The **high-dimensional neural network potential** (HDNNP) is
$$
E(\mathbf{R})=\sum_{i=1}^{N}\mathrm{NN}_{Z_i}\big(\mathbf{G}_i(\mathbf{R})\big),\qquad \mathbf{F}_i=-\sum_{j}\frac{\partial\,\mathrm{NN}_{Z_j}}{\partial\mathbf{G}_j}\cdot\frac{\partial\mathbf{G}_j}{\partial\mathbf{r}_i},
$$
one network per chemical element, shared across all atoms of that element. The force on atom $i$ receives contributions from the atomic energies of all its neighbours $j$ (through $\partial\mathbf{G}_j/\partial\mathbf{r}_i$) — autograd handles this chain rule automatically.

**The loss.** With $B$ structures of $N_b$ atoms,
$$
\mathcal{L}=\frac{w_E}{B}\sum_b\Big(\frac{E_b^\text{pred}-E_b^\text{ref}}{N_b}\Big)^2+\frac{w_F}{3\sum_bN_b}\sum_{b,i,\alpha}\big(F^\text{pred}_{b,i\alpha}-F^\text{ref}_{b,i\alpha}\big)^2 .
$$
Energies are normalized per atom so that large and small structures count equally. Each structure provides one energy but $3N$ force components, and forces carry local information about the *shape* of the PES; force data are the main reason modern potentials are data-efficient (Worked example 28.3 quantifies this). Typical weights put $w_F/w_E$ between 0.01 and 100 depending on units.

**Double backward.** The predicted forces come from `torch.autograd.grad(E.sum(), pos, create_graph=True)`. With `create_graph=True` the force tensor carries its own graph, so `loss.backward()` differentiates through the force computation, i.e. it computes mixed second derivatives $\partial^2E/\partial\theta\,\partial\mathbf{r}$. Without it the force loss contributes *nothing* to the weight gradients, silently (Exercise 28.9). At evaluation time we switch `create_graph` off (`create_graph=self.training`), which halves memory and time.

Since our reference is pairwise, we use radial functions only (22 per atom: $\eta\in\{4,16\}$ and 11 centres $R_s$ from 0.85 to 2.85). In our tests adding the four angular functions of Section 28.4 left the accuracy unchanged at three times the cost — for a genuinely many-body reference they are essential.

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps

X, _ = sample_clusters()
perm = torch.randperm(len(X))
X_tr, X_te = X[perm[:500]], X[perm[500:800]]
E_tr, F_tr, E_te, F_te = lj_energy(X_tr), lj_forces(X_tr), lj_energy(X_te), lj_forces(X_te)

# ---------- Behler-Parrinello radial symmetry functions, batched over structures ----------
def fcut(r):
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))
ETAS, RS = torch.tensor([4.0, 16.0]), torch.linspace(0.85, 2.85, 11)
def radial_acsf(pos):                                 # (B, N, 3) -> (B, N, 22)
    B, N, _ = pos.shape
    eye = torch.eye(N, dtype=torch.bool)
    d = pos[:, :, None, :] - pos[:, None, :, :]
    r = torch.sqrt((d**2).sum(-1) + eye)              # "safe norm": 1 on the diagonal, no NaN gradients
    fc = fcut(r) * (~eye)                             # zero for i == j
    G2 = (torch.exp(-ETAS[:, None] * (r[..., None, None] - RS)**2) * fc[..., None, None]).sum(2)
    return G2.reshape(B, N, -1)

class BPPotential(torch.nn.Module):
    def __init__(self, n_desc, width=32):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_desc)); self.register_buffer("sd", torch.ones(n_desc))
        self.atom_net = torch.nn.Sequential(torch.nn.Linear(n_desc, width), torch.nn.SiLU(),
                                            torch.nn.Linear(width, width), torch.nn.SiLU(),
                                            torch.nn.Linear(width, 1))
    def forward(self, pos):                           # returns total energies (B,) and forces (B, N, 3)
        if not pos.requires_grad:
            pos = pos.clone().requires_grad_(True)
        e_atom = self.atom_net((radial_acsf(pos) - self.mu) / self.sd).squeeze(-1)   # (B, N) atomic energies
        E = e_atom.sum(1)
        F = -torch.autograd.grad(E.sum(), pos, create_graph=self.training)[0]
        return E, F

with torch.no_grad():
    G_tr = radial_acsf(X_tr)
model = BPPotential(G_tr.shape[-1])
model.mu.copy_(G_tr.reshape(-1, G_tr.shape[-1]).mean(0)); model.sd.copy_(G_tr.reshape(-1, G_tr.shape[-1]).std(0) + 1e-6)
with torch.no_grad():                                 # start the per-atom energy at the mean
    model.atom_net[-1].bias.fill_(E_tr.mean().item() / 8)
print("descriptors per atom:", G_tr.shape[-1], "| parameters:", sum(p.numel() for p in model.parameters()))

opt = torch.optim.Adam(model.parameters(), lr=5e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
w_E, w_F = 1.0, 0.1
for it in range(200):
    idx = torch.randint(0, 500, (100,))
    E_p, F_p = model(X_tr[idx])
    loss = w_E * ((E_p - E_tr[idx]) / 8).pow(2).mean() + w_F * (F_p - F_tr[idx]).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
def report(tag):
    model.eval()
    E_p, F_p = model(X_te)
    model.train()
    print(f"{tag}: test energy MAE/atom {((E_p - E_te).abs() / 8).mean().item():.4f} eps, "
          f"force MAE {(F_p - F_te).abs().mean().item():.3f} eps/sigma")
report("after Adam ")
# Full-batch L-BFGS polish (RuNNer-style codes use second-order Kalman filters for the same reason)
lb = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=120, history_size=50, line_search_fn="strong_wolfe")
def closure():
    lb.zero_grad()
    E_p, F_p = model(X_tr)
    l = w_E * ((E_p - E_tr) / 8).pow(2).mean() + w_F * (F_p - F_tr).pow(2).mean()
    l.backward(); return l
lb.step(closure)
report("after LBFGS")
print(f"force component RMS of the test set: {F_te.pow(2).mean().sqrt().item():.2f} eps/sigma")
```

**What you should see.** A network of `1825` parameters on 22 descriptors. After 200 Adam steps on mini-batches of 100 structures the test errors are `0.0135` $\varepsilon$/atom (energy) and `0.699` $\varepsilon/\sigma$ (force MAE, against a force RMS of `4.60`); a full-batch L-BFGS polish (120 iterations) lowers them to `0.0087` and `0.391`, about 8.5% of the typical force. For argon units ($\varepsilon\approx10.3$ meV, $\sigma\approx3.4$ Å) that is roughly 0.09 meV/atom and 1.2 meV/Å. With a few thousand more steps the errors keep falling, but slowly — but see the next section before being impressed.

**Line by line.**

* `radial_acsf` uses the **safe norm** `torch.sqrt((d**2).sum(-1) + eye)`: adding 1 on the diagonal makes every square root differentiable to all orders, and the cutoff mask `fc * (~eye)` removes the self-terms.
* `register_buffer("mu", ...)` and `("sd", ...)` store the descriptor standardization inside the model, so it is saved with the `state_dict` and applied identically at inference.
* Initializing the output bias at the mean energy per atom removes the large constant offset from the first steps of training.
* `create_graph=self.training` — double backward only when we train.
* L-BFGS needs a deterministic full-batch closure (Chapter 27 discusses the same recipe for PINNs). The classic Behler–Parrinello code RuNNer trains with an element-decoupled **Kalman filter**, a second-order method, for exactly this reason: energy–force losses of small networks are ill-conditioned and first-order optimizers converge slowly.

!!! warning "Pitfalls"
    * **ReLU** gives piecewise-constant forces and zero force constants: always use smooth activations.
    * **Energy offsets.** DFT total energies are large (thousands of eV); subtract per-element reference energies (or fit them as the output bias) before training, or the network spends its capacity on a constant.
    * **Memory.** Force training stores the graph of the gradient computation: memory and time are 2–3× those of energy-only training. Use `torch.no_grad()`/`create_graph=False` at inference.
    * **Per-structure vs per-atom normalization** of the energy loss changes the effective weighting between large and small structures; report which one you used.

---

## 28.6 Linear models in a complete basis: SNAP, MTP and ACE

A second family of MLIPs is **linear in the parameters**: $E_i=\mathbf{w}\cdot\mathbf{B}_i+b$, where $\mathbf{B}_i$ is a (near-)complete many-body basis of the local environment — bispectrum components in SNAP (Thompson et al. 2015), moment tensors in MTP (Shapeev 2016), the atomic cluster expansion ACE (Drautz 2019). Because forces are derivatives of $E$, they are linear in the same parameters:
$$
E=\mathbf{w}\cdot\sum_i\mathbf{B}_i+Nb,\qquad \mathbf{F}_k=-\mathbf{w}\cdot\sum_i\frac{\partial\mathbf{B}_i}{\partial\mathbf{r}_k},
$$
so a weighted energy-and-force fit is one **linear least-squares problem**, solved in closed form with `torch.linalg.lstsq`. The derivative rows are just autograd Jacobians of the descriptors.

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps

X, _ = sample_clusters()
perm = torch.randperm(len(X))
X_tr, X_te = X[perm[:500]], X[perm[500:800]]
E_tr, F_tr, E_te, F_te = lj_energy(X_tr), lj_forces(X_tr), lj_energy(X_te), lj_forces(X_te)

# ---------- Behler-Parrinello radial symmetry functions, batched over structures ----------
def fcut(r):
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))
ETAS, RS = torch.tensor([4.0, 16.0]), torch.linspace(0.85, 2.85, 11)
def radial_acsf(pos):                                 # (B, N, 3) -> (B, N, 22)
    B, N, _ = pos.shape
    eye = torch.eye(N, dtype=torch.bool)
    d = pos[:, :, None, :] - pos[:, None, :, :]
    r = torch.sqrt((d**2).sum(-1) + eye)              # "safe norm": 1 on the diagonal, no NaN gradients
    fc = fcut(r) * (~eye)                             # zero for i == j
    G2 = (torch.exp(-ETAS[:, None] * (r[..., None, None] - RS)**2) * fc[..., None, None]).sum(2)
    return G2.reshape(B, N, -1)

# ---------- a LINEAR model in the same descriptors (SNAP/ACE-style), fitted in closed form ----------
# E = sum_i (w . G_i) + N b   ->   F = -sum_k w_k dG_k/dr  : energies AND forces are linear in (w, b)
def design(Xs):
    p = Xs.clone().requires_grad_(True)
    Gsum = radial_acsf(p).sum(1)                                     # (B, D): sum over atoms
    J = torch.stack([torch.autograd.grad(Gsum[:, k].sum(), p, retain_graph=True)[0]
                     for k in range(Gsum.shape[1])], -1)             # (B, N, 3, D)
    return Gsum.detach(), -J.detach()

N_at = X_tr.shape[1]
G, J = design(X_tr)
w_F = 0.3                                                            # relative weight of force rows
A = torch.cat([torch.cat([G / N_at, torch.ones(len(G), 1)], 1),     # energy-per-atom rows
               w_F * torch.cat([J.reshape(-1, J.shape[-1]), torch.zeros(J[..., 0].numel(), 1)], 1)])
y = torch.cat([E_tr / N_at, w_F * F_tr.reshape(-1)])
print("least-squares system:", tuple(A.shape), " condition number of A: %.1e" % torch.linalg.cond(A).item())
coef = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
w, b = coef[:-1], coef[-1]

Gt, Jt = design(X_te)
E_p, F_p = Gt @ w + N_at * b, Jt @ w
print(f"linear model: test energy MAE/atom {((E_p - E_te).abs() / N_at).mean().item():.5f} eps, "
      f"force MAE {(F_p - F_te).abs().mean().item():.4f} eps/sigma")
# The fitted model is an effective pair potential: phi(r) = 2 sum_k w_k g_k(r) fc(r)
r = torch.tensor([1.0, 1.1225, 1.5, 2.0])
g = torch.exp(-ETAS[:, None, None] * (r - RS[:, None])**2).reshape(-1, len(r)) * fcut(r)   # (22, 4), same order as G
phi_fit = 2 * (w[:, None] * g).sum(0)                     # b is a constant per-atom reference energy
phi_true = 4 * (r**-12 - r**-6) * switch(r)
for ri, pf, pt in zip(r.tolist(), phi_fit.tolist(), phi_true.tolist()):
    print(f"  r = {ri:.4f}: learned pair energy {pf:+.4f}   true {pt:+.4f}")
```

**What you should see.** The design matrix has `12500` rows (500 energy rows plus $500\times8\times3=12000$ force rows) and `23` columns; its condition number is `3.1e+07` (overlapping Gaussians are nearly collinear — use an SVD-based or QR solver, never the normal equations). The linear model reaches `0.00041` $\varepsilon$/atom and a force MAE of `0.0164` $\varepsilon/\sigma$ — **twenty-four times better than the neural network** on forces, from a three-second fit.

Why? For a pair potential, $E_i=\tfrac12\sum_j\phi(r_{ij})$ is *exactly linear* in the radial densities $G^2_i$ whenever $\phi$ lies in the span of the Gaussian basis — the network had to discover a linear function by gradient descent, the least-squares solver found it directly. The reconstructed effective pair potential $\phi_\text{fit}(r)=2\,\mathbf{w}\cdot\mathbf{g}(r)f_c(r)$ is `-0.9907` at the LJ minimum (true `-1.0000`), and is offset from the true curve by an almost constant $\approx+0.009$ at every distance. That offset is not an error but a **gauge freedom**: in these 8-atom clusters nearly every structure has all 28 pairs inside the cutoff, so adding a constant $c$ to $\phi$ is indistinguishable from changing the atomic reference energy $b$ by $3.5c$. The data determine only what they constrain.

**Lessons that carry over to real materials.**

1. Always compare a neural potential with a well-regularized linear model in a good basis; linear ACE potentials are often competitive with neural networks at a fraction of the training cost.
2. Neural networks earn their keep for strongly many-body, chemically complex systems — and with message passing (next section), which builds high body-order features cheaply.
3. **Δ-learning**: fit a cheap physical or linear baseline first, then train a network on the residual $E^\text{ref}-E^\text{baseline}$. The network then only learns a small correction.

!!! tip "Regularization"
    With many basis functions, add ridge regularization by appending $\sqrt{\lambda}I$ rows to the design matrix (or use `torch.linalg.lstsq(..., driver="gelsd")` with an `rcond` cut-off). Choose $\lambda$ by cross-validation on held-out *structures*, never on held-out force components from the same structures.

---

## 28.7 Message-passing potentials and equivariance

Descriptor-based models fix the representation by hand. **Message-passing neural networks** (MPNNs, [Chapter 17](17-graph-neural-networks.md)) learn it. Atoms are nodes, edges connect atoms within $r_c$, and each layer updates atom features $\mathbf{h}_i$ with messages from neighbours. **SchNet** (Schütt et al. 2017) uses *continuous-filter convolutions*:
$$
\mathbf{m}_i=\sum_{j\in\mathcal{N}(i)}W\big(e(r_{ij})\big)\odot L\mathbf{h}_j,\qquad \mathbf{h}_i\leftarrow\mathbf{h}_i+\mathrm{MLP}(\mathbf{m}_i),\qquad E=\sum_i\mathrm{MLP}_\text{out}(\mathbf{h}_i),
$$
where $e(r)$ is a radial basis expansion multiplied by a cutoff and the filter network $W$ turns it into per-channel weights. After $T$ layers atom $i$ "sees" a neighbourhood of radius $Tr_c$ and its features encode many-body information, because each message depends on $\mathbf{h}_j$, which already depends on $j$'s neighbours.

**Graph batching.** Structures of different sizes are concatenated into one big disconnected graph: atom indices are offset by the number of atoms in previous structures, edges are lists `src`, `dst`, and two primitives do all the work:

* gather: `h[src]` — features of the sending atom for every edge;
* scatter-add: `torch.zeros_like(h).index_add(0, dst, msg)` — sum messages into receiving atoms; the same call with a `batch` vector sums atomic energies into structures.

Both are differentiable, and `index_add` (out of place) is safe to use inside double backward.

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps

X, _ = sample_clusters()
perm = torch.randperm(len(X))
X_tr, X_te = X[perm[:500]], X[perm[500:800]]
E_tr, F_tr, E_te, F_te = lj_energy(X_tr), lj_forces(X_tr), lj_energy(X_te), lj_forces(X_te)

# ---------- a SchNet-style message-passing potential (invariant: uses distances only) ----------
def fcut(r):
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))

class RadialBasis(torch.nn.Module):
    def __init__(self, n=16, r_min=0.8, gamma=10.0):
        super().__init__()
        self.register_buffer("mu", torch.linspace(r_min, rc, n)); self.gamma = gamma
    def forward(self, r):                                       # (E,) -> (E, n)
        return torch.exp(-self.gamma * (r[:, None] - self.mu)**2) * fcut(r)[:, None]

class Interaction(torch.nn.Module):
    """Continuous-filter convolution: m_i = sum_j W(r_ij) * (L h_j);  h_i <- h_i + MLP(m_i)."""
    def __init__(self, F, n_rbf):
        super().__init__()
        self.filter = torch.nn.Sequential(torch.nn.Linear(n_rbf, F), torch.nn.SiLU(), torch.nn.Linear(F, F))
        self.lin = torch.nn.Linear(F, F, bias=False)
        self.update = torch.nn.Sequential(torch.nn.Linear(F, F), torch.nn.SiLU(), torch.nn.Linear(F, F))
    def forward(self, h, src, dst, rbf):
        msg = self.filter(rbf) * self.lin(h)[src]               # one message per directed edge j -> i
        m = torch.zeros_like(h).index_add(0, dst, msg)          # aggregate: sum over neighbours (scatter-add)
        return h + self.update(m)

class MPPotential(torch.nn.Module):
    def __init__(self, F=32, n_rbf=16, n_inter=2):
        super().__init__()
        self.embed = torch.nn.Parameter(0.1 * torch.randn(F))  # a single species: one learned vector
        self.rbf = RadialBasis(n_rbf)
        self.inter = torch.nn.ModuleList(Interaction(F, n_rbf) for _ in range(n_inter))
        self.readout = torch.nn.Sequential(torch.nn.Linear(F, F), torch.nn.SiLU(), torch.nn.Linear(F, 1))
    def forward(self, pos):                                     # pos: (B, N, 3)
        if not pos.requires_grad:
            pos = pos.clone().requires_grad_(True)
        B, N, _ = pos.shape
        flat = pos.reshape(B * N, 3)
        # edges: all ordered pairs i != j inside each structure (graph batching by index offsets)
        a = torch.arange(N)
        ii, jj = torch.meshgrid(a, a, indexing="ij"); keep = ii != jj
        off = (torch.arange(B) * N)[:, None]
        dst = (ii[keep][None, :] + off).reshape(-1); src = (jj[keep][None, :] + off).reshape(-1)
        r = (flat[dst] - flat[src]).norm(dim=-1)                # never a zero vector: i != j
        rbf = self.rbf(r)
        h = self.embed.expand(B * N, -1)
        for layer in self.inter:
            h = layer(h, src, dst, rbf)
        e_atom = self.readout(h).squeeze(-1)                    # (B*N,)
        batch = torch.arange(B).repeat_interleave(N)
        E = torch.zeros(B, dtype=pos.dtype).index_add(0, batch, e_atom)
        F = -torch.autograd.grad(E.sum(), pos, create_graph=self.training)[0]
        return E, F

model = MPPotential()
with torch.no_grad():
    model.readout[-1].bias.fill_(E_tr.mean().item() / 8)
print("parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600)
w_E, w_F = 1.0, 0.1
for it in range(600):
    idx = torch.randint(0, 500, (50,))
    E_p, F_p = model(X_tr[idx])
    loss = w_E * ((E_p - E_tr[idx]) / 8).pow(2).mean() + w_F * (F_p - F_tr[idx]).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
model.eval()
E_p, F_p = model(X_te)
print(f"message passing: test energy MAE/atom {((E_p - E_te).abs() / 8).mean().item():.4f} eps, "
      f"force MAE {(F_p - F_te).abs().mean().item():.3f} eps/sigma")
# Invariance check: rotate + translate + permute a test structure
Q, _ = torch.linalg.qr(torch.randn(3, 3)); perm = torch.randperm(8)
E1, F1 = model(X_te[:1]); E2, F2 = model((X_te[:1] @ Q.T + 1.7)[:, perm])
print(f"|E(rotated, permuted) - E| = {(E2 - E1).abs().item():.1e};  "
      f"max |F(rotated) - Q F| = {(F2[0] - (F1[0] @ Q.T)[perm]).abs().max().item():.1e}")
```

**What you should see.** A model with `10593` parameters (two interaction layers, 32 features, 16 radial basis functions) reaches `0.0111` $\varepsilon$/atom and a force MAE of `0.475` $\varepsilon/\sigma$ after 600 Adam steps — somewhat better than the Behler–Parrinello network after Adam alone, and, like it, far from the linear model on this pairwise toy problem. The invariance checks are exact to round-off: rotating, translating and permuting a test structure changes the energy by `7.1e-15`, and the forces rotate with the structure (`2.7e-14`).

**Implementation notes.**

* Edges are built for every ordered pair $i\ne j$ inside each structure (`meshgrid`, mask `ii != jj`, plus per-structure offsets), so no zero-length vector is ever normed. For large systems use a radius graph from a neighbour list instead.
* The message is computed **per edge**, `self.filter(rbf) * self.lin(h)[src]`; memory scales with the number of edges, the dominant cost of all MPNN potentials.
* The cutoff $f_c(r)$ multiplies the radial basis, so messages vanish smoothly at $r_c$ — essential for continuous forces.

**Equivariance.** SchNet uses only distances: its features are **invariant** scalars. Invariant MPNNs can struggle to distinguish some geometries and need many layers to encode angles. **Equivariant** networks carry vector (and tensor) features that rotate with the structure: $\mathbf{v}_i(Q\mathbf{R})=Q\,\mathbf{v}_i(\mathbf{R})$. The simplest construction, used by PaiNN (Schütt et al. 2021), is $\mathbf{v}_i=\sum_j\phi(r_{ij})\hat{\mathbf{r}}_{ij}$; scalars are recovered by contractions $\mathbf{v}_a\cdot\mathbf{v}_b$, and the energy, a scalar, stays invariant.

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
# Equivariant (vector) features from scratch, PaiNN-style: v_i = sum_j phi(r_ij) * unit(r_ij)
phi = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4))   # 4 vector channels

def features(pos):
    N = len(pos)
    i, j = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij"); keep = i != j
    i, j = i[keep], j[keep]
    d = pos[j] - pos[i]; r = d.norm(dim=-1, keepdim=True)
    w = phi(r)                                                      # (E, 4) invariant radial weights
    v = torch.zeros(N, 4, 3).index_add(0, i, w[:, :, None] * (d / r)[:, None, :])   # (N, 4, 3) vectors
    s = torch.einsum("nax,nbx->nab", v, v)                          # invariants: all dot products v_a . v_b
    return v, s

pos = torch.randn(6, 3)
Q, _ = torch.linalg.qr(torch.randn(3, 3))
v, s = features(pos)
v_rot, s_rot = features(pos @ Q.T)
print(f"vectors rotate with the input : max |v(Qr) - Q v(r)| = {(v_rot - v @ Q.T).abs().max().item():.1e}")
print(f"dot products are invariant    : max |s(Qr) - s(r)|   = {(s_rot - s).abs().max().item():.1e}")
print(f"vectors are NOT invariant     : max |v(Qr) - v(r)|   = {(v_rot - v).abs().max().item():.2f}")
```

**What you should see.** The vector features rotate exactly with the input (`8.9e-16`), their dot products are invariant (`3.6e-15`), while the vectors themselves change by `5.10` under rotation — equivariant, not invariant. The dot products $\mathbf{v}_a\cdot\mathbf{v}_b=\sum_{jk}\phi_a(r_{ij})\phi_b(r_{ik})\cos\theta_{jik}$ are exactly three-body angular features, built in $O(n_\text{nb})$ instead of $O(n_\text{nb}^2)$ — the key efficiency trick behind ACE and MACE.

Higher-order equivariant networks — NequIP (Batzner et al. 2022), Allegro, MACE (Batatia et al. 2022) — use spherical harmonics $Y^m_\ell(\hat{\mathbf{r}}_{ij})$ and Clebsch–Gordan tensor products to carry features of every angular momentum $\ell$; MACE builds body order up to 4–5 in a single layer, which gives state-of-the-art accuracy with very few message-passing steps. The `e3nn` library implements these operations in PyTorch. The block below (not run here; `e3nn` and `ase` are not installed in the course environment) shows the API and how a PyTorch model is exposed to MD codes through an ASE calculator:

```python
# no-check
# Production route (not installed here): an E(3)-equivariant MACE/NequIP-style model via e3nn,
# exposed to MD codes through an ASE calculator. Shown for orientation only.
import torch
from e3nn import o3
from ase.calculators.calculator import Calculator, all_changes

irreps_sh = o3.Irreps.spherical_harmonics(lmax=2)        # 1x0e + 1x1o + 1x2e
edge_vec = torch.randn(10, 3)
Y = o3.spherical_harmonics(irreps_sh, edge_vec, normalize=True, normalization="component")  # (10, 9)
tp = o3.FullyConnectedTensorProduct("8x0e + 8x1o", irreps_sh, "8x0e + 8x1o")               # equivariant mixing

class TorchCalculator(Calculator):
    """Wrap any model returning (energy, forces) for use with ASE MD, relaxations, phonons ..."""
    implemented_properties = ["energy", "forces"]
    def __init__(self, model, **kw):
        super().__init__(**kw); self.model = model.eval()
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float64)[None]
        E, F = self.model(pos)                                 # forces from autograd inside the model
        self.results = {"energy": E.item(), "forces": F[0].detach().numpy()}
```

---

## 28.8 Molecular dynamics: velocity Verlet and energy conservation

Molecular dynamics integrates Newton's equations $m\ddot{\mathbf{r}}_i=\mathbf{F}_i$. The standard integrator is **velocity Verlet**:
$$
\mathbf{v}_{n+1/2}=\mathbf{v}_n+\tfrac{\Delta t}{2m}\mathbf{F}_n,\qquad \mathbf{r}_{n+1}=\mathbf{r}_n+\Delta t\,\mathbf{v}_{n+1/2},\qquad \mathbf{v}_{n+1}=\mathbf{v}_{n+1/2}+\tfrac{\Delta t}{2m}\mathbf{F}_{n+1}.
$$
It is time-reversible and **symplectic**: it exactly conserves a "shadow" Hamiltonian $\tilde H=H+O(\Delta t^2)$, so the true energy does not drift systematically but fluctuates with an amplitude proportional to $\Delta t^2$. That gives a precise test of an MD code and of a potential: the energy error must scale as $\Delta t^2$; any systematic drift indicates non-conservative forces (forces that are not the gradient of the energy — impossible with autograd forces — or discontinuities at a cutoff).

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

def velocity_verlet(pos, vel, force_fn, dt, n_steps, energy_fn, every=100):
    """Velocity Verlet (mass 1). Returns the total-energy history of each trajectory."""
    F = force_fn(pos); log = []
    for step in range(n_steps + 1):
        if step % every == 0:
            log.append(energy_fn(pos) + 0.5 * (vel**2).sum((1, 2)))
        vel = vel + 0.5 * dt * F            # half kick
        pos = pos + dt * vel                # drift
        F = force_fn(pos)                   # new forces
        vel = vel + 0.5 * dt * F            # half kick
    return pos, vel, torch.stack(log)

torch.manual_seed(0)
# 16 independent clusters starting from a perturbed cube, Maxwell-Boltzmann velocities at kT = 0.2
cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
pos0 = (cube - cube.mean(0)).expand(16, -1, -1).clone() + 0.03 * torch.randn(16, 8, 3)
vel0 = 0.2**0.5 * torch.randn(16, 8, 3); vel0 -= vel0.mean(1, keepdim=True)     # zero total momentum
for dt in (0.004, 0.002, 0.001):
    n = int(round(4.0 / dt))                                                       # t = 4 LJ time units
    _, _, Et = velocity_verlet(pos0, vel0, lj_forces, dt, n, lj_energy, every=n // 20)
    drift = (Et - Et[0]).abs().max(0).values.mean() / 8
    print(f"dt = {dt:.3f}: {n:5d} steps, max |E(t) - E(0)| per atom = {drift.item():.2e}")
```

**What you should see.** Over $t=4\tau$ for 16 independent clusters, the maximal energy deviation per atom is `1.66e-04` at $\Delta t=0.004$, `4.15e-05` at $\Delta t=0.002$ and `1.06e-05` at $\Delta t=0.001$: halving $\Delta t$ divides the error by 4.0 and then 3.9 — exactly the $\Delta t^2$ law of a second-order symplectic integrator.

**Notes.**

* Each step needs one force evaluation, i.e. one autograd reverse pass. With a learned potential this is the dominant cost; use `torch.no_grad()` nowhere inside the force function (forces need the graph) but do not set `create_graph` — no weight gradients are needed in MD.
* Remove the centre-of-mass momentum from the initial velocities (`vel0 -= vel0.mean(1, keepdim=True)`), otherwise the cluster drifts.
* In LJ units the typical stable time step for liquids is $\Delta t\approx0.005\tau$; for real systems with hydrogen, 0.5–1 fs.

!!! tip "Thermostats"
    Velocity Verlet samples the microcanonical (NVE) ensemble. For constant temperature use Langevin dynamics; the BAOAB splitting of Leimkuhler and Matthews has excellent configurational accuracy and is implemented in Exercise 28.13. Do not use velocity rescaling for production sampling: it does not generate the canonical distribution.

---

## 28.9 Molecular dynamics with a learned potential

Now the real test: replace the reference forces by learned ones and compare. A potential can have small test errors yet fail in MD — it may be unstable in rarely sampled regions, or its errors may be correlated in a way that shifts thermodynamic averages. We use the linear model of Section 28.6 (closed-form fit, so the block is fast) and run the same MD from the same held-out initial configurations and velocities with both potentials.

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps

X, _ = sample_clusters()
perm = torch.randperm(len(X))
X_tr, X_te = X[perm[:500]], X[perm[500:800]]
E_tr, F_tr, E_te, F_te = lj_energy(X_tr), lj_forces(X_tr), lj_energy(X_te), lj_forces(X_te)

# ---------- 1. fit the linear (SNAP-style) radial model of Section 28.6 ----------
def fcut(r):
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))
ETAS, RS = torch.tensor([4.0, 16.0]), torch.linspace(0.85, 2.85, 11)
def radial_acsf(pos):
    B, N, _ = pos.shape
    eye = torch.eye(N, dtype=torch.bool)
    d = pos[:, :, None, :] - pos[:, None, :, :]
    r = torch.sqrt((d**2).sum(-1) + eye)
    fc = fcut(r) * (~eye)
    return (torch.exp(-ETAS[:, None] * (r[..., None, None] - RS)**2) * fc[..., None, None]).sum(2).reshape(B, N, -1)
p = X_tr.clone().requires_grad_(True)
Gs = radial_acsf(p).sum(1)
J = torch.stack([torch.autograd.grad(Gs[:, k].sum(), p, retain_graph=True)[0] for k in range(Gs.shape[1])], -1)
A = torch.cat([torch.cat([Gs.detach() / 8, torch.ones(len(Gs), 1)], 1),
               0.3 * torch.cat([-J.reshape(-1, J.shape[-1]), torch.zeros(J[..., 0].numel(), 1)], 1)])
coef = torch.linalg.lstsq(A, torch.cat([E_tr / 8, 0.3 * F_tr.reshape(-1)])[:, None]).solution[:, 0]
ml_energy = lambda pos: radial_acsf(pos).sum(1) @ coef[:-1] + pos.shape[1] * coef[-1]
def ml_forces(pos):
    q = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(ml_energy(q).sum(), q)[0]

# ---------- 2. run the same MD with the reference and with the learned potential ----------
def md(pos, vel, energy_fn, force_fn, dt=0.002, n_steps=3000, every=10):
    F = force_fn(pos); E_tot, E_pot, r_nn = [], [], []
    for step in range(n_steps):
        vel = vel + 0.5 * dt * F; pos = pos + dt * vel; F = force_fn(pos); vel = vel + 0.5 * dt * F
        if step % every == 0:
            ep = energy_fn(pos)
            E_tot.append(ep + 0.5 * (vel**2).sum((1, 2))); E_pot.append(ep)
            r_nn.append(torch.cdist(pos, pos).add(10 * torch.eye(8)).min(-1).values.mean(-1))
    return pos, torch.stack(E_tot), torch.stack(E_pot), torch.stack(r_nn)

torch.manual_seed(1)
pos0 = X_te[:16].clone()                                  # start from held-out MC configurations
vel0 = 0.3**0.5 * torch.randn(16, 8, 3); vel0 -= vel0.mean(1, keepdim=True)
results = {}
for name, ef, ff in (("reference LJ", lj_energy, lj_forces), ("learned", ml_energy, ml_forces)):
    pos_end, Et, Ep, rnn = md(pos0, vel0, ef, ff)
    results[name] = pos_end
    print(f"{name:12s}: energy drift per atom {((Et - Et[0]).abs().max(0).values.mean() / 8).item():.1e}, "
          f"<E_pot>/atom {Ep[100:].mean().item() / 8:.4f}, <nearest-neighbour distance> {rnn[100:].mean().item():.4f}")
# the learned potential evaluated along its own trajectory vs the reference energy of the same configurations
with torch.no_grad():
    dE = (ml_energy(results["learned"]) - lj_energy(results["learned"])).abs().mean() / 8
print(f"|E_learned - E_LJ| per atom on the final learned-MD configurations: {dE.item():.1e}")
print(f"mean distance between final positions of the two trajectories: "
      f"{(results['learned'] - results['reference LJ']).norm(dim=-1).mean().item():.2f} sigma (chaos, not error)")
```

**What you should see.** Both trajectories conserve their *own* energy equally well (drift `7.5e-05` for the reference and `7.2e-05` for the learned potential per atom): learned forces are exact gradients of the learned energy, so energy conservation is inherited from autograd. The thermodynamic averages agree closely: $\langle E_\text{pot}\rangle$ is `-1.8572` versus `-1.8632` $\varepsilon$/atom and the mean nearest-neighbour distance `1.0951` versus `1.0933` $\sigma$. Along the learned trajectory the learned energy differs from the true LJ energy of the same configurations by only `2.5e-04` per atom. Yet after 3000 steps the two sets of trajectories are on average `0.86` $\sigma$ apart: MD is **chaotic** (positive Lyapunov exponents), and any tiny force difference grows exponentially. Validate learned potentials on *statistical* observables — averages, distributions, correlation functions, transport coefficients — never on individual trajectories.

---

## 28.10 Validation, uncertainty and active learning

A test-set MAE is necessary but far from sufficient. A potential is validated when it reproduces the **properties** the simulation is meant to predict, within the error bars of the reference method. A practical validation ladder:

1. **Parity plots** of energies and force components on held-out structures (by trajectory, temperature and phase), with MAE and RMSE; inspect the worst outliers.
2. **Static properties**: lattice constants, equations of state and elastic constants (Worked example 28.1), surface and vacancy energies, relaxed geometries (Worked example 28.2).
3. **Vibrational properties**: phonon frequencies from the autograd Hessian; imaginary modes at a known minimum are a red flag.
4. **Dynamical stability**: long NVE runs with $\Delta t^2$-scaling energy conservation; high-temperature and compressed runs that probe the repulsive wall.
5. **Thermodynamic and transport properties**: radial distribution functions, diffusion coefficients, melting points, compared with reference MD when affordable.

**Uncertainty.** Because test errors grow sharply outside the training distribution, a model should report when it is extrapolating. The cheapest practical estimator is a **committee** (ensemble) of models trained on bootstrap resamples or with different seeds: the spread of their predictions correlates with the error (Exercise 28.12, where the committee spread grows from $1.5\times10^{-3}$ to $2.6\times10^{-2}$ $\varepsilon$/atom as the clusters are compressed by 8%). Gaussian-process-based models (GAP) provide a posterior variance directly; see also [Chapter 30](30-uncertainty-bayesian.md).

**Active learning** closes the loop: run MD with the current model, compute the committee spread on the fly, send structures with high uncertainty to the reference method (DFT), add them to the training set, retrain, repeat. This "on-the-fly" strategy (Podryabinkin and Shapeev 2017; Smith et al. 2018; Vandermause et al. 2020) builds robust potentials with a few hundred to a few thousand DFT calculations.

---

## 28.11 From toy models to production

The tools of this chapter scale to research codes with a few changes:

* **Multiple elements**: one embedding vector (MPNN) or one atomic network (BP) per element; with ACSFs, element-resolved descriptors (separate sums over neighbour species).
* **Periodic systems**: neighbour lists with image shifts; stress from the strain derivative (Section 28.3) works unchanged.
* **Long-range physics**: electrostatics and dispersion are not local; add explicit terms (Ewald sums with learned charges, as in 4G-HDNNP or CENT, and $C_6/r^6$ dispersion) or long-range message passing.
* **Data**: energies, forces and (for variable-cell work) stresses from DFT with consistent settings (functional, $k$-points, smearing); exclude unconverged calculations.
* **Software**: TorchScript- or `torch.export`-compiled models ([Chapter 26](26-deployment.md)) are loaded by LAMMPS (pair styles for NequIP, Allegro, MACE), by ASE through a calculator (Section 28.7), or by OpenMM through `openmm-torch`. Pre-trained **foundation potentials** (MACE-MP-0, CHGNet, M3GNet, and others trained on the Materials Project and similar databases) cover most of the periodic table and can be fine-tuned with a few hundred system-specific DFT calculations ([Chapter 21](21-self-supervised-finetuning.md) covers fine-tuning).

---

## 28.12 Worked examples

### Worked example 28.1 — Equation of state and bulk modulus by automatic differentiation

Elastic properties are derivatives of the energy with respect to deformation, so autograd gives them directly, including higher derivatives that finite differences struggle with. We write the energy per atom of the fcc LJ crystal (shifted-force cutoff $2.5\sigma$) as a function of the volume per atom $V$ and compute
$$
P=-\frac{dE}{dV},\qquad B_0=-V\frac{dP}{dV}=V\frac{d^2E}{dV^2}\Big|_{V_0},\qquad B_0'=\frac{dB}{dP}\Big|_{V_0}=-1-V_0\frac{E'''(V_0)}{E''(V_0)},
$$
the equilibrium volume, the bulk modulus and its pressure derivative — the parameters of a Birch–Murnaghan or Vinet equation of state — with a triple backward pass.

```python
import torch
torch.set_default_dtype(torch.float64)
rc = 2.5
def phi(r): return 4 * (r**-12 - r**-6)
def dphi(r): return -48 * r**-13 + 24 * r**-7
RC = torch.tensor(rc)
def phi_sf(r): return torch.where(r < rc, phi(r) - phi(RC) - (r - rc) * dphi(RC), torch.zeros_like(r))
basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
g = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
frac = ((g + basis) / 4).reshape(-1, 3); N = len(frac)
i, j = torch.triu_indices(N, N, offset=1)
d0 = frac[i] - frac[j]; d0 = d0 - torch.round(d0)              # fractional pair vectors (fixed)

def energy_per_atom(V):                                          # E/N as a differentiable function of volume/atom
    a = (4 * V) ** (1 / 3)                                       # 4 atoms per conventional cubic cell
    return phi_sf((d0 * 4 * a).norm(dim=-1)).sum() / N

V = torch.tensor(1.0, requires_grad=True)
for it in range(8):                                              # Newton on P(V) = -dE/dV = 0
    E = energy_per_atom(V)
    dE, = torch.autograd.grad(E, V, create_graph=True)
    d2E, = torch.autograd.grad(dE, V)
    with torch.no_grad():
        V -= dE / d2E
E0 = energy_per_atom(V)
dE, = torch.autograd.grad(E0, V, create_graph=True)
d2E, = torch.autograd.grad(dE, V, create_graph=True)
d3E, = torch.autograd.grad(d2E, V)
B0 = V * d2E                                                     # B = -V dP/dV = V d2E/dV2
B0p = -1 - V * d3E / d2E                                         # B' = dB/dP
print(f"V0 = {V.item():.5f} sigma^3/atom   a0 = {(4 * V.item())**(1/3):.5f} sigma   E0 = {E0.item():.5f} eps/atom")
print(f"bulk modulus B0 = {B0.item():.3f} eps/sigma^3   B0' = {B0p.item():.3f}")
# Cross-check B0 by a finite-difference fit of E(V) near V0
Vs = V.detach() * torch.linspace(0.98, 1.02, 5)
Es = torch.stack([energy_per_atom(v) for v in Vs]).detach()
c = torch.linalg.lstsq(torch.stack([torch.ones(5), Vs - V.detach(), (Vs - V.detach())**2], 1), Es[:, None]).solution
print(f"quadratic fit: B0 = {(V.detach() * 2 * c[2, 0]).item():.3f} eps/sigma^3")
```

**What you should see.** Newton's method converges to $V_0=0.94546\sigma^3$/atom ($a_0=1.55800\sigma$, the same as Section 28.3, now reached through the volume), $E_0=-6.65408\varepsilon$/atom, $B_0=61.763\,\varepsilon/\sigma^3$ and $B_0'=8.173$. A quadratic fit to five energies within $\pm2\%$ of $V_0$ gives $B_0=61.939$: close, but contaminated by the cubic term — the autograd value is the exact derivative of this model. $B_0'\approx8$ is typical of the strongly anharmonic LJ repulsion (real rare-gas solids have $B'\approx7$–9).

**Discussion.**

1. `d0` holds the fractional pair vectors after the minimum-image reduction, computed once; the volume enters only through the lattice parameter, so each energy evaluation is a single vectorized norm.
2. `create_graph=True` is used for every derivative except the last one; each additional order costs roughly another backward pass.
3. The same pattern gives the full elastic tensor: differentiate the stress (Section 28.3) with respect to strain once more, $C_{\alpha\beta\gamma\delta}=V^{-1}\partial^2E/\partial\varepsilon_{\alpha\beta}\partial\varepsilon_{\gamma\delta}$, plus internal-relaxation corrections for non-Bravais lattices.

### Worked example 28.2 — Relaxed geometry and vibrational spectrum of LJ$_8$, reference versus learned

Fit the linear potential of Section 28.6 to the Monte Carlo data, relax a held-out cluster to a local minimum with L-BFGS, and compute the $24\times24$ Hessian with `torch.func.jacrev(jacrev(...))`. The six smallest eigenvalues must be zero (three translations, three rotations); the square roots of the remaining 18 are the vibrational frequencies (unit masses).

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps

X, _ = sample_clusters()
perm = torch.randperm(len(X))
X_tr, X_te = X[perm[:500]], X[perm[500:800]]
E_tr, F_tr, E_te, F_te = lj_energy(X_tr), lj_forces(X_tr), lj_energy(X_te), lj_forces(X_te)

# ---------- 1. fit the linear (SNAP-style) radial model of Section 28.6 ----------
def fcut(r):
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))
ETAS, RS = torch.tensor([4.0, 16.0]), torch.linspace(0.85, 2.85, 11)
def radial_acsf(pos):
    B, N, _ = pos.shape
    eye = torch.eye(N, dtype=torch.bool)
    d = pos[:, :, None, :] - pos[:, None, :, :]
    r = torch.sqrt((d**2).sum(-1) + eye)
    fc = fcut(r) * (~eye)
    return (torch.exp(-ETAS[:, None] * (r[..., None, None] - RS)**2) * fc[..., None, None]).sum(2).reshape(B, N, -1)
p = X_tr.clone().requires_grad_(True)
Gs = radial_acsf(p).sum(1)
J = torch.stack([torch.autograd.grad(Gs[:, k].sum(), p, retain_graph=True)[0] for k in range(Gs.shape[1])], -1)
A = torch.cat([torch.cat([Gs.detach() / 8, torch.ones(len(Gs), 1)], 1),
               0.3 * torch.cat([-J.reshape(-1, J.shape[-1]), torch.zeros(J[..., 0].numel(), 1)], 1)])
coef = torch.linalg.lstsq(A, torch.cat([E_tr / 8, 0.3 * F_tr.reshape(-1)])[:, None]).solution[:, 0]
ml_energy = lambda pos: radial_acsf(pos).sum(1) @ coef[:-1] + pos.shape[1] * coef[-1]
from torch.func import jacrev

def relax(energy_fn, x0, steps=200):
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=1, max_iter=steps, tolerance_grad=1e-10, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); e = energy_fn(x[None]).sum(); e.backward(); return e
    opt.step(closure)
    return x.detach()

def frequencies(energy_fn, x):
    H = jacrev(jacrev(lambda q: energy_fn(q.reshape(1, 8, 3)).sum()))(x.reshape(-1))   # (24, 24) Hessian
    w2 = torch.linalg.eigvalsh(H)
    return w2, torch.sqrt(w2.clamp(min=0))

start = X_te[0]                                           # a held-out configuration as the starting point
for name, ef in (("reference LJ", lj_energy), ("learned", ml_energy)):
    x = relax(ef, start)
    w2, w = frequencies(ef, x)
    print(f"{name:12s}: E_min = {ef(x[None]).item():.4f}, |max force| = "
          f"{torch.autograd.functional.jacobian(lambda q: ef(q[None]).sum(), x).abs().max().item():.1e}")
    print(f"   6 smallest eigenvalues: {[f'{v:.1e}' for v in w2[:6].tolist()]}")
    print(f"   vibrational frequencies (lowest 4, highest): {[round(v, 3) for v in w[6:10].tolist()]} ... {w[-1].item():.3f}")
```

**What you should see.** The reference relaxation ends at $E_\text{min}=-19.8215\varepsilon$ — the known global-minimum energy of LJ$_8$ ($-19.821489$), with residual forces `5.3e-07`. The six smallest Hessian eigenvalues are zero to within `5e-07`, as symmetry requires. The learned potential relaxes the same starting structure to $-19.8154\varepsilon$ (0.03% higher) and reproduces the vibrational spectrum to about 1.5%: lowest modes `[3.915, 5.536, 6.035, 7.854]` versus `[3.977, 5.552, 6.081, 7.877]`, highest `17.070` versus `17.111`.

**Discussion.**

1. Zero modes are a built-in test: an energy that is not exactly translation/rotation invariant gives non-zero eigenvalues for them.
2. `jacrev(jacrev(f))` (reverse-over-reverse) computes the full Hessian; for large systems use Hessian–vector products and an iterative eigensolver (Lanczos), or finite differences of autograd forces (the "frozen-phonon" method used with DFT).
3. Frequencies test the *curvature* of the PES, which energies and forces at thermal configurations constrain only indirectly; including a few Hessian-derived data (or more configurations near minima) improves them.

### Worked example 28.3 — Why forces matter: a data-efficiency study

How much is force data worth? We fit the linear model with an increasing number of training structures, either to energies only or to energies plus forces, and measure test errors.

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rc, r_on = 3.0, 2.5

# ---------- reference potential: LJ with a smooth switch to zero between r_on and rc ----------
def switch(r):
    x = ((r - r_on) / (rc - r_on)).clamp(0, 1)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
def lj_energy(pos):                                   # pos: (B, N, 3) -> (B,)
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6) * switch(r)).sum(-1)
def lj_forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]

# ---------- data: Metropolis Monte Carlo on 8-atom clusters at kT = 0.3 ----------
def sample_clusters(n_chains=64, n_atoms=8, kT=0.3, n_steps=3000, every=25, burn=500):
    cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
    pos = (cube - cube.mean(0)).expand(n_chains, -1, -1).clone() + 0.02 * torch.randn(n_chains, n_atoms, 3)
    E = lj_energy(pos); snaps = []; acc = 0
    ar = torch.arange(n_chains)
    for step in range(n_steps):
        k = torch.randint(0, n_atoms, (n_chains,))
        trial = pos.clone()
        trial[ar, k] += 0.3 * (torch.rand(n_chains, 3) - 0.5)
        Et = lj_energy(trial)
        inside = (trial - trial.mean(1, keepdim=True)).norm(dim=-1).max(1).values < 2.5   # container
        ok = inside & (torch.rand(n_chains) < torch.exp(-(Et - E) / kT))
        pos[ok], E[ok] = trial[ok], Et[ok]; acc += ok.float().mean().item()
        if step >= burn and step % every == 0:
            snaps.append(pos.clone())
    return torch.cat(snaps), acc / n_steps

X, _ = sample_clusters()
perm = torch.randperm(len(X))
X_tr, X_te = X[perm[:500]], X[perm[500:800]]
E_tr, F_tr, E_te, F_te = lj_energy(X_tr), lj_forces(X_tr), lj_energy(X_te), lj_forces(X_te)
def fcut(r):
    return torch.where(r < rc, 0.5 * (torch.cos(math.pi * r / rc) + 1), torch.zeros_like(r))
ETAS, RS = torch.tensor([4.0, 16.0]), torch.linspace(0.85, 2.85, 11)
def radial_acsf(pos):
    B, N, _ = pos.shape
    eye = torch.eye(N, dtype=torch.bool)
    d = pos[:, :, None, :] - pos[:, None, :, :]
    r = torch.sqrt((d**2).sum(-1) + eye)
    fc = fcut(r) * (~eye)
    return (torch.exp(-ETAS[:, None] * (r[..., None, None] - RS)**2) * fc[..., None, None]).sum(2).reshape(B, N, -1)
def design(Xs):
    p = Xs.clone().requires_grad_(True)
    Gs = radial_acsf(p).sum(1)
    J = torch.stack([torch.autograd.grad(Gs[:, k].sum(), p, retain_graph=True)[0] for k in range(Gs.shape[1])], -1)
    return torch.cat([Gs.detach(), 8 * torch.ones(len(Gs), 1)], 1), torch.cat([-J.detach(), torch.zeros(*J.shape[:3], 1)], -1)

A_E, A_F = design(X_tr); T_E, T_F = design(X_te)
print("  n_train | fit to      | energy MAE/atom | force MAE")
for n in (5, 20, 100):
    for use_forces in (False, True):
        rows, rhs = [A_E[:n] / 8], [E_tr[:n] / 8]
        if use_forces:
            rows.append(0.3 * A_F[:n].reshape(-1, A_F.shape[-1])); rhs.append(0.3 * F_tr[:n].reshape(-1))
        coef = torch.linalg.lstsq(torch.cat(rows), torch.cat(rhs)[:, None], driver="gelsd").solution[:, 0]
        e_mae = ((T_E @ coef - E_te).abs() / 8).mean().item(); f_mae = (T_F @ coef - F_te).abs().mean().item()
        print(f"  {n:7d} | {'E + F' if use_forces else 'E only':11s} | {e_mae:15.2e} | {f_mae:9.2e}")
```

**What you should see.** With 5 structures the energy-only fit has 23 parameters but only 5 equations: it is underdetermined, and its force error (`2.80e+00`, as large as the forces themselves) is useless; adding the forces of the same 5 structures (120 more equations) gives a force MAE of `1.27e-01` and an energy error three times lower. With 20 structures the energy-only model is still seven times worse on forces (`1.03e-01` versus `1.41e-02`). With 100 structures both converge; the energy-only fit is then slightly better on energies (it puts all its weight there). Each structure contributes one energy but $3N$ force components, and those components carry gradient information about the surface — the reason all modern MLIPs train on forces.

---

## 28.13 Exercises with full solutions

**Exercise 28.1 (★).** Find the minimum of the LJ dimer energy by gradient descent on the distance $r$ with Adam, and compare with $2^{1/6}$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
r = torch.tensor(1.5, requires_grad=True)
opt = torch.optim.Adam([r], lr=0.01)
for it in range(2000):
    E = 4 * (r**-12 - r**-6)
    opt.zero_grad(); E.backward(); opt.step()
print(f"r_min = {r.item():.6f}  (2^(1/6) = {2**(1/6):.6f}),  E_min = {(4 * (r**-12 - r**-6)).item():.6f}")
```

**Output.** `r_min = 1.122462  (2^(1/6) = 1.122462),  E_min = -1.000000`.

**Explanation.** The distance itself is the trainable parameter (a 0-dimensional tensor with `requires_grad=True`); `E.backward()` fills `r.grad` with $\phi'(r)$, and Adam drives it to zero. Setting $\phi'(r)=4(-12r^{-13}+6r^{-7})=0$ gives $r^6=2$, i.e. $r_\text{min}=2^{1/6}$ and $\phi(r_\text{min})=4(1/4-1/2)=-1$.

</details>

**Exercise 28.2 (★).** Implement the minimum-image convention for a general cell and test it on two atoms near opposite faces of a cubic box of side 10.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
def minimum_image(d, cell):
    """d: (..., 3) Cartesian displacements; cell: (3, 3) lattice vectors as rows."""
    frac = d @ torch.linalg.inv(cell)
    return (frac - torch.round(frac)) @ cell
cell = torch.diag(torch.tensor([10.0, 10.0, 10.0]))
a, b = torch.tensor([0.1, 5.0, 9.8]), torch.tensor([9.9, 5.0, 0.3])
print("naive distance        :", round((a - b).norm().item(), 4))
print("minimum-image distance:", round(minimum_image(a - b, cell).norm().item(), 4))
```

**Output.** `naive distance : 13.6488` and `minimum-image distance: 0.5385`.

**Explanation.** Convert the displacement to fractional coordinates with the inverse cell, subtract the nearest integer vector (wrapping each component into $[-\tfrac12,\tfrac12]$), and convert back. The displacement $(-9.8,0,9.5)$ becomes $(0.2,0,-0.5)$ with length $\sqrt{0.29}=0.5385$. For strongly skewed cells this simple wrap is not always the true minimum image; production neighbour lists search over neighbouring image cells.

</details>

**Exercise 28.3 (★).** Compare the cosine cutoff with the polynomial cutoff $1-10x^3+15x^4-6x^5$ ($x=r/r_c$): compute value, first and second derivative at $r_c$ with autograd.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
rc = 3.0
cos_cut = lambda r: 0.5 * (torch.cos(math.pi * r / rc) + 1)
def poly_cut(r):                       # 1 - 10x^3 + 15x^4 - 6x^5: value, 1st and 2nd derivative vanish at rc
    x = r / rc
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
for name, f in (("cosine", cos_cut), ("polynomial", poly_cut)):
    r = torch.tensor(rc, requires_grad=True)
    v = f(r)
    d1, = torch.autograd.grad(v, r, create_graph=True)
    d2, = torch.autograd.grad(d1, r)
    print(f"{name:10s}: f(rc) = {v.item():.1e}, f'(rc) = {d1.item():.1e}, f''(rc) = {d2.item():.3f}")
```

**Output.** `cosine : f(rc) = 0.0e+00, f'(rc) = -6.4e-17, f''(rc) = 0.548` and `polynomial: f(rc) = 0.0e+00, f'(rc) = 0.0e+00, f''(rc) = 0.000`.

**Explanation.** Both vanish with zero slope at $r_c$, so energies and forces are continuous. Only the polynomial also has a vanishing second derivative, so force constants (and phonon frequencies) are continuous too; with the cosine cutoff $f''(r_c)=\pi^2/(2r_c^2)=0.548$ for $r_c=3$.

</details>

**Exercise 28.4 (★).** Sum per-atom energies into per-structure energies for a batch of three structures with 3, 5 and 4 atoms using `index_add`, and verify against a loop.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
sizes = torch.tensor([3, 5, 4])                          # three structures with different atom counts
e_atom = torch.randn(int(sizes.sum()))                   # per-atom energies, concatenated
batch = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
E = torch.zeros(len(sizes)).index_add(0, batch, e_atom)  # scatter-add
loop = torch.stack([c.sum() for c in torch.split(e_atom, sizes.tolist())])
print("batch index :", batch.tolist())
print("index_add   :", [round(v, 4) for v in E.tolist()])
print("loop        :", [round(v, 4) for v in loop.tolist()])
```

**Output.** `batch index : [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]`; `index_add` and the loop both give `[-0.9312, -0.6733, -1.5372]`.

**Explanation.** `repeat_interleave(arange(3), sizes)` builds the batch vector (which structure each atom belongs to); `index_add(0, batch, e_atom)` adds every atom's energy into its structure's slot. This is the readout of every graph-batched MLIP and is differentiable, so forces flow back through it.

</details>

**Exercise 28.5 (★★).** Compute the $6\times6$ Hessian of the LJ dimer at its minimum with `torch.func`, and identify the zero modes and the stretching frequency.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.func import jacrev
torch.set_default_dtype(torch.float64)
def dimer_energy(x):                                     # x: flat (6,) positions of two atoms
    r = (x[:3] - x[3:]).norm()
    return 4 * (r**-12 - r**-6)
rmin = 2 ** (1 / 6)
x0 = torch.tensor([0.0, 0.0, 0.0, rmin, 0.0, 0.0])
H = jacrev(jacrev(dimer_energy))(x0)                     # (6, 6) Hessian = force-constant matrix
ev = torch.linalg.eigvalsh(H)
print("Hessian eigenvalues:", [round(v, 4) for v in ev.tolist()])
k = 4 * (156 * rmin**-14 - 42 * rmin**-8)                # phi''(r_min) analytically
print(f"phi''(r_min) = {k:.4f};  stretch eigenvalue = 2k = {2 * k:.4f};  omega = sqrt(2k) = {(2 * k)**0.5:.4f}")
```

**Output.** `Hessian eigenvalues: [-0.0, 0.0, 0.0, 0.0, 0.0, 114.2929]` and `phi''(r_min) = 57.1464;  stretch eigenvalue = 2k = 114.2929;  omega = sqrt(2k) = 10.6908`.

**Explanation.** Five eigenvalues vanish: three translations and two rotations (a linear molecule has only two). The stretching eigenvalue of the mass-weighted Hessian (unit masses) is $2k$ with $k=\phi''(r_\text{min})=4(156r^{-14}-42r^{-8})=57.146$; the factor 2 is $1/\mu$ for the reduced mass $\mu=1/2$, giving $\omega=\sqrt{k/\mu}=10.69$ in units of $\tau^{-1}$.

</details>

**Exercise 28.6 (★★).** For an fcc crystal ($a=1.55$, $4\times4\times4$ cells) count neighbours of one atom by shell and within $r_c=2.5$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
a, n = 1.55, 4
basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
g = torch.stack(torch.meshgrid(*[torch.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
frac = ((g + basis) / n).reshape(-1, 3); cell = a * n * torch.eye(3)
d = frac[:, None] - frac[None]; d = (d - torch.round(d)) @ cell
r = d.norm(dim=-1)[0, 1:]                                   # distances from atom 0 to all others
shells = torch.unique(torch.round(r / a, decimals=4), return_counts=True)
for dist, cnt in list(zip(*shells))[:4]:
    print(f"shell at r/a = {dist.item():.4f}: {cnt.item():2d} neighbours")
print("neighbours within rc = 2.5:", int((r < 2.5).sum()))
```

**Output.** Shells at $r/a=$ `0.7071`, `1.0000`, `1.2247`, `1.4142` with `12`, `6`, `24`, `12` neighbours, and `neighbours within rc = 2.5: 78`.

**Explanation.** The fcc shells at $a/\sqrt2$, $a$, $a\sqrt{3/2}$ and $a\sqrt2$ have 12, 6, 24 and 12 atoms. Within $2.5\sigma$ (about $1.61a$) there are 78 neighbours, the number that enters the per-atom cost of any local potential in a dense solid.

</details>

**Exercise 28.7 (★★).** Show that a naive MLP on flattened Cartesian coordinates is neither translation-, rotation- nor permutation-invariant.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
# A naive model: an MLP on the flattened Cartesian coordinates of 5 atoms
naive = torch.nn.Sequential(torch.nn.Linear(15, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
pos = torch.randn(5, 3)
Q, _ = torch.linalg.qr(torch.randn(3, 3)); perm = torch.tensor([1, 0, 2, 3, 4])
E = lambda p: naive(p.reshape(1, -1)).item()
print(f"original   : {E(pos):+.4f}")
print(f"translated : {E(pos + 1.0):+.4f}")
print(f"rotated    : {E(pos @ Q.T):+.4f}")
print(f"permuted   : {E(pos[perm]):+.4f}")
```

**Output.** `original : +0.2107`, `translated : +0.0776`, `rotated : -0.2915`, `permuted : -0.0164`.

**Explanation.** All four energies differ: the model would have to learn every symmetry from data, which is hopeless for realistic sizes ($N!$ permutations, a continuum of rotations), and it is not extensive either (its input size is fixed). Invariant descriptors or invariant/equivariant message passing remove these degrees of freedom exactly.

</details>

**Exercise 28.8 (★★).** Verify the time reversibility of velocity Verlet: integrate $n$ steps forward, reverse the velocities, integrate $n$ steps again, and measure the distance to the initial positions.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
def lj_energy(pos):
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6)).sum(-1)
def forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]
def verlet(pos, vel, dt, n):
    F = forces(pos)
    for _ in range(n):
        vel = vel + 0.5 * dt * F; pos = pos + dt * vel; F = forces(pos); vel = vel + 0.5 * dt * F
    return pos, vel
cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
pos0 = cube[None] + 0.03 * torch.randn(1, 8, 3); vel0 = 0.3 * torch.randn(1, 8, 3)
for n in (100, 500, 2000):
    p1, v1 = verlet(pos0, vel0, 0.002, n)               # forward
    p2, v2 = verlet(p1, -v1, 0.002, n)                  # reverse the velocities and integrate again
    print(f"{n:5d} steps forward + back: max |r_back - r_0| = {(p2 - pos0).abs().max().item():.1e}")
```

**Output.** `100 steps ... 6.9e-18`, `500 steps ... 1.8e-15`, `2000 steps ... 1.9e-12`.

**Explanation.** In exact arithmetic velocity Verlet is exactly time-reversible, so the error would be zero. In floating point, round-off errors of order $10^{-16}$ are amplified by the chaotic dynamics — exponential growth with the Lyapunov exponent — from `6.9e-18` after 100 steps to `1.9e-12` after 2000. This is the same chaos that separates the two trajectories of Section 28.9.

</details>

**Exercise 28.9 (★★).** Demonstrate the silent failure when forces are computed without `create_graph=True` during training.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
# A tiny per-atom model E = sum_i MLP(descriptor_i); compare parameter gradients of the FORCE loss
net = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
def energy(pos):                                        # descriptor: distance of each atom to the centroid
    d = (pos - pos.mean(1, keepdim=True)).norm(dim=-1, keepdim=True)
    return net(d).sum((1, 2))
pos = torch.randn(4, 5, 3); F_ref = torch.randn(4, 5, 3)
for create_graph in (True, False):
    net.zero_grad()
    p = pos.clone().requires_grad_(True)
    E = energy(p)
    F = -torch.autograd.grad(E.sum(), p, create_graph=create_graph, retain_graph=True)[0]
    loss = (F - F_ref).pow(2).mean() + 0.0 * E.sum()    # the energy term keeps the graph alive
    loss.backward()
    print(f"create_graph={create_graph!s:5s}: F.requires_grad={F.requires_grad!s:5s} "
          f"grad norm of first layer = {net[0].weight.grad.norm().item():.4f}")
```

**Output.** `create_graph=True : F.requires_grad=True  grad norm of first layer = 0.0087` and `create_graph=False: F.requires_grad=False grad norm of first layer = 0.0000`.

**Explanation.** With `create_graph=False` the returned forces are plain tensors (`requires_grad=False`). The force loss is then a constant with respect to the weights, and the backward pass only sees the (here zero-weighted) energy term, so the weight gradient is exactly zero — no error, no warning. With a non-zero energy weight the model would train *on energies only* and the bug could go unnoticed for a long time. `retain_graph=True` is needed in the `False` case because the energy term is backpropagated afterwards through the same graph.

</details>

**Exercise 28.10 (★★).** Fit a linear radial model to **forces only**. Show that the energies are then determined only up to a constant, and fix the constant with the mean energy.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
# Force-only fitting of a linear pair model: energies are determined only up to a constant
rc = 3.0
def lj_energy(pos):
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6)).sum(-1)
RS = torch.linspace(0.8, 3.0, 23)
def G(pos):                                             # sum over atoms of radial basis functions
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    fc = 0.5 * (torch.cos(math.pi * r.clamp(max=rc) / rc) + 1)
    return (torch.exp(-25 * (r[..., None] - RS)**2) * fc[..., None]).sum(1)        # (B, K)
cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
X = cube[None] + 0.05 * torch.randn(300, 8, 3)
p = X.clone().requires_grad_(True)
F = -torch.autograd.grad(lj_energy(p).sum(), p)[0]
g = G(p)
J = torch.stack([torch.autograd.grad(g[:, k].sum(), p, retain_graph=True)[0] for k in range(len(RS))], -1)
w = torch.linalg.lstsq(-J.reshape(-1, len(RS)), F.reshape(-1, 1)).solution[:, 0]     # forces only
with torch.no_grad():
    E_ref, E_fit = lj_energy(X), G(X) @ w
    off = (E_ref - E_fit).mean()
print(f"force RMSE: {((-J @ w) - F).pow(2).mean().sqrt().item():.2e}")
print(f"energy error before fixing the constant: mean {off.item():+.3f}, std {(E_ref - E_fit).std().item():.2e}")
print(f"after adding the constant ({off.item():+.3f}): energy RMSE {(E_fit + off - E_ref).pow(2).mean().sqrt().item():.2e}")
```

**Output.** `force RMSE: 1.23e-01`; `energy error before fixing the constant: mean +7857.055, std 8.17e-03`; `after adding the constant (+7857.055): energy RMSE 8.16e-03`.

**Explanation.** Forces are derivatives, so they are blind to any energy contribution that is constant over the data set. Here the sum of all Gaussians over all pairs is nearly constant for these perturbed cubes (28 pairs in a narrow range of distances), so the least-squares solution can carry a huge component along that direction: a mean offset of several thousand $\varepsilon$, with a standard deviation of only `8.17e-03`. Adding the constant recovers the energies to `8.16e-03`. In practice, include at least some energies (or fit only the per-element reference energies to them).

</details>

**Exercise 28.11 (★★★).** Compute the stress tensor of a sheared (monoclinic) fcc supercell with thermal disorder by the strain derivative, and check it against the virial formula.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
rc = 2.5
def phi(r): return 4 * (r**-12 - r**-6)
def dphi(r): return -48 * r**-13 + 24 * r**-7
RC = torch.tensor(rc)
def phi_sf(r): return torch.where(r < rc, phi(r) - phi(RC) - (r - rc) * dphi(RC), torch.zeros_like(r))
basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
g = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
frac = ((g + basis) / 4).reshape(-1, 3)
torch.manual_seed(0); frac = frac + 0.005 * torch.randn_like(frac)      # thermal-like disorder
i, j = torch.triu_indices(len(frac), len(frac), offset=1)
def energy(cell):
    d = frac[i] - frac[j]; d = (d - torch.round(d)) @ cell
    return phi_sf(d.norm(dim=-1)).sum()
# a sheared (monoclinic) cell: still safe for the minimum image because rc < half of each width
cell = 1.56 * 4 * torch.eye(3); cell[1, 0] = 0.4
V = torch.det(cell)
eps = torch.zeros(3, 3, requires_grad=True)
sig = torch.autograd.grad(energy(cell @ (torch.eye(3) + eps)), eps)[0] / V
sig = 0.5 * (sig + sig.T)
d = frac[i] - frac[j]; d = (d - torch.round(d)) @ cell; r = d.norm(dim=-1); m = r < rc
vir = ((dphi(r[m]) - dphi(RC))[:, None, None] * d[m][:, :, None] * d[m][:, None, :] / r[m][:, None, None]).sum(0) / V
print("autograd stress:\n", sig.numpy().round(5))
print(f"max |autograd - virial| = {(sig - vir).abs().max().item():.1e}")
```

**Output.** The stress matrix has diagonal elements `-3.33956`, `-3.69963`, `-2.45069` and a large shear component $\sigma_{xy}=$ `3.75767` (with $\sigma_{xz}=0.23428$, $\sigma_{yz}=0.14521$), and `max |autograd - virial| = 1.3e-15`.

**Explanation.** The strain derivative works for any cell shape and any model, while the virial formula is pair-potential specific; they agree to round-off. The shear (`cell[1, 0] = 0.4`) produces large off-diagonal stresses $\sigma_{xy}$, and the disorder breaks the cubic symmetry of the diagonal. Note that the minimum image in fractional coordinates remains valid here only because $r_c$ is well below half the cell width in every direction.

</details>

**Exercise 28.12 (★★★).** Build a committee of 8 bootstrap linear energy-and-force models from 60 training structures and compare committee error and committee spread in distribution and on clusters compressed by 4% and 8%.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
# Committee (bootstrap ensemble) of linear energy+force models: does disagreement flag extrapolation?
def lj_energy(pos):
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6)).sum(-1)
RS = torch.linspace(0.8, 3.0, 23)
def G(pos):                                               # (B, K): summed radial basis
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return torch.exp(-25 * (r[..., None] - RS)**2).sum(1)
def rows(X):                                              # energy rows and force rows of the design matrix
    p = X.clone().requires_grad_(True)
    g = G(p)
    J = torch.stack([torch.autograd.grad(g[:, k].sum(), p, retain_graph=True)[0] for k in range(len(RS))], -1)
    E, F = lj_energy(p), -torch.autograd.grad(lj_energy(p).sum(), p)[0]
    return g.detach(), -J.detach(), E.detach(), F.detach()
cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
cube = cube - cube.mean(0)
g, J, E, F = rows(cube[None] + 0.05 * torch.randn(60, 8, 3))          # small training set
committee = []
for m in range(8):                                                     # bootstrap over structures
    idx = torch.randint(0, len(g), (len(g),))
    A = torch.cat([torch.cat([g[idx], torch.ones(len(idx), 1)], 1),
                   torch.cat([J[idx].reshape(-1, len(RS)), torch.zeros(len(idx) * 24, 1)], 1)])
    y = torch.cat([E[idx], F[idx].reshape(-1)])
    committee.append(torch.linalg.lstsq(A, y[:, None]).solution[:, 0])
W = torch.stack(committee)                                             # (8, K + 1)
for name, scale in (("in-distribution", 1.0), ("compressed 4%", 0.96), ("compressed 8%", 0.92)):
    Xt = scale * cube[None] + 0.05 * torch.randn(200, 8, 3)
    preds = torch.cat([G(Xt), torch.ones(200, 1)], 1) @ W.T            # (200, 8 models)
    err = (preds.mean(1) - lj_energy(Xt)).abs().mean() / 8
    print(f"{name:16s}: committee error/atom {err.item():.2e}   spread/atom {(preds.std(1).mean() / 8).item():.2e}")
```

**Output.** `in-distribution : committee error/atom 1.20e-03   spread/atom 1.45e-03`, `compressed 4% : 2.13e-03 / 4.19e-03`, `compressed 8% : 1.86e-02 / 2.59e-02`.

**Explanation.** Each model is fitted to a bootstrap resample of the 60 training structures (energies and forces). On in-distribution test data the error and the spread are both about $10^{-3}$ $\varepsilon$/atom. Under compression, where short distances absent from the training set appear, the error grows by more than an order of magnitude and the spread grows with it. The spread is not a calibrated error bar (it can under- or over-estimate), but its *increase* is a reliable extrapolation flag — the trigger of active learning.

</details>

**Exercise 28.13 (★★★).** Implement Langevin dynamics with the BAOAB splitting and check that the kinetic temperature matches the target for $k_BT=0.1$ and $0.2$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
def lj_energy(pos):
    i, j = torch.triu_indices(pos.shape[1], pos.shape[1], offset=1)
    r = (pos[:, i] - pos[:, j]).norm(dim=-1)
    return (4 * (r**-12 - r**-6)).sum(-1)
def forces(pos):
    p = pos.clone().requires_grad_(True)
    return -torch.autograd.grad(lj_energy(p).sum(), p)[0]
def baoab(pos, vel, dt, gamma, kT, n):
    """Langevin dynamics, BAOAB splitting (Leimkuhler-Matthews), unit masses."""
    c1 = torch.exp(torch.tensor(-gamma * dt)); c2 = torch.sqrt((1 - c1**2) * kT)
    F = forces(pos); temps = []
    for step in range(n):
        vel = vel + 0.5 * dt * F                                   # B
        pos = pos + 0.5 * dt * vel                                 # A
        vel = c1 * vel + c2 * torch.randn_like(vel)                # O (exact Ornstein-Uhlenbeck step)
        pos = pos + 0.5 * dt * vel                                 # A
        F = forces(pos); vel = vel + 0.5 * dt * F                  # B
        if step >= n // 2:
            v = vel - vel.mean(1, keepdim=True)
            temps.append((v**2).sum((1, 2)) / (3 * pos.shape[1] - 3))   # equipartition, minus 3 COM dof
    return torch.stack(temps).mean()
cube = 1.12 * torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.float64)
pos = cube[None].repeat(32, 1, 1) + 0.02 * torch.randn(32, 8, 3)
for kT in (0.1, 0.2):
    print(f"target kT = {kT}: measured kinetic temperature {baoab(pos, torch.zeros_like(pos), 0.005, 1.0, kT, 3000).item():.4f}")
```

**Output.** `target kT = 0.1: measured kinetic temperature 0.1026` and `target kT = 0.2: measured kinetic temperature 0.1985`.

**Explanation.** B is a half kick with the forces, A a half drift, O the exact solution of the Ornstein–Uhlenbeck process $d\mathbf{v}=-\gamma\mathbf{v}\,dt+\sqrt{2\gamma k_BT}\,d\mathbf{W}$ over one step: $\mathbf{v}\leftarrow c_1\mathbf{v}+\sqrt{(1-c_1^2)k_BT}\,\boldsymbol{\xi}$ with $c_1=e^{-\gamma\Delta t}$. The kinetic temperature is $\sum m v^2/(3N-3)$, after subtracting the centre-of-mass velocity (three degrees of freedom). The measured values agree with the targets to within 3% (statistical error of 1500 correlated samples on 32 clusters).

</details>

---

## 28.14 Projects

!!! example "Project 28.1 — A Morse/LJ binary alloy potential"
    Generate MC data for a binary cluster or periodic cell with two species interacting through different Morse parameters (A–A, B–B, A–B). Implement element-resolved ACSFs and one atomic network per element, train on energies and forces, and compare with a two-species SchNet (one embedding vector per element). Validate mixing energies, the radial distribution functions of each pair, and the vibrational density of states from velocity autocorrelation functions.

!!! example "Project 28.2 — A three-body potential that needs angles"
    Replace the pair reference by the Stillinger–Weber potential for silicon (two-body plus a three-body term favouring tetrahedral angles). Show that radial-only descriptors fail while ACSFs with angular terms, a PaiNN-style equivariant model, or a linear ACE-like basis with three-body products succeed. Compute the diamond lattice constant, bulk modulus and the phonon frequencies at $\Gamma$ with autograd, and the energy-volume curves of diamond, β-tin and simple cubic structures.

!!! example "Project 28.3 — Active learning on the fly"
    Start from 20 configurations of an LJ cluster at $k_BT=0.2$. Run Langevin MD at $k_BT=0.5$ with a committee of models; whenever the committee spread exceeds a threshold, compute the reference energy and forces of the current configuration, add it to the training set and refit. Plot the number of reference calls versus simulation time and the final test error at $k_BT=0.5$, and compare with random sampling of the same number of configurations.

!!! example "Project 28.4 — Magnetic interatomic potentials"
    Extend a learned potential to include atomic magnetic moments: generate data from a Heisenberg-plus-pair model $E=\sum_{i<j}\phi(r_{ij})-\sum_{i<j}J(r_{ij})\,\mathbf{m}_i\cdot\mathbf{m}_j$ with a distance-dependent exchange $J(r)$, and design a model that is invariant under *joint* rotations of positions and spins (and, without spin–orbit coupling, under separate spin rotations). Learn both forces and effective magnetic fields $-\partial E/\partial\mathbf{m}_i$ with autograd and run coupled spin–lattice dynamics. Compare the learned $J(r)$ with the reference — the starting point of spin–lattice machine-learned potentials for magnetic materials.

---

## 28.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Long-range electrostatics, charge transfer and different charge states | Learned charges with Ewald summation (4G-HDNNP, CENT), latent long-range message passing, self-consistent field-based models | Physical Review Letters, Nature Communications, Journal of Chemical Theory and Computation, npj Computational Materials |
| Reliable uncertainty and robustness in long MD | Calibrated ensembles, last-layer Bayesian methods, conformal prediction for forces, stability-aware training against unphysical collapses | Journal of Chemical Physics, Machine Learning: Science and Technology, NeurIPS, ICML |
| Universal foundation potentials across the periodic table | Large equivariant models (MACE-MP, eSEN, Orb, UMA-style models) pre-trained on millions of DFT calculations, fine-tuning and distillation into fast models | Nature, Nature Machine Intelligence, npj Computational Materials, NeurIPS |
| Magnetism and spin–lattice coupling | Spin-dependent descriptors and equivariant models for non-collinear moments, learned exchange and DMI, coupled spin–lattice dynamics | Physical Review B, npj Computational Materials, Physical Review Materials |
| Beyond energies: learning electronic structure | Equivariant prediction of Hamiltonians, densities and Wannier tight-binding models (DeepH, PhiSNet, MACE-H), giving band structures, Berry curvature and transport from learned operators | Nature Computational Science, Physical Review Letters, Nature Communications |

---

## 28.16 Summary

* An interatomic potential maps positions and species to an energy; forces, stresses and force constants are its derivatives, obtained exactly with autograd (`-autograd.grad(E, pos)`, the strain derivative, `jacrev(jacrev(...))`).
* Physical symmetries — translation, rotation, reflection, permutation — plus locality, extensivity and smoothness must be built into the model, not learned.
* Never take the norm of a zero vector in a model you will differentiate twice: select pairs first or use a safe norm.
* Behler–Parrinello potentials sum atomic networks of symmetry-function descriptors; message-passing potentials learn the representation with gather/scatter (`h[src]`, `index_add`) on batched graphs; equivariant features carry vectors and tensors and give higher body order cheaply.
* Training on forces needs `create_graph=True`; forgetting it fails silently. Forces dominate data efficiency.
* Linear models in complete bases (SNAP, MTP, ACE) are fitted in closed form and are strong baselines; neural networks need careful optimization (L-BFGS or Kalman filters for small models).
* Velocity Verlet conserves energy with $O(\Delta t^2)$ fluctuations; learned potentials inherit exact energy conservation from autograd forces; validate them on statistical observables, static and vibrational properties, and use committees to detect extrapolation.

**Quiz:** [100 questions on this chapter](../quizzes/28-ml-interatomic-potentials-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.autograd.grad` (`create_graph`, `retain_graph`), `torch.func` (`jacrev`, `hessian`, `vmap`), `Tensor.index_add_`, `torch.linalg.lstsq` — [https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/).
* J. Behler, M. Parrinello, "Generalized neural-network representation of high-dimensional potential-energy surfaces", *Physical Review Letters* (2007); J. Behler, "Atom-centered symmetry functions for constructing high-dimensional neural network potentials", *Journal of Chemical Physics* (2011); J. Behler, "Four generations of high-dimensional neural network potentials", *Chemical Reviews* (2021).
* A. P. Bartók, M. C. Payne, R. Kondor, G. Csányi, "Gaussian approximation potentials", *Physical Review Letters* (2010).
* A. P. Thompson et al., "Spectral neighbor analysis method (SNAP)", *Journal of Computational Physics* (2015); A. V. Shapeev, "Moment tensor potentials", *Multiscale Modeling & Simulation* (2016); R. Drautz, "Atomic cluster expansion for accurate and transferable interatomic potentials", *Physical Review B* (2019).
* K. T. Schütt et al., "SchNet: a continuous-filter convolutional neural network for modeling quantum interactions", NeurIPS (2017); K. T. Schütt, O. Unke, M. Gastegger, "Equivariant message passing for the prediction of tensorial properties and molecular spectra (PaiNN)", ICML (2021).
* S. Batzner et al., "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials (NequIP)", *Nature Communications* (2022); I. Batatia et al., "MACE: higher order equivariant message passing neural networks for fast and accurate force fields", NeurIPS (2022).
* S. N. Pozdnyakov et al., "Incompleteness of atomic structure representations", *Physical Review Letters* (2020).
* E. V. Podryabinkin, A. V. Shapeev, "Active learning of linearly parametrized interatomic potentials", *Computational Materials Science* (2017).
* B. Leimkuhler, C. Matthews, *Molecular Dynamics: With Deterministic and Stochastic Numerical Methods*, Springer (2015); D. Frenkel, B. Smit, *Understanding Molecular Simulation*, Academic Press (2002).
