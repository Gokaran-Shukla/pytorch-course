# Chapter 32 — Capstone projects

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Plan and execute a multi-week deep-learning project: milestones, baselines, ablations, evaluation and write-up.
    2. Combine the course's tools (tensors and autograd, `nn.Module`, data pipelines, training loops, architectures, performance and deployment) in one coherent codebase.
    3. Build at least one scientific-ML system end to end: a learned interatomic potential, a neural operator, a differentiable tight-binding model, a neural quantum state, or a crystal graph network.
    4. Build at least one mainstream system end to end: a small GPT, a vision model with calibrated outputs, a flow-matching generator, a PPO agent, an optimized training pipeline, a distributed trainer, or a deployed model.
    5. Evaluate a project honestly with the statistics and engineering practices of [Chapter 31](31-research-engineering.md), and present it as a reproducible repository with a short report.

**Prerequisites:** the whole course. Each capstone lists the chapters it draws on most.

!!! note "Running the code"
    Every code block is self-contained and runs on a CPU in seconds to about a minute. Each block calls `torch.set_num_threads(1)` so that it behaves well (and times reproducibly) on shared machines; delete that line to use all cores of your own computer.

---

## 32.1 How to run a capstone

Each of the twelve capstones below is sized for **three to six weeks** of part-time work and has the same anatomy:

- **Goal** — what you will have built and what question it answers.
- **Chapters used** — where to look things up.
- **Milestones** — weekly checkpoints, each ending in something you can run and measure.
- **Starter code** — a small, runnable skeleton (it runs on a laptop CPU in seconds to a minute) that fixes the interfaces and demonstrates the core mechanism. It is deliberately minimal: your job is to grow it into the full project.
- **Evaluation criteria** — the numbers and artefacts that decide whether the project succeeded.
- **Stretch goals** — for those who finish early or want a publishable extension.
- **Reference solution sketch** — the design decisions, hyperparameters and pitfalls of a complete solution, at the level of detail a supervisor would give.

**A generic schedule.**

| Week | Deliverable |
|---|---|
| 1 | Spec sheet (Chapter 31), data pipeline with tests, the starter running, a trivial baseline evaluated |
| 2 | The core model trained at small scale; overfits a tiny batch; first honest evaluation |
| 3 | Full-scale training; configs and logging in place; seeds measured |
| 4 | Ablations (at least two), with paired seeds and confidence intervals |
| 5 | Stretch goal or scale-up; performance profiling |
| 6 | Report (4–8 pages), cleaned repository, one-command reproduction, short talk |

**A generic rubric (100 points).** Correctness and testing (25): unit tests for shapes, gradients and the physical or logical invariants of the problem. Results (25): the evaluation criteria met, compared with a sensible baseline. Experimental rigour (20): seeds, confidence intervals, fair tuning budgets, ablations. Engineering (15): configs, logging, reproducibility, clean layout. Communication (15): report, figures, honest discussion of limitations.

!!! tip "Use the starters as tests"
    Every starter prints a few numbers. When you refactor the starter into a package, keep a test that reproduces those numbers (a golden test, [Chapter 31](31-research-engineering.md)) until you deliberately change the behaviour.

---

## 32.2 Capstone 1 — A machine-learned interatomic potential and molecular dynamics

**Goal.** Train a Behler–Parrinello-style neural network potential on energies and forces of small Lennard-Jones clusters, validate it against the true potential, and run stable molecular dynamics with it. The question: how much data and which descriptor resolution are needed for energy-conserving MD?

**Chapters used.** [4](04-autograd-basics.md)–[5](05-autograd-advanced.md) (forces through autograd, `create_graph`), [8](08-losses-optimizers.md) (multi-term losses), [17](17-graph-neural-networks.md) (message passing for the stretch goal), [28](28-ml-interatomic-potentials.md) (descriptors, energy+force training, MD), [30](30-uncertainty-bayesian.md) (ensembles for uncertainty).

**Milestones.**

1. Reference data: relax LJ$_N$ clusters ($N=7,13,38$), sample configurations by perturbation and by high-temperature MD with the true potential; store positions, energies, forces. Test that forces equal $-\nabla E$ (finite differences) and sum to zero.
2. Descriptor: radial (and, in week 3, angular) symmetry functions with a smooth cutoff; test rotation/translation/permutation invariance.
3. Model and training: per-atom MLP, total energy as the sum of atomic energies; loss $w_E\,\mathrm{MSE}(E)/N^2+w_F\,\mathrm{MSE}(\mathbf F)$; report energy MAE per atom and force RMSE on a held-out set.
4. MD: velocity Verlet in the NVE ensemble with the learned forces; measure total-energy drift over $10^4$ steps and compare the radial distribution function with true-potential MD.
5. Ablations: force weight, number of radial functions, data size; uncertainty with a 4-member ensemble.

**Starter code.**

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
N_AT = 7
IU = torch.triu_indices(N_AT, N_AT, 1)

def lj_energy(R):                                   # R: (B, N, 3), reduced units (eps = sigma = 1)
    r = (R[:, IU[0]] - R[:, IU[1]]).norm(dim=-1)
    return (4 * (r ** -12 - r ** -6)).sum(-1)

def energy_and_forces(energy_fn, R, create_graph=False):
    R = R.detach().requires_grad_(True)
    E = energy_fn(R)
    (g,) = torch.autograd.grad(E.sum(), R, create_graph=create_graph)
    return (E, -g) if create_graph else (E.detach(), -g.detach())

# 1. Reference data: relax one cluster, then perturb it
R0 = torch.randn(1, N_AT, 3) * 0.8
R0.requires_grad_(True)
opt = torch.optim.LBFGS([R0], max_iter=500, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad(); e = lj_energy(R0).sum(); e.backward(); return e
opt.step(closure)
R0 = R0.detach()
print(f"relaxed LJ7 energy {lj_energy(R0).item():.4f}  (global minimum is -16.5054)")
R = R0 + 0.04 * torch.randn(400, N_AT, 3)
E, F = energy_and_forces(lj_energy, R)

# 2. Descriptor: radial symmetry functions with a cosine cutoff
ETAS = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0]); RS = torch.tensor([0.9, 1.1, 1.3, 1.6, 2.0]); RC = 3.0
def descriptors(R):                                  # (B, N, 3) -> (B, N, 25)
    d = R[:, :, None, :] - R[:, None, :, :]
    eye = torch.eye(N_AT, dtype=torch.bool)
    r = (d ** 2).sum(-1).masked_fill(eye, 1.0).sqrt()   # fill diagonal before sqrt: no NaN gradients
    fc = torch.where(r < RC, 0.5 * (torch.cos(torch.pi * r / RC) + 1), torch.zeros_like(r)).masked_fill(eye, 0)
    g = torch.exp(-ETAS[:, None] * (r[..., None, None] - RS[None, :]) ** 2) * fc[..., None, None]
    return g.sum(2).flatten(-2)

# 3. Model: sum of atomic energies
class BPNN(nn.Module):
    def __init__(self, d_in=25, h=32):
        super().__init__()
        self.atom = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.register_buffer("mu", torch.zeros(d_in)); self.register_buffer("sd", torch.ones(d_in))
    def forward(self, R):
        G = (descriptors(R) - self.mu) / self.sd
        return self.atom(G).squeeze(-1).sum(-1)

model = BPNN()
G = descriptors(R)
model.mu.copy_(G.mean((0, 1))); model.sd.copy_(G.std((0, 1)) + 1e-6)
E_shift = (E / N_AT).mean()                          # per-atom reference energy
train, test = slice(0, 320), slice(320, 400)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
E_var, F_var = E[train].var(), F[train].var()          # scale both terms to order one
for step in range(500):
    idx = torch.randint(0, 320, (32,))
    Ep, Fp = energy_and_forces(lambda r: model(r) + N_AT * E_shift, R[idx], create_graph=True)
    loss = ((Ep - E[idx]) ** 2).mean() / E_var + ((Fp - F[idx]) ** 2).mean() / F_var
    opt.zero_grad(); loss.backward(); opt.step()
Ep, Fp = energy_and_forces(lambda r: model(r) + N_AT * E_shift, R[test])
print(f"test energy MAE/atom {((Ep - E[test]).abs().mean() / N_AT).item():.4f}   "
      f"force RMSE {((Fp - F[test]) ** 2).mean().sqrt().item():.4f}   (force std {F.std().item():.3f})")

# 4. A short NVE run with the learned forces (velocity Verlet)
x, v, dt = R0.clone(), 0.05 * torch.randn(1, N_AT, 3), 0.002
v -= v.mean(1, keepdim=True)                          # no centre-of-mass drift
pot = lambda r: model(r) + N_AT * E_shift
_, f = energy_and_forces(pot, x)
energies = []
for step in range(200):
    v = v + 0.5 * dt * f
    x = x + dt * v
    e, f = energy_and_forces(pot, x)
    v = v + 0.5 * dt * f
    energies.append((e + 0.5 * (v ** 2).sum()).item())
print(f"learned-potential NVE: total energy drift over 200 steps {energies[-1] - energies[0]:+.2e}")
print(f"true LJ energy at the final frame {lj_energy(x).item():.4f}, learned {pot(x).item():.4f}")
```

**What you should see:** the relaxed cluster reaches $-16.5054$, the known global minimum of LJ$_7$ (a pentagonal bipyramid). On 80 held-out perturbed configurations the energy MAE is about 0.03 per atom and the force RMSE about 2.0 against a force standard deviation of about 9.6 — a rough model after 500 steps on 320 configurations, as expected for a starter. The short NVE run with the learned forces conserves the *learned* total energy to about $10^{-7}$ (velocity Verlet is symplectic and the learned forces are exact gradients of the learned energy), and at the final frame the true LJ energy ($\approx-16.43$) and the learned one ($\approx-16.26$) differ by about 0.17. Energy conservation tests the integrator and force consistency; agreement with the true potential tests the model — milestones 3 and 4 tighten both.

**Evaluation criteria.** Energy MAE below 1% of the cohesive energy per atom and force RMSE below 5% of the force standard deviation on held-out configurations; NVE energy drift below $10^{-4}$ per atom per 1000 steps at $\Delta t=0.002$; the radial distribution function from learned-potential MD within the statistical error of the reference MD; invariance tests passing to $10^{-10}$ in `float64`.

**Stretch goals.** Angular (three-body) symmetry functions; a message-passing potential (SchNet-like) with continuous-filter convolutions, compared at equal parameter count; periodic boundary conditions for a bulk LJ liquid with neighbour lists; on-the-fly active learning with an ensemble ([Chapter 30](30-uncertainty-bayesian.md)); `torch.compile` of the energy+force function and a speed comparison.

**Reference solution sketch.** Generate data at three temperatures plus the relaxed minima of LJ$_7$, LJ$_{13}$ and LJ$_{38}$, a few thousand configurations in total; split by *trajectory*, not by frame, to avoid near-duplicate leakage. Use 8–16 radial and 8 angular functions per atom with $r_c=3\sigma$, standardize descriptors with training statistics stored as buffers, and train a 2×64 SiLU atomic network with AdamW (lr $10^{-3}$, cosine decay) on $\mathcal L=\mathrm{MSE}(E)/N^2+10\,\mathrm{MSE}(\mathbf F)$ — force supervision gives $3N$ labels per configuration and dominates accuracy. Smooth activations and a smooth cutoff (value *and* derivative zero at $r_c$) are essential for energy conservation; ReLU makes forces discontinuous and MD drifts. Train in `float64` or at least compute forces in `float64` for MD. Expected outcome: force RMSE of a few percent, drift orders of magnitude below the thermal energy scale over $10^4$ steps, and an ensemble whose force spread correlates with the true error (Spearman $\rho>0.6$).

---

## 32.3 Capstone 2 — A Fourier neural operator for PDE surrogates

**Goal.** Learn the solution operator of a time-dependent PDE — map an initial condition to the solution at a later time — with a Fourier neural operator (FNO), test **resolution invariance** (train on one grid, evaluate on a finer one), and compare with a CNN and a DeepONet.

**Chapters used.** [6](06-numerics-linalg.md) (FFT, complex tensors), [13](13-cnns.md) (CNN baseline), [27](27-physics-informed-operators.md) (FNO, DeepONet), [23](23-performance.md) (profiling), [31](31-research-engineering.md) (ablations).

**Milestones.**

1. Data generators: the heat equation $u_t=\nu u_{xx}$ (exact in Fourier space) and viscous Burgers $u_t+uu_x=\nu u_{xx}$ (pseudo-spectral solver with integrating-factor RK4), periodic on $[0,1)$, random smooth initial conditions from a Gaussian random field.
2. FNO from scratch: spectral convolution with `torch.fft.rfft`/`irfft`, truncation to $k_{\max}$ modes, lifting/projection layers; test that it runs at any grid size.
3. Train on 1,000 Burgers samples at 128 points; relative $L^2$ test error; compare with a CNN of similar size.
4. Zero-shot super-resolution: evaluate at 256 and 512 points; plot error versus resolution.
5. Ablations: number of modes, width, depth; autoregressive rollout stability.

**Starter code.**

```python
import math, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)

def random_field(B, N, n_modes=8, decay=2.0):
    """Smooth periodic initial conditions: random Fourier series with power-law decay."""
    x = torch.arange(N) / N
    k = torch.arange(1, n_modes + 1)
    a, b = torch.randn(B, n_modes), torch.randn(B, n_modes)
    amp = k.float() ** (-decay)
    return (a[:, :, None] * amp[:, None] * torch.sin(2 * math.pi * k[:, None] * x)
            + b[:, :, None] * amp[:, None] * torch.cos(2 * math.pi * k[:, None] * x)).sum(1)

def heat_solution(u0, nu=0.01, T=1.0):
    """Exact solution of u_t = nu u_xx on [0,1) periodic: damp each Fourier mode."""
    N = u0.shape[-1]
    k = torch.fft.rfftfreq(N, d=1.0 / N)                       # integer wavenumbers 0..N/2
    return torch.fft.irfft(torch.fft.rfft(u0) * torch.exp(-nu * (2 * math.pi * k) ** 2 * T), n=N)

class SpectralConv1d(nn.Module):
    def __init__(self, c_in, c_out, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (c_in * c_out)
        self.w = nn.Parameter(scale * torch.randn(c_in, c_out, modes, dtype=torch.cfloat))
    def forward(self, x):                                        # x: (B, C, N)
        xf = torch.fft.rfft(x)
        out = torch.zeros(x.shape[0], self.w.shape[1], xf.shape[-1], dtype=torch.cfloat)
        m = min(self.modes, xf.shape[-1])
        out[..., :m] = torch.einsum("bik,iok->bok", xf[..., :m], self.w[..., :m])
        return torch.fft.irfft(out, n=x.shape[-1])

class FNO1d(nn.Module):
    def __init__(self, width=24, modes=12, depth=3):
        super().__init__()
        self.lift = nn.Conv1d(2, width, 1)                       # input: u0 and the grid coordinate
        self.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(depth)])
        self.skip = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv1d(width, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
    def forward(self, u0):                                       # u0: (B, N)
        grid = torch.linspace(0, 1, u0.shape[-1] + 1)[:-1].expand_as(u0)
        h = self.lift(torch.stack([u0, grid], 1))
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            h = s(h) + w(h)
            if i < len(self.spec) - 1:
                h = nn.functional.gelu(h)
        return self.proj(h).squeeze(1)

def rel_l2(pred, true):
    return ((pred - true).norm(dim=-1) / true.norm(dim=-1)).mean().item()

N = 64
u0 = random_field(600, N); uT = heat_solution(u0)
model = FNO1d()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(400):
    idx = torch.randint(0, 500, (32,))
    loss = ((model(u0[idx]) - uT[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}")
    print(f"test relative L2 at N=64:  {rel_l2(model(u0[500:]), uT[500:]):.4f}")
    v0 = random_field(100, 256); vT = heat_solution(v0)          # zero-shot, 4x finer grid
    print(f"test relative L2 at N=256: {rel_l2(model(v0), vT):.4f}  (never trained at this resolution)")
    print(f"identity baseline at N=64: {rel_l2(u0[500:], uT[500:]):.4f}")
```

**What you should see:** about 24,000 parameters; a relative $L^2$ test error of about 0.35% at 64 points, and about the same (0.37%) at 256 points although the model never saw that resolution; the identity baseline (predicting $u(T)=u_0$) has 75% error. The heat equation is linear and diagonal in Fourier space, so a spectral layer can represent its solution operator almost exactly — the real test is Burgers (milestone 3).

**Evaluation criteria.** On Burgers with $\nu=0.01$ at 128 points: relative $L^2$ error below 2% for the FNO, clearly below a CNN with the same parameter count; error at 256 and 512 points within a factor 1.5 of the 128-point error; a figure of error versus training-set size; autoregressive rollouts that stay bounded for at least $5\times$ the training horizon.

**Stretch goals.** 2D Navier–Stokes vorticity (FFT-based solver) with a 2D FNO; a physics-informed loss term (the PDE residual in Fourier space) and its effect at small data; uncertainty with an FNO ensemble; a factorized or low-rank spectral weight to cut parameters.

**Reference solution sketch.** Generate Burgers data with a pseudo-spectral solver at 1024 points and subsample to 128/256/512 so that all resolutions share the same ground truth. Normalize inputs and outputs with training statistics (per channel). Use width 64, 16 modes, 4 Fourier layers, GELU, Adam with lr $10^{-3}$ and a step or cosine schedule over 500 epochs, batch 20; the relative $L^2$ loss (rather than MSE) balances samples of different amplitude. Pitfalls: the `irfft` length must be passed explicitly (`n=N`), otherwise odd $N$ comes back with the wrong length; the spectral weights are complex — use `torch.cfloat` parameters, and note that `AdamW` handles complex parameters by viewing them as pairs of reals; with too many modes for the coarsest grid, `min(modes, N//2+1)` truncation is required (as in the starter). Expected outcome: about 1% error at 128 points, almost flat across resolutions, while the CNN's error grows when evaluated off its training grid.

---

## 32.4 Capstone 3 — Differentiable tight-binding: fitting bands and computing topology

**Goal.** Build a differentiable tight-binding (TB) library in PyTorch: construct Bloch Hamiltonians $H(\mathbf k)$ from hopping parameters, diagonalize them with `torch.linalg.eigh`, fit hopping parameters to reference band structures by gradient descent through the eigensolver, and compute Berry curvature and Chern numbers. Apply it to graphene and the Haldane model, then to a material of your choice with reference bands from DFT if you have them.

**Chapters used.** [5](05-autograd-advanced.md) (gradients through linear algebra), [6](06-numerics-linalg.md) (complex tensors, `eigh`, degeneracies), [29](29-quantum-differentiable-physics.md) (differentiable tight-binding, Berry curvature), [31](31-research-engineering.md) (testing against analytic results).

**Milestones.**

1. Hamiltonian builder: lattice vectors, orbital positions, a list of hoppings $(i,j,\mathbf R,t)$; batched over $\mathbf k$; tests for Hermiticity and for the analytic graphene dispersion $E=\pm t|f(\mathbf k)|$.
2. Band fitting: fit $(t_1,t_2,t_3,\Delta)$ of a third-neighbour graphene model to "target" bands generated with known parameters plus noise; recover the parameters; study what happens at band crossings (degenerate eigenvalues make `eigh` gradients ill-defined).
3. Berry curvature and Chern number with the Fukui–Hatsugai–Suzuki link method; reproduce the Haldane phase diagram ($C=\pm1$ vs $0$ as a function of $M/t_2$ and $\phi$).
4. Inverse design: find parameters that open a topological gap of a target size, with a differentiable gap objective.
5. Extension: fit a TB model to DFT bands of a real material (e.g. from a Wannier90 `_hr.dat` file you have) and compute its anomalous Hall conductivity.

**Starter code.**

```python
import math, torch
torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
# Graphene geometry: nearest-neighbour vectors from sublattice A to B (C-C distance 1)
delta = torch.tensor([[0.0, 1.0], [math.sqrt(3) / 2, -0.5], [-math.sqrt(3) / 2, -0.5]])
a1 = torch.tensor([math.sqrt(3), 0.0]); a2 = torch.tensor([math.sqrt(3) / 2, 1.5])
nnn = torch.stack([a1, a2 - a1, -a2])               # one orientation of the second neighbours

def h_graphene(k, t1, t2, delta_m):
    """Bloch Hamiltonian (nk, 2, 2): staggered potential delta_m, NN hopping t1, NNN hopping t2."""
    f = torch.exp(1j * (k @ delta.T)).sum(-1)
    g = 2 * torch.cos(k @ nnn.T).sum(-1)            # NNN term, same on both sublattices
    H = torch.zeros(k.shape[0], 2, 2, dtype=torch.cdouble)
    H[:, 0, 0] = delta_m + t2 * g; H[:, 1, 1] = -delta_m + t2 * g
    H[:, 0, 1] = -t1 * f; H[:, 1, 0] = -t1 * f.conj()
    return H

# k-path Gamma -> K -> M -> Gamma
K = torch.tensor([4 * math.pi / (3 * math.sqrt(3)), 0.0]); M = torch.tensor([math.pi / math.sqrt(3), math.pi / 3])
G = torch.zeros(2)
path = torch.cat([G + (K - G) * s for s in torch.linspace(0, 1, 40)[:, None]] +
                 [K + (M - K) * s for s in torch.linspace(0, 1, 20)[1:, None]] +
                 [M + (G - M) * s for s in torch.linspace(0, 1, 35)[1:, None]]).view(-1, 2)

true = dict(t1=2.8, t2=0.10, delta_m=0.25)
target = torch.linalg.eigvalsh(h_graphene(path, **true)) + 0.01 * torch.randn(len(path), 2)

params = {k: torch.tensor(v, requires_grad=True) for k, v in dict(t1=2.0, t2=0.0, delta_m=0.5).items()}
opt = torch.optim.Adam(params.values(), lr=0.05)
for step in range(400):
    bands = torch.linalg.eigvalsh(h_graphene(path, **params))
    loss = ((bands - target) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print("fitted:", {k: round(v.item(), 3) for k, v in params.items()}, " true:", true,
      f" rms {loss.sqrt().item():.4f}")

# Haldane model: complex NNN hopping t2 * exp(i*phi * nu_ij) and Chern number by the link method
def h_haldane(k, t1=1.0, t2=0.1, phi=math.pi / 2, m=0.0):
    f = torch.exp(1j * (k @ delta.T)).sum(-1)
    c = torch.cos(k @ nnn.T).sum(-1); s = torch.sin(k @ nnn.T).sum(-1)
    d0 = 2 * t2 * math.cos(phi) * c
    dz = m - 2 * t2 * math.sin(phi) * s
    H = torch.zeros(k.shape[0], 2, 2, dtype=torch.cdouble)
    H[:, 0, 0] = d0 + dz; H[:, 1, 1] = d0 - dz
    H[:, 0, 1] = -t1 * f; H[:, 1, 0] = -t1 * f.conj()
    return H

def chern_number(hfun, n=36, **kw):
    b1 = 2 * math.pi * torch.tensor([1 / math.sqrt(3), -1 / 3]); b2 = 2 * math.pi * torch.tensor([0.0, 2 / 3])
    s = torch.arange(n) / n
    kk = (s[:, None, None] * b1 + s[None, :, None] * b2).reshape(-1, 2)
    _, vecs = torch.linalg.eigh(hfun(kk, **kw))
    u = vecs[:, :, 0].reshape(n, n, 2)                              # lower band
    def link(a, b):
        z = (a.conj() * b).sum(-1); return z / z.abs()
    u1, u2 = torch.roll(u, -1, 0), torch.roll(u, -1, 1)
    u12 = torch.roll(u1, -1, 1)
    F = torch.angle(link(u, u1) * link(u1, u12) * link(u12, u2) * link(u2, u))   # lattice Berry flux
    return (F.sum() / (2 * math.pi)).item()

for m in [0.0, 0.3, 0.8]:
    print(f"Haldane m={m:.1f} (3*sqrt(3)*t2 = {3 * math.sqrt(3) * 0.1:.3f}): Chern number {chern_number(h_haldane, m=m):+.3f}")
```

**What you should see:** the fit recovers $t_1=2.80$, $t_2\approx0.099$ and $\Delta\approx0.26$ (true 2.8, 0.10, 0.25) with an RMS band error of about 0.01 — the noise level we added. The Haldane model with $t_2=0.1$, $\phi=\pi/2$ has $C=-1$ for $m=0$ and $m=0.3$ (both below $3\sqrt3\,t_2\approx0.520$) and $C=0$ for $m=0.8$; the sign of $C$ depends on the sign convention of $\phi$ and of the band ordering.

**Evaluation criteria.** Parameter recovery within the noise-limited uncertainty on synthetic targets (estimate it with the Laplace approximation of [Chapter 30](30-uncertainty-bayesian.md)); band-fit RMS error comparable to the noise; Chern numbers integer to $10^{-6}$ for grids of $24^2$ and larger and a Haldane phase diagram matching the analytic boundary $|m|=3\sqrt3\,t_2|\sin\phi|$; gradient checks of the fitting loss against finite differences away from degeneracies.

**Stretch goals.** Multi-orbital models with spin–orbit coupling (Kane–Mele, $\mathbb Z_2$ invariant via Wilson loops); fitting to DFT bands with band-window weighting and disentanglement of entangled bands; anomalous Hall conductivity by Kubo formula on a dense $k$-grid, vectorized; orbital Hall conductivity as in modern orbitronics studies, which reuses exactly the same machinery with orbital angular momentum operators.

**Reference solution sketch.** Represent the model as tensors of hopping amplitudes and lattice vectors so that $H(\mathbf k)=\sum_{\mathbf R}t(\mathbf R)e^{i\mathbf k\cdot\mathbf R}$ is one `einsum` over a batch of $k$-points. Fit with Adam then L-BFGS, in `float64`, with a loss on eigenvalues sorted by `eigvalsh` (sorting is automatic). Degenerate bands (Dirac points at $\Delta=0$, $t_2=0$) give infinite eigenvector gradients ($1/(E_i-E_j)$ terms) and ill-conditioned eigenvalue gradients; mitigate by fitting eigenvalues only, adding a tiny symmetry-breaking term, or using a smooth spectral loss such as $\mathrm{Tr}\,f(H)$. The link method is gauge invariant, so no smooth gauge is needed, and the Chern number converges to an integer once the grid resolves the Berry curvature hot spots near K and K′. Expected outcome: parameters within about 1% for the noise level of the starter, and the expected phase diagram in under a minute on a laptop.

---

## 32.5 Capstone 4 — Neural quantum states for the transverse-field Ising model

**Goal.** Find ground states of the 1D (then 2D) transverse-field Ising model (TFIM) $H=-J\sum_{\langle ij\rangle}\sigma^z_i\sigma^z_j-h\sum_i\sigma^x_i$ with a neural-network wavefunction trained by variational Monte Carlo (VMC), validate against exact diagonalization (ED) for small systems, and locate the quantum phase transition at $h/J=1$.

**Chapters used.** [5](05-autograd-advanced.md) (gradients of expectation values), [6](06-numerics-linalg.md) (Kronecker products, `eigvalsh`, log-sum-exp), [22](22-reinforcement-learning.md) (score-function gradients), [29](29-quantum-differentiable-physics.md) (VMC, local energies, stochastic reconfiguration).

**Milestones.**

1. ED reference: build $H$ as a sparse or dense matrix for $N\le14$ with Kronecker products; ground energy and magnetization versus $h$.
2. Exact variational optimization: for $N\le12$, enumerate all $2^N$ configurations and minimize $\langle\psi|H|\psi\rangle/\langle\psi|\psi\rangle$ for an RBM wavefunction directly with autograd (the starter).
3. VMC with Metropolis sampling: local energies $E_{\text{loc}}(s)=\sum_{s'}H_{ss'}\psi(s')/\psi(s)$, the score-function gradient estimator, and many chains in parallel as a batch.
4. Stochastic reconfiguration (natural gradient with the quantum geometric tensor) and comparison with Adam.
5. Physics: energy per site and $\langle|\sum_i\sigma^z_i|\rangle/N$ across $h/J\in[0.5,1.5]$ for $N=16,32,64$; finite-size crossing near $h/J=1$.

**Starter code.**

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
N, J, h = 8, 1.0, 1.0
sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]]); sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]]); I2 = torch.eye(2)

def op(single, site):
    mats = [single if i == site else I2 for i in range(N)]
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out
H = torch.zeros(2 ** N, 2 ** N)
for i in range(N):
    H -= J * op(sz, i) @ op(sz, (i + 1) % N)          # periodic boundary conditions
    H -= h * op(sx, i)
E_exact = torch.linalg.eigvalsh(H)[0].item()

# All 2^N basis states as spins +-1, in the same order as the Kronecker basis (|0> = up = +1)
idx = torch.arange(2 ** N)
spins = 1.0 - 2.0 * ((idx[:, None] >> torch.arange(N - 1, -1, -1)) & 1).double()

class RBM(nn.Module):
    def __init__(self, n, alpha=2):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(n))
        self.b = nn.Parameter(0.01 * torch.randn(alpha * n))
        self.W = nn.Parameter(0.01 * torch.randn(alpha * n, n))
    def log_psi(self, s):                              # positive amplitudes: fine for the TFIM
        theta = s @ self.W.T + self.b
        return s @ self.a + (torch.cosh(theta)).log().sum(-1)

rbm = RBM(N)
opt = torch.optim.Adam(rbm.parameters(), lr=0.02)
for step in range(600):
    lp = rbm.log_psi(spins)
    psi = torch.exp(lp - lp.max())                     # rescale for stability; cancels in the ratio
    E = psi @ H @ psi / (psi @ psi)
    opt.zero_grad(); E.backward(); opt.step()
print(f"N={N}, h/J={h}: exact E0 = {E_exact:.6f},  RBM E = {E.item():.6f},  "
      f"relative error {abs((E.item() - E_exact) / E_exact):.2e}")
with torch.no_grad():
    p = psi ** 2 / (psi ** 2).sum()
    mz = (p * spins.sum(1).abs()).sum() / N
print(f"<|M_z|>/N = {mz.item():.4f}   parameters {sum(q.numel() for q in rbm.parameters())}")
```

**What you should see:** the exact ground energy $-10.251662$ for $N=8$ at the critical point $h/J=1$, and an RBM energy of $-10.251379$, a relative error of about $3\times10^{-5}$ with 152 parameters. $\langle|M_z|\rangle/N\approx0.73$: at criticality the finite chain is neither fully ordered (1) nor disordered (small).

**Evaluation criteria.** Relative energy error below $10^{-3}$ against ED for $N\le14$ at $h/J\in\{0.5,1,1.5\}$ with sampled VMC (not only exact enumeration); correct order-parameter curve; for $N=32$ and $64$, agreement with the exact free-fermion solution of the periodic TFIM (available in closed form) to $10^{-3}$; an honest account of the number of samples and the statistical error of every energy.

**Stretch goals.** 2D TFIM on $L\times L$ lattices with a convolutional or translation-symmetric RBM; the $J_1$–$J_2$ Heisenberg chain with complex amplitudes and a Marshall sign rule; time evolution with the time-dependent variational principle; a transformer wavefunction with autoregressive exact sampling.

**Reference solution sketch.** Implement Metropolis sampling with single-spin flips on a batch of 512 chains, discarding a burn-in and thinning by $N$ sweeps; compute local energies vectorially: for the TFIM, $E_{\text{loc}}(s)=-J\sum s_is_{i+1}-h\sum_i\psi(s^{(i)})/\psi(s)$ where $s^{(i)}$ flips spin $i$, i.e. $N$ extra evaluations of $\log\psi$ per sample, done as one batched call. The gradient is $2\,\mathrm{Re}\,\mathbb E[(E_{\text{loc}}-\bar E)\,\partial_\theta\log\psi^*]$, implemented by back-propagating the surrogate loss $\mathbb E[\mathrm{sg}(E_{\text{loc}}-\bar E)\log\psi]$. Stochastic reconfiguration solves $(S+\lambda I)\delta=F$ with $S$ the covariance of $\partial\log\psi$, built with `torch.func.vmap` + `jacrev` per sample, and $\lambda\sim10^{-3}$–$10^{-2}$. Work in `float64`; use log-amplitudes everywhere and `logcosh` written stably. Expected outcome: relative errors of $10^{-4}$–$10^{-3}$ with $\alpha=2$ hidden-unit density, and a clear finite-size crossing of the Binder cumulant near $h/J=1$.

---
## 32.6 Capstone 5 — A crystal graph network for materials property prediction

**Goal.** Build a message-passing graph neural network for **periodic** structures — graphs built with the minimum-image convention, batched with index offsets, aggregated with `index_add_` — and use it to predict an extensive property (energy) and an intensive one (e.g. a band-gap-like target). Compare with a composition-only baseline and quantify what the structure adds.

**Chapters used.** [9](09-data-pipelines.md) (custom collate for graphs), [17](17-graph-neural-networks.md) (message passing, batching graphs, crystals), [28](28-ml-interatomic-potentials.md) (radial bases, cutoffs), [30](30-uncertainty-bayesian.md) (uncertainty), [31](31-research-engineering.md) (splits by chemistry, ablations).

**Milestones.**

1. Data: a generator of periodic structures (random and perturbed lattices: simple cubic, bcc, fcc, rocksalt) with 2–3 species and synthetic but physically structured targets (pair potentials for energy; a smooth function of coordination and electronegativity difference for the intensive target). Write a `Dataset` and a `collate_fn` that concatenates graphs.
2. Graph construction with periodic images (minimum image for cells larger than twice the cutoff; explicit image enumeration otherwise); tests for translation invariance and for invariance to the choice of unit cell (a supercell must give the same per-atom energy).
3. Model: species embedding, Gaussian radial basis with smooth cutoff, 3–4 interaction blocks, sum readout for energy and mean readout for intensive targets.
4. Evaluation with a **chemistry-aware split** (hold out one composition family) as well as a random split; compare against a composition-only MLP.
5. Ablations: number of interaction blocks, cutoff, readout; ensemble uncertainty and its calibration on the held-out family.

**Starter code.**

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
RC, L = 2.5, 6.0                                             # L > 2 * RC: minimum image is valid
A = torch.tensor([[1.0, -0.6], [-0.6, 0.8]])                 # species-pair interaction strengths

def make_structure(n=16):
    return torch.rand(n, 3) * L, torch.randint(0, 2, (n,))

def periodic_edges(pos, rc=RC):
    d = pos[None, :, :] - pos[:, None, :]                      # d[i, j] = r_j - r_i
    d = d - L * torch.round(d / L)                             # minimum-image convention (needs L > 2 rc)
    r = d.norm(dim=-1)
    mask = (r < rc) & ~torch.eye(len(pos), dtype=torch.bool)
    src, dst = mask.nonzero(as_tuple=True)
    return src, dst, r[src, dst]

def target_energy(pos, Z):
    src, dst, r = periodic_edges(pos)
    fc = 0.5 * (torch.cos(torch.pi * r / RC) + 1)
    return 0.5 * (A[Z[src], Z[dst]] * torch.exp(-r ** 2 / 0.8) * fc).sum()

def collate(structs):
    """Concatenate graphs: offset node indices and record which graph each node belongs to."""
    Zs, srcs, dsts, rs, batch, offset = [], [], [], [], [], 0
    for g, (pos, Z) in enumerate(structs):
        s, d, r = periodic_edges(pos)
        Zs.append(Z); srcs.append(s + offset); dsts.append(d + offset); rs.append(r)
        batch.append(torch.full((len(Z),), g)); offset += len(Z)
    return torch.cat(Zs), torch.cat(srcs), torch.cat(dsts), torch.cat(rs), torch.cat(batch), len(structs)

class Interaction(nn.Module):
    def __init__(self, h, n_rbf):
        super().__init__()
        self.filter = nn.Sequential(nn.Linear(n_rbf, h), nn.SiLU(), nn.Linear(h, h))
        self.update = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
    def forward(self, h, src, dst, rbf, fc):
        msg = h[src] * self.filter(rbf) * fc[:, None]           # continuous-filter convolution
        agg = torch.zeros_like(h).index_add_(0, dst, msg)       # sum messages into receiving atoms
        return h + self.update(agg)

class CrystalGNN(nn.Module):
    def __init__(self, h=32, n_rbf=16, n_blocks=3):
        super().__init__()
        self.embed = nn.Embedding(2, h)
        self.register_buffer("centers", torch.linspace(0, RC, n_rbf))
        self.blocks = nn.ModuleList([Interaction(h, n_rbf) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
    def forward(self, Z, src, dst, r, batch, n_graphs):
        rbf = torch.exp(-((r[:, None] - self.centers) ** 2) / 0.1)
        fc = 0.5 * (torch.cos(torch.pi * r / RC) + 1)
        h = self.embed(Z)
        for blk in self.blocks:
            h = blk(h, src, dst, rbf, fc)
        e_atom = self.out(h).squeeze(-1)
        return torch.zeros(n_graphs).index_add_(0, batch, e_atom)   # sum readout per structure

structs = [make_structure() for _ in range(500)]
energies = torch.stack([target_energy(p, z) for p, z in structs])
train, test = structs[:400], structs[400:]
model = CrystalGNN()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(400):
    idx = torch.randint(0, 400, (32,)).tolist()
    pred = model(*collate([train[i] for i in idx]))
    loss = ((pred - energies[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    pred = model(*collate(test))
mae = (pred - energies[400:]).abs().mean().item()
print(f"test MAE {mae:.4f}   mean-predictor MAE {(energies[400:] - energies[:400].mean()).abs().mean().item():.4f}")
# Invariance check: translate all atoms (with wrap-around) and permute them
pos, Z = test[0]
perm = torch.randperm(len(Z))
moved = ((pos + torch.tensor([1.3, -0.7, 2.2])) % L)[perm]
with torch.no_grad():
    e1, e2 = model(*collate([(pos, Z)])), model(*collate([(moved, Z[perm])]))
print(f"translation+permutation invariance: |dE| = {(e1 - e2).abs().item():.2e}")
```

**What you should see:** a test MAE of about 0.013 against 0.38 for always predicting the training mean (about 30× better after 400 small steps), and a change of about $5\times10^{-7}$ in the predicted energy when the structure is translated (with wrap-around into the cell) and its atoms are permuted — float32 round-off, as it should be.

**Evaluation criteria.** On the random split, MAE at least 5× below the mean predictor and clearly below the composition-only baseline; on the held-out-family split, an honest report of the degradation; invariance tests (translation, permutation, supercell) passing to $10^{-5}$ in `float32`; calibration of ensemble uncertainty on both splits.

**Stretch goals.** Explicit periodic-image enumeration for small cells and tests against the minimum-image graph for large cells; line-graph (bond-angle) messages as in ALIGNN; E(3)-equivariant vector features ([Chapter 17](17-graph-neural-networks.md)); forces and stress through autograd with a strain-dependent cell; pre-training on energies and fine-tuning on a small intensive-property set.

**Reference solution sketch.** Precompute neighbour lists once per structure in the `Dataset` (not in `forward`), store `src`, `dst`, displacement vectors and cell shifts, and let `collate_fn` add node offsets. Normalize the energy target by subtracting per-species reference energies fitted by linear regression on composition (this alone removes most of the variance and makes the GNN learn the structural part). Use 64-dimensional features, 3 interaction blocks, 32 Gaussian basis functions with a cosine cutoff, AdamW with lr $5\times10^{-4}$ and a plateau scheduler, batch size 32, and early stopping on a validation split taken from the training families. Pitfalls: the minimum-image convention is wrong when the cell is smaller than twice the cutoff (atoms then interact with several images); `index_add_` on GPU is non-deterministic (atomic adds) — irrelevant for accuracy but visible in bitwise tests; intensive targets need mean (not sum) readout or they scale with cell size. Expected outcome: random-split MAE a few percent of the target spread, held-out-family error several times larger, and an ensemble whose uncertainty rises on the held-out family.

---

## 32.7 Capstone 6 — A small GPT from scratch, trained, sampled and served with a KV cache

**Goal.** Implement a decoder-only transformer language model from scratch, train it on a synthetic but structured corpus (arithmetic, a formal grammar, or chemical SMILES-like strings; the starter uses single-digit sums with 20 of the 100 possible problems held out), measure what it learned with exact-match tasks, and implement fast generation with a key–value cache whose outputs are tested to equal the uncached model.

**Chapters used.** [15](15-attention-transformers.md) (attention, masks, RoPE), [16](16-language-models.md) (tokenization, GPT, sampling, KV cache), [10](10-training-loop.md) (training loop), [23](23-performance.md) (benchmarking), [26](26-deployment.md) (export).

**Milestones.**

1. Corpus and tokenizer: a character-level tokenizer and a byte-pair encoder from scratch; the corpus generator with train/validation/test split by *problem*, not by line.
2. Model: token + positional embeddings (learned, then RoPE), pre-norm blocks, causal `F.scaled_dot_product_attention`, weight tying; tests for causality and parameter count.
3. Training: AdamW, warm-up + cosine schedule, gradient clipping, validation perplexity; scaling the model 4× and measuring the change.
4. Sampling: greedy, temperature, top-$k$, top-$p$; exact-match accuracy on held-out arithmetic; length generalization (longer numbers than in training).
5. KV cache and benchmark: tokens/second with and without the cache; test that logits are identical.

**Starter code.**

```python
import random, time, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0); random.seed(0)
chars = "0123456789+=;"
stoi = {c: i for i, c in enumerate(chars)}
def encode(s): return [stoi[c] for c in s]
def decode(ids): return "".join(chars[i] for i in ids)
pairs = [(a, b) for a in range(10) for b in range(10)]
random.shuffle(pairs)
train_pairs, test_pairs = pairs[:80], pairs[80:]                    # 20 sums are never seen in training
def problem(): a, b = random.choice(train_pairs); return f"{a}+{b}={a + b};"
corpus = torch.tensor(encode("".join(problem() for _ in range(5000))))
CTX = 24

class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.h = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None and cache[0] is not None:                  # append to past keys/values
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        causal = cache is None or cache[0] is None                     # new token attends to all past
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal and T > 1)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x)), (k, v)

class GPT(nn.Module):
    def __init__(self, vocab=len(chars), d=64, n_heads=4, n_layers=2):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight                                  # weight tying
    def forward(self, idx, caches=None, start=0):
        x = self.tok(idx) + self.pos(torch.arange(start, start + idx.shape[1]))
        new = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i])
            new.append(c)
        return self.head(self.ln_f(x)), new

model = GPT()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
for step in range(600):
    ix = torch.randint(0, len(corpus) - CTX - 1, (32,))
    x = torch.stack([corpus[i:i + CTX] for i in ix]); y = torch.stack([corpus[i + 1:i + CTX + 1] for i in ix])
    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1))
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
print(f"parameters {sum(p.numel() for p in model.parameters()):,}; final train loss {loss.item():.3f}")

@torch.no_grad()
def generate(prompt, n_new, use_cache):
    idx = torch.tensor([encode(prompt)])
    if not use_cache:
        for _ in range(n_new):
            logits, _ = model(idx[:, -CTX:])
            idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], 1)
        return decode(idx[0].tolist())
    logits, caches = model(idx, [(None, None)] * len(model.blocks))   # prefill
    for t in range(n_new):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], 1)
        logits, caches = model(nxt, caches, start=idx.shape[1] - 1)    # one token at a time
    return decode(idx[0].tolist())

model.eval()
def accuracy(pairs):
    return sum(generate(f";{a}+{b}=", 3, True).split("=")[1].split(";")[0] == str(a + b) for a, b in pairs) / len(pairs)
print(f"exact-match accuracy: 80 training sums {accuracy(train_pairs):.2f}, 20 held-out sums {accuracy(test_pairs):.2f}")
print("cached == uncached:", generate(";3+4=", 12, True) == generate(";3+4=", 12, False),
      "| sample:", generate(";3+4=", 12, True))
t0 = time.perf_counter(); generate(";1+2=", 16, False); t1 = time.perf_counter(); generate(";1+2=", 16, True)
print(f"16 tokens: no cache {1e3 * (t1 - t0):.1f} ms, with cache {1e3 * (time.perf_counter() - t1):.1f} ms")
```

**What you should see:** about 102,000 parameters and a final training loss of about 0.81 (most of the remaining loss is the unpredictable operand digits). Exact-match accuracy is 0.97 on the 80 training sums but only 0.30 on the 20 held-out sums: after 600 steps the model has mostly *memorized* the table rather than learned addition — the gap between the two numbers is the quantity the capstone asks you to close. The KV-cached and uncached greedy generations are identical, a sample continues with well-formed problems, and the cache roughly halves the time for 16 tokens even for this tiny model (the gap grows with length).

**Evaluation criteria.** Validation perplexity close to the entropy floor of the corpus (the answer digits are deterministic given the problem; the operand digits are random — compute this floor analytically and report the gap); exact-match accuracy above 99% on held-out sums of the training length; a documented study of length generalization; KV-cached generation bit-for-bit equal to uncached greedy decoding and at least 3× faster for 128 new tokens on CPU.

**Stretch goals.** RoPE and a comparison of length generalization against learned positions; BPE tokenization and its effect on arithmetic (digit splitting matters); multiplication, which is much harder; LoRA fine-tuning on a new task ([Chapter 21](21-self-supervised-finetuning.md)); `torch.export` of the decoding step with a dynamic sequence dimension.

**Reference solution sketch.** Generate problems with a seeded RNG and hold out a set of operand pairs entirely. Train a 4-layer, 128-dimensional, 4-head model with context 64, AdamW (lr $10^{-3}$, $\beta_2=0.95$, weight decay 0.1 on matrices only), 500 warm-up steps then cosine decay over 20k steps, batch 128, gradient clipping at 1. Mask the loss to the answer tokens for a sharper exact-match metric (optional). The KV cache must store keys and values *after* the projection and per head, use positions `start..start+T-1` for new tokens, and must not apply the causal mask when a single new token attends to the cache (with `T=1`, `is_causal=True` in SDPA would mask everything but the first key, a classic bug the starter avoids). Expected outcome: near-perfect in-distribution accuracy, a sharp drop on longer operands with learned positions and a smaller drop with RoPE, and a cache speed-up that grows linearly with sequence length.

---

## 32.8 Capstone 7 — Vision: a residual network with calibrated, conformal predictions

**Goal.** Train a small ResNet on a procedurally generated image dataset (shapes, textures, or simulated microscopy/diffraction images), with a proper data pipeline and augmentation, and deliver a model whose probabilities are calibrated and whose prediction sets carry a coverage guarantee. Study robustness to distribution shift (noise, blur, contrast).

**Chapters used.** [9](09-data-pipelines.md) (datasets, transforms), [11](11-init-norm-regularization.md) (BatchNorm, augmentation), [13](13-cnns.md) (ResNets), [30](30-uncertainty-bayesian.md) (calibration, conformal), [12](12-debugging-profiling.md) (debugging), [26](26-deployment.md) (quantization).

**Milestones.**

1. A procedural image generator as an `IterableDataset` (infinite, seeded per worker) and a fixed test set; augmentation implemented with tensor ops (random flips, crops, intensity jitter).
2. A ResNet-ish model from scratch; overfit one batch; train to a strong baseline; learning-rate range test ([Chapter 31](31-research-engineering.md)).
3. Calibration: ECE and reliability diagrams; temperature scaling; label smoothing and mixup ablations.
4. Conformal prediction sets (LAC and APS) with coverage checked per class; selective prediction.
5. Shift study: corrupt the test set at five severities; accuracy, ECE and set size versus severity for a single model and a 5-member ensemble.

**Starter code.**

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
S = 24
yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing="ij")

def draw(n, g):
    """Images of 4 shape classes (disk, square, ring, cross) with random size, position and noise."""
    labels = torch.randint(0, 4, (n,), generator=g)
    cx, cy = (torch.rand(n, generator=g) * 10 + 7)[:, None, None], (torch.rand(n, generator=g) * 10 + 7)[:, None, None]
    r = (torch.rand(n, generator=g) * 3 + 4)[:, None, None]
    dx, dy = xx - cx, yy - cy
    dist = (dx ** 2 + dy ** 2).sqrt()
    shapes = torch.stack([(dist < r), (dx.abs() < r) & (dy.abs() < r),
                          (dist < r) & (dist > r - 2), ((dx.abs() < 1.5) | (dy.abs() < 1.5)) & (dist < r + 1)], 1)
    img = shapes[torch.arange(n), labels].float()
    img = img * (0.5 + 0.5 * torch.rand(n, 1, 1, generator=g)) + 0.35 * torch.randn(n, S, S, generator=g)
    return img.unsqueeze(1), labels

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(c_out)
        self.short = (nn.Sequential() if stride == 1 and c_in == c_out else
                      nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))
    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.short(x))

model = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                      ResBlock(16, 16, 1), ResBlock(16, 32, 2), ResBlock(32, 64, 2),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 4))
g = torch.Generator().manual_seed(1)
xte, yte = draw(1000, torch.Generator().manual_seed(99))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=150)
model.train()
for step in range(150):
    x, y = draw(64, g)
    x = torch.where(torch.rand(64, 1, 1, 1, generator=g) < 0.5, x.flip(-1), x)   # augmentation: h-flip
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
model.eval()
with torch.no_grad():
    logits = model(xte)
p = logits.softmax(1)
acc = (p.argmax(1) == yte).float().mean().item()
conf = p.max(1).values
print(f"parameters {sum(q.numel() for q in model.parameters()):,}; test accuracy {acc:.3f}; "
      f"mean confidence {conf.mean().item():.3f}")
with torch.no_grad():
    noisy = model(xte + 0.5 * torch.randn_like(xte)).softmax(1)   # a simple distribution shift
print(f"under extra noise: accuracy {(noisy.argmax(1) == yte).float().mean().item():.3f}, "
      f"mean confidence {noisy.max(1).values.mean().item():.3f}")
```

**What you should see:** about 77,000 parameters, a clean test accuracy of about 0.98 after only 150 steps with mean confidence about 0.93, and under extra noise an accuracy of about 0.44 while the mean confidence stays at about 0.87 — overconfidence under distribution shift, the theme of milestone 5.

**Evaluation criteria.** Test accuracy above 98% on clean data; ECE below 2% after temperature scaling; conformal coverage within $\pm1$% of the 95% target overall and within $\pm3$% per class; a shift study with curves for at least three corruption types; all numbers with 95% CIs over 3 seeds.

**Stretch goals.** Simulated scientific images (diffraction patterns of random lattices with labels = Bravais lattice; or synthetic microscopy with defects); test-time augmentation; channels-last and bf16 autocast speed study; post-training int8 quantization and its effect on calibration.

**Reference solution sketch.** Use an `IterableDataset` that seeds its generator from `torch.utils.data.get_worker_info()` and the epoch so each worker draws different images; a ResNet with widths 32-64-128, BatchNorm, OneCycle schedule with AdamW, 20k images per epoch for 10 epochs, random crops with padding 2 and flips (all shape classes are flip-invariant, so flips are label-preserving — check such assumptions for scientific images, where chirality can be the label). Fit the temperature on a validation set drawn from a separate seed, conformalize on another; evaluate on a fixed test seed. Typical finding: accuracy and calibration are excellent in distribution, confidence stays high under heavy noise while accuracy drops (overconfidence under shift), the ensemble degrades more gracefully, and conformal sets grow under shift but lose their guarantee because exchangeability is broken.

---

## 32.9 Capstone 8 — Generative modelling with flow matching

**Goal.** Implement conditional flow matching (rectified flow) from scratch, first on 2D distributions where everything can be visualized and measured, then on small images (procedural digits or microstructure images); compare with a DDPM baseline, study the number of sampling steps, and add classifier-free guidance.

**Chapters used.** [19](19-gans-flows.md) (flows, change of variables), [20](20-diffusion-flow-matching.md) (diffusion, flow matching, guidance), [13](13-cnns.md) (U-Net-style backbones), [6](06-numerics-linalg.md) (ODE integration, numerics), [31](31-research-engineering.md) (evaluation).

**Milestones.**

1. 2D targets (eight Gaussians, two moons, checkerboard) and a source $\mathcal N(0,I)$; a time-conditioned MLP velocity field; the flow-matching loss $\|v_\theta(x_t,t)-(x_1-x_0)\|^2$ with $x_t=(1-t)x_0+tx_1$.
2. Samplers: Euler, Heun (2nd order), and an adaptive RK45 from SciPy; quality versus number of function evaluations (NFE).
3. Metrics: an MMD estimator with a Gaussian kernel, mode coverage, and the exact log-likelihood via the instantaneous change-of-variables formula (Hutchinson trace estimator).
4. Images: a small U-Net on 28×28 procedurally generated images; class-conditional generation with classifier-free guidance; guidance-scale sweep.
5. Rectification ("reflow"): retrain on coupled pairs from the first model and measure how straight trajectories become (1-step sampling quality).

**Starter code.**

```python
import math, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
def sample_target(n):
    """Eight Gaussians on a circle of radius 4."""
    k = torch.randint(0, 8, (n,))
    ang = 2 * math.pi * k / 8
    return torch.stack([4 * torch.cos(ang), 4 * torch.sin(ang)], 1) + 0.3 * torch.randn(n, 2), k

class Velocity(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(100), 8)))
    def forward(self, x, t):                       # x: (B, 2), t: (B,)
        tf = t[:, None] * self.freqs
        return self.net(torch.cat([x, torch.sin(tf), torch.cos(tf)], 1))

v = Velocity()
opt = torch.optim.Adam(v.parameters(), lr=2e-3)
for step in range(2000):
    x1, _ = sample_target(256)
    x0 = torch.randn_like(x1)
    t = torch.rand(256)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    loss = ((v(xt, t) - (x1 - x0)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"final flow-matching loss {loss.item():.3f}")

@torch.no_grad()
def sample(n, steps):
    x = torch.randn(n, 2)
    for i in range(steps):                          # explicit Euler on dx/dt = v(x, t)
        t = torch.full((n,), i / steps)
        x = x + v(x, t) / steps
    return x

def mmd(a, b, bw=1.0):
    k = lambda u, w: torch.exp(-torch.cdist(u, w) ** 2 / (2 * bw ** 2))
    return (k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean()).item()

ref, _ = sample_target(2000)
centers = torch.stack([4 * torch.cos(2 * math.pi * torch.arange(8) / 8), 4 * torch.sin(2 * math.pi * torch.arange(8) / 8)], 1)
for steps in [1, 4, 16, 64]:
    s = sample(2000, steps)
    d = torch.cdist(s, centers)
    near = d.min(1).values < 1.0
    modes = torch.bincount(d.argmin(1)[near], minlength=8)
    print(f"{steps:3d} Euler steps: MMD {mmd(s, ref):.4f}  on-mode fraction {near.float().mean():.3f}  "
          f"min/max samples per mode {modes.min().item()}/{modes.max().item()}")
print(f"reference MMD between two target samples {mmd(sample_target(2000)[0], ref):.4f}")
```

**What you should see:** a flow-matching loss around 3.7 (it does not go to zero: the target velocity $x_1-x_0$ is random given $(x_t,t)$, and the network learns its conditional mean). With one Euler step no sample lands near a mode (MMD 0.87); with 4 steps 80% of samples are on a mode; with 16 and 64 steps about 92–94% are, every mode gets roughly 200–290 of the 2,000 samples, and the MMD (0.0036 and 0.0027) approaches the floor of 0.0009 measured between two independent target samples.

**Evaluation criteria.** On 2D targets, MMD within $2\times$ of the target-vs-target MMD at 16 Euler steps, all modes covered with balanced counts; a quality-versus-NFE plot for three samplers; on images, class-conditional samples recognisable by an independently trained classifier at over 90% accuracy with guidance, and an FID-like score computed with that classifier's features (Fréchet distance) reported versus guidance scale.

**Stretch goals.** Optimal-transport coupling within minibatches (Hungarian matching or Sinkhorn) and its effect on straightness; a DDPM with the same backbone and equal training compute; exact likelihoods via the ODE and the trace estimator; a physics application, e.g. generating microstructures with a prescribed two-point correlation function or sampling Boltzmann distributions of a small molecule's torsions.

**Reference solution sketch.** Use sinusoidal time embeddings, a 4×256 SiLU MLP for 2D and a 3-level U-Net with 32-64-128 channels and GroupNorm for images; Adam with lr $10^{-3}$–$2\times10^{-4}$, EMA of weights (decay 0.999) for sampling; 20k–100k steps. For guidance, drop the class label 10–20% of the time (replace with a null token) and sample with $v=v_\varnothing+w(v_c-v_\varnothing)$. Measure straightness as $\mathbb E\int_0^1\|v-(x_1-x_0)\|^2dt$ along sampled trajectories. Pitfalls: time conditioning that the network can ignore (inject time in every block); evaluating with the training-time weights instead of the EMA weights; comparing samplers at equal *steps* instead of equal function evaluations (Heun uses two per step). Expected outcome: rectified flow at 8–16 Euler steps matches DDPM at 100+ steps on 2D data, and one round of reflow makes 1–2-step sampling usable.

---
## 32.10 Capstone 9 — Reinforcement learning: PPO on environments you write yourself

**Goal.** Implement proximal policy optimization (PPO) with generalized advantage estimation (GAE) from scratch, on vectorized environments written directly in PyTorch (no external RL library), and study the effect of its key design choices. Extend to a continuous-control task and to a scientific control problem.

**Chapters used.** [22](22-reinforcement-learning.md) (policy gradients, actor–critic, PPO), [8](08-losses-optimizers.md) (clipped objectives, gradient clipping), [10](10-training-loop.md) (logging), [31](31-research-engineering.md) (seeds: RL is notoriously high-variance; IQM and stratified bootstrap).

**Milestones.**

1. Environments as batched tensor programs: a stochastic corridor (the starter), CartPole dynamics integrated with explicit Euler, and a continuous "reach the target" task; `reset`/`step` with automatic reset of finished episodes; tests for the dynamics against hand-computed transitions.
2. REINFORCE with a baseline, then an actor–critic; then PPO with clipping, GAE, value-function loss, entropy bonus, advantage normalization, minibatch epochs.
3. CartPole solved (average return 475+ of 500) within $2\times10^5$ environment steps; learning curves over 10 seeds with IQM and confidence bands.
4. Ablations from the "implementation details" literature: advantage normalization, value clipping, learning-rate annealing, number of epochs, clip range.
5. A continuous-action Gaussian policy and a scientific task, e.g. controlling a driven damped oscillator or a two-level quantum system to reach a target state.

**Starter code.**

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)

class Corridor:
    """Vectorized 1D corridor: start at 0, goal at L. Actions: 0 = left, 1 = right; 20% of actions slip."""
    def __init__(self, n_envs, L=10, max_steps=40, slip=0.2):
        self.n, self.L, self.max_steps, self.slip = n_envs, L, max_steps, slip
        self.reset()
    def obs(self):
        return nn.functional.one_hot(self.pos, self.L + 1).float()
    def reset(self):
        self.pos = torch.zeros(self.n, dtype=torch.long); self.t = torch.zeros(self.n, dtype=torch.long)
        return self.obs()
    def step(self, action):
        slip = torch.rand(self.n) < self.slip
        move = torch.where(slip, torch.randint(0, 2, (self.n,)), action) * 2 - 1
        self.pos = (self.pos + move).clamp(0, self.L); self.t += 1
        at_goal = self.pos == self.L
        reward = torch.where(at_goal, 1.0, -0.01)
        done = at_goal | (self.t >= self.max_steps)
        info = {"success": at_goal & done, "length": self.t.clone()}
        self.pos[done] = 0; self.t[done] = 0                          # automatic reset
        return self.obs(), reward, done, info

class ActorCritic(nn.Module):
    def __init__(self, d_obs, n_act, h=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_obs, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.pi, self.v = nn.Linear(h, n_act), nn.Linear(h, 1)
    def forward(self, x):
        z = self.body(x)
        return torch.distributions.Categorical(logits=self.pi(z)), self.v(z).squeeze(-1)

def evaluate(policy, episodes=200):
    env = Corridor(episodes); obs = env.reset(); finished = torch.zeros(episodes, dtype=torch.bool)
    success = torch.zeros(episodes, dtype=torch.bool)
    for _ in range(env.max_steps):
        with torch.no_grad():
            a = policy(obs)[0].sample()
        obs, _, done, info = env.step(a)
        success |= info["success"] & ~finished; finished |= done
    return success.float().mean().item()

n_envs, T, gamma, lam, clip = 16, 64, 0.99, 0.95, 0.2
env, ac = Corridor(n_envs), ActorCritic(11, 2)
opt = torch.optim.Adam(ac.parameters(), lr=3e-3)
print(f"success rate before training: {evaluate(ac):.2f}")
obs = env.reset()
for it in range(25):
    buf = {k: [] for k in ["obs", "act", "logp", "rew", "done", "val"]}
    for t in range(T):                                            # 1) collect a rollout
        with torch.no_grad():
            dist, val = ac(obs)
            a = dist.sample()
        nobs, r, d, _ = env.step(a)
        for k, v in zip(buf, [obs, a, dist.log_prob(a), r, d.float(), val]):
            buf[k].append(v)
        obs = nobs
    with torch.no_grad():
        last_val = ac(obs)[1]
    B = {k: torch.stack(v) for k, v in buf.items()}               # (T, n_envs)
    adv = torch.zeros_like(B["rew"]); gae = torch.zeros(n_envs)   # 2) GAE, backwards in time
    for t in reversed(range(T)):
        nxt = last_val if t == T - 1 else B["val"][t + 1]
        delta = B["rew"][t] + gamma * nxt * (1 - B["done"][t]) - B["val"][t]
        gae = delta + gamma * lam * (1 - B["done"][t]) * gae
        adv[t] = gae
    ret = adv + B["val"]
    flat = {k: v.reshape(T * n_envs, *v.shape[2:]) for k, v in B.items()}
    adv_f, ret_f = adv.flatten(), ret.flatten()
    for epoch in range(4):                                        # 3) PPO epochs over minibatches
        for idx in torch.randperm(T * n_envs).split(256):
            dist, v = ac(flat["obs"][idx])
            ratio = (dist.log_prob(flat["act"][idx]) - flat["logp"][idx]).exp()
            a_n = (adv_f[idx] - adv_f[idx].mean()) / (adv_f[idx].std() + 1e-8)
            pg = -torch.min(ratio * a_n, ratio.clamp(1 - clip, 1 + clip) * a_n).mean()
            loss = pg + 0.5 * ((v - ret_f[idx]) ** 2).mean() - 0.01 * dist.entropy().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
print(f"success rate after 25 PPO iterations ({25 * T * n_envs} env steps): {evaluate(ac):.2f}")
with torch.no_grad():
    probs_right = ac(torch.eye(11))[0].probs[:, 1]
print("P(right) by position:", [round(p, 2) for p in probs_right.tolist()])
```

**What you should see:** a random policy reaches the goal within 40 steps in about 27% of episodes; after 25 PPO iterations (25,600 environment steps) the success rate is 1.00 and the policy moves right with probability 1.00 in every state.

**Evaluation criteria.** CartPole: IQM return above 475 over 10 seeds within $2\times10^5$ steps, with 95% stratified-bootstrap CIs; ablation table showing which implementation details matter on your tasks; unit tests for GAE against a naive Monte Carlo computation with $\lambda=1$, and for the environments' dynamics.

**Stretch goals.** Continuous control with a tanh-squashed Gaussian policy and the correct log-probability correction; a quantum-control task (drive a qubit from $|0\rangle$ to $|1\rangle$ with a bounded field, reward = fidelity, dynamics by `torch.matrix_exp`); comparison with a differentiable-simulation baseline that back-propagates through the dynamics ([Chapter 29](29-quantum-differentiable-physics.md)); DQN on the corridor and CartPole for a value-based comparison.

**Reference solution sketch.** Keep environments fully vectorized (all state as tensors, `torch.where` for branches, automatic resets) so that 64–256 parallel environments cost about as much as one. For CartPole use the standard equations of motion and termination rules, 8 envs × 128 steps per rollout, 10 epochs of minibatch 64, Adam lr $2.5\times10^{-4}$ annealed linearly, clip 0.2, GAE $\lambda=0.95$, $\gamma=0.99$, entropy 0.0, value coefficient 0.5, orthogonal initialization with gain $\sqrt2$ (policy head 0.01). Distinguish *termination* (the pole fell: no bootstrap) from *truncation* (time limit: bootstrap from the value of the final observation) — conflating them is a classic, silent bug that the starter has too (its corridor treats time-outs as terminal; fix it in milestone 2). Expected outcome: CartPole solved in about $10^5$ steps for most seeds, with one or two slow seeds — report them; advantage normalization and gradient clipping matter, value clipping usually does not.

---

## 32.11 Capstone 10 — Performance engineering: make training 5× faster

**Goal.** Take a deliberately naive but correct training script (a small transformer or CNN on synthetic data) and make it as fast as possible on the hardware you have, without changing its results beyond numerical noise. Every optimization must be measured, explained and kept only if it pays.

**Chapters used.** [9](09-data-pipelines.md) (DataLoader workers, pinning), [12](12-debugging-profiling.md) (profiler), [23](23-performance.md) (benchmarking, `torch.compile`, mixed precision, memory), [25](25-custom-ops-extensions.md) (custom/fused ops), [31](31-research-engineering.md) (statistics of timings).

**Milestones.**

1. Correct benchmarking: `torch.utils.benchmark.Timer` with warm-up, enough repeats, medians and interquartile ranges; on GPU, synchronization. Baseline throughput (samples/s) and a golden test of the loss curve for the first 100 steps.
2. Profile: `torch.profiler` table and trace; find the top kernels, host overheads, data-loading stalls and needless synchronizations (`.item()`, `print` of tensors, CPU–GPU copies).
3. Low-hanging fruit: vectorize Python loops, avoid re-allocations, `set_to_none` gradients, fused optimizers (`foreach`/`fused`), data-loader workers and pinned memory, larger batches with LR scaling.
4. Numerics: bf16/fp16 autocast with `GradScaler` where needed; TF32 on Ampere+; channels-last for convolutions; check the golden test still holds within tolerance.
5. Compilation: `torch.compile` (default, `max-autotune`), graph-break analysis, dynamic shapes; activation checkpointing to trade compute for memory and enable larger batches.

**Starter code.** A measurement harness that compares implementations fairly and a profiler summary.

```python
import torch, torch.nn as nn
from torch.utils import benchmark
torch.manual_seed(0)
torch.set_num_threads(1)                      # stable CPU timings (and polite on shared machines)

# 1) A Python loop over a batch vs one batched operation
W = torch.randn(64, 64); X = torch.randn(256, 64)
def loop(): return torch.stack([W @ x for x in X])
def batched(): return X @ W.T
torch.testing.assert_close(loop(), batched())
for name, fn in [("python loop", loop), ("batched matmul", batched)]:
    m = benchmark.Timer(stmt="fn()", globals={"fn": fn}).blocked_autorange(min_run_time=0.5)
    print(f"{name:>15}: median {m.median * 1e6:8.1f} us  (IQR {m.iqr * 1e6:.1f} us, {m.number_per_run * len(m.times)} runs)")

# 2) A training step in float32 vs bfloat16 autocast (CPU supports bf16 autocast)
model = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
xb, yb = torch.randn(128, 256), torch.randn(128, 256)
def step(amp):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        loss = ((model(xb) - yb) ** 2).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return loss
for amp in [False, True]:
    m = benchmark.Timer(stmt="step(amp)", globals={"step": step, "amp": amp}).blocked_autorange(min_run_time=0.5)
    print(f"train step {'bf16 autocast' if amp else 'float32':>13}: median {m.median * 1e3:.2f} ms  "
          f"(loss dtype under autocast: {step(amp).dtype})")

# 3) Where does the time go? The profiler's operator table
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(5):
        step(False)
table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=5)
print("\n".join(table.splitlines()[:9]))
```

**What you should see:** a Python loop of 256 small matrix–vector products takes milliseconds while one batched matrix multiply takes well under a millisecond (about 27× faster in our run, on a heavily loaded machine; your numbers will differ but not the ordering). The bf16-autocast training step was faster than float32 on our CPU (about 24 ms vs 42 ms), and the loss under autocast is still `float32` because loss reductions run in full precision. The profiler table lists `aten::mm` (backward matmuls) and `aten::addmm` (forward linear layers) at the top, followed by GELU and copies.

**Evaluation criteria.** A table of optimizations with median throughput, IQR and speed-up over the baseline, each verified by the golden test (loss curve within a stated tolerance); a profiler trace before and after; a memory-versus-batch-size plot with and without activation checkpointing; a clear explanation of *why* each change helped or did not on your hardware.

**Stretch goals.** A fused custom operator (e.g. a fused bias-GELU or a fused attention for short sequences) written with `torch.library` and Triton or C++ ([Chapter 25](25-custom-ops-extensions.md)), registered for autograd and compile; CUDA graphs for a small-batch inference loop; an analysis of where the remaining time goes using a roofline model (arithmetic intensity versus bandwidth).

**Reference solution sketch.** Expected big wins, in typical order: removing per-step host synchronizations and Python loops (often 2–3×), mixed precision on GPUs with tensor cores (1.5–3×), `torch.compile` for memory-bound element-wise chains (1.2–2×), larger batches enabled by checkpointing and bf16 (throughput, not latency), data-loader workers when the data pipeline is the bottleneck. On CPU, bf16 may be *slower* unless the processor has native bf16 matrix instructions — measure, never assume. Report medians, not means (timing distributions are skewed by interrupts), warm up before timing (first calls include allocation, compilation and cache effects), and on GPU synchronize before reading the clock (`torch.cuda.synchronize()`; `benchmark.Timer` does this for you).

---

## 32.12 Capstone 11 — Distributed data-parallel training from first principles

**Goal.** Understand data parallelism by building it: run several processes with `torch.distributed` (gloo backend on CPU), implement gradient averaging by hand with `all_reduce`, compare with `DistributedDataParallel` (DDP), verify that both reproduce single-process large-batch training, and then implement communication-reducing tricks (gradient accumulation with `no_sync`, gradient compression with error feedback) and measure their effect.

**Chapters used.** [24](24-distributed-training.md) (process groups, collectives, DDP, FSDP concepts, torchrun), [10](10-training-loop.md) (gradient accumulation, checkpointing), [9](09-data-pipelines.md) (`DistributedSampler`), [31](31-research-engineering.md) (equivalence tests).

**Milestones.**

1. Collectives: `all_reduce`, `broadcast`, `all_gather`, `reduce_scatter` on CPU with gloo; tests of their semantics with 2–4 processes.
2. Manual data parallelism: identical initialization by broadcasting from rank 0, per-rank shards with `DistributedSampler`, gradient averaging with `all_reduce` after `backward`; test equality with single-process training on the concatenated batch.
3. DDP: the same with `DistributedDataParallel`, bucketing, `no_sync` for gradient accumulation, `find_unused_parameters` pitfalls; checkpointing from rank 0 and resuming.
4. Communication compression: a DDP communication hook doing top-$k$ sparsification or PowerSGD with error feedback; convergence versus bytes communicated.
5. Sharding concepts: implement ZeRO-1 (optimizer-state sharding) by hand with `reduce_scatter` + `all_gather`, and compare memory per rank.

**Starter code.** Two processes, DDP over gloo, checked against single-process training.

```python
import os, socket, tempfile, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

def make_data():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(64, 8, generator=g); Y = X @ torch.randn(8, 1, generator=g)
    return X, Y

def make_model():
    torch.manual_seed(42)
    return nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))

def worker(rank, world, port, out_dir):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    X, Y = make_data()
    shard = slice(rank * 32, (rank + 1) * 32)                 # each rank sees half of every batch
    model = DDP(make_model())
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(20):
        loss = ((model(X[shard]) - Y[shard]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()          # DDP all-reduces (averages) gradients
    t = torch.tensor([float(rank + 1)])
    dist.all_reduce(t, op=dist.ReduceOp.SUM)                  # a bare collective: 1 + 2 = 3
    torch.save({"params": [p.detach() for p in model.module.parameters()], "allreduce": t.item()},
               os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()

if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]   # a free port
    out = tempfile.mkdtemp()
    mp.spawn(worker, args=(2, port, out), nprocs=2, join=True)
    r0, r1 = (torch.load(os.path.join(out, f"rank{r}.pt")) for r in range(2))
    print("all_reduce result:", r0["allreduce"], r1["allreduce"])
    print("ranks hold identical parameters:", all(torch.equal(a, b) for a, b in zip(r0["params"], r1["params"])))
    # Reference: one process, full batch of 64 (the mean over 64 = average of the two 32-sample means)
    X, Y = make_data(); ref = make_model()
    opt = torch.optim.SGD(ref.parameters(), lr=0.1)
    for step in range(20):
        loss = ((ref(X) - Y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    diff = max((a - b).abs().max().item() for a, b in zip(r0["params"], ref.parameters()))
    print(f"max |DDP - single-process| parameter difference: {diff:.2e}")
```

**What you should see:** `all_reduce result: 3.0 3.0` (each rank contributed rank+1), `ranks hold identical parameters: True`, and a maximum difference to single-process full-batch training of about $10^{-7}$, i.e. float32 round-off.

**Evaluation criteria.** Equivalence tests (manual all-reduce, DDP, single process) passing to float32 round-off for 2 and 4 processes; a measured speed-up curve versus number of processes (on one multi-core machine) with an explanation of where it saturates; for compression, a plot of validation loss versus bytes communicated and versus steps, with and without error feedback.

**Stretch goals.** ZeRO-2/3 by hand; FSDP2 (`fully_shard`) on a multi-GPU node if available; tensor parallelism of an MLP block (column- then row-parallel linear layers with one all-reduce), checked against the unsharded block; fault tolerance with `torchrun --max-restarts` and resumable checkpoints.

**Reference solution sketch.** Launch with `torchrun --nproc_per_node=N train.py` in the full project (the starter uses `mp.spawn` to stay self-contained), read `RANK`, `WORLD_SIZE`, `LOCAL_RANK` from the environment, use `DistributedSampler(dataset, shuffle=True, seed=s)` and call `sampler.set_epoch(epoch)` every epoch (forgetting it gives every epoch the same order). The all-reduce averages gradients, so the global batch is $N\times$ the per-rank batch and the learning rate must be chosen for the global batch. With gradient accumulation, wrap all but the last micro-step in `model.no_sync()` to skip redundant communication. Error feedback stores the part of the gradient not transmitted and adds it to the next step's gradient; without it top-$k$ compression stalls. Save checkpoints from rank 0 only, after a `dist.barrier()`, and load them on every rank with `map_location`. Expected outcome: exact equivalence, near-linear speed-up for compute-heavy models until communication dominates, and compression that cuts bytes by 10–100× at a modest convergence cost when error feedback is used.

---

## 32.13 Capstone 12 — Deployment: export, quantize and serve under a latency budget

**Goal.** Take a trained model and deliver it as a service that meets a latency budget (e.g. p95 latency under 5 ms for batch 1 on CPU) with a bounded accuracy loss. Export it with `torch.export`, apply post-training quantization, measure the accuracy–latency–size trade-off, and build a small batched inference server with input validation and a regression test suite.

**Chapters used.** [26](26-deployment.md) (saving, `torch.export`, ONNX, quantization, pruning, serving), [23](23-performance.md) (benchmarking), [31](31-research-engineering.md) (golden tests, model cards), [30](30-uncertainty-bayesian.md) (monitoring confidence in production).

**Milestones.**

1. Train the model (any earlier capstone's model is fine); save the `state_dict` and config; reload in a fresh process and check outputs bit-for-bit.
2. `torch.export.export` with a dynamic batch dimension; save and load the `ExportedProgram`; verify outputs; optional ONNX export and ONNX Runtime comparison if available.
3. Quantization: weight-only int8 (per-channel, written by hand to understand it), then the library path (`torchao` or the PT2E flow) for dynamic and static int8; accuracy, size and latency for each.
4. Serving: a function or small HTTP service with micro-batching (collect requests for up to $t_{\max}$ ms), `torch.inference_mode`, thread settings; measure p50/p95/p99 latency and throughput under a synthetic load.
5. Operations: a model card; golden tests for the exported artefact; monitoring hooks (input statistics drift, confidence histogram).

**Starter code.**

```python
import io, time, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
torch.set_num_threads(1)
X = torch.randn(4000, 32); w = torch.randn(32, 4); Y = (X @ w + 0.3 * torch.randn(4000, 4)).argmax(1)
model = nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(300):
    idx = torch.randint(0, 3000, (128,))
    loss = F.cross_entropy(model(X[idx]), Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
model.eval()
acc = lambda m: (m(X[3000:]).argmax(1) == Y[3000:]).float().mean().item()

# 1) torch.export with a dynamic batch dimension, saved to and loaded from bytes
batch = torch.export.Dim("batch", min=1, max=1024)
ep = torch.export.export(model, (X[:8],), dynamic_shapes=({0: batch},))
buf = io.BytesIO(); torch.export.save(ep, buf); buf.seek(0)
loaded = torch.export.load(buf).module()
with torch.inference_mode():
    torch.testing.assert_close(loaded(X[:3]), model(X[:3]))
    print(f"exported program reproduces the model; accuracy {acc(model):.3f}")

# 2) Weight-only int8 quantization, per output channel, written by hand
class Int8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach()
        scale = w.abs().amax(1, keepdim=True) / 127.0
        self.register_buffer("qweight", torch.round(w / scale).to(torch.int8))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", lin.bias.detach().clone())
    def forward(self, x):
        return F.linear(x, self.qweight.float() * self.scale, self.bias)   # dequantize on the fly
qmodel = nn.Sequential(*[Int8Linear(m) if isinstance(m, nn.Linear) else m for m in model]).eval()
def size_bytes(m):
    return sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers()))
with torch.inference_mode():
    print(f"int8 weight-only: accuracy {acc(qmodel):.3f}, size {size_bytes(qmodel) / 1e3:.1f} kB "
          f"vs float32 {size_bytes(model) / 1e3:.1f} kB, "
          f"max |logit diff| {(qmodel(X[3000:]) - model(X[3000:])).abs().max().item():.4f}")

# 3) Latency percentiles for single requests
def latencies(m, n=300):
    ts = []
    with torch.inference_mode():
        for i in range(n):
            x = X[i:i + 1]
            t0 = time.perf_counter(); m(x); ts.append((time.perf_counter() - t0) * 1e3)
    ts = torch.tensor(ts[20:])                          # drop warm-up
    return [round(torch.quantile(ts, q).item(), 3) for q in (0.5, 0.95, 0.99)]
for name, m in [("eager float32", model), ("exported", loaded), ("int8 weight-only", qmodel)]:
    print(f"{name:>17}: p50/p95/p99 latency (ms) {latencies(m)}")
```

**What you should see:** the exported program reproduces the eager model (accuracy 0.928), the int8 weight-only model keeps the accuracy (0.927) at about a quarter of the size (79 kB vs 301 kB, biases and scales stay float32), with a maximum logit difference of about 0.07. The latency percentiles on a loaded CPU were tens of microseconds at the median for eager and int8, about 0.1 ms for the exported module, with long p99 tails from interference: the unexported eager model was fastest at batch 1 here, and on-the-fly dequantization is not free. That is the lesson of the capstone: measure each variant under realistic conditions before choosing.

**Evaluation criteria.** A table of variants (eager, exported, dynamic int8, static int8, pruned) with accuracy (95% CI over the test set via bootstrap), model size and p50/p95/p99 latency at batch 1 and throughput at the best batch size; the budget met with the smallest accuracy loss; golden tests for every artefact; a model card.

**Stretch goals.** Static (activation) quantization with calibration data and per-channel weights; quantization-aware training for the variant that loses the most accuracy; structured pruning followed by fine-tuning; ONNX export and an ONNX Runtime comparison; an HTTP server with micro-batching and a load generator, reporting latency under increasing request rates (queueing theory: latency explodes as utilization approaches 1).

**Reference solution sketch.** Export once, with explicit dynamic dimensions, and treat the exported artefact (not the Python class) as the thing you test and ship. Weight-only int8 saves 4× memory for weights but, dequantized on the fly in Python as in the starter, is *slower* on CPU; real speed-ups need int8 kernels (dynamic quantization of `Linear` layers in `torchao`/PT2E uses them) or memory-bound large models where loading weights dominates. Calibrate static quantization on a few hundred representative inputs; keep the first and last layers in higher precision if accuracy drops. For serving, set `torch.set_num_threads` deliberately (one thread per worker process for latency, more for throughput), use `inference_mode`, pre-allocate and warm up at start-up, and micro-batch with a small timeout to trade a little latency for a lot of throughput. Expected outcome: export with no accuracy change, int8 with under 0.5% accuracy loss on this kind of model, and the latency budget met by the exported float32 or dynamically quantized model at batch 1.

---
## 32.14 Exercises with full solutions

These exercises are small, self-contained versions of a key step in one or more capstones. Each runs in seconds.

**Exercise 32.1 ★ — Shapes through a convolutional stem.** For an input of shape `(8, 1, 24, 24)`, predict the output shape after `Conv2d(1, 16, 3, 1, 1)`, a residual block with stride 2 (as in Capstone 7), another with stride 2, and global average pooling. Verify in code using the formula $H_{out}=\lfloor(H+2p-d(k-1)-1)/s\rfloor+1$.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
def out_size(h, k, s, p, d=1):
    return (h + 2 * p - d * (k - 1) - 1) // s + 1
h = 24
h = out_size(h, 3, 1, 1)        # stem: 24
h = out_size(h, 3, 2, 1)        # first strided 3x3 conv: 12
h = out_size(h, 3, 2, 1)        # second strided conv: 6
print("predicted spatial sizes: 24 -> 12 -> 6, then 1 after global pooling; computed", h)
net = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), nn.Conv2d(16, 32, 3, 2, 1), nn.Conv2d(32, 64, 3, 2, 1),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten())
x = torch.randn(8, 1, 24, 24)
for layer in net:
    x = layer(x); print(type(layer).__name__, tuple(x.shape))
```

**What you should see:** the predicted spatial sizes and the computed value 6, followed by the shape after each layer: `(8, 16, 24, 24)`, `(8, 32, 12, 12)`, `(8, 64, 6, 6)`, `(8, 64, 1, 1)` and `(8, 64)`.

A 3×3 convolution with padding 1 and stride 1 preserves size; with stride 2 it halves even sizes ($\lfloor(24+2-2-1)/2\rfloor+1=12$). The shortcut of a strided residual block must downsample identically (a 1×1 convolution with the same stride), otherwise the addition fails with a shape error — one of the most common errors in Appendix B.

</details>

**Exercise 32.2 ★ — Forces through autograd.** For the Lennard-Jones dimer $E(r)=4(r^{-12}-r^{-6})$, compute the force on atom 1 with autograd at $r=1.0,1.12,1.5$, compare with the analytic $-dE/dr$ and finite differences, and find the equilibrium distance by L-BFGS. Compare with $2^{1/6}$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
def energy(pos):                                   # pos: (2, 3)
    r = (pos[0] - pos[1]).norm()
    return 4 * (r ** -12 - r ** -6)
for r in [1.0, 1.12, 1.5]:
    pos = torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], requires_grad=True)
    (g,) = torch.autograd.grad(energy(pos), pos)
    analytic = -(4 * (-12 * r ** -13 + 6 * r ** -7))          # F_x on atom 1 = -dE/dr
    h = 1e-6
    fd = -(energy(torch.tensor([[0, 0, 0], [r + h, 0, 0.0]])) - energy(torch.tensor([[0, 0, 0], [r - h, 0, 0.0]]))) / (2 * h)
    print(f"r={r}: autograd F_x {-g[1, 0].item():+.6f}  analytic {analytic:+.6f}  finite diff {fd.item():+.6f}  "
          f"sum of forces {(-g).sum(0).abs().max().item():.1e}")
r = torch.tensor(1.5, requires_grad=True)
opt = torch.optim.LBFGS([r], line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad(); e = 4 * (r ** -12 - r ** -6); e.backward(); return e
opt.step(closure)
print(f"equilibrium r = {r.item():.8f};  2^(1/6) = {2 ** (1 / 6):.8f}")
```

**What you should see:** forces of $+24.000000$ at $r=1$, $+0.143980$ at $r=1.12$ and $-1.158029$ at $r=1.5$ from all three methods, the sum of the two atoms' forces exactly 0, and an equilibrium distance of about 1.122464 against $2^{1/6}=1.122462$.

At $r=1$ the force is strongly repulsive (+24 along $+x$ for atom 1), near $2^{1/6}\approx1.1225$ it almost vanishes, and at $r=1.5$ it is attractive (negative). Autograd, the analytic derivative and finite differences agree, and the two atoms' forces cancel exactly (Newton's third law). L-BFGS finds the minimum to about eight digits in double precision.

</details>

**Exercise 32.3 ★ — A KV cache for one attention layer.** For a single causal self-attention layer with random weights, compute outputs for a length-10 sequence in one pass, then again token by token with a growing cache of keys and values. Show they agree to round-off.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
d, T = 16, 10
Wq, Wk, Wv = (torch.randn(d, d) / d ** 0.5 for _ in range(3))
x = torch.randn(1, T, d)
full = F.scaled_dot_product_attention(x @ Wq, x @ Wk, x @ Wv, is_causal=True)
K, V, outs = [], [], []
for t in range(T):
    xt = x[:, t:t + 1]
    K.append(xt @ Wk); V.append(xt @ Wv)
    q = xt @ Wq
    outs.append(F.scaled_dot_product_attention(q, torch.cat(K, 1), torch.cat(V, 1)))  # no mask needed
inc = torch.cat(outs, 1)
print("max |full - incremental| =", (full - inc).abs().max().item())
wrong = F.scaled_dot_product_attention(x[:, -1:] @ Wq, x @ Wk, x @ Wv, is_causal=True)
print("is_causal=True with one query sees only the first key: max error", (wrong - full[:, -1:]).abs().max().item())
```

**What you should see:** a maximum difference of about $3\times10^{-7}$ between the full and the incremental computation, and an error of about 1.5 for the single-query `is_causal=True` call.

The last query should attend to *all* cached keys; with `is_causal=True` and a single query, SDPA builds a top-left-aligned mask that lets the query see only key 0, which gives a large error. This is why Capstone 6's starter disables the causal flag for one-token steps.

</details>

**Exercise 32.4 ★★ — The FNO layer is a global convolution.** Show that a 1-channel spectral convolution that keeps *all* modes with weights $\hat w_k$ equals circular convolution with the kernel $w=\mathrm{irfft}(\hat w)$, computed explicitly with `torch.roll`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
N = 32
x = torch.randn(N, dtype=torch.float64)
w = torch.randn(N, dtype=torch.float64)                     # a real kernel in physical space
w_hat = torch.fft.rfft(w)                                   # its spectral weights (N/2 + 1 modes)
spectral = torch.fft.irfft(torch.fft.rfft(x) * w_hat, n=N)  # what a full-mode spectral layer does
explicit = torch.stack([sum(w[j] * x[(i - j) % N] for j in range(N)) for i in range(N)])
rolled = sum(w[j] * torch.roll(x, j) for j in range(N))      # same thing with torch.roll
print("spectral vs explicit:", (spectral - explicit).abs().max().item())
print("spectral vs roll:    ", (spectral - rolled).abs().max().item())
w_hat_trunc = w_hat.clone(); w_hat_trunc[6:] = 0            # an FNO keeps only low modes
smooth_kernel = torch.fft.irfft(w_hat_trunc, n=N)
print("truncated kernel is still global: nonzero taps", int((smooth_kernel.abs() > 1e-12).sum()), "of", N)
```

**What you should see:** differences of about $5\times10^{-15}$ between the spectral, explicit and rolled computations, and `nonzero taps 32 of 32` for the truncated kernel.

Multiplication in Fourier space is circular convolution in real space (convolution theorem). An FNO layer is therefore a convolution whose kernel spans the whole domain, parameterized by a few low-frequency coefficients — which is why it is resolution-independent: the same $\hat w_k$ define the same continuous kernel at any grid size.

</details>

**Exercise 32.5 ★★ — Testing GAE.** Implement vectorized GAE and test it against a naive computation for (a) $\lambda=1$, where advantages equal discounted returns minus values, and (b) $\lambda=0$, where advantages equal one-step TD errors. Include episode boundaries.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
T, gamma = 12, 0.9
r = torch.randn(T); v = torch.randn(T); done = torch.zeros(T); done[5] = 1.0; last_v = torch.tensor(0.3)
def gae(r, v, done, last_v, gamma, lam):
    adv, g = torch.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        nxt = last_v if t == len(r) - 1 else v[t + 1]
        delta = r[t] + gamma * nxt * (1 - done[t]) - v[t]
        g = delta + gamma * lam * (1 - done[t]) * g
        adv[t] = g
    return adv
# (a) lambda = 1: discounted return (bootstrapped at the end, cut at episode ends) minus value
ret, G = torch.zeros(T), last_v
for t in reversed(range(T)):
    G = r[t] + gamma * G * (1 - done[t]); ret[t] = G
print("lambda=1 matches returns - values:", torch.allclose(gae(r, v, done, last_v, gamma, 1.0), ret - v, atol=1e-6))
# (b) lambda = 0: one-step TD errors
nxt = torch.cat([v[1:], last_v[None]])
td = r + gamma * nxt * (1 - done) - v
print("lambda=0 matches TD errors:     ", torch.allclose(gae(r, v, done, last_v, gamma, 0.0), td, atol=1e-6))
```

**What you should see:** `True` for both checks.

GAE interpolates between the low-variance, biased one-step TD error ($\lambda=0$) and the unbiased, high-variance Monte Carlo advantage ($\lambda=1$). The `(1 - done[t])` factors stop both bootstrapping and the accumulation across episode boundaries; testing both limits catches the off-by-one errors that are common in this loop.

</details>

**Exercise 32.6 ★★ — A topological phase diagram.** For the two-band Qi–Wu–Zhang model $H(\mathbf k)=\sin k_x\,\sigma_x+\sin k_y\,\sigma_y+(m+\cos k_x+\cos k_y)\,\sigma_z$ on the square lattice, compute the Chern number of the lower band with the link method for $m\in\{-3,-1,1,3\}$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.cdouble); sy = torch.tensor([[0, -1j], [1j, 0]])
sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.cdouble)
def chern(m, n=40):
    k = 2 * math.pi * torch.arange(n) / n
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    H = (torch.sin(kx)[..., None, None] * sx + torch.sin(ky)[..., None, None] * sy
         + (m + torch.cos(kx) + torch.cos(ky))[..., None, None] * sz)
    u = torch.linalg.eigh(H)[1][..., 0]                       # lower band, (n, n, 2)
    def link(a, b):
        z = (a.conj() * b).sum(-1); return z / z.abs()
    u1, u2 = torch.roll(u, -1, 0), torch.roll(u, -1, 1); u12 = torch.roll(u1, -1, 1)
    F = torch.angle(link(u, u1) * link(u1, u12) * link(u12, u2) * link(u2, u))
    return F.sum().item() / (2 * math.pi)
for m in [-3.0, -1.0, 1.0, 3.0]:
    print(f"m={m:+.0f}: Chern number {chern(m):+.4f}")
```

**What you should see:** Chern numbers $0$, $-1$, $+1$ and $0$ for $m=-3,-1,1,3$ (printed as $\pm1.0000$ and $+0.0000$).

The gap closes at $m=0,\pm2$; for $|m|>2$ the band is trivial ($C=0$) and for $0<|m|<2$ it carries $C=\pm1$ with opposite signs on the two sides of $m=0$. The link method returns integers (to round-off) without any gauge fixing, because each plaquette's phase is gauge invariant. This is the same routine as in Capstone 3, applied to a different Hamiltonian.

</details>

**Exercise 32.7 ★★★ — Exact solution as a test for VMC.** The periodic TFIM ground-state energy for even $N$ is $E_0=-\sum_k\sqrt{J^2+h^2-2Jh\cos k}$ with $k=\pm\pi(2n-1)/N$, $n=1..N/2$. Check it against exact diagonalization for $N=8$ and several $h$, then use it to get the exact energy at $N=64$, which ED cannot reach.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
def e0_exact(N, J=1.0, h=1.0):
    n = torch.arange(1, N // 2 + 1)
    k = torch.cat([math.pi * (2 * n - 1) / N, -math.pi * (2 * n - 1) / N])
    return -torch.sqrt(J ** 2 + h ** 2 - 2 * J * h * torch.cos(k)).sum().item()
def e0_ed(N, J=1.0, h=1.0):
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]]); sz = torch.diag(torch.tensor([1.0, -1.0])); I = torch.eye(2)
    def op(m, i):
        out = torch.ones(1, 1)
        for j in range(N):
            out = torch.kron(out, m if j == i else I)
        return out
    H = sum(-J * op(sz, i) @ op(sz, (i + 1) % N) - h * op(sx, i) for i in range(N))
    return torch.linalg.eigvalsh(H)[0].item()
for h in [0.5, 1.0, 1.5]:
    print(f"N=8, h={h}: free fermions {e0_exact(8, h=h):.8f}   ED {e0_ed(8, h=h):.8f}")
print(f"N=64, h=1: E0/N = {e0_exact(64) / 64:.8f}   (thermodynamic limit -4/pi = {-4 / math.pi:.8f})")
```

**What you should see:** agreement to all eight decimals for $h=0.5$ ($-8.50908224$), $h=1$ ($-10.25166179$) and $h=1.5$ ($-13.38500523$), and $E_0/N=-1.27336739$ for $N=64$, close to the thermodynamic-limit value $-4/\pi=-1.27323954$.

The Jordan–Wigner transformation maps the TFIM to free fermions; with periodic spin boundary conditions the ground state lies in the even-parity sector, whose fermions obey antiperiodic boundary conditions, hence the half-integer momenta. Agreement with ED to all printed digits validates the formula, which then provides exact references for any $N$ — the evaluation criterion of Capstone 4. At $h=J$ the energy per site approaches $-4/\pi$.

</details>

**Exercise 32.8 ★★ — Why data parallelism is exact.** In one process, split a batch of 64 into 4 shards of 16, compute each shard's mean-loss gradient, and average them. Show the result equals the full-batch gradient; then show that with unequal shards (10, 20, 34) a plain average is wrong and a size-weighted average is right.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1))
X, Y = torch.randn(64, 5), torch.randn(64, 1)
def grads(x, y):
    model.zero_grad(); ((model(x) - y) ** 2).mean().backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])
full = grads(X, Y)
equal = torch.stack([grads(X[i:i + 16], Y[i:i + 16]) for i in range(0, 64, 16)]).mean(0)
print("equal shards, plain average:", torch.allclose(equal, full, atol=1e-6))
sizes = [10, 20, 34]; bounds = [0, 10, 30, 64]
gs = [grads(X[a:b], Y[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
plain = torch.stack(gs).mean(0)
weighted = sum(n * g for n, g in zip(sizes, gs)) / 64
print("unequal shards, plain average:", torch.allclose(plain, full, atol=1e-6),
      "| size-weighted:", torch.allclose(weighted, full, atol=1e-6))
```

**What you should see:** `equal shards, plain average: True`, then `unequal shards, plain average: False | size-weighted: True`.

The mean over 64 examples is the average of four means over 16 examples each, so DDP's all-reduce *average* of per-rank gradients reproduces single-process training exactly (up to float round-off). With unequal shards — the last, smaller batch of an epoch, or `drop_last=False` with a `DistributedSampler` that pads — the plain average over-weights small shards. That is one reason `DistributedSampler` pads or drops to equal sizes.

</details>

**Exercise 32.9 ★ — The flow-matching probability path.** With independent coupling of $x_0\sim\mathcal N(0,1)$ and $x_1\sim\mathcal N(m,s^2)$, the interpolant $x_t=(1-t)x_0+tx_1$ has mean $tm$ and variance $(1-t)^2+t^2s^2$. Verify by simulation for $m=3$, $s=0.5$ at $t\in\{0.25,0.5,0.75\}$, and find the time of minimum variance analytically.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
m, s, n = 3.0, 0.5, 1_000_000
x0, x1 = torch.randn(n), m + s * torch.randn(n)
for t in [0.25, 0.5, 0.75]:
    xt = (1 - t) * x0 + t * x1
    print(f"t={t}: mean {xt.mean().item():.4f} (theory {t * m:.4f})  var {xt.var().item():.4f} "
          f"(theory {(1 - t) ** 2 + t ** 2 * s ** 2:.4f})")
t_star = 1 / (1 + s ** 2)
print(f"minimum variance at t = 1/(1+s^2) = {t_star:.3f}, variance {(1 - t_star) ** 2 + t_star ** 2 * s ** 2:.3f}")
```

**What you should see:** simulated means and variances matching theory to three decimals (e.g. variance 0.3122 vs 0.3125 at $t=0.5$) and the minimum variance 0.200 at $t=0.8$.

Setting $\frac{d}{dt}[(1-t)^2+t^2s^2]=0$ gives $t^\ast=1/(1+s^2)=0.8$ and minimum variance $s^2/(1+s^2)=0.2$. The marginal path narrows before widening to the target, because independent noise from the two ends partly averages out; the network learns the velocity field that transports these marginals.

</details>

**Exercise 32.10 ★★★ — Per-channel vs per-tensor int8 quantization.** For a weight matrix whose rows have very different scales, compare the relative reconstruction error of symmetric int8 quantization with one scale per tensor versus one scale per output channel (row).

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
W = torch.randn(64, 128) * torch.logspace(-2, 0, 64)[:, None]     # row scales from 0.01 to 1
def quant(W, per_channel):
    amax = W.abs().amax(1, keepdim=True) if per_channel else W.abs().max()
    scale = amax / 127
    q = torch.clamp(torch.round(W / scale), -127, 127).to(torch.int8)
    return q.float() * scale
for pc in [False, True]:
    Wq = quant(W, pc)
    rel = ((Wq - W).norm(dim=1) / W.norm(dim=1))
    print(f"{'per-channel' if pc else 'per-tensor':>11}: mean relative row error {rel.mean().item():.4f}, "
          f"worst row {rel.max().item():.4f}")
```

**What you should see:** per-tensor quantization gives a mean relative row error of about 12% and a worst row of about 62%; per-channel quantization gives about 0.7% on average and under 1% for the worst row.

With one scale for the whole tensor, the step size is set by the largest row ($\approx1/127$ of its maximum), so rows with entries around 0.01 are rounded to a handful of levels or to zero, and their relative error approaches 100%. Per-channel scales adapt the step to each row and keep every row's error near the int8 floor (about 0.5–1%). This is why weight quantization is almost always per-channel (Capstone 12).

</details>

**Exercise 32.11 ★★★ — Accumulation error in low precision.** Compute dot products of random vectors of length $K\in\{64,1024,16384\}$ with inputs rounded to `float32`, `bfloat16` and `float16`, (a) accumulating the products *sequentially in that format* (every addition rounded) and (b) with `torch.sum` on the low-precision products. Compare the relative errors against a `float64` reference.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
def sequential_sum(v):
    acc = torch.zeros((), dtype=v.dtype)
    for x in v:                                   # each addition is rounded to v.dtype
        acc = acc + x
    return acc
for K in [64, 1024, 16384]:
    a, b = torch.rand(K, dtype=torch.float64), torch.rand(K, dtype=torch.float64)
    ref = (a * b).sum().item()
    cells = []
    for dt in [torch.float32, torch.bfloat16, torch.float16]:
        prod = a.to(dt) * b.to(dt)
        seq = abs(sequential_sum(prod).item() - ref) / ref
        lib = abs(prod.sum().item() - ref) / ref
        cells.append(f"{str(dt).split('.')[-1]:>8}: seq {seq:.1e} sum {lib:.1e}")
    print(f"K={K:5d} | " + " | ".join(cells))
```

**What you should see:** for `float32`, relative errors around $10^{-7}$ either way. For `bfloat16`, sequential accumulation gives 2.3e-04 at $K=64$ but 0.19 at $K=1024$ and 0.94 at $K=16384$ (the sum stagnates far below the answer), while `torch.sum` stays near $10^{-3}$. For `float16`, sequential accumulation degrades from 1.2e-03 to 0.50, while `torch.sum` stays at a few $10^{-4}$.

With sequential accumulation, every addition rounds the running sum to the format's precision (24, 8 and 11 significant bits). Once the sum is large, the spacing between representable numbers exceeds the size of the products being added (for bf16 near 4096 the spacing is 32, for fp16 it is 4, while each product is at most 1), so further additions are rounded away and the sum *stagnates*: bf16 and fp16 lose most of the answer for $K=16384$, while fp32 stays accurate. `torch.sum` is far better because the library accumulates reduced-precision inputs in a wider type and in blocks; its remaining error mostly comes from rounding the inputs and the final result. This is why mixed precision keeps matrix-multiply *accumulation* in fp32 (tensor cores accumulate in fp32) and runs reductions such as softmax and normalization statistics in fp32 under autocast ([Chapter 23](23-performance.md)).

</details>

**Exercise 32.12 ★★★ — Why loss scaling exists.** Show that a gradient of $10^{-8}$ underflows to zero in `float16` but not in `bfloat16`, and that multiplying the loss by $2^{16}$ (as a `GradScaler` does) before the backward pass preserves it in `float16`; then unscale in `float32`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
g = torch.tensor(1e-8)
print("smallest positive float16 (subnormal):", torch.finfo(torch.float16).smallest_normal * 2 ** -10)
print("1e-8 in float16:", g.half().item(), "| in bfloat16:", g.bfloat16().item())
scale = 2.0 ** 16
scaled = (g * scale).half()                         # what the backward pass would carry in fp16
print("scaled gradient in float16:", scaled.item(), "-> unscaled in float32:", (scaled.float() / scale).item())
w = torch.tensor(1.0, dtype=torch.float16)
print("fp16 weight update 1.0 + 1e-4 =", (w + torch.tensor(1e-4, dtype=torch.float16)).item(),
      "| fp32 master weight:", (torch.tensor(1.0) + 1e-4).item())
```

**What you should see:** the smallest positive float16 (subnormal) is about $5.96\times10^{-8}$; $10^{-8}$ becomes `0.0` in float16 but about $1.0012\times10^{-8}$ in bfloat16; the gradient scaled by $2^{16}$ survives in float16 (about $6.55\times10^{-4}$) and unscales to about $9.997\times10^{-9}$ in float32; and in float16 $1+10^{-4}$ evaluates to exactly `1.0`, whereas a float32 master weight becomes 1.0001.

`float16` has a small exponent range: values below about $6\times10^{-8}$ flush to zero, so small gradients vanish silently. Scaling the loss shifts all gradients into the representable range; the optimizer unscales them in `float32` (and skips steps that overflowed to inf). `bfloat16` has the same exponent range as `float32`, so it needs no loss scaling — but only 8 mantissa bits, which is why weights and updates are kept in `float32` "master" copies: the last line shows a small update vanishing entirely in fp16 arithmetic ($1+10^{-4}$ rounds to 1).

</details>

---

## 32.15 Research frontier

Each capstone touches open problems; these are the ones where a strong capstone can become a first paper.

| Open problem | Line of attack | Venues |
|---|---|---|
| Foundation potentials that are accurate, fast and uncertainty-aware across the periodic table | Equivariant message passing at scale, active learning with calibrated ensembles, distillation into fast models for MD | npj Computational Materials, Nature Communications, NeurIPS (AI4Science) |
| Neural operators that generalize across geometries and parameters with guarantees | Geometry-aware operators, physics-informed fine-tuning, error estimators and conformal bounds for PDE surrogates | JCP, ICLR, NeurIPS |
| Differentiable electronic structure for inverse design | Differentiable tight-binding and Wannier models fitted to DFT, gradients of topological and transport quantities, end-to-end design of heterostructures | PRB, PRL, npj Computational Materials |
| Neural quantum states for frustrated and fermionic systems | Transformer and autoregressive wavefunctions with symmetries, improved natural-gradient optimizers, sign-structure learning | PRL, PRX, Nature Physics, ICML |
| Efficient, reliable training and deployment at small scale | Compiler-driven fusion, low-precision training with stability guarantees, quantization with calibrated accuracy loss | MLSys, ICLR, NeurIPS |

---

## 32.16 Summary

- A capstone is a small research project: write a spec sheet, build bottom-up with tests, establish a baseline, then scale, ablate with paired seeds and report with confidence intervals.
- The scientific capstones (interatomic potentials, neural operators, differentiable tight-binding, neural quantum states, crystal graph networks) all rest on the same PyTorch core: autograd for physical derivatives, complex and spectral linear algebra, symmetry-respecting architectures, and tests against exact or analytic references.
- The mainstream capstones (GPT with a KV cache, calibrated vision, flow matching, PPO, performance, distributed training, deployment) exercise the rest of the course: architectures, generative modelling, RL, systems and production concerns.
- Every starter here runs in seconds on a CPU and fixes the interfaces; the reference sketches give the design choices, hyperparameters and pitfalls of full solutions.
- The exercises isolate the critical step of each capstone (shapes, forces, caches, spectral layers, GAE, Chern numbers, exact references, gradient averaging, probability paths, quantization, precision) so that the larger projects rest on verified pieces.

**Quiz:** [100 questions reviewing the whole course](../quizzes/32-capstones-quiz.md)

**Further reading:**

- PyTorch docs: tutorials and API reference for `torch.func`, `torch.fft`, `torch.linalg`, `torch.distributed`, `torch.export`, `torch.profiler`, `torch.utils.benchmark`, `torch.autocast` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
- Behler & Parrinello (2007), *Generalized neural-network representation of high-dimensional potential-energy surfaces*; Schütt et al. (2018), *SchNet*; Batzner et al. (2022), *E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials*.
- Li et al. (2021), *Fourier neural operator for parametric partial differential equations*; Lu et al. (2021), *DeepONet*.
- Haldane (1988), *Model for a quantum Hall effect without Landau levels*; Fukui, Hatsugai & Suzuki (2005), *Chern numbers in discretized Brillouin zone*.
- Carleo & Troyer (2017), *Solving the quantum many-body problem with artificial neural networks*; Pfeuty (1970), *The one-dimensional Ising model with a transverse field*.
- Xie & Grossman (2018), *Crystal graph convolutional neural networks*; Choudhary & DeCost (2021), *ALIGNN*.
- Vaswani et al. (2017), *Attention is all you need*; Radford et al. (2019), *Language models are unsupervised multitask learners*.
- He et al. (2016), *Deep residual learning*; Angelopoulos & Bates (2023), *Conformal prediction: a gentle introduction*.
- Lipman et al. (2023), *Flow matching for generative modeling*; Liu, Gong & Liu (2023), *Flow straight and fast (rectified flow)*; Ho et al. (2020), *DDPM*.
- Schulman et al. (2017), *Proximal policy optimization algorithms*; Huang et al. (2022), *The 37 implementation details of PPO*.
- Li et al. (2020), *PyTorch Distributed: experiences on accelerating data parallel training*; Rajbhandari et al. (2020), *ZeRO*; Vogels et al. (2019), *PowerSGD*.
- Jacob et al. (2018), *Quantization and training of neural networks for efficient integer-arithmetic-only inference*; Mitchell et al. (2019), *Model cards for model reporting*.
