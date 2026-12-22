# Chapter 29 — Neural quantum states and differentiable physics

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Build many-body spin Hamiltonians (transverse-field Ising, Heisenberg) as dense matrices in PyTorch, diagonalize them exactly for small chains, and check the results against exact solutions (Jordan–Wigner free fermions, Bethe ansatz).
    2. Represent a many-body wavefunction by a neural network (restricted Boltzmann machine, NQS) with a numerically stable log-amplitude, and optimize it by exact enumeration for small systems.
    3. Implement variational Monte Carlo from scratch: Metropolis sampling of $|\psi|^2$, local energies, the covariance gradient estimator written as a surrogate loss, and stochastic reconfiguration (natural gradient) with `torch.func`.
    4. Explain the sign problem for frustrated or antiferromagnetic models and handle it with the Marshall sign rule or complex-valued networks.
    5. Write differentiable tight-binding models (graphene, Haldane), compute bands with `torch.linalg.eigvalsh`, Berry curvature from autograd velocity operators, and Chern numbers with the Fukui–Hatsugai–Suzuki method.
    6. Fit tight-binding parameters to target bands by gradient descent through an eigensolver, and know when gradients of eigenvectors are ill-defined (degeneracies, gauge freedom).
    7. Use differentiable simulation — transfer matrices, ODE integrators, unitary time evolution — for inverse design and parameter estimation.

**Prerequisites:** [Chapter 5](05-autograd-advanced.md) (`torch.func`, higher-order derivatives), [Chapter 6](06-numerics-linalg.md) (complex tensors, `torch.linalg`, float64), [Chapter 8](08-losses-optimizers.md). Quantum mechanics at the level of spin-1/2 operators and Bloch's theorem; [Chapter 27](27-physics-informed-operators.md) for the variational principle in one dimension.

---

## 29.1 Differentiable physics: the common idea

Chapters [27](27-physics-informed-operators.md) and [28](28-ml-interatomic-potentials.md) used networks to *represent* solutions and potentials. This chapter makes a broader point: any computation written in PyTorch — a quantum wavefunction, an eigensolver, a band structure, a transfer matrix, a time integrator — is differentiable end to end. That opens three families of methods:

| Family | What is differentiated | Example in this chapter |
|---|---|---|
| **Variational quantum methods** | an energy functional $\langle\psi_\theta\vert\hat H\vert\psi_\theta\rangle/\langle\psi_\theta\vert\psi_\theta\rangle$ with respect to the parameters of a neural wavefunction | neural quantum states for spin chains (29.2–29.6) |
| **Differentiable models** | observables (bands, Berry curvature, Chern numbers) with respect to model parameters or crystal momentum | tight-binding graphene and the Haldane model (29.7–29.9) |
| **Differentiable simulation** | the outcome of a simulation with respect to its inputs | inverse design of quantum heterostructures, parameter recovery through an ODE solver, optimal control (29.10) |

The guiding principle is the same as in reverse-mode automatic differentiation everywhere: the gradient of a scalar objective with respect to *all* parameters costs a small multiple of one forward evaluation, so we can optimize models with thousands or millions of parameters where finite differences would need one simulation per parameter.

---

## 29.2 Exact diagonalization: the reference every method needs

A chain of $N$ spins-1/2 has a Hilbert space of dimension $2^N$. We use the basis of $\sigma^z$ eigenstates $|s_1\dots s_N\rangle$, $s_i=\pm1$, and label basis states by integers whose bit $i$ is 0 for $s_i=+1$ and 1 for $s_i=-1$. Two models will accompany us:

* the **transverse-field Ising model** (TFIM) $\hat H=-J\sum_i\sigma^z_i\sigma^z_{i+1}-h\sum_i\sigma^x_i$, with a quantum phase transition at $h=J$ between a ferromagnet ($h<J$) and a paramagnet ($h>J$);
* the **antiferromagnetic Heisenberg model** $\hat H=J\sum_i\mathbf{S}_i\cdot\mathbf{S}_{i+1}=J\sum_i\big[S^z_iS^z_{i+1}+\tfrac12(S^+_iS^-_{i+1}+S^-_iS^+_{i+1})\big]$.

Building $\hat H$ needs no Kronecker products: diagonal terms are functions of the spin configuration, and $\sigma^x_i$ simply flips bit $i$ of the state index (`idx ^ (1 << i)`). For $N\le12$ a dense matrix and `torch.linalg.eigvalsh` are fine; beyond that use sparse matrices and Lanczos (`scipy.sparse.linalg.eigsh`).

The TFIM is exactly solvable: a Jordan–Wigner transformation maps it to free fermions with quasiparticle energies $\varepsilon_k=2\sqrt{J^2+h^2-2Jh\cos k}$ (for Pauli matrices), and the ground state fills the Fermi sea, $E_0=-\tfrac12\sum_k\varepsilon_k$. For the periodic chain this is
$$
E_0=-\sum_k\sqrt{J^2+h^2-2Jh\cos k},\qquad k=\pm\frac{\pi}{N},\pm\frac{3\pi}{N},\dots,\pm\frac{(N-1)\pi}{N}
$$
(antiperiodic momenta, the even-fermion-parity sector that contains the ground state). An exact formula against which to test ED, and later VMC on chains too large for ED.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def basis_spins(N):
    """All 2^N configurations as +-1 spins, shape (2^N, N); bit i of the index -> spin i."""
    idx = torch.arange(2**N)
    bits = (idx[:, None] >> torch.arange(N)) & 1
    return 1 - 2 * bits                                  # bit 0 -> +1 (up), bit 1 -> -1 (down)

def tfim_hamiltonian(N, J=1.0, h=1.0):
    """Dense H = -J sum_i s^z_i s^z_{i+1} - h sum_i s^x_i (Pauli matrices, periodic chain)."""
    s = basis_spins(N)
    H = torch.diag(-J * (s * torch.roll(s, -1, dims=1)).sum(1).double())
    idx = torch.arange(2**N)
    for i in range(N):
        H[idx ^ (1 << i), idx] += -h                     # sigma^x_i flips spin i
    return H

def tfim_exact_free_fermions(N, J=1.0, h=1.0):
    """Jordan-Wigner: E0 = -sum_k eps_k, eps_k = sqrt(J^2 + h^2 - 2 J h cos k), k = +-(2n-1) pi / N."""
    k = math.pi * (2 * torch.arange(N) + 1 - N) / N      # antiperiodic momenta (even fermion parity)
    return -torch.sqrt(J**2 + h**2 - 2 * J * h * torch.cos(k)).sum()

N = 10
for h in (0.5, 1.0, 2.0):
    H = tfim_hamiltonian(N, h=h)
    E = torch.linalg.eigvalsh(H)
    print(f"h = {h}: ED E0/N = {E[0].item() / N:.8f}   free fermions {tfim_exact_free_fermions(N, h=h).item() / N:.8f}"
          f"   gap = {(E[1] - E[0]).item():.4f}")
print("Hamiltonian symmetric:", torch.allclose(H, H.T), "| shape", tuple(H.shape))
```

**What you should see.** For $N=10$ ED and free fermions agree to all printed digits: $E_0/N=$ `-1.06356044` ($h=0.5$), `-1.27849064` ($h=1$, critical), `-2.12712088` ($h=2$). The gap tells the physics: in the ferromagnetic phase it is exponentially small (`0.0003`, the splitting of the two symmetry-broken states in a finite chain), at criticality it closes as $1/N$ (`0.1574`), and in the paramagnet it is $\approx2(h-J)=$ `2.0006`. The matrix is real symmetric, `(1024, 1024)`.

!!! warning "Pitfalls"
    * Memory: a dense $2^N\times2^N$ float64 matrix is 8 MB at $N=10$, 128 MB at $N=12$, 34 GB at $N=16$ and 550 GB at $N=18$. Exact diagonalization is a *reference* tool for small systems.
    * Bit conventions: be consistent about which bit is which spin and whether bit 0 means up or down; Exercise 29.1 checks the bit construction against explicit Kronecker products (where site 0 is the *last* factor).
    * Periodic boundary conditions: `torch.roll(s, -1, dims=1)` pairs spin $N-1$ with spin 0.

---

## 29.3 Neural quantum states

Carleo and Troyer (2017) proposed to write the amplitudes $\psi(\mathbf{s})=\langle\mathbf{s}|\psi\rangle$ of a many-body state as the output of a neural network, a **neural quantum state** (NQS). The first and still instructive architecture is the **restricted Boltzmann machine** (RBM): with $M=\alpha N$ hidden units traced out analytically,
$$
\psi_\theta(\mathbf{s})=e^{\mathbf{a}\cdot\mathbf{s}}\prod_{j=1}^{M}2\cosh\big(b_j+\mathbf{W}_j\cdot\mathbf{s}\big),\qquad \log\psi_\theta(\mathbf{s})=\mathbf{a}\cdot\mathbf{s}+\sum_j\log\cosh\big(b_j+\mathbf{W}_j\cdot\mathbf{s}\big)+\text{const}.
$$
Always work with $\log\psi$: amplitudes of many-body states span hundreds of orders of magnitude. For large arguments $\cosh$ overflows; the stable form is $\log\cosh x=|x|+\log(1+e^{-2|x|})-\log2$ (Exercise 29.2).

**Positivity.** For the TFIM with $J,h>0$ every off-diagonal matrix element of $\hat H$ in the $\sigma^z$ basis is non-positive ($-h$). By the Perron–Frobenius theorem the ground state can then be chosen with all amplitudes positive — so a *real* RBM, which is always positive, is a valid ansatz. Such Hamiltonians are called **stoquastic**; for them quantum Monte Carlo has no sign problem either.

**Exact enumeration for small systems.** For $N\le20$ or so we can evaluate $\log\psi$ on *all* $2^N$ configurations and compute the variational energy exactly,
$$
E(\theta)=\frac{\boldsymbol\psi^\top H\boldsymbol\psi}{\boldsymbol\psi^\top\boldsymbol\psi},
$$
and let autograd differentiate it. This deterministic setting is ideal for debugging architectures and optimizers before adding Monte Carlo noise.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)

def basis_spins(N):
    idx = torch.arange(2**N)
    return (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()

def tfim_hamiltonian(N, J=1.0, h=1.0):
    s = basis_spins(N)
    H = torch.diag(-J * (s * torch.roll(s, -1, dims=1)).sum(1))
    idx = torch.arange(2**N)
    for i in range(N):
        H[idx ^ (1 << i), idx] += -h
    return H

class RBM(torch.nn.Module):
    """log psi(s) = a.s + sum_j log cosh(b_j + W_j . s)   (real parameters -> positive psi)."""
    def __init__(self, N, alpha=1):
        super().__init__()
        M = alpha * N
        self.a = torch.nn.Parameter(torch.zeros(N))
        self.b = torch.nn.Parameter(0.01 * torch.randn(M))
        self.W = torch.nn.Parameter(0.01 * torch.randn(M, N))
    def forward(self, s):                                  # s: (B, N) of +-1 -> log psi: (B,)
        theta = s @ self.W.T + self.b
        return s @ self.a + (theta.abs() + torch.log1p(torch.exp(-2 * theta.abs())) - math.log(2)).sum(-1)

N, h = 10, 1.0
H, S = tfim_hamiltonian(N, h=h), basis_spins(N)
E_exact = torch.linalg.eigvalsh(H)[0].item()
model = RBM(N, alpha=1)
print("RBM parameters:", sum(p.numel() for p in model.parameters()), "| Hilbert-space dimension:", 2**N)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for it in range(1001):
    logpsi = model(S)
    psi = torch.exp(logpsi - logpsi.max())                # unnormalized amplitudes for ALL 2^N states
    E = psi @ (H @ psi) / (psi @ psi)                     # exact variational energy (Rayleigh quotient)
    opt.zero_grad(); E.backward(); opt.step()
    if it % 250 == 0:
        print(f"it {it:4d}  E/N = {E.item() / N:.6f}   relative error {(E.item() - E_exact) / abs(E_exact):.2e}")
psi = psi.detach() / psi.detach().norm()
v0 = torch.linalg.eigh(H)[1][:, 0]
print(f"exact E0/N = {E_exact / N:.6f};  fidelity |<psi_RBM|psi_0>|^2 = {(psi @ v0).pow(2).item():.6f}")
```

**What you should see.** An RBM with $\alpha=1$ has `120` parameters for a Hilbert space of dimension `1024`. Starting from an almost uniform state ($E/N\approx-1$, the energy of the $\sigma^x$-polarized product state), Adam reaches a relative error of `9.68e-04` after 250 steps and `7.28e-05` after 1000, with $E/N=$ `-1.278398` against the exact `-1.278491` at the critical point. The overlap with the exact ground state is $|\langle\psi_\text{RBM}|\psi_0\rangle|^2=$ `0.999894`.

**Line by line.**

* `psi = torch.exp(logpsi - logpsi.max())` — subtracting the maximum before exponentiating avoids overflow; the Rayleigh quotient is invariant to the overall scale.
* `psi @ (H @ psi) / (psi @ psi)` — the exact energy; autograd differentiates through the matrix–vector product and through the RBM.
* The energy is a rigorous upper bound on $E_0$ (variational principle). The fidelity is the more demanding measure: correlation functions are sensitive to the wavefunction, not just the energy.

---

## 29.4 Variational Monte Carlo from scratch

For larger $N$ we cannot enumerate. **Variational Monte Carlo** (VMC) writes the energy as an expectation over the Born distribution $p(\mathbf{s})=|\psi(\mathbf{s})|^2/\sum|\psi|^2$:
$$
E(\theta)=\sum_\mathbf{s}p(\mathbf{s})\,E_\text{loc}(\mathbf{s}),\qquad E_\text{loc}(\mathbf{s})=\frac{\langle\mathbf{s}|\hat H|\psi\rangle}{\langle\mathbf{s}|\psi\rangle}=\sum_{\mathbf{s}'}H_{\mathbf{s}\mathbf{s}'}\frac{\psi(\mathbf{s}')}{\psi(\mathbf{s})}.
$$
Because $\hat H$ is sparse, the sum over $\mathbf{s}'$ has only $O(N)$ terms (for the TFIM: the diagonal term plus $N$ single spin flips), and each ratio is $\exp(\log\psi(\mathbf{s}')-\log\psi(\mathbf{s}))$. Two facts make VMC work:

1. **Zero-variance property.** If $\psi$ is an exact eigenstate, $E_\text{loc}(\mathbf{s})=E$ for every $\mathbf{s}$: the variance of the local energy measures the distance to an eigenstate and goes to zero at convergence.
2. **The gradient** is again an expectation. With $O_k(\mathbf{s})=\partial\log\psi(\mathbf{s})/\partial\theta_k$ (real parameters, real $\psi$),
$$
\frac{\partial E}{\partial\theta_k}=2\,\mathbb{E}_p\Big[\big(E_\text{loc}(\mathbf{s})-E\big)\,O_k(\mathbf{s})\Big].
$$

In PyTorch we never form $O_k$ explicitly: the **surrogate loss**
$$
\mathcal{L}_\text{sur}(\theta)=\frac{2}{N_s}\sum_{n}\big[E_\text{loc}(\mathbf{s}_n)-\bar E\big]_\text{detached}\,\log\psi_\theta(\mathbf{s}_n)
$$
has exactly this gradient when the local energies are treated as constants (computed under `torch.no_grad()`) and the samples are drawn from $p$. Its *value* is meaningless; only its gradient matters — the same trick as the REINFORCE estimator in [Chapter 22](22-reinforcement-learning.md).

**Sampling.** Metropolis–Hastings with single spin flips: propose flipping a random spin, accept with probability $\min\big(1,|\psi(\mathbf{s}')/\psi(\mathbf{s})|^2\big)$. We run hundreds of independent chains in parallel as a batch, which vectorizes perfectly. We test on $N=20$ — a Hilbert space of a million states — against the free-fermion energy.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)

class RBM(torch.nn.Module):
    def __init__(self, N, alpha=2):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(N))
        self.b = torch.nn.Parameter(0.01 * torch.randn(alpha * N))
        self.W = torch.nn.Parameter(0.01 * torch.randn(alpha * N, N))
    def forward(self, s):
        theta = s @ self.W.T + self.b
        return s @ self.a + (theta.abs() + torch.log1p(torch.exp(-2 * theta.abs())) - math.log(2)).sum(-1)

def metropolis(model, s, n_sweeps):
    """Single-spin-flip Metropolis on |psi|^2, all chains in parallel. s: (C, N) of +-1."""
    C, N = s.shape
    with torch.no_grad():
        logp = 2 * model(s)
        for _ in range(n_sweeps * N):
            i = torch.randint(0, N, (C,))
            s_new = s.clone(); s_new[torch.arange(C), i] *= -1
            logp_new = 2 * model(s_new)
            acc = torch.rand(C).log() < logp_new - logp
            s[acc], logp[acc] = s_new[acc], logp_new[acc]
    return s

def local_energy(model, s, J=1.0, h=1.0):
    """E_loc(s) = sum_s' H_{s s'} psi(s') / psi(s) for H = -J sum s^z s^z - h sum s^x (periodic)."""
    C, N = s.shape
    with torch.no_grad():
        diag = -J * (s * torch.roll(s, -1, dims=1)).sum(1)
        flipped = s[:, None, :].repeat(1, N, 1)
        flipped[:, torch.arange(N), torch.arange(N)] *= -1              # (C, N, N): flip spin i
        ratio = torch.exp(model(flipped.reshape(-1, N)).reshape(C, N) - model(s)[:, None])
        return diag - h * ratio.sum(1)

N, h = 20, 1.0
k = math.pi * (2 * torch.arange(N) + 1 - N) / N
E_exact = -torch.sqrt(1 + h**2 - 2 * h * torch.cos(k)).sum().item()     # Jordan-Wigner exact energy
model = RBM(N)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
s = torch.randint(0, 2, (256, N)).double() * 2 - 1
s = metropolis(model, s, 5)                                            # burn-in
history = []
for it in range(300):
    s = metropolis(model, s, 1)
    El = local_energy(model, s, h=h)
    E_mean = El.mean()
    # surrogate loss whose gradient is the VMC estimator 2 <(E_loc - <E_loc>) d log psi>
    loss = 2 * ((El - E_mean) * model(s)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    history.append(E_mean.item())
    if it % 75 == 0:
        print(f"it {it:3d}  E/N = {E_mean.item() / N:.5f}  (std of E_loc/N {El.std().item() / N:.4f})")
last = torch.tensor(history[-50:]) / N
print(f"VMC E/N (mean of last 50 iterations) = {last.mean().item():.5f} +- {last.std().item() / 50**0.5:.5f}")
print(f"exact (free fermions)               = {E_exact / N:.5f}   relative error {(last.mean().item() - E_exact / N) / abs(E_exact / N):.1e}")
```

**What you should see.** The energy per spin falls from `-0.99987` to about `-1.27`, while the spread of the local energy (`0.2242` → `0.0265` per spin) shrinks, as the zero-variance property predicts. The average over the last 50 iterations is $E/N=$ `-1.27272` against the exact `-1.27455`, a relative error of `1.4e-03` after only 300 Adam steps with 256 samples per step. The quoted error bar `0.00018` is naive (it ignores the correlation between successive iterations and the residual optimization drift); the difference to the exact result is dominated by the variational (bias) error of the not-yet-converged state, not by noise.

**Details that matter.**

* The local energy needs $\log\psi$ at all $N$ single-flip neighbours of each sample: `flipped` has shape `(C, N, N)` and one batched forward pass evaluates all $C\cdot N$ configurations.
* `metropolis` uses only ratios of amplitudes, so $\psi$ need not be normalized.
* `torch.rand(C).log() < logp_new - logp` is the acceptance test in log space, never overflowing.
* One sweep ($N$ proposals per chain) between optimization steps is the minimum; autocorrelated samples bias nothing but increase variance. Production codes thin the chains, monitor acceptance and the integrated autocorrelation time, and use exchange moves for models with conserved magnetization.

!!! warning "Pitfalls"
    * Never let gradients flow through $E_\text{loc}$ or through the samples: compute both without gradient, then backpropagate the surrogate.
    * Subtracting the mean $\bar E$ (a baseline) does not change the expected gradient but reduces its variance enormously; forgetting it makes training very noisy.
    * Multimodal distributions (ordered phases at low $h$) trap single-flip Metropolis chains; use global moves (flip all spins, which is a symmetry of the TFIM) or symmetric ansätze.

---

## 29.5 Stochastic reconfiguration: natural gradient for wavefunctions

Plain gradient descent treats all parameter directions alike. But the relevant geometry is that of quantum states: the distance between $\psi_\theta$ and $\psi_{\theta+\delta}$ (the Fubini–Study metric) is $\delta^\top S\,\delta$ with the **quantum geometric tensor**
$$
S_{kl}=\mathbb{E}_p\big[O_k^*O_l\big]-\mathbb{E}_p\big[O_k^*\big]\mathbb{E}_p\big[O_l\big].
$$
**Stochastic reconfiguration** (SR; Sorella 1998) updates $\theta\leftarrow\theta-\eta\,(S+\lambda I)^{-1}F$ with $F_k=\mathbb{E}_p[(E_\text{loc}-E)O_k^*]$ — the natural gradient of Amari, and equivalently a projected imaginary-time evolution $e^{-\tau\hat H}$ restricted to the variational manifold. The small diagonal shift $\lambda$ regularizes the often singular $S$.

To build $S$ we need the per-sample log-derivatives $O_k(\mathbf{s})$ — the Jacobian of $\log\psi$ over the batch. `torch.func` provides it in one line: `vmap(jacrev(logpsi_one), in_dims=(None, 0))(params, S)` with `functional_call` to run the module with an explicit parameter dictionary ([Chapter 5](05-autograd-advanced.md)). We compare SR and Adam with exact expectation values (enumeration) on the critical TFIM.

```python
import math, torch
from torch.func import functional_call, vmap, jacrev
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def basis_spins(N):
    idx = torch.arange(2**N)
    return (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()
def tfim_hamiltonian(N, J=1.0, h=1.0):
    s = basis_spins(N)
    H = torch.diag(-J * (s * torch.roll(s, -1, dims=1)).sum(1))
    idx = torch.arange(2**N)
    for i in range(N):
        H[idx ^ (1 << i), idx] += -h
    return H
class RBM(torch.nn.Module):
    def __init__(self, N, alpha=1):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(N))
        self.b = torch.nn.Parameter(0.01 * torch.randn(alpha * N))
        self.W = torch.nn.Parameter(0.01 * torch.randn(alpha * N, N))
    def forward(self, s):
        theta = s @ self.W.T + self.b
        return s @ self.a + (theta.abs() + torch.log1p(torch.exp(-2 * theta.abs())) - math.log(2)).sum(-1)

N, h = 10, 1.0
H, S = tfim_hamiltonian(N, h=h), basis_spins(N)
E_exact = torch.linalg.eigvalsh(H)[0].item()

def energy(model):
    logpsi = model(S); psi = torch.exp(logpsi - logpsi.max())
    return psi @ (H @ psi) / (psi @ psi), psi

def sr_step(model, lr=0.05, shift=1e-3):
    """Stochastic reconfiguration with exact expectation values over all 2^N states."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    def logpsi_one(p, s):
        return functional_call(model, p, (s[None],))[0]
    jac = vmap(jacrev(logpsi_one), in_dims=(None, 0))(params, S)          # dict of (2^N, *shape)
    O = torch.cat([jac[k].reshape(2**N, -1) for k in params], 1)          # (2^N, P): O_k = d log psi / d theta_k
    with torch.no_grad():
        E, psi = energy(model)
        p = psi**2 / (psi**2).sum()                                        # Born probabilities
        E_loc = (H @ psi) / psi
        O_mean = p @ O
        Oc = O - O_mean
        S_mat = Oc.T @ (p[:, None] * Oc)                                    # quantum geometric tensor (real case)
        F = Oc.T @ (p * (E_loc - E))                                        # = (1/2) dE/dtheta
        delta = torch.linalg.solve(S_mat + shift * torch.eye(len(F)), F)
        i = 0
        for prm in model.parameters():
            n = prm.numel(); prm -= lr * delta[i:i + n].reshape(prm.shape); i += n
    return E.item()

for method in ("Adam", "SR"):
    torch.manual_seed(0)
    model = RBM(N)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for it in range(1, 151):
        if method == "Adam":
            E, _ = energy(model); opt.zero_grad(); E.backward(); opt.step(); E = E.item()
        else:
            E = sr_step(model)
        if it in (25, 50, 150):
            print(f"{method:4s} iteration {it:3d}: relative error {(E - E_exact) / abs(E_exact):.2e}")
```

**What you should see.** After 25 iterations Adam is at a relative error of `1.90e-02`, SR already at `1.98e-03`; after 50, `9.76e-03` versus `1.33e-04`; after 150, `2.20e-03` versus `3.64e-05` — SR is about two orders of magnitude ahead at equal iteration count. Each SR step costs more (a $P\times P$ linear solve, $P=120$ here), which is why large-scale NQS codes use iterative solvers, the "MinSR" formulation that solves in sample space when $N_s\ll P$, or kernel tricks.

**Line by line.**

* `p = psi**2 / (psi**2).sum()` — Born probabilities from exact enumeration (with sampling, replace weighted sums by sample means).
* `Oc = O - O_mean` — centred log-derivatives; `S_mat = Oc.T @ (p[:, None] * Oc)` and `F = Oc.T @ (p * (E_loc - E))` are the weighted covariance and force.
* The update is applied in place under `torch.no_grad()`, parameter by parameter, from the flat vector `delta`.

---

## 29.6 The sign problem: Heisenberg antiferromagnet, Marshall sign and complex networks

The Heisenberg antiferromagnet has *positive* off-diagonal elements ($+J/2$ for the spin flip-flop), so its ground state is not positive in the $\sigma^z$ basis. On a bipartite lattice the signs are known exactly: **Marshall's sign rule** states that $\psi_0(\mathbf{s})=(-1)^{N_\uparrow^{B}(\mathbf{s})}|\psi_0(\mathbf{s})|$, where $N_\uparrow^B$ counts up spins on sublattice B (equivalently, a rotation of every other spin by $\pi$ about $z$ makes the Hamiltonian stoquastic). Frustrated models have no such rule, and learning the sign structure is one of the hardest problems for NQS.

We compare three ansätze on a 10-site ring, restricted to the total $S^z=0$ sector (252 states) where the ground state lives: a positive RBM, a positive RBM multiplied by the Marshall sign, and a **complex** RBM whose parameters are complex, $\log\psi=\mathbf{a}\cdot\mathbf{s}+\sum_j\log\cosh(b_j+\mathbf{W}_j\cdot\mathbf{s})$ with $\mathbf{a},\mathbf{b},\mathbf{W}\in\mathbb{C}$ — the phase is $\mathrm{Im}\log\psi$. PyTorch supports complex parameters and optimizers directly; the energy $\mathrm{Re}\langle\psi|\hat H|\psi\rangle/\langle\psi|\psi\rangle$ is real, and autograd uses Wirtinger calculus to produce the correct gradient for each complex parameter.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def basis_spins(N):
    idx = torch.arange(2**N)
    return (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()

def heisenberg_hamiltonian(N, J=1.0):
    """H = J sum_i S_i . S_{i+1} (spin-1/2, periodic) = J sum [Sz Sz + (S+S- + S-S+)/2]."""
    s = basis_spins(N); idx = torch.arange(2**N)
    H = torch.diag(J * 0.25 * (s * torch.roll(s, -1, dims=1)).sum(1)).to(torch.complex128)
    for i in range(N):
        j = (i + 1) % N
        anti = s[:, i] != s[:, j]                                   # flip-flop acts on antiparallel pairs only
        H[idx[anti] ^ (1 << i) ^ (1 << j), idx[anti]] += 0.5 * J
    return H

class RBM(torch.nn.Module):
    def __init__(self, N, alpha=2, dtype=torch.float64):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.a = torch.nn.Parameter(torch.zeros(N, dtype=dtype))
        def init(*shape):                                           # complex: random real AND imaginary parts
            x = 0.05 * torch.randn(*shape, generator=g)
            return x if dtype == torch.float64 else torch.complex(x, 0.05 * torch.randn(*shape, generator=g))
        self.b = torch.nn.Parameter(init(alpha * N))
        self.W = torch.nn.Parameter(init(alpha * N, N))
    def forward(self, s):                                           # complex-safe log psi
        s = s.to(self.W.dtype)
        return s @ self.a + torch.log(torch.cosh(s @ self.W.T + self.b)).sum(-1)

N = 10
H, S = heisenberg_hamiltonian(N), basis_spins(N)
sector = S.sum(1) == 0                                              # total S^z = 0: 252 of the 1024 states
H, S = H[sector][:, sector], S[sector]
E0 = torch.linalg.eigvalsh(H)[0].item()
n_up_odd = (S[:, 1::2] > 0).sum(1)
marshall = (-1.0) ** n_up_odd                                       # Marshall sign rule for the bipartite ring

def energy(logpsi):
    psi = torch.exp(logpsi - logpsi.real.max())
    psi = psi.to(torch.complex128)
    return ((psi.conj() @ (H @ psi)) / (psi.conj() @ psi)).real

for name, dtype, sign in (("positive RBM", torch.float64, None),
                          ("RBM x Marshall sign", torch.float64, marshall),
                          ("complex RBM", torch.complex128, None)):
    model = RBM(N, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for it in range(1500):
        logpsi = model(S).to(torch.complex128)
        if sign is not None:
            logpsi = logpsi + torch.log(sign.to(torch.complex128))    # log(-1) = i pi
        E = energy(logpsi)
        opt.zero_grad(); E.backward(); opt.step()
    print(f"{name:20s}: E/N = {E.item() / N:+.5f}   relative error {(E.item() - E0) / abs(E0):.1e}")
print(f"exact diagonalization: E/N = {E0 / N:+.5f}   (Bethe ansatz, N -> infinity: {0.25 - math.log(2):+.5f})")
```

**What you should see.** The positive RBM is stuck at exactly $E/N=$ `-0.25000`, the energy of the classical Néel state ($-\tfrac14$ per bond): without signs, the quantum fluctuations that lower the energy cannot be represented, a 45% error. With the Marshall sign the same network reaches `-0.45152` (relative error `5.8e-05`) against the exact `-0.45154`. The complex RBM, which must *learn* the signs, reaches `-0.44996` (`3.5e-03`). For reference, the Bethe-ansatz energy of the infinite chain is $\tfrac14-\ln2=$ `-0.44315`; the 10-site ring is lower because of finite-size effects.

**Why the complex RBM needs care.** We initialize both real and imaginary parts randomly; with purely real initial parameters the imaginary parts start at a symmetric point where their gradients vanish, and the optimizer stays on the real (positive) manifold — the first version of this block did exactly that and converged to the Néel energy. `log(cosh(z))` for complex `z` is evaluated directly here; for large complex arguments a stable branch-aware form is needed.

!!! tip "Production NQS"
    Modern NQS replace the RBM by deep convolutional networks, transformers (with autoregressive sampling, which gives exact independent samples without Markov chains), or symmetric architectures that enforce translation and spin-flip symmetry exactly. For fermions in continuous space, FermiNet and PauliNet use determinants of neural orbitals. A typical NetKet (JAX) script for the same problem at scale, shown for orientation (not run here):

```python
# no-check
# Production route (NetKet, JAX-based; not installed here): the same TFIM study at scale.
import netket as nk
L = 40
g = nk.graph.Chain(length=L, pbc=True)
hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
H = nk.operator.Ising(hilbert=hi, graph=g, h=1.0)
model = nk.models.RBM(alpha=2)
sampler = nk.sampler.MetropolisLocal(hi, n_chains=256)
vstate = nk.vqs.MCState(sampler, model, n_samples=4096)
opt = nk.optimizer.Sgd(learning_rate=0.02)
sr = nk.optimizer.SR(diag_shift=1e-3)                  # stochastic reconfiguration = natural gradient
gs = nk.driver.VMC(H, opt, variational_state=vstate, preconditioner=sr)
gs.run(n_iter=300, out="tfim_rbm")
```

---

## 29.7 Differentiable tight-binding: graphene and the Haldane model

A tight-binding (TB) model is a Bloch Hamiltonian $H(\mathbf{k})$ built from hopping parameters; diagonalizing it gives bands $E_n(\mathbf{k})$ and Bloch eigenvectors $|u_n(\mathbf{k})\rangle$. Written in PyTorch it becomes a differentiable function of the hoppings *and* of $\mathbf{k}$: derivatives with respect to $\mathbf{k}$ give velocities and Berry curvature, derivatives with respect to the hoppings allow fitting to DFT bands or Wannier Hamiltonians.

**Graphene.** On the honeycomb lattice with carbon–carbon distance $a=1$, sublattice A connects to B through $\boldsymbol\delta_1=(1,0)$, $\boldsymbol\delta_{2,3}=(-\tfrac12,\pm\tfrac{\sqrt3}{2})$, and
$$
H(\mathbf{k})=\begin{pmatrix}0&-t\,f(\mathbf{k})\\-t\,f^*(\mathbf{k})&0\end{pmatrix},\qquad f(\mathbf{k})=\sum_{j=1}^3e^{i\mathbf{k}\cdot\boldsymbol\delta_j},\qquad E_\pm=\pm t|f(\mathbf{k})|.
$$
At $\Gamma$, $|f|=3$; at the Brillouin-zone corners $K,K'$, $f=0$: the Dirac points.

**The Haldane model** (Haldane 1988) adds a sublattice mass $M$ and complex next-nearest-neighbour hoppings $t_2e^{\pm i\phi}$ that break time-reversal symmetry without net flux:
$$
H(\mathbf{k})=2t_2\cos\phi\sum_i\cos(\mathbf{k}\cdot\mathbf{b}_i)\,\mathbb{1}+\Big[M-2t_2\sin\phi\sum_i\sin(\mathbf{k}\cdot\mathbf{b}_i)\Big]\sigma_z-t\big(\mathrm{Re}f\,\sigma_x-\mathrm{Im}f\,\sigma_y\big),
$$
with $\mathbf{b}_1=\boldsymbol\delta_2-\boldsymbol\delta_3$ and cyclic. The mass term at the Dirac points is $m_{K,K'}=M\mp3\sqrt3\,t_2\sin\phi$, so the gaps at $K$ and $K'$ are $2|M\mp3\sqrt3t_2\sin\phi|$. When the two masses have opposite signs ($|M|<3\sqrt3t_2|\sin\phi|$) the insulator is a **Chern insulator** — a quantum anomalous Hall state with $\sigma_{xy}=Ce^2/h$, $C=\pm1$.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
s3 = math.sqrt(3)
# Honeycomb lattice, nearest-neighbour distance 1. A -> B vectors and next-nearest-neighbour vectors
DELTA = torch.tensor([[1.0, 0.0], [-0.5, s3 / 2], [-0.5, -s3 / 2]])
BNNN = torch.stack([DELTA[1] - DELTA[2], DELTA[2] - DELTA[0], DELTA[0] - DELTA[1]])


def haldane_h(k, t=1.0, t2=0.0, phi=0.0, M=0.0):
    """Bloch Hamiltonian H(k), k: (..., 2) real -> (..., 2, 2) complex. t2 = 0, M = 0 gives graphene."""
    f = torch.exp(1j * (k @ DELTA.T)).sum(-1)                      # sum_delta e^{i k.delta}
    kb = k @ BNNN.T
    d0 = 2 * t2 * math.cos(phi) * torch.cos(kb).sum(-1)
    dz = M - 2 * t2 * math.sin(phi) * torch.sin(kb).sum(-1)
    row0 = torch.stack([(d0 + dz).to(f.dtype), -t * f], -1)          # out-of-place (works under vmap)
    row1 = torch.stack([-t * f.conj(), (d0 - dz).to(f.dtype)], -1)
    return torch.stack([row0, row1], -2)

G = torch.tensor([0.0, 0.0]); K = torch.tensor([2 * math.pi / 3, 2 * math.pi / (3 * s3)])
Kp = torch.tensor([2 * math.pi / 3, -2 * math.pi / (3 * s3)]); Mpt = torch.tensor([2 * math.pi / 3, 0.0])
def path(points, n=60):
    return torch.cat([a + (b - a) * torch.linspace(0, 1, n)[:, None] for a, b in zip(points[:-1], points[1:])])

E = torch.linalg.eigvalsh(haldane_h(path([G, K, Mpt, G])))           # (n_k, 2) graphene bands
print(f"graphene: E(Gamma) = {E[0].tolist()},  E(M) = {[round(v, 6) for v in E[119].tolist()]}")
print(f"graphene: E(K) = {[f'{v:.1e}' for v in torch.linalg.eigvalsh(haldane_h(K)).tolist()]}  (Dirac point)")
for t2, phi, M in ((0.0, 0.0, 0.2), (0.1, math.pi / 2, 0.0), (0.1, math.pi / 2, 0.2)):
    gK = torch.linalg.eigvalsh(haldane_h(K, t2=t2, phi=phi, M=M)).diff().item()
    gKp = torch.linalg.eigvalsh(haldane_h(Kp, t2=t2, phi=phi, M=M)).diff().item()
    print(f"t2={t2}, phi={phi:.3f}, M={M}: gap at K = {gK:.4f}, gap at K' = {gKp:.4f}")
print(f"expected |2(M -+ 3 sqrt(3) t2 sin phi)|: {2 * abs(0.2 - 3 * s3 * 0.1):.4f}, {2 * abs(0.2 + 3 * s3 * 0.1):.4f}")
```

**What you should see.** Graphene bands at $\Gamma$ are $\pm3t$ (`[-3.0, 3.0]`), at $M$ $\pm t$, and at $K$ zero to round-off (`±4.4e-16`): the Dirac point. A sublattice mass $M=0.2$ opens equal gaps `0.4000` at $K$ and $K'$; the Haldane term alone ($t_2=0.1$, $\phi=\pi/2$) gives equal gaps `1.0392` $=2\cdot3\sqrt3\cdot0.1$; both together give *different* gaps, `0.6392` at $K$ and `1.4392` at $K'$, exactly $2|M\mp3\sqrt3t_2\sin\phi|$.

**Implementation notes.**

* The Hamiltonian is assembled **out of place** with `torch.stack` (no `H[..., 0, 1] = ...` assignment into a preallocated tensor). Both work with ordinary autograd, but only the out-of-place version works under `torch.vmap`, which we use next; in-place writes into a non-batched buffer raise *"vmap: inplace arithmetic ... is not possible"*.
* `torch.linalg.eigvalsh` accepts a batch of Hermitian matrices `(..., 2, 2)` and returns sorted real eigenvalues; it is differentiable, with gradients given by Hellmann–Feynman, $\partial E_n/\partial\lambda=\langle n|\partial H/\partial\lambda|n\rangle$ (Exercise 29.5).
* Complex dtype: the Hamiltonian must be `complex128` when hoppings are complex; we cast the real diagonal `d0` explicitly with `.to(f.dtype)` before stacking. (`torch.stack` would promote float64 and complex128 to complex128 by itself; the explicit cast documents the intended dtype.)

---

## 29.8 Berry curvature and Chern numbers

For a band $n$ the **Berry connection** $\mathbf{A}_n=i\langle u_n|\nabla_\mathbf{k}u_n\rangle$ and **Berry curvature** $\Omega_n=\partial_{k_x}A_{n,y}-\partial_{k_y}A_{n,x}$ govern the anomalous velocity and the intrinsic anomalous Hall conductivity, and the **Chern number** $C_n=\frac1{2\pi}\int_\text{BZ}\Omega_n\,d^2k$ is an integer topological invariant. Two numerically robust routes:

**(1) Kubo / sum-over-states formula,** gauge invariant and local in $\mathbf{k}$:
$$
\Omega_n(\mathbf{k})=-2\,\mathrm{Im}\sum_{m\ne n}\frac{\langle u_n|\partial_{k_x}H|u_m\rangle\langle u_m|\partial_{k_y}H|u_n\rangle}{(E_n-E_m)^2}.
$$
The velocity operators $\partial_{k_\alpha}H$ are exactly what autograd provides: we differentiate the real view of $H(\mathbf{k})$ with `jacrev` and batch over $\mathbf{k}$ with `vmap` — no hand-derived derivative of the Hamiltonian, which matters for Wannier Hamiltonians with hundreds of hoppings.

**(2) Fukui–Hatsugai–Suzuki (FHS) lattice method** (Fukui, Hatsugai and Suzuki 2005): on a discrete $\mathbf{k}$ grid define the $U(1)$ link variables $U_\mu(\mathbf{k})=\langle u(\mathbf{k})|u(\mathbf{k}+\hat\mu)\rangle/|\cdot|$ and the plaquette field strength
$$
F_{12}(\mathbf{k})=\arg\big[U_1(\mathbf{k})U_2(\mathbf{k}+\hat1)U_1(\mathbf{k}+\hat2)^{*}U_2(\mathbf{k})^{*}\big]\in(-\pi,\pi],\qquad C=\frac1{2\pi}\sum_\mathbf{k}F_{12}(\mathbf{k}).
$$
Each eigenvector's arbitrary phase cancels in the closed loop, so no gauge fixing is needed, and the sum is an *integer* on surprisingly coarse grids, as long as the gap stays open.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
s3 = math.sqrt(3)
# Honeycomb lattice, nearest-neighbour distance 1. A -> B vectors and next-nearest-neighbour vectors
DELTA = torch.tensor([[1.0, 0.0], [-0.5, s3 / 2], [-0.5, -s3 / 2]])
BNNN = torch.stack([DELTA[1] - DELTA[2], DELTA[2] - DELTA[0], DELTA[0] - DELTA[1]])


def haldane_h(k, t=1.0, t2=0.0, phi=0.0, M=0.0):
    """Bloch Hamiltonian H(k), k: (..., 2) real -> (..., 2, 2) complex. t2 = 0, M = 0 gives graphene."""
    f = torch.exp(1j * (k @ DELTA.T)).sum(-1)                      # sum_delta e^{i k.delta}
    kb = k @ BNNN.T
    d0 = 2 * t2 * math.cos(phi) * torch.cos(kb).sum(-1)
    dz = M - 2 * t2 * math.sin(phi) * torch.sin(kb).sum(-1)
    row0 = torch.stack([(d0 + dz).to(f.dtype), -t * f], -1)          # out-of-place (works under vmap)
    row1 = torch.stack([-t * f.conj(), (d0 - dz).to(f.dtype)], -1)
    return torch.stack([row0, row1], -2)

# reciprocal lattice of a1 = (3/2, sqrt3/2), a2 = (3/2, -sqrt3/2)
B1 = torch.tensor([2 * math.pi / 3, 2 * math.pi / s3]); B2 = torch.tensor([2 * math.pi / 3, -2 * math.pi / s3])

def chern_fhs(n=24, **model):
    """Fukui-Hatsugai-Suzuki: gauge-invariant lattice Chern number of the lower band."""
    f = torch.arange(n) / n
    k = f[:, None, None] * B1 + f[None, :, None] * B2                      # (n, n, 2) grid over the BZ
    _, U = torch.linalg.eigh(haldane_h(k, **model))
    u = U[..., :, 0]                                                       # lower-band eigenvectors (n, n, 2)
    def link(a, b):                                                        # U(1) link <a|b>/|<a|b>|
        z = (a.conj() * b).sum(-1)
        return z / z.abs()
    U1 = link(u, torch.roll(u, -1, 0)); U2 = link(u, torch.roll(u, -1, 1))
    F = torch.angle(U1 * torch.roll(U2, -1, 0) * torch.roll(U1, -1, 1).conj() * U2.conj())   # plaquette flux in (-pi, pi]
    return F.sum().item() / (2 * math.pi)

def berry_curvature_kubo(k, **model):
    """Omega_0(k) = -2 Im <0|dH/dkx|1><1|dH/dky|0> / (E0 - E1)^2, with dH/dk from forward-mode autograd."""
    E, U = torch.linalg.eigh(haldane_h(k, **model))
    Hr = lambda kk: torch.view_as_real(haldane_h(kk, **model))               # real view: jacrev needs real outputs
    dH = torch.vmap(torch.func.jacrev(Hr))(k)                                # (n, 2, 2, 2[re,im], 2[kx,ky])
    dH = torch.complex(dH[..., 0, :], dH[..., 1, :])                         # (n, 2, 2, 2)
    vx = torch.einsum("nia,nij,njb->nab", U.conj(), dH[..., 0], U)           # velocity matrices in the band basis
    vy = torch.einsum("nia,nij,njb->nab", U.conj(), dH[..., 1], U)
    return -2 * (vx[:, 0, 1] * vy[:, 1, 0]).imag / (E[:, 0] - E[:, 1])**2

model = dict(t=1.0, t2=0.1, phi=math.pi / 2)
for M in (0.0, 0.3, 0.5, 0.55, 0.8, -0.3):
    print(f"M = {M:+.2f}  (M/(3 sqrt3 t2) = {M / (3 * s3 * 0.1):+.2f}):  C_FHS = {chern_fhs(M=M, **model):+.4f}")
# Chern number by integrating the Kubo Berry curvature on a fine grid (needs many more k-points)
n = 90
f = (torch.arange(n) + 0.5) / n
k = (f[:, None, None] * B1 + f[None, :, None] * B2).reshape(-1, 2)
area = abs(torch.linalg.det(torch.stack([B1, B2]))).item()
Om = berry_curvature_kubo(k, M=0.0, **model)
print(f"Kubo integral, M = 0, {n}x{n} grid: C = {(Om.sum() * area / n**2 / (2 * math.pi)).item():+.4f}")
print(f"Berry curvature at K: {berry_curvature_kubo(torch.tensor([[2 * math.pi / 3, 2 * math.pi / (3 * s3)]]), M=0.0, **model).item():+.3f}")
```

**What you should see.** With $t_2=0.1$, $\phi=\pi/2$ the FHS Chern number on a $24\times24$ grid is `-1.0000` for $M=0,0.3,0.5$ and $-0.3$, and `0` for $M=0.55,0.8$ — the transition sits at $M=3\sqrt3t_2=0.520$, between 0.5 and 0.55 (printed in units of $3\sqrt3t_2$ as `+0.96` and `+1.06`). Integrating the Kubo Berry curvature on a $90\times90$ midpoint grid also gives `-1.0000`, and at the $K$ point $\Omega=$ `-4.167`, matching the massive-Dirac value $-v^2/(2m^2)$ with $v=3t/2$ and $m=3\sqrt3t_2$: $-2.25/(2\cdot0.27)=-4.167$. The sign of $C$ depends on conventions (sign of $\phi$, orientation of $\mathbf{b}_i$, which band); physical statements are about $|C|$ and about changes of $C$ across transitions.

**Why the FHS method needs so few points.** The curvature is concentrated near $K$ (where the gap is smallest) and its integral is quantized; the Kubo integral needs a fine grid to resolve the peak, the FHS sum needs only that no plaquette carries flux larger than $\pi$. Near a gap closing both become hard and the grid must be refined.

!!! warning "Pitfalls"
    * Use the eigenvectors of *one* band consistently; at band crossings (degeneracies) the band index is ill-defined and you need the non-Abelian (multi-band) version with determinants of overlap matrices.
    * `torch.angle` returns values in $(-\pi,\pi]$, which is exactly the principal branch the FHS method requires.
    * `jacrev` needs real outputs: differentiate `torch.view_as_real(H)` and reassemble complex derivatives. (`jacfwd` works too, but currently emits TorchScript deprecation warnings from its decompositions.)

---

## 29.9 Fitting tight-binding models by gradient descent through an eigensolver

Fitting TB parameters to bands from DFT (or ARPES) is an inverse problem: minimize $\sum_{\mathbf{k},n}\big(E_n(\mathbf{k};\mathbf{p})-E_n^\text{target}(\mathbf{k})\big)^2$ over hoppings $\mathbf{p}$. With `eigvalsh` in the graph, autograd gives the exact gradient through the diagonalization. We generate "DFT" target bands from graphene with first-, second- and third-neighbour hoppings $(t_1,t_2,t_3,\varepsilon_0)=(2.7,0.2,0.25,0.1)$ eV plus 5 meV noise along $\Gamma$–$K$–$M$–$\Gamma$, and fit from a crude guess.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)
s3 = math.sqrt(3)
DELTA = torch.tensor([[1.0, 0.0], [-0.5, s3 / 2], [-0.5, -s3 / 2]])          # 1st neighbours (A -> B)
BNNN = torch.stack([DELTA[1] - DELTA[2], DELTA[2] - DELTA[0], DELTA[0] - DELTA[1]])   # 2nd neighbours (A -> A)
D3 = -2 * DELTA                                                               # 3rd neighbours (A -> B)

def bands(k, p):
    """Graphene with 1st/2nd/3rd-neighbour hoppings p = (t1, t2, t3, eps0); returns eigenvalues (n_k, 2)."""
    t1, t2, t3, e0 = p
    f1 = torch.exp(1j * (k @ DELTA.T)).sum(-1); f3 = torch.exp(1j * (k @ D3.T)).sum(-1)
    d0 = (e0 + 2 * t2 * torch.cos(k @ BNNN.T).sum(-1)).to(f1.dtype)
    off = -t1 * f1 - t3 * f3
    H = torch.stack([torch.stack([d0, off], -1), torch.stack([off.conj(), d0], -1)], -2)
    return torch.linalg.eigvalsh(H)

G = torch.tensor([0.0, 0.0]); K = torch.tensor([2 * math.pi / 3, 2 * math.pi / (3 * s3)]); M = torch.tensor([2 * math.pi / 3, 0.0])
k = torch.cat([a + (b - a) * torch.linspace(0, 1, 40)[:, None] for a, b in ((G, K), (K, M), (M, G))])
p_true = torch.tensor([2.7, 0.2, 0.25, 0.1])                                  # "DFT" reference model, eV
target = bands(k, p_true) + 0.005 * torch.randn(len(k), 2)                    # target bands with 5 meV noise

p = torch.tensor([2.0, 0.0, 0.0, 0.0], requires_grad=True)                    # initial guess
opt = torch.optim.Adam([p], lr=0.02)
for it in range(601):
    loss = (bands(k, p) - target).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 200 == 0:
        print(f"it {it:4d}  RMS band error {loss.sqrt().item() * 1000:7.1f} meV   p = {[round(v, 4) for v in p.tolist()]}")
print("true parameters:", p_true.tolist())
```

**What you should see.** The RMS band error drops from about `1607.8` meV to `5.0` meV — the noise level — within 200 iterations, and the parameters converge to `[2.7, 0.1999, 0.2501, 0.0997]` against the true `[2.7, 0.2, 0.25, 0.1]`. (The values printed at "it 0" are already after the first Adam step of size 0.02.)

**Identifiability.** A gauge transformation $c_B\to-c_B$ maps $(t_1,t_3)\to(-t_1,-t_3)$ with identical bands, so the sign of the A–B hoppings is not determined by eigenvalues alone; likewise $\varepsilon_0$ and $t_2$ are only distinguishable because $t_2$ is $\mathbf{k}$-dependent. Fitting eigenvalues alone can also produce unphysical models when target bands cross or entangle with others; Wannier-function methods fit the Hamiltonian, not just its spectrum, and differentiable fitting can include eigenvector information (orbital character) through gauge-invariant quantities such as projectors.

**Gradients through eigenvectors.** Eigenvalue gradients are always well defined for non-degenerate levels. Eigenvector gradients contain factors $1/(E_n-E_m)$ and break down near degeneracies; for complex Hermitian matrices each eigenvector also carries an arbitrary phase, and a loss that depends on that phase is meaningless. PyTorch detects the second problem and refuses:

```python
import torch
torch.set_default_dtype(torch.float64)
sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]]); sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]])

def check(x0, y0):
    x = torch.tensor(x0, requires_grad=True); y = torch.tensor(y0, requires_grad=True)
    H = x * sz + y * sx                                       # eigenvalues +-sqrt(x^2 + y^2)
    E = torch.linalg.eigvalsh(H)
    gE = torch.autograd.grad(E[1], (x, y))                   # eigenvalue gradient (Hellmann-Feynman)
    _, U = torch.linalg.eigh(x * sz + y * sx)
    obs = U[0, 1]**2                                         # a gauge-invariant eigenvector observable
    gU = torch.autograd.grad(obs, (x, y))
    print(f"(x, y) = ({x0}, {y0}): dE+/d(x,y) = {[round(g.item(), 4) for g in gE]},  "
          f"d|U_01|^2/d(x,y) = {[round(g.item(), 4) for g in gU]}")

check(0.6, 0.8)        # gap 2: everything finite
check(1e-6, 1e-6)      # nearly degenerate: eigenvector derivatives ~ 1/gap
check(0.0, 0.0)        # exactly degenerate

# complex Hermitian case: a loss that depends on the arbitrary phase of an eigenvector is rejected
z = torch.tensor(0.3, requires_grad=True)
Hc = torch.tensor([[1.0, 0.5], [0.5, -1.0]], dtype=torch.complex128) + z * torch.tensor([[0, 1j], [-1j, 0]])
_, V = torch.linalg.eigh(Hc)
try:
    V[1, 0].imag.backward()                                # depends on the arbitrary phase of the eigenvector
except RuntimeError as e:
    print("RuntimeError:", str(e).split(".")[0])
```

**What you should see.** For $H=x\sigma_z+y\sigma_x$ with gap 2 everything is finite (`[0.6, 0.8]` and `[0.32, -0.24]`). With $x=y=10^{-6}$ the eigenvalue gradient is still perfect (`[0.7071, 0.7071]`) but the eigenvector gradient is about $1.8\times10^5$; at exact degeneracy the eigenvalue gradient is an arbitrary subgradient (`[-1.0, 0.0]`) and the eigenvector gradient is `nan`. For the complex matrix, backpropagating a phase-dependent quantity raises `RuntimeError: linalg_eigh_backward: The eigenvectors in the complex case are specified up to multiplication by e^{i phi}`. Remedies: losses built from eigenvalues, projectors $|u\rangle\langle u|$ or Wilson loops (all gauge invariant); Lorentzian broadening of $1/\Delta E$ factors; or avoiding exact degeneracies by symmetry-adapted blocks.

---

## 29.10 Differentiable simulation and inverse design

The same machinery turns any simulation into an optimization problem. Three compact examples.

**(a) Inverse design of a quantum heterostructure.** For a 1D Schrödinger equation $-\psi''+V(x)\psi=E\psi$ (units $\hbar^2/2m=1$) with piecewise-constant $V$, the wavefunction in layer $j$ is $A_je^{ik_jx}+B_je^{-ik_jx}$, $k_j=\sqrt{E-V_j}$ (imaginary in barriers). Continuity of $\psi$ and $\psi'$ at each interface gives a $2\times2$ **transfer matrix**, and the transmission through the stack is $T=1/|M_{11}|^2$ for identical leads. Everything is complex arithmetic that PyTorch differentiates. We ask for a **band-pass filter**: $T\approx1$ for $E\in(0.75,1.05)$, $T\approx0$ in two stop bands, by optimizing twelve barrier heights constrained to $[0,1.5]$ through a sigmoid.

```python
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)
# Units hbar^2 / 2m = 1:  -psi'' + V(x) psi = E psi.  Piecewise-constant layers between two leads with V = 0.

def transmission(E, V, width):
    """E: (nE,) energies; V: (L,) layer potentials; returns T(E) via 2x2 transfer matrices (complex)."""
    pots = torch.cat([torch.zeros(1), V, torch.zeros(1)])                 # lead, layers, lead
    x_int = width * torch.arange(len(V) + 1, dtype=torch.float64)         # interface positions
    k = torch.sqrt((E[:, None] - pots[None, :]).to(torch.complex128))    # (nE, L+2); evanescent -> imaginary k
    def D(kk, x):                                                         # [psi, psi'] = D [A, B]
        e, em = torch.exp(1j * kk * x), torch.exp(-1j * kk * x)
        return torch.stack([torch.stack([e, em], -1), torch.stack([1j * kk * e, -1j * kk * em], -1)], -2)
    M = torch.eye(2, dtype=torch.complex128).expand(len(E), 2, 2)
    for j in range(len(V) + 1):                                           # interface between region j and j+1
        M = M @ torch.linalg.solve(D(k[:, j], x_int[j]), D(k[:, j + 1], x_int[j]))
    return 1.0 / M[:, 0, 0].abs()**2                                      # leads identical: T = |A_out / A_in|^2

E = torch.linspace(0.05, 2.0, 160)
passband = (E > 0.75) & (E < 1.05)                                        # design target: a band-pass filter
stopband = ((E > 0.15) & (E < 0.55)) | ((E > 1.35) & (E < 1.9))
raw = torch.nn.Parameter(torch.randn(12) * 0.5)                           # 12 layers of width 1
heights = lambda: 1.5 * torch.sigmoid(raw)                                # barriers constrained to [0, 1.5]
opt = torch.optim.Adam([raw], lr=0.05)
for it in range(401):
    T = transmission(E, heights(), 1.0)
    loss = (1 - T[passband]).pow(2).mean() + T[stopband].pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 100 == 0:
        print(f"it {it:3d}  loss {loss.item():.4f}  <T> pass {T[passband].mean().item():.3f}  <T> stop {T[stopband].mean().item():.3f}")
print("designed barrier heights:", [round(v, 2) for v in heights().tolist()])
# sanity check: a single rectangular barrier against the textbook formula
V0, a, e = 1.0, 1.0, torch.tensor([0.5])
kap = (V0 - e)**0.5
T_exact = 1 / (1 + V0**2 * torch.sinh(kap * a)**2 / (4 * e * (V0 - e)))
print(f"single barrier check: transfer matrix {transmission(e, torch.tensor([V0]), a).item():.6f}  formula {T_exact.item():.6f}")
```

**What you should see.** From random barriers (`<T>` `0.604` in the pass band, `0.411` in the stop bands) Adam reaches `0.969` and `0.053` after 400 steps; the design is an irregular sequence of high and low barriers (`[1.39, 0.18, 0.37, ...]`) that no one would guess by hand. The single-barrier sanity check reproduces the textbook formula $T=[1+V_0^2\sinh^2(\kappa a)/4E(V_0-E)]^{-1}$ exactly (`0.629290`).

**Notes.** `torch.sqrt` of a complex tensor takes the principal branch, so evanescent waves get $k=i\kappa$ with $\kappa>0$ automatically; `torch.linalg.solve(D_l, D_r)` is preferred to an explicit inverse. The same code with layer-dependent effective masses describes semiconductor superlattices; with spin-dependent potentials it describes spin filtering in magnetic tunnel junctions, and with optical admittances it designs thin-film coatings (Exercise 29.12).

**(b) Parameter estimation through an ODE solver.** Unroll a fourth-order Runge–Kutta integrator for a damped nonlinear pendulum $\ddot\theta=-\omega^2\sin\theta-\gamma\dot\theta$ and fit $(\omega^2,\gamma)$ to a noisy observed trajectory by backpropagating through all time steps ("discretize-then-differentiate").

```python
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)
# Differentiable simulation: recover pendulum parameters by backpropagating through an RK4 integrator
def rhs(y, omega2, gamma):                                  # y = (theta, theta_dot)
    return torch.stack([y[1], -omega2 * torch.sin(y[0]) - gamma * y[1]])

def simulate(omega2, gamma, y0, dt=0.08, n=120):
    y, traj = y0, [y0[0]]
    for _ in range(n):                                       # classic RK4, every operation recorded by autograd
        k1 = rhs(y, omega2, gamma); k2 = rhs(y + 0.5 * dt * k1, omega2, gamma)
        k3 = rhs(y + 0.5 * dt * k2, omega2, gamma); k4 = rhs(y + dt * k3, omega2, gamma)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        traj.append(y[0])
    return torch.stack(traj)

y0 = torch.tensor([2.0, 0.0])                                # large amplitude: strongly nonlinear
true = dict(omega2=torch.tensor(4.0), gamma=torch.tensor(0.3))
with torch.no_grad():
    obs = simulate(**true, y0=y0) + 0.02 * torch.randn(121)  # noisy "measurement" of theta(t)

log_w2 = torch.tensor(0.0, requires_grad=True)               # start at omega^2 = 1, gamma = 1
log_g = torch.tensor(0.0, requires_grad=True)
opt = torch.optim.Adam([log_w2, log_g], lr=0.05)
for it in range(151):
    pred = simulate(log_w2.exp(), log_g.exp(), y0)
    loss = (pred - obs).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 50 == 0:
        print(f"it {it:3d}  loss {loss.item():.2e}  omega^2 {log_w2.exp().item():.4f}  gamma {log_g.exp().item():.4f}")
print("true: omega^2 = 4.0, gamma = 0.3")
```

**What you should see.** Starting from $\omega^2=1$, $\gamma=1$, the loss falls from `9.73e-01` to `4.15e-04` (the noise variance is $4\times10^{-4}$) and the parameters converge to $\omega^2=$ `4.0016`, $\gamma=$ `0.3007` against the true $4.0$ and $0.3$. Compare the PINN approach to the same kind of inverse problem in [Chapter 27](27-physics-informed-operators.md): a differentiable solver keeps the physics exact and has only the physical parameters as unknowns, so it is usually better conditioned; its costs are memory (the graph of every time step, unless you use checkpointing or the adjoint method) and possible gradient explosion for chaotic dynamics over long horizons.

!!! tip "Adjoint methods"
    For long integrations, storing the graph of every step is expensive. The **adjoint sensitivity method** integrates an auxiliary ODE backwards in time to obtain gradients with $O(1)$ memory (libraries such as `torchdiffeq` implement it as `odeint_adjoint`), and gradient checkpointing ([Chapter 23](23-performance.md)) trades recomputation for memory inside an unrolled loop.

**(c) Quantum optimal control.** The propagator of a piecewise-constant Hamiltonian is a product of matrix exponentials, and `torch.linalg.matrix_exp` is differentiable, so optimizing control fields for a target state or gate (GRAPE) is a few lines (Exercise 29.13).

---

## 29.11 Worked examples

### Worked example 29.1 — The quantum phase transition of the transverse-field Ising chain with an RBM

A variational state is only useful if it reproduces *observables*, not just energies. We train an RBM by exact enumeration at four fields across the transition and compare, with ED, the energy, the squared magnetization $\langle m_z^2\rangle=\langle(\frac1N\sum_i\sigma^z_i)^2\rangle$ (the finite-size order parameter; $\langle m_z\rangle=0$ by symmetry in a finite chain) and the transverse magnetization $\langle\sigma^x\rangle=-\langle\hat H_x\rangle/N$.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)
def basis_spins(N):
    idx = torch.arange(2**N)
    return (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()
def tfim_parts(N):
    s = basis_spins(N)
    Hzz = torch.diag(-(s * torch.roll(s, -1, dims=1)).sum(1))
    Hx = torch.zeros(2**N, 2**N); idx = torch.arange(2**N)
    for i in range(N):
        Hx[idx ^ (1 << i), idx] += -1.0
    return Hzz, Hx, s
class RBM(torch.nn.Module):
    def __init__(self, N, alpha=1):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(N))
        self.b = torch.nn.Parameter(0.01 * torch.randn(alpha * N))
        self.W = torch.nn.Parameter(0.01 * torch.randn(alpha * N, N))
    def forward(self, s):
        theta = s @ self.W.T + self.b
        return s @ self.a + (theta.abs() + torch.log1p(torch.exp(-2 * theta.abs())) - math.log(2)).sum(-1)

N = 10
Hzz, Hx, S = tfim_parts(N)
mz2 = (S.mean(1))**2                                      # (m_z)^2 for every basis state
print("   h  |  E/N (RBM)   E/N (ED)  | <m_z^2> RBM  ED | <sigma^x> RBM  ED")
for h in (0.5, 0.9, 1.1, 2.0):
    H = Hzz + h * Hx
    model = RBM(N)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for it in range(400):
        lp = model(S); psi = torch.exp(lp - lp.max())
        E = psi @ (H @ psi) / (psi @ psi)
        opt.zero_grad(); E.backward(); opt.step()
    with torch.no_grad():
        p = psi**2 / (psi**2).sum()
        sx = -(psi @ (Hx @ psi)) / (psi @ psi) / N      # <sigma^x> = -<H_x>/N
        evals, evecs = torch.linalg.eigh(H); v = evecs[:, 0]
        print(f" {h:4.1f} | {E.item() / N:10.5f} {evals[0].item() / N:10.5f} | {(p @ mz2).item():6.3f} {(v**2 @ mz2).item():6.3f}"
              f" | {sx.item():6.3f} {-(v @ (Hx @ v)).item() / N:6.3f}")
```

**What you should see.**

| $h$ | $E/N$ RBM | $E/N$ ED | $\langle m_z^2\rangle$ RBM / ED | $\langle\sigma^x\rangle$ RBM / ED |
|---|---|---|---|---|
| 0.5 | -1.06316 | -1.06356 | 0.941 / 0.938 | 0.256 / 0.259 |
| 0.9 | -1.21893 | -1.21919 | 0.703 / 0.701 | 0.545 / 0.546 |
| 1.1 | -1.34608 | -1.34661 | 0.478 / 0.475 | 0.719 / 0.720 |
| 2.0 | -2.12707 | -2.12712 | 0.186 / 0.186 | 0.934 / 0.934 |

The order parameter falls from near 1 to the paramagnetic value ($\approx1/N$ plus short-range correlations) across $h=1$, and the RBM tracks ED to a few parts in $10^3$ after only 400 steps. The relative energy error is largest in the ordered phase ($4\times10^{-4}$ at $h=0.5$), where the true ground state is a cat-like superposition of the two ferromagnetic states that a small, nearly symmetric RBM represents less easily.

**Discussion.** `p @ mz2` is an exact expectation value because we have all amplitudes; with Monte Carlo the same quantities are sample means (Exercise 29.11). Note that $\langle\sigma^x\rangle$ comes for free from the decomposition $\hat H=\hat H_{zz}+h\hat H_x$ — by Hellmann–Feynman it is also $-\frac1N\partial E/\partial h$.

### Worked example 29.2 — The Haldane phase diagram

Sweep the flux phase $\phi$ and the sublattice mass $M$ and compute the Chern number with FHS on an $18\times18$ grid. The identity term $2t_2\cos\phi$ shifts both bands equally and cannot change topology, so we drop it.

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
s3 = math.sqrt(3)
DELTA = torch.tensor([[1.0, 0.0], [-0.5, s3 / 2], [-0.5, -s3 / 2]])
BNNN = torch.stack([DELTA[1] - DELTA[2], DELTA[2] - DELTA[0], DELTA[0] - DELTA[1]])
B1 = torch.tensor([2 * math.pi / 3, 2 * math.pi / s3]); B2 = torch.tensor([2 * math.pi / 3, -2 * math.pi / s3])
def lower_band_states(k, t2, phi, M, t=1.0):
    f = torch.exp(1j * (k @ DELTA.T)).sum(-1); kb = k @ BNNN.T
    dz = (M - 2 * t2 * math.sin(phi) * torch.sin(kb).sum(-1)).to(f.dtype)
    H = torch.stack([torch.stack([dz, -t * f], -1), torch.stack([-t * f.conj(), -dz], -1)], -2)
    # (the t2 cos(phi) identity term shifts both bands equally and cannot change the Chern number)
    return torch.linalg.eigh(H)[1][..., 0]
def chern(t2, phi, M, n=18):
    f = torch.arange(n) / n
    u = lower_band_states(f[:, None, None] * B1 + f[None, :, None] * B2, t2, phi, M)
    link = lambda a, b: ((a.conj() * b).sum(-1) / (a.conj() * b).sum(-1).abs())
    U1, U2 = link(u, torch.roll(u, -1, 0)), link(u, torch.roll(u, -1, 1))
    return round((torch.angle(U1 * torch.roll(U2, -1, 0) * torch.roll(U1, -1, 1).conj() * U2.conj()).sum() / (2 * math.pi)).item())
t2 = 0.1
phis = torch.tensor([-0.75, -0.5, -0.25, 0.25, 0.5, 0.75]) * math.pi  # avoid phi = 0, pi: gapless at M = 0
Ms = torch.linspace(-0.8, 0.8, 9)
print("M/t2 \\ phi/pi " + " ".join(f"{p / math.pi:+5.2f}" for p in phis.tolist()))
for M in Ms.tolist():
    print(f"   {M / t2:+5.1f}      " + " ".join(f"{chern(t2, p, M):+5d}" for p in phis.tolist()))
print(f"phase boundary: |M| = 3 sqrt(3) t2 |sin phi|, at most {3 * s3 * t2:.3f}")
```

**What you should see.** A table of integers: $C=+1$ for $\phi<0$ and $C=-1$ for $\phi>0$ inside the region $|M|<3\sqrt3t_2|\sin\phi|$, and $C=0$ outside. At $\phi=\pm\pi/2$ the topological region extends to $|M/t_2|=4$ (since $3\sqrt3\approx5.20$), while at $\phi=\pm\pi/4$ and $\pm3\pi/4$ it ends between $|M/t_2|=2$ and $4$ ($3\sqrt3\sin\frac\pi4\approx3.67$). This is Haldane's famous phase diagram, the parent of the quantum anomalous Hall effect observed in magnetic topological insulators and moiré materials. We avoid $\phi=0,\pi$, where the model is time-reversal symmetric and gapless at $M=0$, so that the Chern number is undefined there.

### Worked example 29.3 — Designing a resonant-tunnelling diode

A double-barrier structure transmits perfectly at the quasi-bound-state energies of the well. Make the **well width** $w$ a trainable parameter — it enters the interface positions of the transfer matrix — and maximize $\log T(E^\star)$ at $E^\star=0.4$.

```python
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
# Resonant tunnelling diode: two barriers (height 1, width 0.6) around a well of trainable width w.
def transmission(E, edges, pots):
    """edges: interface positions (L+1,); pots: potentials of the L inner regions; leads at V = 0."""
    V = torch.cat([torch.zeros(1), pots, torch.zeros(1)])
    k = torch.sqrt((E[:, None] - V[None, :]).to(torch.complex128))
    def D(kk, x):
        e, em = torch.exp(1j * kk * x), torch.exp(-1j * kk * x)
        return torch.stack([torch.stack([e, em], -1), torch.stack([1j * kk * e, -1j * kk * em], -1)], -2)
    M = torch.eye(2, dtype=torch.complex128).expand(len(E), 2, 2)
    for j in range(len(edges)):
        M = M @ torch.linalg.solve(D(k[:, j], edges[j]), D(k[:, j + 1], edges[j]))
    return 1.0 / M[:, 0, 0].abs()**2
def device(w):                                         # barrier | well | barrier, positions depend on w
    b = 0.6
    edges = torch.stack([torch.zeros(()), torch.tensor(b), b + w, 2 * b + w])
    return edges, torch.tensor([1.0, 0.0, 1.0])
E_star = torch.tensor([0.40])                           # want the resonance exactly here
w = torch.tensor(1.5, requires_grad=True)
E_scan = torch.linspace(0.05, 0.95, 901)
def resonance(w):
    T = transmission(E_scan, *device(w)); return E_scan[T.argmax()].item(), T.max().item()
print(f"initial w = {w.item():.3f}: resonance at E = {resonance(w)[0]:.3f}, T(E*) = {transmission(E_star, *device(w)).item():.4f}")
opt = torch.optim.Adam([w], lr=0.02)
for it in range(200):
    loss = -torch.log(transmission(E_star, *device(w)))  # maximize T at the target energy
    opt.zero_grad(); loss.backward(); opt.step()
Er, Tr = resonance(w)
print(f"optimized w = {w.item():.4f}: resonance at E = {Er:.3f} (peak T = {Tr:.4f}), T(E*) = {transmission(E_star, *device(w)).item():.4f}")
# compare: ground state of a finite square well of depth 1 and width w (even state: z tan z = sqrt(z0^2 - z^2))
z0 = w.item() / 2; lo, hi = 0.0, min(z0, 1.5707)
for _ in range(60):
    z = 0.5 * (lo + hi)
    lo, hi = (z, hi) if z * torch.tan(torch.tensor(z)).item() < (z0**2 - z**2)**0.5 else (lo, z)
print(f"finite-square-well bound state for this w: E = {(2 * z / w.item())**2:.3f};  infinite well: {(torch.pi / w).pow(2).item():.3f}")
```

**What you should see.** The initial well ($w=1.5$) resonates at $E=0.826$ with $T(E^\star)=0.6620$; the optimized width $w=2.6234$ puts the resonance at `0.400` with peak transmission `1.0000` (symmetric barriers give unit transmission on resonance). A finite square well of depth 1 and the same width has its bound state at `0.428`; the resonance is lower because the barriers have finite width and the state leaks into the leads, while the infinite-well estimate (`1.434`) is far off.

**Discussion.** The gradient here flows through the *geometry* (interface positions), not only through material parameters. `-torch.log(T)` is a better objective than `-T`: it has large gradients far from resonance where $T$ is tiny. In a real device one would add a bias voltage (a linear potential, discretized into thin layers) and optimize the peak-to-valley current ratio.

---

## 29.12 Exercises with full solutions

**Exercise 29.1 (★).** Build the $N=3$ TFIM Hamiltonian from explicit Kronecker products of Pauli matrices and verify that it equals the bit-flip construction.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from functools import reduce
torch.set_default_dtype(torch.float64)
I2 = torch.eye(2); X = torch.tensor([[0.0, 1.0], [1.0, 0.0]]); Z = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
def op(single, site, N):
    """single-site operator on `site` of N spins; site 0 is the LEAST significant bit (last Kronecker factor)."""
    return reduce(torch.kron, [single if j == site else I2 for j in reversed(range(N))])
N, J, h = 3, 1.0, 0.7
H_kron = sum(-J * op(Z, i, N) @ op(Z, (i + 1) % N, N) - h * op(X, i, N) for i in range(N))
idx = torch.arange(2**N); s = 1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)
H_bits = torch.diag(-J * (s * torch.roll(s, -1, 1)).sum(1).double())
for i in range(N):
    H_bits[idx ^ (1 << i), idx] += -h
print("Kronecker and bit-flip constructions agree:", torch.allclose(H_kron, H_bits))
print("ground-state energy:", round(torch.linalg.eigvalsh(H_kron)[0].item(), 6))
```

**Output.** `Kronecker and bit-flip constructions agree: True` and `ground-state energy: -3.477639`.

**Explanation.** `op(single, site, N)` places a Pauli matrix on one site and identities elsewhere. The Kronecker product order is the subtle part: with `torch.kron(A, B)` the *last* factor acts on the least significant bit, so the list is reversed to make site 0 the least significant bit, matching `idx >> i & 1`. Getting this order wrong gives a Hamiltonian with the same spectrum for translation-invariant chains but wrong matrix elements — a bug that only shows up in site-resolved observables.

</details>

**Exercise 29.2 (★).** Show that $\log\cosh x$ computed naively overflows at $x=800$, implement the stable form, and check its derivative against $\tanh x$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
x = torch.tensor([1.0, 30.0, 800.0], requires_grad=True)
naive = torch.log(torch.cosh(x))
stable = x.abs() + torch.log1p(torch.exp(-2 * x.abs())) - math.log(2)
print("naive :", naive.tolist())
print("stable:", stable.tolist())
g, = torch.autograd.grad(stable.sum(), x)
print("d/dx stable =", g.tolist(), " tanh(x) =", torch.tanh(x).tolist())
```

**Output.** `naive : [0.4337808304830271, 29.306852819440056, inf]`, `stable: [0.4337808304830272, 29.306852819440056, 799.3068528194401]`, and the derivative `[0.7615941559557649, 1.0, 1.0]` equals $\tanh x$.

**Explanation.** $\cosh800\approx e^{800}/2$ exceeds the float64 range ($\approx1.8\times10^{308}\approx e^{709.8}$), so the naive value is `inf`. The stable expression $|x|+\log(1+e^{-2|x|})-\log2$ uses `log1p` of a number in $(0,1]$ and never overflows; its autograd derivative is $\tanh x$ exactly. In NQS, hidden-unit pre-activations of order 10–100 are common, so this matters in practice.

</details>

**Exercise 29.3 (★).** For a random RBM on 6 spins, verify that the sparse local-energy formula equals $(H\boldsymbol\psi)/\boldsymbol\psi$ computed with the dense Hamiltonian, and that $\mathbb{E}_p[E_\text{loc}]$ equals the Rayleigh quotient.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
N, h = 6, 0.8
idx = torch.arange(2**N); S = (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()
H = torch.diag(-(S * torch.roll(S, -1, 1)).sum(1))
for i in range(N):
    H[idx ^ (1 << i), idx] += -h
W, b, a = 0.5 * torch.randn(12, N), 0.5 * torch.randn(12), 0.2 * torch.randn(N)
logpsi = lambda s: s @ a + torch.log(torch.cosh(s @ W.T + b)).sum(-1)
def local_energy(s):
    diag = -(s * torch.roll(s, -1, 1)).sum(1)
    fl = s[:, None, :].repeat(1, N, 1); fl[:, torch.arange(N), torch.arange(N)] *= -1
    return diag - h * torch.exp(logpsi(fl.reshape(-1, N)).reshape(-1, N) - logpsi(s)[:, None]).sum(1)
psi = torch.exp(logpsi(S))
print("max |E_loc - (H psi)/psi| =", f"{(local_energy(S) - (H @ psi) / psi).abs().max().item():.1e}")
p = psi**2 / (psi**2).sum()
print(f"<E_loc>_p = {(p @ local_energy(S)).item():.6f}   <psi|H|psi>/<psi|psi> = {(psi @ H @ psi / (psi @ psi)).item():.6f}")
```

**Output.** `max |E_loc - (H psi)/psi| = 5.7e-14` and `<E_loc>_p = -2.998406   <psi|H|psi>/<psi|psi> = -2.998406`.

**Explanation.** The local energy only needs the diagonal term and the $N$ amplitude ratios for single spin flips. Its Born-weighted average equals $\langle\psi|\hat H|\psi\rangle/\langle\psi|\psi\rangle$ identically, which is the identity VMC relies on. Unit tests like this one catch most VMC bugs (wrong flip index, missing periodic bond, wrong sign of $h$).

</details>

**Exercise 29.4 (★).** Compute the Fermi velocity of graphene at the Dirac point by differentiating the upper band with autograd along two directions, and compare with $v=3ta/2$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
s3 = math.sqrt(3); t = 2.7
DELTA = torch.tensor([[1.0, 0.0], [-0.5, s3 / 2], [-0.5, -s3 / 2]])
def upper_band(k):
    return t * torch.exp(1j * (k @ DELTA.T)).sum(-1).abs()        # E_+ = t |f(k)|
K = torch.tensor([2 * math.pi / 3, 2 * math.pi / (3 * s3)])
for direction in (torch.tensor([1.0, 0.0]), torch.tensor([0.6, 0.8])):
    q = torch.tensor(1e-4, requires_grad=True)
    E = upper_band(K + q * direction)
    v, = torch.autograd.grad(E, q)
    print(f"direction {direction.tolist()}: dE/dq = {v.item():.5f}")
print(f"3 t a / 2 = {1.5 * t:.5f}  (a = 1 = C-C distance)")
```

**Output.** `direction [1.0, 0.0]: dE/dq = 4.05000`, `direction [0.6, 0.8]: dE/dq = 4.04993`, and `3 t a / 2 = 4.05000`.

**Explanation.** Near $K$ the bands are cones $E=\pm v|\mathbf{q}|$ with $v=3ta/2$ (in units with $\hbar=1$), isotropic to leading order — the slope is the same in both directions. We evaluate at $q=10^{-4}$, not exactly at $K$, because $|f|$ is not differentiable at the cone apex (autograd of `abs` at 0 would give a subgradient). Trigonal warping makes the slope direction dependent at larger $q$ (already visible in the fifth digit).

</details>

**Exercise 29.5 (★★).** Verify the Hellmann–Feynman theorem $\partial E_n/\partial\lambda=\langle n|B|n\rangle$ for $H=A+\lambda B$ with random complex Hermitian $A,B$, using `eigvalsh` gradients.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
A = torch.randn(6, 6, dtype=torch.complex128); A = A + A.conj().T
B = torch.randn(6, 6, dtype=torch.complex128); B = B + B.conj().T
lam = torch.tensor(0.3, requires_grad=True)
E = torch.linalg.eigvalsh(A + lam * B)
grads = torch.stack([torch.autograd.grad(E[n], lam, retain_graph=True)[0] for n in range(6)])
_, U = torch.linalg.eigh((A + 0.3 * B).detach())
hf = torch.einsum("in,ij,jn->n", U.conj(), B, U).real                 # <n|dH/dlambda|n>
print("autograd dE_n/dlambda :", [round(v, 6) for v in grads.tolist()])
print("Hellmann-Feynman      :", [round(v, 6) for v in hf.tolist()])
```

**Output.** Both lines print `[1.282717, -1.74525, 0.778644, -2.203165, 0.912567, 0.761277]`.

**Explanation.** The backward pass of `eigvalsh` implements exactly $\bar H=U\,\mathrm{diag}(\bar E)\,U^\dagger$, whose contraction with $\partial H/\partial\lambda=B$ gives $\langle n|B|n\rangle$. All six eigenvalues agree to the printed precision. This is also why eigenvalue gradients are safe even when eigenvectors are not: only $|n\rangle\langle n|$ enters.

</details>

**Exercise 29.6 (★★).** Check a Metropolis sampler against the exact Born distribution of a 4-spin RBM (16 states) by the total variation distance.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
N, C = 4, 4000
W = 0.5 * torch.randn(4, N); b = 0.5 * torch.randn(4)
logpsi = lambda s: torch.log(torch.cosh(s @ W.T + b)).sum(-1)
s = torch.randint(0, 2, (C, N)).double() * 2 - 1
for sweep in range(30):                                   # 30 sweeps of single-spin-flip Metropolis
    for _ in range(N):
        i = torch.randint(0, N, (C,)); new = s.clone(); new[torch.arange(C), i] *= -1
        acc = torch.rand(C).log() < 2 * (logpsi(new) - logpsi(s))
        s[acc] = new[acc]
idx = ((1 - s) / 2 * (2 ** torch.arange(N))).sum(1).long()   # configuration -> integer
emp = torch.bincount(idx, minlength=2**N).double() / C
allS = 1 - 2 * ((torch.arange(2**N)[:, None] >> torch.arange(N)) & 1).double()
p = torch.exp(2 * logpsi(allS)); p /= p.sum()
print("exact  :", [round(v, 3) for v in p.tolist()])
print("sampled:", [round(v, 3) for v in emp.tolist()])
print(f"total variation distance: {0.5 * (emp - p).abs().sum().item():.3f}")
```

**Output.** The two distributions agree entry by entry (for example `0.321` exact versus `0.328` sampled for the most probable state) and `total variation distance: 0.015`.

**Explanation.** 4000 independent chains, each run for 30 sweeps, give one sample each; the empirical frequencies match $|\psi|^2/\sum|\psi|^2$ with a total variation distance of `0.015`, consistent with the statistical error of 4000 samples. With larger random weights (a rugged, multimodal distribution) the same sampler gave a distance above 0.1 in our tests — single-flip chains get trapped between modes — which is why convergence diagnostics are essential.

</details>

**Exercise 29.7 (★★).** Verify Marshall's sign rule on the exact ground state of the 8-site Heisenberg ring.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
N = 8
idx = torch.arange(2**N); S = (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()
H = torch.diag(0.25 * (S * torch.roll(S, -1, 1)).sum(1))
for i in range(N):
    j = (i + 1) % N; anti = S[:, i] != S[:, j]
    H[idx[anti] ^ (1 << i) ^ (1 << j), idx[anti]] += 0.5
sector = S.sum(1) == 0
E, V = torch.linalg.eigh(H[sector][:, sector])
psi0 = V[:, 0]
marshall = (-1.0) ** (S[sector][:, 1::2] > 0).sum(1)
signs = torch.sign(psi0) * marshall
print(f"E0 = {E[0].item():.6f};  states in the S^z = 0 sector: {int(sector.sum())}")
print("sign(psi0) * Marshall sign takes the values:", torch.unique(signs[psi0.abs() > 1e-12]).tolist())
```

**Output.** `E0 = -3.651093;  states in the S^z = 0 sector: 70` and `sign(psi0) * Marshall sign takes the values: [1.0]`.

**Explanation.** In the $S^z=0$ sector (70 states) the product of the sign of $\psi_0(\mathbf{s})$ with $(-1)^{N_\uparrow^\text{odd}}$ takes a single value for every configuration with non-zero amplitude: the rule holds exactly (the overall sign is arbitrary). The ground-state energy $-3.651093$ for $N=8$ is a standard check value ($E/N=-0.4564$).

</details>

**Exercise 29.8 (★★).** Compute the Berry phase of a spin-1/2 whose field direction is transported around a cone of opening angle $\theta$, using a discrete Wilson loop of LAPACK eigenvectors with arbitrary phases, and compare with $-\Omega/2=-\pi(1-\cos\theta)$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
# Spin-1/2 aligned with a field n(theta, phi); transport phi around a circle at fixed theta
def ground_state(theta, phi):
    H = -(math.sin(theta) * math.cos(phi) * torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
          + math.sin(theta) * math.sin(phi) * torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
          + math.cos(theta) * torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128))
    return torch.linalg.eigh(H)[1][:, 0]                    # arbitrary phase from LAPACK: no gauge fixing
for theta in (math.pi / 6, math.pi / 3, math.pi / 2):
    phis = torch.linspace(0, 2 * math.pi, 201)[:-1]
    states = [ground_state(theta, p.item()) for p in phis]
    W = torch.tensor(1.0, dtype=torch.complex128)
    for a, b in zip(states, states[1:] + states[:1]):
        W = W * (a.conj() @ b)                               # Wilson loop: product of overlaps (gauge invariant)
    gamma = -torch.angle(W).item()
    exact = -math.pi * (1 - math.cos(theta))                 # minus half the solid angle
    print(f"theta = {theta:.4f}: Berry phase {gamma:+.5f}   -Omega/2 = {math.remainder(exact, 2 * math.pi):+.5f}")
```

**Output.** `theta = 0.5236: Berry phase -0.42084   -Omega/2 = -0.42089`; `theta = 1.0472: -1.57070` versus `-1.57080`; `theta = 1.5708: +3.14159` versus `-3.14159`.

**Explanation.** The product of overlaps $\prod_j\langle u_j|u_{j+1}\rangle$ around the closed loop is gauge invariant: every arbitrary phase appears once as $e^{i\alpha}$ and once as $e^{-i\alpha}$. Its phase converges to the Berry phase, minus half the solid angle subtended by the loop. At $\theta=\pi/2$ the result $+\pi$ equals $-\pi$ modulo $2\pi$. This is the one-band, one-loop version of the FHS plaquette.

</details>

**Exercise 29.9 (★★).** Compute the Chern number of the Qi–Wu–Zhang model $H=\sin k_x\sigma_x+\sin k_y\sigma_y+(m+\cos k_x+\cos k_y)\sigma_z$ for several $m$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
# Qi-Wu-Zhang model: H = sin kx sx + sin ky sy + (m + cos kx + cos ky) sz
sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128); sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
def chern(m, n=30):
    k = 2 * math.pi * torch.arange(n) / n
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    H = (torch.sin(kx)[..., None, None] * sx + torch.sin(ky)[..., None, None] * sy
         + (m + torch.cos(kx) + torch.cos(ky))[..., None, None] * sz)
    u = torch.linalg.eigh(H)[1][..., 0]
    link = lambda a, b: (a.conj() * b).sum(-1) / (a.conj() * b).sum(-1).abs()
    U1, U2 = link(u, torch.roll(u, -1, 0)), link(u, torch.roll(u, -1, 1))
    F = torch.angle(U1 * torch.roll(U2, -1, 0) * torch.roll(U1, -1, 1).conj() * U2.conj())
    return F.sum().item() / (2 * math.pi)
for m in (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0):
    print(f"m = {m:+.1f}: C = {chern(m):+.4f}")
```

**Output.** $C=0$ for $m=\pm3$, $C=-1$ for $m=-1.5,-0.5$ and $C=+1$ for $m=0.5,1.5$ (printed as `+0.0000`, `-1.0000`, `+1.0000`).

**Explanation.** The gap closes at $m=0$ (at $(0,\pi)$ and $(\pi,0)$) and at $m=\pm2$ (at $\Gamma$ or $(\pi,\pi)$). The lower band has $C=-\mathrm{sign}(m)$ for $0<|m|<2$ in this convention and $C=0$ for $|m|>2$. The QWZ model is the minimal two-band Chern insulator and a convenient test of any Berry-curvature code.

</details>

**Exercise 29.10 (★★).** Compute the Zak phase of the lower band of the Su–Schrieffer–Heeger chain for $v>w$ and $v<w$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
# SSH chain: intra-cell hopping v, inter-cell hopping w; Zak phase of the lower band by a discrete Wilson loop
def zak_phase(v, w, n=200):
    k = 2 * math.pi * torch.arange(n) / n
    q = (v + w * torch.exp(1j * k))
    H = torch.zeros(n, 2, 2, dtype=torch.complex128)
    H[:, 0, 1] = q; H[:, 1, 0] = q.conj()
    u = torch.linalg.eigh(H)[1][:, :, 0]
    W = torch.prod((u.conj() * torch.roll(u, -1, 0)).sum(-1))
    return -torch.angle(W).item()
for v, w in ((1.0, 0.5), (0.5, 1.0), (1.0, 0.9), (0.9, 1.0)):
    print(f"v = {v}, w = {w}: Zak phase / pi = {zak_phase(v, w) / math.pi:+.4f}")
```

**Output.** `v = 1.0, w = 0.5: 0`, `v = 0.5, w = 1.0: -1`, `v = 1.0, w = 0.9: 0`, `v = 0.9, w = 1.0: +1` (Zak phase in units of $\pi$).

**Explanation.** The Zak phase $\oint A\,dk$ of the 1D chain is quantized to $0$ or $\pi$ (mod $2\pi$) by inversion/chiral symmetry: $0$ in the trivial phase $v>w$ and $\pi$ in the topological phase $v<w$, where the open chain has zero-energy end states. $\pm\pi$ are the same value modulo $2\pi$. The Zak phase is the 1D polarization in units of $e/2$ — the Berry phase of the modern theory of polarization.

</details>

**Exercise 29.11 (★★★).** Train an RBM for the critical TFIM ($N=10$) by exact enumeration, then estimate the correlation function $\langle\sigma^z_0\sigma^z_r\rangle$ from Metropolis samples and compare with ED.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(0)
# Train an RBM (exact enumeration) for the TFIM, then estimate <s^z_0 s^z_r> from Metropolis samples
N, h = 10, 1.0
idx = torch.arange(2**N); S = (1 - 2 * ((idx[:, None] >> torch.arange(N)) & 1)).double()
H = torch.diag(-(S * torch.roll(S, -1, 1)).sum(1))
for i in range(N):
    H[idx ^ (1 << i), idx] += -h
a = torch.zeros(N, requires_grad=True); b = (0.01 * torch.randn(N)).requires_grad_(); W = (0.01 * torch.randn(N, N)).requires_grad_()
logpsi = lambda s: s @ a + torch.log(torch.cosh(s @ W.T + b)).sum(-1)
opt = torch.optim.Adam([a, b, W], lr=0.02)
for it in range(400):
    lp = logpsi(S); psi = torch.exp(lp - lp.max())
    E = psi @ H @ psi / (psi @ psi); opt.zero_grad(); E.backward(); opt.step()
C = 2000
s = torch.randint(0, 2, (C, N)).double() * 2 - 1
with torch.no_grad():
    for _ in range(40 * N):
        i = torch.randint(0, N, (C,)); new = s.clone(); new[torch.arange(C), i] *= -1
        acc = torch.rand(C).log() < 2 * (logpsi(new) - logpsi(s)); s[acc] = new[acc]
    corr_mc = torch.stack([(s[:, 0] * s[:, r]).mean() for r in range(N // 2 + 1)])
    v0 = torch.linalg.eigh(H)[1][:, 0]
    corr_ed = torch.stack([(v0**2 * S[:, 0] * S[:, r]).sum() for r in range(N // 2 + 1)])
print("r          :", list(range(N // 2 + 1)))
print("RBM + MC   :", [round(v, 3) for v in corr_mc.tolist()])
print("exact (ED) :", [round(v, 3) for v in corr_ed.tolist()])
print(f"statistical error ~ 1/sqrt({C}) = {C**-0.5:.3f} (independent chains)")
```

**Output.** For $r=0\dots5$: RBM + MC `[1.0, 0.639, 0.527, 0.489, 0.49, 0.468]` versus exact `[1.0, 0.639, 0.549, 0.508, 0.488, 0.482]`, with a statistical error of about `0.022`.

**Explanation.** The Monte Carlo estimates agree with the exact correlations within the statistical error of 2000 independent chains ($\approx0.02$). At $h=1$ the correlations decay as a power law ($\propto r^{-1/4}$ for the infinite chain) and saturate at the finite ring's half-length. Correlation functions are a stricter test of the wavefunction than the energy, which is quadratically insensitive to wavefunction errors.

</details>

**Exercise 29.12 (★★★).** Design a single-layer anti-reflection coating on glass ($n_s=1.5$) at 550 nm by gradient descent on the layer index and thickness, using the optical characteristic-matrix (transfer-matrix) method, and compare with the quarter-wave rule.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_default_dtype(torch.float64)
# Single-layer anti-reflection coating on glass at normal incidence, characteristic-matrix method
lam, n_sub = 550.0, 1.5
def reflectance(n_film, d, wavelength):
    delta = 2 * math.pi * n_film * d / wavelength
    m11 = torch.cos(delta).to(torch.complex128); m22 = m11
    m12 = 1j * torch.sin(delta) / n_film; m21 = 1j * n_film * torch.sin(delta)
    B = m11 + m12 * n_sub; Cc = m21 + m22 * n_sub
    r = (B - Cc) / (B + Cc)                                  # incident medium: air, n = 1
    return (r.abs()**2)
n_raw = torch.tensor(0.0, requires_grad=True); d = torch.tensor(80.0, requires_grad=True)
n_film = lambda: 1.0 + 0.8 * torch.sigmoid(n_raw)            # physical index range [1.0, 1.8]
print(f"bare glass R = {((n_sub - 1) / (n_sub + 1))**2:.4f};  initial coated R = {reflectance(n_film(), d, lam).item():.4f}")
opt = torch.optim.Adam([{"params": [n_raw], "lr": 0.05}, {"params": [d], "lr": 1.0}])
for it in range(500):
    R = reflectance(n_film(), d, lam)
    opt.zero_grad(); R.backward(); opt.step()
print(f"optimized: n = {n_film().item():.4f}, d = {d.item():.2f} nm, R < 1e-10: {reflectance(n_film(), d, lam).item() < 1e-10}")
print(f"quarter-wave theory: n = sqrt(1.5) = {math.sqrt(n_sub):.4f}, d = lambda/(4n) = {lam / (4 * math.sqrt(n_sub)):.2f} nm")
```

**Output.** `bare glass R = 0.0400;  initial coated R = 0.0196`, `optimized: n = 1.2247, d = 112.27 nm, R < 1e-10: True`, and the quarter-wave theory gives `n = 1.2247, d = 112.27 nm`.

**Explanation.** For a single layer at normal incidence the characteristic matrix is $\begin{pmatrix}\cos\delta&i\sin\delta/n\\in\sin\delta&\cos\delta\end{pmatrix}$ with phase thickness $\delta=2\pi nd/\lambda$. Zero reflection requires a quarter-wave layer ($\delta=\pi/2$) with $n=\sqrt{n_s}$; the optimizer finds $n=1.2247$, $d=112.27$ nm exactly. Bare glass reflects 4%. The same mathematics as the electronic transfer matrix of Section 29.10 — electrons and photons obey the same wave equation in 1D.

</details>

**Exercise 29.13 (★★★).** Quantum optimal control: find a piecewise-constant control field $u(t)$ that drives a detuned qubit $H=u(t)\sigma_x+\tfrac12\sigma_z$ from $|0\rangle$ to $|1\rangle$ in time $T=2$, by differentiating through products of `matrix_exp`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
# Quantum optimal control (GRAPE-style): piecewise-constant field u_j drives H_j = u_j sx + 0.5 sz (detuning)
sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128); sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
n_steps, T = 20, 2.0
dt = T / n_steps
u = (0.1 * torch.randn(n_steps)).requires_grad_()
psi0 = torch.tensor([1, 0], dtype=torch.complex128); target = torch.tensor([0, 1], dtype=torch.complex128)
def evolve(u):
    psi = psi0
    for j in range(n_steps):
        psi = torch.linalg.matrix_exp(-1j * dt * (u[j] * sx + 0.5 * sz)) @ psi     # differentiable propagator
    return psi
opt = torch.optim.Adam([u], lr=0.1)
for it in range(201):
    fid = (target.conj() @ evolve(u)).abs()**2
    loss = 1 - fid + 1e-3 * (u**2).mean()                    # small penalty on field energy
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 50 == 0:
        print(f"it {it:3d}  fidelity {fid.item():.6f}")
print(f"pulse area sum(u) dt = {(u.sum() * dt).item():.4f}  (resonant pi pulse would need pi/2 = 1.5708)")
```

**Output.** The fidelity goes `0.000762` → `0.995506` (50 steps) → `0.999999` (100) and ends at `0.999997`; `pulse area sum(u) dt = -1.3612`.

**Explanation.** The final state is $\prod_je^{-i\Delta t H_j}|0\rangle$; autograd differentiates through each matrix exponential, which is exactly GRAPE (Khaneja et al. 2005) with exact gradients. The fidelity reaches $0.999997$ (limited by the small penalty on the field energy). The pulse area $\sum_ju_j\Delta t=-1.36$ differs from the resonant $\pi$-pulse value $\pi/2$ (sign is irrelevant) because the detuning tilts the rotation axis and the optimizer finds a shaped pulse that compensates.

</details>

---

## 29.13 Projects

!!! example "Project 29.1 — VMC for the 2D Heisenberg and $J_1$–$J_2$ models"
    Extend the VMC code to a $4\times4$ and $6\times6$ square lattice with periodic boundaries. Use a convolutional NQS with translation symmetry (sum over translated copies or circular convolutions), the Marshall sign for $J_2=0$, and SR with a diagonal shift. Compare with ED for $4\times4$ (sparse Lanczos in the $S^z=0$ sector, 12870 states) and with published QMC energies for $6\times6$. Then switch on frustration $J_2/J_1=0.5$ where the Marshall sign fails and quantify how much a complex network recovers.

!!! example "Project 29.2 — From Wannier Hamiltonian to Hall conductivities"
    Read a Wannier90 `_hr.dat` file (generate a synthetic one for a Haldane or Kane–Mele model with spin–orbit coupling if no DFT data are at hand), build $H(\mathbf{k})$ as a differentiable PyTorch function, and compute the anomalous Hall conductivity $\sigma_{xy}(E_F)=-\frac{e^2}{\hbar}\int\frac{d^2k}{(2\pi)^2}\sum_nf_n\Omega_n$ with autograd velocity operators, the spin Hall conductivity with a spin current operator $\frac12\{s_z,\partial_kH\}$, and the Berry curvature dipole $\int f_0\,\partial_{k_x}\Omega$ for the nonlinear Hall effect. Validate integer quantization in the gap and convergence with the $k$-grid.

!!! example "Project 29.3 — Differentiable design of a magnetic tunnel junction"
    Model a 1D MTJ: ferromagnetic leads with exchange-split spin bands, an insulating barrier of tunable height and thickness, and spin-dependent transfer matrices. Compute the spin-resolved transmission at the Fermi energy for parallel and antiparallel alignment and the tunnelling magnetoresistance $\mathrm{TMR}=(G_P-G_{AP})/G_{AP}$ with a $k_\parallel$ sum. Optimize the barrier profile (a multilayer) for maximal TMR at fixed resistance–area product, and analyze which features of the design (resonances, spin filtering) the optimizer exploits.

!!! example "Project 29.4 — Autoregressive neural quantum states"
    Implement an autoregressive NQS (a masked MLP or small transformer outputting conditional probabilities $p(s_i|s_{<i})$ plus phases), which provides exact independent samples without Markov chains. Compare its accuracy, sample efficiency and wall-clock cost against the RBM+Metropolis code on the TFIM at $N=40$ (free-fermion reference) and on the Heisenberg chain at $N=24$ (Lanczos reference).

---

## 29.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Sign structure of frustrated magnets and fermions in 2D | Complex and sign-structured NQS, transformer wavefunctions, symmetry projections, hybrid tensor-network/neural ansätze, comparison with DMRG on cylinders | Physical Review Letters, Physical Review X, Nature Physics, Science |
| Optimization at scale | MinSR and kernel SR, natural-gradient variants for millions of parameters, better samplers (autoregressive, exchange moves), mixed precision and distributed VMC | Nature Physics, Physical Review B, NeurIPS, ICML |
| Ab initio electrons with neural wavefunctions | FermiNet/PauliNet-type ansätze, neural backflow in second quantization, periodic solids and the homogeneous electron gas, excited states | Nature Chemistry, Physical Review Research, Journal of Chemical Physics |
| Differentiable electronic structure and topology | Differentiable DFT and tight-binding, gradient-based design of Chern/quantum anomalous Hall materials, inverse design of Berry curvature and orbital textures | Physical Review Letters, npj Computational Materials, Nature Computational Science |
| Real-time dynamics and open quantum systems | Time-dependent VMC, neural density matrices and Lindblad dynamics, differentiable control of quantum devices | Physical Review X, PRX Quantum, Quantum |

---

## 29.15 Summary

* Exact diagonalization with bit-manipulated dense Hamiltonians is the indispensable reference for $N\lesssim16$; free-fermion and Bethe-ansatz results test it and extend it.
* A neural quantum state parameterizes $\log\psi(\mathbf{s})$; work in log space with numerically stable functions.
* Exact enumeration gives deterministic energies and gradients for small systems — ideal for debugging. VMC samples $|\psi|^2$ with Metropolis, uses local energies (zero variance at eigenstates) and a detached surrogate loss whose gradient is the covariance estimator.
* Stochastic reconfiguration (natural gradient with the quantum geometric tensor, built with `torch.func.vmap(jacrev(...))`) converges far faster than Adam per iteration.
* Non-stoquastic Hamiltonians need signs: known sign rules (Marshall) or complex networks with complex parameters, initialized away from the real manifold.
* Tight-binding models in PyTorch are differentiable in $\mathbf{k}$ and in their parameters: `eigvalsh` for bands, `jacrev` for velocity operators, Kubo and FHS for Berry curvature and Chern numbers, gradient descent through the eigensolver to fit parameters.
* Eigenvalue gradients are safe; eigenvector gradients break near degeneracies and are gauge dependent — use gauge-invariant objectives.
* Transfer matrices, ODE integrators and matrix exponentials are differentiable simulations: inverse design, parameter estimation and optimal control follow from the same `loss.backward()`.

**Quiz:** [100 questions on this chapter](../quizzes/29-quantum-differentiable-physics-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.linalg.eigh`/`eigvalsh` (gradient notes on degenerate and complex eigenvectors), complex numbers and Wirtinger calculus in autograd, `torch.func` (`functional_call`, `vmap`, `jacrev`), `torch.linalg.matrix_exp` — [https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/).
* G. Carleo, M. Troyer, "Solving the quantum many-body problem with artificial neural networks", *Science* (2017).
* S. Sorella, "Green function Monte Carlo with stochastic reconfiguration", *Physical Review Letters* (1998); F. Becca, S. Sorella, *Quantum Monte Carlo Approaches for Correlated Systems*, Cambridge University Press (2017).
* W. Marshall, "Antiferromagnetism", *Proceedings of the Royal Society A* (1955).
* D. Pfau, J. S. Spencer, A. G. D. G. Matthews, W. M. C. Foulkes, "Ab initio solution of the many-electron Schrödinger equation with deep neural networks", *Physical Review Research* (2020); J. Hermann, Z. Schätzle, F. Noé, "Deep-neural-network solution of the electronic Schrödinger equation", *Nature Chemistry* (2020).
* F. Vicentini et al., "NetKet 3: machine learning toolbox for many-body quantum systems", *SciPost Physics Codebases* (2022).
* F. D. M. Haldane, "Model for a quantum Hall effect without Landau levels", *Physical Review Letters* (1988).
* T. Fukui, Y. Hatsugai, H. Suzuki, "Chern numbers in discretized Brillouin zone", *Journal of the Physical Society of Japan* (2005).
* D. Xiao, M.-C. Chang, Q. Niu, "Berry phase effects on electronic properties", *Reviews of Modern Physics* (2010); D. Vanderbilt, *Berry Phases in Electronic Structure Theory*, Cambridge University Press (2018).
* N. Khaneja et al., "Optimal control of coupled spin dynamics: design of NMR pulse sequences by gradient ascent algorithms", *Journal of Magnetic Resonance* (2005).
* R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, "Neural ordinary differential equations", NeurIPS (2018).
