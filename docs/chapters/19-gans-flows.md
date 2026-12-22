# Chapter 19 — GANs and normalizing flows

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. State the GAN minimax game, derive the optimal discriminator and the Jensen–Shannon connection, and explain why the non-saturating generator loss is used in practice.
    2. Write a correct two-optimizer GAN training loop in PyTorch (detach, `zero_grad` order, `BCEWithLogitsLoss`, `train`/`eval`), and diagnose mode collapse and oscillation with quantitative metrics.
    3. Build a DCGAN with `ConvTranspose2d`, compute transposed-convolution output shapes by hand, and apply the DCGAN initialization and normalization rules.
    4. Implement WGAN-GP (gradient penalty with `torch.autograd.grad(create_graph=True)`), R1 regularization and spectral normalization, and explain what each controls.
    5. Evaluate generative models with the Fréchet distance, kernel MMD, and precision/recall-style coverage metrics, and know what each can and cannot detect.
    6. Derive the change-of-variables formula, implement affine coupling layers (RealNVP) with exact inverses and log-determinants, and verify them against brute-force Jacobians.
    7. Train a normalizing flow by maximum likelihood on 2-D data and by reverse KL against an energy (a Boltzmann generator), and use importance weights to correct its bias.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) and [Chapter 5](05-autograd-advanced.md) (autograd, `autograd.grad`, Jacobians), [Chapter 8](08-losses-optimizers.md) (losses, Adam), [Chapter 11](11-init-norm-regularization.md) (initialization, normalization), [Chapter 13](13-cnns.md) (convolutions) and [Chapter 18](18-autoencoders-vaes.md) (latent-variable models, the ELBO).

---

## 19.1 Generative modelling: what we want and the three families

A generative model is a distribution $p_\theta(\mathbf{x})$ that we can **sample from**, and sometimes also **evaluate**. Given samples $\mathbf{x}_1,\dots,\mathbf{x}_N$ from an unknown data distribution $p_{\text{data}}$, we want $p_\theta \approx p_{\text{data}}$. The families differ in which of the two operations they make easy:

| Family | Sample? | Exact $\log p_\theta(\mathbf{x})$? | Training signal | Chapter |
|---|---|---|---|---|
| VAE | yes (decode $\mathbf{z}$) | no, only a lower bound (ELBO) | maximise ELBO | [18](18-autoencoders-vaes.md) |
| GAN | yes (one network pass) | no, the density is *implicit* | a learned discriminator | this chapter |
| Normalizing flow | yes (invert a bijection) | **yes, exactly** | maximum likelihood | this chapter |
| Autoregressive model | yes, but sequential | yes | maximum likelihood | [16](16-language-models.md) |
| Diffusion / flow matching | yes, iterative | via an ODE (expensive) | denoising / regression | [20](20-diffusion-flow-matching.md) |

Two ideas run through this chapter:

* **Implicit models (GANs).** We never write down $p_\theta$. A generator $G_\theta:\mathbb{R}^{d_z}\to\mathbb{R}^{d}$ pushes simple noise $\mathbf{z}\sim\mathcal{N}(0,I)$ forward, $\mathbf{x}=G_\theta(\mathbf{z})$. The distribution of $\mathbf{x}$ is the *push-forward* $G_\#p_z$. Since we cannot evaluate it, we compare it to the data with a second network that learns to tell them apart.
* **Explicit invertible models (flows).** If $G$ is a *bijection* with a tractable Jacobian determinant, the change-of-variables formula gives the density of $\mathbf{x}$ exactly, and we can train by maximum likelihood like any other probabilistic model.

Throughout we use 2-D toy distributions. They train in seconds on a CPU, we can see every failure mode, and we can compute exact reference quantities (true densities, true mode locations). The three we use most are written in plain PyTorch below.

```python
import math
import torch

torch.manual_seed(0)

def ring8(n, r=2.0, s=0.05):
    """Mixture of 8 Gaussians on a circle of radius r; returns points and mode index."""
    k = torch.randint(0, 8, (n,))
    a = k.float() * (2 * math.pi / 8)
    centers = torch.stack([r * torch.cos(a), r * torch.sin(a)], 1)
    return centers + s * torch.randn(n, 2), k

def moons(n, noise=0.05):
    """Two interleaving half circles."""
    t = torch.rand(n) * math.pi
    up = torch.rand(n) < 0.5
    x = torch.where(up, torch.cos(t), 1 - torch.cos(t))
    y = torch.where(up, torch.sin(t), 0.5 - torch.sin(t))
    return torch.stack([x, y], 1) + noise * torch.randn(n, 2)

def spiral(n, noise=0.05):
    """A single Archimedean spiral arm."""
    t = 3 * math.pi * torch.sqrt(torch.rand(n))
    x = torch.stack([t * torch.cos(t), t * torch.sin(t)], 1) / (3 * math.pi)
    return x + noise * torch.randn(n, 2)

x8, k8 = ring8(10_000)
xm, xs = moons(10_000), spiral(10_000)
fmt = lambda t: "[" + ", ".join(f"{v:.3f}" for v in t.tolist()) + "]"
print("ring8 :", tuple(x8.shape), "mean", fmt(x8.mean(0)), "counts per mode", torch.bincount(k8).tolist())
print("moons :", "mean", fmt(xm.mean(0)), "std", fmt(xm.std(0)))
print("spiral:", f"radius range {xs.norm(dim=1).min().item():.3f} .. {xs.norm(dim=1).max().item():.3f}")
```

What you should see: the ring has shape `(10000, 2)`, mean close to the origin (`[-0.003, 0.011]`) and roughly 1,250 points per mode (`[1270, 1300, 1185, 1310, 1237, 1262, 1223, 1213]`); the moons have mean `[0.480, 0.256]` and standard deviations `[0.866, 0.497]`; the spiral's radius runs from `0.011` to `1.136`. These are the numbers to compare against if you change the samplers.

**How do we measure success on these toys?** For the 8-Gaussian ring we know the mode centres, so we use the two numbers from the GAN literature (Metz et al. 2017): the **number of modes covered** (a mode counts if at least 1% of samples fall within $3\sigma$ of its centre) and the **fraction of high-quality samples** (samples within $3\sigma$ of *some* centre). The first detects mode collapse; the second detects blurry, off-manifold samples. For flows we report the held-out **negative log-likelihood** in nats per point, which is only possible because flows have exact densities.

!!! warning "Pitfalls when building toy datasets"
    * Always draw a *fresh* minibatch from the sampler every step; reusing one fixed batch makes any model look good at memorizing it.
    * Keep the data scale near unit variance. A ring of radius 200 with a `tanh` output in the generator cannot be reached at all.
    * Seed once at the top (`torch.manual_seed`) and print summary statistics so silent regressions in the data code show up.

---

## 19.2 The GAN game: objective, optimal discriminator, saturation

Goodfellow et al. (2014) set up a two-player game between a **discriminator** $D_\phi:\mathbb{R}^d\to(0,1)$ that outputs the probability that its input is real, and a generator $G_\theta$:
$$
\min_\theta\max_\phi\; V(\phi,\theta)=\mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}\big[\log D_\phi(\mathbf{x})\big]+\mathbb{E}_{\mathbf{z}\sim p_z}\big[\log\big(1-D_\phi(G_\theta(\mathbf{z}))\big)\big].
$$
The discriminator's half is exactly binary cross-entropy with label 1 for real and 0 for fake, so for fixed $G$ the inner maximisation trains an ordinary classifier.

**Optimal discriminator.** Write $p_g=G_\#p_z$ for the generator's distribution. For fixed $G$, $V=\int\big[p_{\text{data}}(\mathbf{x})\log D(\mathbf{x})+p_g(\mathbf{x})\log(1-D(\mathbf{x}))\big]d\mathbf{x}$. The integrand is maximised pointwise; for $a\log y+b\log(1-y)$ the derivative $a/y-b/(1-y)=0$ gives $y=a/(a+b)$. Therefore
$$
D^*(\mathbf{x})=\frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x})}.
$$
**What the generator minimises.** Substitute $D^*$ and add and subtract $\log 2$ inside each expectation:
$$
V(D^*,G)=-\log 4+\mathrm{KL}\Big(p_{\text{data}}\,\Big\|\,\tfrac{p_{\text{data}}+p_g}{2}\Big)+\mathrm{KL}\Big(p_g\,\Big\|\,\tfrac{p_{\text{data}}+p_g}{2}\Big)=-\log 4+2\,\mathrm{JS}(p_{\text{data}}\|p_g).
$$
So with a perfect discriminator the generator minimises the Jensen–Shannon divergence, whose minimum $0$ is attained only at $p_g=p_{\text{data}}$, where $D^*\equiv 1/2$ and $V=-\log4\approx-1.386$.

We can check both formulas numerically for two 1-D Gaussians on a grid:

```python
import math
import torch

torch.manual_seed(0)
x = torch.linspace(-10, 10, 200_001, dtype=torch.float64)
dx = x[1] - x[0]

def normal_pdf(x, mu, s):
    return torch.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))

p_data = normal_pdf(x, 0.0, 1.0)
for mu_g in [0.0, 1.0, 3.0]:
    p_g = normal_pdf(x, mu_g, 1.0)
    D = p_data / (p_data + p_g)
    V = ((p_data * torch.log(D) + p_g * torch.log1p(-D)) * dx).sum()
    m = 0.5 * (p_data + p_g)
    kl = lambda p, q: (p * (torch.log(p) - torch.log(q)) * dx).sum()
    js = 0.5 * kl(p_data, m) + 0.5 * kl(p_g, m)
    print(f"mu_g={mu_g}:  V(D*,G)={V.item():.4f}   -log4+2JS={(-math.log(4) + 2 * js).item():.4f}"
          f"   JS={js.item():.4f}  (max is log2={math.log(2):.4f})")
```

What you should see: for $\mu_g=0$ the value is exactly $-1.3863=-\log 4$ and $\mathrm{JS}=0$; for $\mu_g=1$ both columns read $-1.1635$ ($\mathrm{JS}=0.1114$); for $\mu_g=3$ both read $-0.3327$ ($\mathrm{JS}=0.5268$), approaching the ceiling $\log 2=0.6931$ as the two Gaussians separate. The two columns agree to all printed digits, which is the identity $V(D^*,G)=-\log4+2\,\mathrm{JS}$.

**The saturation problem and the non-saturating loss.** Early in training the generator is bad, so $D(G(\mathbf{z}))\approx0$. Look at the generator's term as a function of the discriminator *logit* $\ell$ (with $D=\sigma(\ell)$):
$$
\frac{\partial}{\partial\ell}\log(1-\sigma(\ell))=-\sigma(\ell)\xrightarrow{\ \ell\to-\infty\ }0,\qquad
\frac{\partial}{\partial\ell}\big[-\log\sigma(\ell)\big]=-(1-\sigma(\ell))\xrightarrow{\ \ell\to-\infty\ }-1.
$$
Minimising $\log(1-D)$ (the "minimax" or *saturating* loss) gives vanishing gradients exactly when the generator most needs them. Goodfellow's fix, used by essentially every implementation, is the **non-saturating** loss: the generator *maximises* $\log D(G(\mathbf{z}))$, i.e. minimises BCE with the *real* label on fake samples. Same fixed point, very different gradients:

```python
import torch

logits = torch.tensor([-8.0, -4.0, 0.0, 4.0], requires_grad=True)
saturating = torch.log1p(-torch.sigmoid(logits)).sum()        # G minimises log(1 - D)
g_sat, = torch.autograd.grad(saturating, logits)
non_saturating = -torch.nn.functional.logsigmoid(logits).sum() # G minimises -log D
g_ns, = torch.autograd.grad(non_saturating, logits)
print("D(G(z))          :", torch.sigmoid(logits).detach().numpy().round(5))
print("grad saturating   :", g_sat.numpy().round(5))
print("grad non-saturat. :", g_ns.numpy().round(5))
```

What you should see: when the discriminator confidently rejects a fake ($D=3.4\times10^{-4}$ at logit $-8$), the saturating loss passes back a gradient of only $-3.4\times10^{-4}$ while the non-saturating loss passes back $-0.99966$, about 3,000 times larger. At logit $0$ both give $-0.5$, and once the fake fools $D$ (logit $+4$) the roles reverse: the non-saturating gradient fades ($-0.018$) because there is nothing left to fix.

!!! note "Losses as divergences"
    Different generator/discriminator loss pairs minimise different divergences. The original minimax pair targets JS; the non-saturating pair corresponds to $\mathrm{KL}(p_g\|p_{\text{data}})-2\,\mathrm{JS}$ at the optimum (Arjovsky & Bottou 2017), which is mode-seeking; least-squares GAN targets a Pearson $\chi^2$; f-GAN (Nowozin et al. 2016) generalises this to any f-divergence; WGAN (Section 19.6) targets the Wasserstein-1 distance; the **hinge** loss used in BigGAN and StyleGAN-era models is $L_D=\mathbb{E}[\mathrm{relu}(1-\ell_{\text{real}})]+\mathbb{E}[\mathrm{relu}(1+\ell_{\text{fake}})]$, $L_G=-\mathbb{E}[\ell_{\text{fake}}]$.

!!! warning "Pitfalls"
    * Never put a `Sigmoid` at the end of $D$ and then call `nn.BCELoss`. Output raw logits and use `nn.BCEWithLogitsLoss` (or `F.logsigmoid`), which uses the log-sum-exp trick; `BCELoss` clamps $\log$ at $-100$ and silently kills gradients once $D$ saturates.
    * The value $-\log4$ is the theoretical equilibrium of $V$; in code $L_D=-V$ so a discriminator loss near $\log 4\approx1.386$ means "D cannot tell", not "training is broken".

---

## 19.3 A correct GAN training loop in PyTorch

The loop alternates two optimisation steps on the *same* fake batch. The order of operations is where most GAN bugs live, so we spell out every line:

1. Sample a real batch $\mathbf{x}$ and noise $\mathbf{z}$; compute $\tilde{\mathbf{x}}=G(\mathbf{z})$ once.
2. **Discriminator step.** $L_D=\mathrm{BCE}(D(\mathbf{x}),1)+\mathrm{BCE}(D(\tilde{\mathbf{x}}.\mathrm{detach}()),0)$. The `detach()` cuts the graph so $L_D$'s backward does not flow into $G$ (it would be wasted work, and with `retain_graph` bugs it pollutes $G$'s `.grad`).
3. `opt_D.zero_grad(); L_D.backward(); opt_D.step()`.
4. **Generator step.** $L_G=\mathrm{BCE}(D(\tilde{\mathbf{x}}),1)$ — note: *not* detached, and evaluated with the **updated** discriminator. Backward fills `.grad` for both $G$ and $D$ parameters; we only step $G$, and the $D$ gradients are wiped by the next `opt_D.zero_grad()`.
5. `opt_G.zero_grad(); L_G.backward(); opt_G.step()`.

Adam with $\beta_1=0.5$ (instead of 0.9) is the DCGAN-era default: the game's gradient field rotates (Section 19.4), and heavy momentum overshoots.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)   # small nets: one thread is fastest and friendly to shared machines

def ring8(n, r=2.0, s=0.05):
    k = torch.randint(0, 8, (n,))
    a = k.float() * (2 * math.pi / 8)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1) + s * torch.randn(n, 2), k

CENTERS = 2 * torch.stack([torch.cos(torch.arange(8) * math.pi / 4),
                           torch.sin(torch.arange(8) * math.pi / 4)], 1)

def coverage(x, s=0.05):
    """(#modes with >=1% of samples within 3 sigma, fraction of samples within 3 sigma)."""
    dmin, idx = torch.cdist(x, CENTERS).min(1)
    good = dmin < 3 * s
    counts = torch.bincount(idx[good], minlength=8)
    return int((counts >= 0.01 * len(x)).sum()), good.float().mean().item()

def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

G, D = mlp(8, 2), mlp(2, 1)
opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
ones, zeros = torch.ones(256, 1), torch.zeros(256, 1)

for step in range(1, 2001):
    x, _ = ring8(256)
    fake = G(torch.randn(256, 8))
    # --- discriminator step ---
    loss_D = bce(D(x), ones) + bce(D(fake.detach()), zeros)
    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()
    # --- generator step (non-saturating loss) ---
    loss_G = bce(D(fake), ones)
    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()
    if step % 500 == 0:
        with torch.no_grad():
            modes, quality = coverage(G(torch.randn(2000, 8)))
        print(f"step {step:4d}  L_D={loss_D.item():.3f}  L_G={loss_G.item():.3f}  "
              f"modes={modes}/8  high-quality={quality:.2f}")
```

What you should see: at step 500 the generator has not reached the ring yet (`modes=0/8`, quality `0.01`); by step 1000 all 8 modes are covered but only 22% of samples are sharp; at step 1500 quality rises to `0.66` with `8/8` modes; at step 2000 quality is `0.77` but one mode has dropped below the 1% threshold (`modes=7/8`). Throughout, $L_D$ stays between 1.15 and 1.25 and $L_G$ between 0.84 and 0.97 — the losses barely move while the samples change completely.

**Reading GAN losses.** Unlike supervised learning, the losses do not go to zero and are not a progress bar: $L_D$ hovering around $1.1$–$1.3$ (close to $\log4\approx1.386$) just says the two players are roughly balanced. Progress is measured by sample metrics (here mode coverage and quality). A discriminator loss collapsing to $0$ means $D$ wins and $G$'s gradients are uninformative; $L_G$ climbing steadily is the same symptom seen from the other side.

**Why `fake` is computed once.** Re-running `G(z)` for the generator step would also be correct, but costs an extra forward pass. Reusing `fake` is safe because the discriminator step used `fake.detach()`, so the graph from `z` to `fake` is still intact for the generator's backward. If instead you wrote `bce(D(fake), zeros)` (without detach) in the D step and called `backward()`, PyTorch would free that graph, and the later `loss_G.backward()` would raise "Trying to backward through the graph a second time".

!!! warning "Classic GAN-loop bugs"
    * **Forgetting `detach()` in the D step.** Training still "works" but $G$ receives gradients that push it to make fakes *more* detectable, mixed into its `.grad` if you zero gradients in the wrong place.
    * **Calling `opt_G.zero_grad()` before the D step and not after.** The D step's backward (without detach) accumulates into $G$'s grads, and the next `opt_G.step()` applies a mixture.
    * **Using `D.eval()` mode inconsistently.** If $D$ has BatchNorm, real and fake batches pass through it separately; running statistics then mix two distributions. Many implementations keep both in `train()` mode during training and only use `G.eval()` for sampling.
    * **Shared optimizer** over `list(G.parameters()) + list(D.parameters())`: one `step()` then updates both players with both losses. Always use two optimizers.

---

## 19.4 Training dynamics: oscillation, mode collapse and how to see them

A GAN is not a minimisation problem; it is a search for a **saddle point** of $V$. Gradient methods on games behave very differently from gradient descent on a loss.

**The Dirac-GAN (Mescheder et al. 2018).** Take the data to be a point mass at $0$, the generator a point mass at $\theta$, and a linear discriminator $D(x)=\sigma(\psi x)$. With the minimax objective and $f(t)=-\log(1+e^{-t})=\log\sigma(t)$, the game is $V(\psi,\theta)=f(0)+f(-\psi\theta)$ (real point at $0$, fake point at $\theta$), which $D$ maximises and $G$ minimises. Its unique equilibrium is $(\psi,\theta)=(0,0)$. Near it the gradient field is
$$
\dot\psi=\partial_\psi V=-f'(-\psi\theta)\,\theta,\qquad \dot\theta=-\partial_\theta V=f'(-\psi\theta)\,\psi,
$$
a pure **rotation** scaled by the positive factor $f'(-\psi\theta)=\sigma(\psi\theta)$ (it equals $\tfrac12$ at the equilibrium): $\tfrac{d}{dt}(\psi^2+\theta^2)=0$ exactly. Continuous-time gradient dynamics circle the equilibrium forever; simultaneous gradient steps (explicit Euler) spiral *outwards*, because each step moves tangentially and increases the radius by a factor $\sqrt{1+(\eta/2)^2}$. Alternating updates are better but still do not converge. A **gradient penalty** on the discriminator ($R_1$, Section 19.6) adds damping $-\gamma\psi$ to $\dot\psi$ and makes the equilibrium attractive.

```python
import torch
import torch.nn.functional as F

def run(mode, steps=2000, lr=0.1, gamma=0.0):
    psi = torch.tensor(1.0, requires_grad=True)     # discriminator parameter
    theta = torch.tensor(1.0, requires_grad=True)   # generator parameter (location of fake point)
    for _ in range(steps):
        # V = log sigmoid(psi*0) + log sigmoid(-psi*theta); D maximises V - gamma/2 psi^2 (R1 on real data)
        V = F.logsigmoid(psi * 0.0) + F.logsigmoid(-psi * theta)
        gpsi, = torch.autograd.grad(-V + 0.5 * gamma * psi ** 2, psi)
        if mode == "alternating":
            with torch.no_grad():
                psi -= lr * gpsi                        # alternating: G will see the updated D
        V = F.logsigmoid(psi * 0.0) + F.logsigmoid(-psi * theta)   # fresh graph for G's gradient
        gtheta, = torch.autograd.grad(V, theta)         # G minimises V
        with torch.no_grad():
            if mode == "simultaneous":
                psi -= lr * gpsi
            theta -= lr * gtheta
    return psi.item(), theta.item()

for mode, gamma in [("simultaneous", 0.0), ("alternating", 0.0), ("simultaneous", 1.0)]:
    psi, theta = run(mode, gamma=gamma)
    print(f"{mode:12s} gamma={gamma}:  final psi={psi:+.3f}  theta={theta:+.3f}  "
          f"radius={(psi**2 + theta**2) ** 0.5:.3f}")
```

What you should see: from the start point $(1,1)$ (radius $1.414$) simultaneous updates spiral **outwards** to radius $3.225$; alternating updates stay on a roughly constant orbit (radius $1.376$, still circling after 2,000 steps); with the $R_1$ damping term ($\gamma=1$) the iterates converge to the equilibrium, `psi=-0.000 theta=+0.000`.

**Mode collapse.** In the minimax formulation the discriminator is maximised *inside* the generator's minimisation. Alternating gradient steps do not respect that order: at any instant the generator only sees the current $D$, and the cheapest way to fool the current $D$ is often to move *all* samples to the one region where $D$ is currently most fooled. If the optimisation behaves more like $\max_D\min_G$, the solution is a generator that outputs a single point (the argmax of $D$), then $D$ learns to reject that point, the generator jumps to another, and so on: the textbook "mode hopping" seen on the 8-Gaussian ring. Remedies, roughly in order of how much they are used today:

| Remedy | Idea | Where |
|---|---|---|
| Gradient penalties ($R_1$, GP) | make $D$ smooth so its gradient points towards *all* data | Sec. 19.6 |
| Spectral normalization | Lipschitz-constrain every layer of $D$ | Sec. 19.6 |
| Minibatch standard deviation | give $D$ a feature that measures sample diversity | StyleGAN family |
| Two time-scale update rule (TTUR) | larger LR for $D$ than $G$ | Heusel et al. 2017 |
| Unrolled GAN | $G$ differentiates through $k$ future $D$ steps | Metz et al. 2017 |
| EMA of generator weights | evaluate an average generator, damping oscillation | Sec. 19.8 |
| Conditioning | labels split the problem into easier sub-problems | Sec. 19.8 |

We can watch mode hopping directly by tracking *which* modes the generator covers over time with a deliberately weakened setup (low-dimensional noise and a fast discriminator):

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(1)
torch.set_num_threads(1)

def ring8(n, r=2.0, s=0.05):
    k = torch.randint(0, 8, (n,))
    a = k.float() * (2 * math.pi / 8)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1) + s * torch.randn(n, 2)

C = 2 * torch.stack([torch.cos(torch.arange(8) * math.pi / 4), torch.sin(torch.arange(8) * math.pi / 4)], 1)

def histogram(x):
    """Share of samples (in %) nearest to each mode."""
    idx = torch.cdist(x, C).argmin(1)
    return (100 * torch.bincount(idx, minlength=8) / len(x)).round().int().tolist()

mlp = lambda i, o: nn.Sequential(nn.Linear(i, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, o))
G, D = mlp(1, 2), mlp(2, 1)                       # 1-D noise: an easy way to provoke collapse
opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=4e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
for step in range(1, 1201):
    x, fake = ring8(128), G(torch.randn(128, 1))
    lD = bce(D(x), torch.ones(128, 1)) + bce(D(fake.detach()), torch.zeros(128, 1))
    opt_D.zero_grad(); lD.backward(); opt_D.step()
    lG = bce(D(fake), torch.ones(128, 1))
    opt_G.zero_grad(); lG.backward(); opt_G.step()
    if step % 200 == 0:
        with torch.no_grad():
            print(f"step {step:4d}  % of samples per mode: {histogram(G(torch.randn(4000, 1)))}")
```

What you should see: for the first 800 steps the samples are spread unevenly over all eight modes (mode 3 holds only 3–5%); between steps 800 and 1000 the generator abandons mode 2 entirely (`0%`) and piles onto modes 0 and 1 (`23%`, `30%`), and by step 1200 mode 3 is nearly gone too (`1%`). This is the mode-dropping half of mode collapse: the 1-D noise forces the generator to trace a single curve through the plane, the fast discriminator punishes whatever region is over-represented, and modes that lose their samples are rarely won back.

!!! tip "Diagnosing a GAN in practice"
    Log, at fixed intervals and with a **fixed** noise batch: (1) $L_D$, $L_G$; (2) the mean of $\sigma(D)$ on real and on fake samples (if real $\to1$ and fake $\to0$ quickly, $D$ is too strong); (3) the gradient norm reaching $G$'s first layer; (4) a diversity statistic of the samples (pairwise distances, per-mode histogram, or a feature-space metric such as FID, Section 19.7). Plot samples from the *same* $\mathbf{z}$ over time: oscillation is obvious there and invisible in the losses.

!!! warning "Pitfalls"
    * A single good-looking sample grid proves nothing about coverage; always report a diversity metric.
    * Learning rates that are fine for supervised learning (e.g. Adam with $\beta_1=0.9$) often make GANs cycle. Start from $\beta_1\in\{0,0.5\}$, $\beta_2\in\{0.9,0.99,0.999\}$.
    * Do not "fix" oscillation by training $D$ to convergence every step: a perfect $D$ on disjoint supports has zero gradient almost everywhere (Arjovsky & Bottou 2017). That observation motivates the Wasserstein loss.

---
## 19.5 DCGAN: convolutional generators and discriminators

Radford, Metz & Chintala (2016) turned GANs from a curiosity into a working image model with a short list of architecture rules:

1. Replace pooling with **strided convolutions** in $D$ and **transposed convolutions** (`nn.ConvTranspose2d`) in $G$, so both learn their own up/down-sampling.
2. Use **BatchNorm** in both networks, except the generator's output layer and the discriminator's input layer.
3. No fully connected hidden layers (beyond the first projection of $\mathbf{z}$).
4. `ReLU` in $G$ with `Tanh` at the output (so images live in $[-1,1]$); `LeakyReLU(0.2)` everywhere in $D$.
5. Initialise all weights from $\mathcal{N}(0,0.02^2)$; Adam with LR $2\times10^{-4}$ and $\beta_1=0.5$.

**Transposed convolution shapes.** `ConvTranspose2d` is the adjoint (gradient) of a `Conv2d` with the same hyper-parameters: it maps the convolution's output shape back to its input shape. For input size $H_{\text{in}}$,
$$
H_{\text{out}}=(H_{\text{in}}-1)\cdot\text{stride}-2\cdot\text{padding}+\text{dilation}\cdot(\text{kernel}-1)+\text{output\_padding}+1.
$$
The DCGAN choice `kernel=4, stride=2, padding=1` gives $H_{\text{out}}=2H_{\text{in}}$ exactly, and its mirror `Conv2d(4, 2, 1)` halves the size. `output_padding` exists because a strided convolution maps several input sizes to the same output size (e.g. 7 and 8 both become 4 with `Conv2d(3, 2, 1)`), so the transpose needs a tie-breaker.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

def tconv_out(h, k, s, p, op=0, d=1):
    return (h - 1) * s - 2 * p + d * (k - 1) + op + 1

for (k, s, p, op) in [(4, 2, 1, 0), (3, 2, 1, 1), (3, 2, 1, 0), (5, 1, 2, 0)]:
    layer = nn.ConvTranspose2d(8, 4, kernel_size=k, stride=s, padding=p, output_padding=op)
    out = layer(torch.randn(1, 8, 7, 7))
    print(f"k={k} s={s} p={p} op={op}:  7x7 -> {tuple(out.shape[-2:])}  formula={tconv_out(7, k, s, p, op)}")

# ConvTranspose2d is the adjoint of Conv2d: <conv(x), y> == <x, conv_T(y)> with shared weights
conv = nn.Conv2d(3, 5, 4, 2, 1, bias=False)
convT = nn.ConvTranspose2d(5, 3, 4, 2, 1, bias=False)
convT.weight.data.copy_(conv.weight.data)        # both store weight as (5, 3, 4, 4)
x, y = torch.randn(2, 3, 16, 16), torch.randn(2, 5, 8, 8)
print("adjoint check:", torch.allclose((conv(x) * y).sum(), (x * convT(y)).sum(), atol=1e-4))
```

What you should see: `k=4 s=2 p=1` doubles $7\to14$; `k=3 s=2 p=1` gives $13$ without and $14$ with `output_padding=1`; `k=5 s=1 p=2` preserves the size. The formula column agrees in every row, and the adjoint check prints `True`: copying the `Conv2d` weight into the `ConvTranspose2d` makes $\langle \mathrm{conv}(x),y\rangle=\langle x,\mathrm{conv}^\top(y)\rangle$.

**Checkerboard artifacts.** When the kernel size is not divisible by the stride, output pixels receive contributions from an uneven number of input pixels, producing a checkerboard pattern (Odena et al. 2016). Kernel 4 with stride 2 avoids the unevenness; the alternative used in StyleGAN-type models is `nn.Upsample(scale_factor=2)` followed by a normal `Conv2d(3, 1, 1)`.

Now a complete, CPU-sized DCGAN. The "images" are $16\times16$ single-channel Gaussian blobs at random positions — a distribution with a clear structure (one bright, round spot) that we can measure: the **concentration** of an image is the fraction of its total intensity within 3 pixels of its brightest pixel. Real blobs score about 0.86, uniform noise about 0.10.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)

def blobs(n, size=16, sigma=1.5):
    c = 3 + (size - 6) * torch.rand(n, 2)                  # blob centres, away from the border
    g = torch.arange(size).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    img = torch.exp(-((xx - c[:, 0, None, None]) ** 2 + (yy - c[:, 1, None, None]) ** 2) / (2 * sigma ** 2))
    return (2 * img - 1).unsqueeze(1)                        # (n, 1, 16, 16) in [-1, 1]

def concentration(img):
    x = (img.squeeze(1) + 1) / 2
    n, H, W = x.shape
    flat = x.flatten(1)
    idx = flat.argmax(1)
    r, c = (idx // W).float(), (idx % W).float()
    g = torch.arange(H).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    near = (yy - r[:, None, None]) ** 2 + (xx - c[:, None, None]) ** 2 <= 9
    return (x * near).flatten(1).sum(1) / flat.sum(1).clamp_min(1e-8)

class Generator(nn.Module):
    def __init__(self, nz=16, nf=16):
        super().__init__()
        self.nf = nf
        self.project = nn.Linear(nz, 2 * nf * 4 * 4)
        self.net = nn.Sequential(
            nn.BatchNorm2d(2 * nf), nn.ReLU(True),
            nn.ConvTranspose2d(2 * nf, nf, 4, 2, 1, bias=False),   # 4x4 -> 8x8
            nn.BatchNorm2d(nf), nn.ReLU(True),
            nn.ConvTranspose2d(nf, 1, 4, 2, 1), nn.Tanh())         # 8x8 -> 16x16
    def forward(self, z):
        return self.net(self.project(z).view(-1, 2 * self.nf, 4, 4))

class Discriminator(nn.Module):
    def __init__(self, nf=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, nf, 4, 2, 1), nn.LeakyReLU(0.2, True),                          # 16 -> 8, no BN at input
            nn.Conv2d(nf, 2 * nf, 4, 2, 1, bias=False), nn.BatchNorm2d(2 * nf), nn.LeakyReLU(0.2, True),  # 8 -> 4
            nn.Flatten(), nn.Linear(2 * nf * 16, 1))                                       # logit
    def forward(self, x):
        return self.net(x)

def dcgan_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)

G, D = Generator(), Discriminator()
G.apply(dcgan_init); D.apply(dcgan_init)
opt_G = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999))   # see the note on balance below
opt_D = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
ones, zeros = torch.ones(64, 1), torch.zeros(64, 1)
print(f"real blobs: {concentration(blobs(500)).mean():.3f}   uniform noise: "
      f"{concentration(torch.rand(500, 1, 16, 16) * 2 - 1).mean():.3f}")
z_fixed = torch.randn(500, 16)
for step in range(1, 601):
    x, fake = blobs(64), G(torch.randn(64, 16))
    loss_D = bce(D(x), ones) + bce(D(fake.detach()), zeros)
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()
    loss_G = bce(D(fake), ones)
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()
    if step % 150 == 0:
        G.eval()                                   # BatchNorm uses running statistics for sampling
        with torch.no_grad():
            conc = concentration(G(z_fixed)).mean().item()
        G.train()
        print(f"step {step}: L_D={loss_D.item():.3f} L_G={loss_G.item():.3f} generated concentration={conc:.3f}")
```

What you should see: real blobs score `0.862` and uniform noise `0.100`. The generated concentration climbs from `0.441` at step 150 to `0.723` at step 300 and `0.828` at step 600 — close to the real value — while $L_D$ sits near $1.1$–$1.3$ (a balanced game) after the first 150 steps.

**A note on balance.** The DCGAN recipe uses the same LR ($2\times10^{-4}$) for both players. With these tiny networks that recipe lets $D$ win quickly: in our runs $L_D$ fell to about $0.1$ and the concentration crawled to about $0.5$ after 600 steps. Giving $G$ the larger LR ($10^{-3}$ vs $2\times10^{-4}$) restores the balance. TTUR (Section 19.8) gives $D$ the *larger* LR; both are instances of the same principle — tune the relative speed of the two players until neither loss collapses.

!!! warning "Pitfalls specific to convolutional GANs"
    * **BatchNorm couples samples.** In $D$, a batch of only fakes and a batch of only reals get *different* normalisations, which leaks "is this the fake batch?" information. Alternatives: spectral normalization (Section 19.6), no normalization in $D$, or LayerNorm/GroupNorm.
    * **`G.eval()` changes the output** when $G$ contains BatchNorm. Decide whether you sample in train mode (batch statistics) or eval mode (running statistics) and be consistent when you compute metrics.
    * **Data range.** A `Tanh` output requires training images scaled to $[-1,1]$; feeding $[0,1]$ images makes the discriminator's job trivial (no fake can be below $0$... but none of the reals are either, and the generator wastes capacity on half its range).
    * **Image size.** Each `ConvTranspose2d(4, 2, 1)` doubles the size: for $64\times64$ from a $4\times4$ seed you need four of them. Check shapes with a dummy forward before training.

---

## 19.6 Wasserstein GANs, gradient penalties and spectral normalization

**Why JS fails.** Natural images lie near a low-dimensional manifold. Early in training the supports of $p_{\text{data}}$ and $p_g$ are essentially disjoint, so $\mathrm{JS}=\log2$ *regardless of how far apart they are*: the divergence is flat and its gradient is zero. A perfect discriminator saturates. We want a distance that decreases smoothly as $p_g$ moves towards $p_{\text{data}}$.

**Wasserstein-1 (earth mover's) distance.** $W_1(p,q)=\inf_{\gamma\in\Pi(p,q)}\mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\|\mathbf{x}-\mathbf{y}\|$, the cheapest way to move the mass of $q$ onto $p$. For two point masses at $0$ and $\theta$, $W_1=|\theta|$ (smooth, informative gradient) while $\mathrm{JS}=\log 2$ for every $\theta\ne0$. The Kantorovich–Rubinstein duality makes it computable with a network:
$$
W_1(p_{\text{data}},p_g)=\sup_{\|f\|_L\le1}\;\mathbb{E}_{p_{\text{data}}}[f(\mathbf{x})]-\mathbb{E}_{p_g}[f(\mathbf{x})],
$$
the supremum over **1-Lipschitz** functions. WGAN (Arjovsky, Chintala & Bottou 2017) replaces the discriminator by a **critic** $f_\phi$ with unbounded real output (no sigmoid, no BCE): the critic maximises $\mathbb{E}[f(\mathbf{x})]-\mathbb{E}[f(G(\mathbf{z}))]$, the generator minimises $-\mathbb{E}[f(G(\mathbf{z}))]$. The difficulty is the Lipschitz constraint:

* **Weight clipping** (original WGAN): clamp every weight to $[-c,c]$ after each step. Crude: it biases the critic towards very simple functions and needs careful $c$.
* **Gradient penalty, WGAN-GP** (Gulrajani et al. 2017): an optimal critic has $\|\nabla f\|=1$ almost everywhere on lines between coupled points, so penalise $\lambda\,\mathbb{E}_{\hat{\mathbf{x}}}\big[(\|\nabla_{\hat{\mathbf{x}}}f(\hat{\mathbf{x}})\|_2-1)^2\big]$ at random interpolates $\hat{\mathbf{x}}=\epsilon\mathbf{x}+(1-\epsilon)\tilde{\mathbf{x}}$, with $\lambda=10$.
* **$R_1$ penalty** (Mescheder et al. 2018), used with the ordinary non-saturating loss in StyleGAN: $\frac{\gamma}{2}\mathbb{E}_{p_{\text{data}}}\|\nabla_{\mathbf{x}}D(\mathbf{x})\|^2$ on *real* data only. It is the damping term that made the Dirac-GAN converge in Section 19.4.
* **Spectral normalization** (Miyato et al. 2018): divide each weight matrix by an estimate of its largest singular value, so every linear layer is 1-Lipschitz and (with 1-Lipschitz activations) so is the network.

**Implementing a gradient penalty needs a second-order graph.** The penalty is a function of $\nabla_{\hat{\mathbf{x}}}f$; to update $\phi$ we need $\nabla_\phi\|\nabla_{\hat{\mathbf{x}}} f\|$, a mixed second derivative. `torch.autograd.grad(..., create_graph=True)` returns the input gradient *as a differentiable tensor* (its own graph is recorded), so the penalty can be backpropagated like any other loss term ([Chapter 5](05-autograd-advanced.md)).

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

def gradient_penalty(critic, real, fake):
    eps = torch.rand(real.size(0), *([1] * (real.dim() - 1)))   # one epsilon per sample, broadcast over features
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(critic(x_hat).sum(), x_hat, create_graph=True)
    return ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()

def r1_penalty(D, real):
    real = real.detach().requires_grad_(True)
    grad, = torch.autograd.grad(D(real).sum(), real, create_graph=True)
    return grad.flatten(1).pow(2).sum(1).mean()

# 1) A function with gradient norm exactly 1 everywhere has zero gradient penalty.
lin = nn.Linear(2, 1, bias=False)
with torch.no_grad():
    lin.weight.copy_(torch.tensor([[0.6, 0.8]]))                 # ||w|| = 1
real, fake = torch.randn(64, 2), torch.randn(64, 2) + 3
print("GP of a unit-norm linear critic :", gradient_penalty(lin, real, fake).item())
with torch.no_grad():
    lin.weight.mul_(3.0)                                          # ||w|| = 3 -> penalty (3-1)^2 = 4
print("GP after scaling weights by 3   :", gradient_penalty(lin, real, fake).item())

# 2) The penalty is differentiable w.r.t. the critic's parameters (needs create_graph=True).
critic = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 1))
gp = gradient_penalty(critic, real, fake)
gp.backward()
print("GP for an MLP critic            :", round(gp.item(), 4),
      "| grad of GP reaches first layer:", critic[0].weight.grad.abs().sum().item() > 0)
print("R1 penalty on real data         :", round(r1_penalty(critic, real).item(), 4))
```

What you should see: `0.0` for the unit-norm linear critic (its gradient is $\mathbf{w}$ everywhere, with norm 1) and `4.0` after scaling the weights by 3 (penalty $(3-1)^2$). For the small MLP the penalty is `0.6581`, and `backward()` deposits a non-zero gradient in the first layer's weight, proving the penalty is differentiable with respect to the critic's parameters. The $R_1$ value on real data is `0.0566`.

Training WGAN-GP on the 8-Gaussian ring. Two practical differences from the BCE GAN: the critic is updated several times per generator step (`n_critic`), and the critic output is unbounded, so we monitor the **critic's estimate of $W_1$**, $\hat W=\mathbb{E}f(\mathbf{x})-\mathbb{E}f(\tilde{\mathbf{x}})$, which (unlike a BCE loss) does correlate with sample quality.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)

def ring8(n, r=2.0, s=0.05):
    k = torch.randint(0, 8, (n,))
    a = k.float() * (2 * math.pi / 8)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1) + s * torch.randn(n, 2)

C = 2 * torch.stack([torch.cos(torch.arange(8) * math.pi / 4), torch.sin(torch.arange(8) * math.pi / 4)], 1)

def coverage(x, s=0.05):
    dmin, idx = torch.cdist(x, C).min(1)
    good = dmin < 3 * s
    return int((torch.bincount(idx[good], minlength=8) >= 0.01 * len(x)).sum()), good.float().mean().item()

def gradient_penalty(critic, real, fake):
    eps = torch.rand(real.size(0), 1)
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(critic(x_hat).sum(), x_hat, create_graph=True)
    return ((grad.norm(dim=1) - 1) ** 2).mean()

def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o))

G, f = mlp(8, 2), mlp(2, 1)
opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.9))
opt_f = torch.optim.Adam(f.parameters(), lr=1e-3, betas=(0.5, 0.9))
for step in range(1, 1001):
    for _ in range(3):                                   # n_critic = 3
        x = ring8(256)
        with torch.no_grad():
            fake = G(torch.randn(256, 8))                 # no graph into G during critic steps
        w_hat = f(x).mean() - f(fake).mean()
        loss_f = -w_hat + 10.0 * gradient_penalty(f, x, fake)
        opt_f.zero_grad(); loss_f.backward(); opt_f.step()
    loss_G = -f(G(torch.randn(256, 8))).mean()
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()
    if step % 250 == 0:
        with torch.no_grad():
            xs = G(torch.randn(2000, 8))
            modes, q = coverage(xs)
            med = torch.cdist(xs, C).min(1).values.median().item()
        print(f"step {step:4d}  W_hat={w_hat.item():.3f}  modes={modes}/8  high-quality={q:.2f}  "
              f"median dist to nearest centre={med:.3f}")
```

What you should see: for the first 500 steps the generator is still far from the ring (`modes=0–1/8`, median distance to the nearest centre about `0.7–0.8`). By step 750 it covers 5 modes and by step 1000 it covers `7/8` modes with median distance `0.348`, while the critic's Wasserstein estimate falls from `0.810` to `0.310`. Only `22%` of samples are within $3\sigma$ yet: WGAN-GP is known to approach tight mixtures slowly and smoothly, without the abrupt mode hopping of Section 19.4 — the decreasing $\hat W$ is a genuine progress signal. Running ten times longer sharpens the samples.

**Spectral normalization in PyTorch.** `torch.nn.utils.parametrizations.spectral_norm(module)` registers a parametrization ([Chapter 7](07-nn-module.md)): the module keeps the raw matrix in `parametrizations.weight.original`, and every access to `module.weight` returns $W/\hat\sigma(W)$, where $\hat\sigma$ comes from one step of **power iteration** per forward pass in training mode (the singular-vector estimates `_u`, `_v` are stored as buffers and refined over time). In `eval()` mode no iteration is run.

```python
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

torch.manual_seed(0)
layer = spectral_norm(nn.Linear(20, 30))
W_raw = layer.parametrizations.weight.original
print("true sigma_max of raw weight :", torch.linalg.matrix_norm(W_raw, ord=2).item())
x = torch.randn(4, 20)
for it in [1, 5, 50]:
    layer.train()
    for _ in range(it):
        layer(x)                                          # each training-mode forward = one power iteration
    layer.eval()
    print(f"after {it:2d} more forwards: sigma_max(W / sigma_hat) = "
          f"{torch.linalg.matrix_norm(layer.weight, ord=2).item():.4f}")
print("parameters:", [n for n, _ in layer.named_parameters()])
print("buffers   :", [n for n, _ in layer.named_buffers()])
```

What you should see: the raw weight's largest singular value is `1.2461`; after one training-mode forward the normalised weight already has $\sigma_{\max}=1.0002$, and after more iterations `1.0000`. The only *parameters* are `bias` and `parametrizations.weight.original`; the power-iteration vectors `_u` and `_v` are *buffers* (saved in the `state_dict`, not optimised).

!!! warning "Pitfalls"
    * **Do not combine WGAN-GP with BatchNorm in the critic.** The penalty is defined per sample, and BatchNorm makes each output depend on the whole batch; use LayerNorm or no normalization.
    * **`create_graph=True` is mandatory** for GP and $R_1$; without it the returned gradient is a constant and the penalty contributes nothing to `loss.backward()`. This is a silent bug: training runs, the penalty value prints, and it has no effect.
    * **Use `.sum()` before `autograd.grad`** (or pass `grad_outputs=torch.ones_like(out)`): `autograd.grad` needs a scalar or explicit output gradients. Because each sample's output depends only on its own input (without BatchNorm), the gradient of the sum gives every per-sample gradient at once.
    * **Lazy regularization.** $R_1$ is costly (a double backward). StyleGAN2 applies it every 16 minibatches with $\gamma$ scaled by 16; the result is nearly identical.
    * **Spectral norm and `eval()`.** Power iteration only happens in training mode. A freshly created layer in eval mode uses its initial (random) $u$; run a few training-mode forwards first, or call the parametrization while training.

---

## 19.7 Evaluating generative models

Generative models have no single test loss, so we compare **sets of samples**. Every metric is a statistical two-sample test with blind spots. On images the standard practice is to embed samples with a fixed pretrained network (Inception-v3 for FID) and compare the embeddings; on our 2-D toys the coordinates themselves serve as features.

**Fréchet distance (FID).** Fit Gaussians $\mathcal{N}(\boldsymbol\mu_r,\Sigma_r)$ and $\mathcal{N}(\boldsymbol\mu_g,\Sigma_g)$ to the two feature sets; the squared 2-Wasserstein distance between them is
$$
\mathrm{FD}=\|\boldsymbol\mu_r-\boldsymbol\mu_g\|^2+\operatorname{tr}\!\Big(\Sigma_r+\Sigma_g-2\big(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2}\big)^{1/2}\Big).
$$
It only sees first and second moments, it is biased for finite sample size (always compare at the same $N$, e.g. 50k), and its value depends on the feature network.

**Kernel MMD (and KID).** With a characteristic kernel $k$, $\mathrm{MMD}^2=\mathbb{E}k(\mathbf{x},\mathbf{x}')+\mathbb{E}k(\mathbf{y},\mathbf{y}')-2\mathbb{E}k(\mathbf{x},\mathbf{y})$ is zero iff the distributions are equal. The unbiased estimator drops diagonal terms. KID is MMD with a cubic polynomial kernel on Inception features; unlike FID it is unbiased.

**Precision and recall** (Kynkäänniemi et al. 2019). Approximate each manifold by the union of balls around each sample reaching its $k$-th nearest neighbour. *Precision* = fraction of generated samples inside the real manifold (quality); *recall* = fraction of real samples inside the generated manifold (coverage). They separate the two failure modes that FID mixes.

```python
import math
import torch
from scipy import linalg

torch.manual_seed(0)

def ring8(n, r=2.0, s=0.05, modes=8):
    k = torch.randint(0, modes, (n,))
    a = k.float() * (2 * math.pi / 8)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1) + s * torch.randn(n, 2)

def frechet_distance(a, b):
    mu1, mu2 = a.mean(0).double(), b.mean(0).double()
    s1, s2 = torch.cov(a.T).double(), torch.cov(b.T).double()
    covmean = linalg.sqrtm((s1 @ s2).numpy()).real          # sqrt(S1 S2) has the same trace as the symmetric form
    return ((mu1 - mu2).pow(2).sum() + torch.trace(s1 + s2) - 2 * float(covmean.trace())).item()

def mmd2_unbiased(x, y, bw=0.5):
    k = lambda a, b: torch.exp(-torch.cdist(a, b).pow(2) / (2 * bw ** 2))
    m, n = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return ((kxx.sum() - kxx.diag().sum()) / (m * (m - 1)) + (kyy.sum() - kyy.diag().sum()) / (n * (n - 1))
            - 2 * kxy.mean()).item()

def precision_recall(real, fake, k=3):
    def radii(x):                                            # distance to k-th neighbour (index k: 0 is self)
        return torch.cdist(x, x).kthvalue(k + 1, dim=1).values
    r_real, r_fake = radii(real), radii(fake)
    precision = (torch.cdist(fake, real) <= r_real[None, :]).any(1).float().mean().item()
    recall = (torch.cdist(real, fake) <= r_fake[None, :]).any(1).float().mean().item()
    return precision, recall

real = ring8(2000)
candidates = {"same distribution": ring8(2000), "4 of 8 modes": ring8(2000, modes=4),
              "blurry (s=0.3)": ring8(2000, s=0.3), "shifted by 0.2": ring8(2000) + 0.2}
for name, fake in candidates.items():
    p, r = precision_recall(real, fake)
    print(f"{name:18s} FD={frechet_distance(real, fake):7.4f}  MMD2={mmd2_unbiased(real, fake):7.4f}  "
          f"precision={p:.3f}  recall={r:.3f}")
```

What you should see: the four candidates expose different blind spots.

| Candidate | FD | MMD² | precision | recall |
|---|---|---|---|---|
| same distribution | 0.0030 | −0.0005 | 0.978 | 0.971 |
| 4 of 8 modes | 2.3734 | 0.1165 | 0.970 | **0.502** |
| blurry ($s=0.3$) | **0.0043** | 0.0127 | **0.161** | 0.969 |
| shifted by 0.2 | 0.0680 | 0.0322 | 0.031 | 0.057 |

The unbiased MMD² can be slightly negative for identical distributions (that is what unbiased means). Mode dropping halves recall while precision stays high: every generated point is realistic, but half the real manifold is missing. Blur does the opposite: recall stays high and precision drops to 0.16. Most striking, the **Fréchet distance barely notices the blur** (0.0043 vs 0.0030), because blurring each tight cluster changes the overall covariance of the ring by only about 4%. FD on raw coordinates only sees means and covariances; on images this is why it is computed on deep features, and why it is paired with precision/recall.

!!! warning "Pitfalls in evaluation"
    * **FID is not comparable across sample sizes, image resizing methods, or Inception implementations.** Report $N$ and the implementation; compute both sides with identical preprocessing.
    * **Memorization is invisible to FID.** A generator that outputs training images exactly gets a perfect score. Check nearest training neighbours of generated samples.
    * **`torch.cov` expects variables in rows** (shape `(features, samples)`); passing `(samples, features)` gives a huge, wrong covariance. Hence `a.T` above.
    * **`scipy.linalg.sqrtm` can return tiny imaginary parts** from round-off; take `.real` and, for near-singular covariances, add $\epsilon I$ to both.

---

## 19.8 Conditional GANs and the training-stability toolkit

**Conditioning.** A conditional GAN models $p(\mathbf{x}\mid y)$: both networks receive the label. The simplest wiring concatenates a learned label embedding to $\mathbf{z}$ (generator) and to $\mathbf{x}$ (discriminator). The **projection discriminator** (Miyato & Koyama 2018) instead computes $D(\mathbf{x},y)=\psi(\phi(\mathbf{x}))+\mathbf{e}_y^\top\phi(\mathbf{x})$, an inner product between the label embedding and the features, which works much better on many classes. AC-GAN adds an auxiliary classifier head to $D$. Conditioning usually *stabilises* training because each class is an easier, often unimodal, sub-problem.

**The stability toolkit, each in one line of PyTorch:**

| Trick | Code idea |
|---|---|
| One-sided label smoothing (Salimans et al. 2016) | real target $0.9$ instead of $1$: `bce(D(x), torch.full_like(..., 0.9))`; never smooth the fake label |
| TTUR (Heusel et al. 2017) | `Adam(D.parameters(), lr=4e-4)` vs `Adam(G.parameters(), lr=1e-4)` |
| Hinge loss | `F.relu(1 - D(x)).mean() + F.relu(1 + D(fake)).mean()`, generator `-D(fake).mean()` |
| EMA generator (Karras et al. 2018) | keep `G_ema`, after each step `p_ema.lerp_(p, 1 - beta)`; sample and evaluate with `G_ema` |
| Instance noise | add decaying Gaussian noise to both real and fake inputs of $D$ so supports overlap |
| DiffAugment / ADA (Zhao et al. 2020; Karras et al. 2020) | apply the *same* differentiable augmentation to real and fake inputs of $D$; essential with little data |

The example trains a conditional GAN on the ring where the label is the mode index, keeps an EMA copy of the generator with `torch.optim.swa_utils.AveragedModel`, and measures **class accuracy**: the fraction of samples generated with label $k$ that land nearest to centre $k$.

```python
import math
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

torch.manual_seed(0)
torch.set_num_threads(1)

def ring8(n, r=2.0, s=0.05):
    k = torch.randint(0, 8, (n,))
    a = k.float() * (2 * math.pi / 8)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1) + s * torch.randn(n, 2), k

C = 2 * torch.stack([torch.cos(torch.arange(8) * math.pi / 4), torch.sin(torch.arange(8) * math.pi / 4)], 1)

class CondG(nn.Module):
    def __init__(self, nz=4, n_cls=8, h=64):
        super().__init__()
        self.emb = nn.Embedding(n_cls, 8)
        self.net = nn.Sequential(nn.Linear(nz + 8, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
    def forward(self, z, y):
        return self.net(torch.cat([z, self.emb(y)], 1))

class CondD(nn.Module):                                   # projection discriminator
    def __init__(self, n_cls=8, h=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(2, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2))
        self.psi = nn.Linear(h, 1)
        self.emb = nn.Embedding(n_cls, h)
    def forward(self, x, y):
        f = self.phi(x)
        return self.psi(f) + (self.emb(y) * f).sum(1, keepdim=True)

def evaluate(G, n=4000, s=0.05):
    """(class accuracy, fraction of samples within 3 sigma of their own class centre)."""
    y = torch.randint(0, 8, (n,))
    with torch.no_grad():
        x = G(torch.randn(n, 4), y)
    acc = (torch.cdist(x, C).argmin(1) == y).float().mean().item()
    sharp = ((x - C[y]).norm(dim=1) < 3 * s).float().mean().item()
    return acc, sharp

G, D = CondG(), CondD()
G_ema = AveragedModel(G, multi_avg_fn=get_ema_multi_avg_fn(0.99))
opt_G = torch.optim.Adam(G.parameters(), lr=5e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))   # TTUR: D faster than G
relu = nn.functional.relu
print("before training: class accuracy=%.3f (chance 0.125), sharp=%.3f" % evaluate(G))
for step in range(1, 1501):
    x, y = ring8(256)
    yf = torch.randint(0, 8, (256,))
    fake = G(torch.randn(256, 4), yf)
    loss_D = relu(1 - D(x, y)).mean() + relu(1 + D(fake.detach(), yf)).mean()   # hinge loss
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()
    loss_G = -D(fake, yf).mean()
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()
    G_ema.update_parameters(G)
    if step % 500 == 0:
        torch.manual_seed(123)                       # same evaluation noise for both generators
        a, q = evaluate(G)
        torch.manual_seed(123)
        a_ema, q_ema = evaluate(G_ema.module)
        torch.manual_seed(1000 + step)               # continue training with a fresh stream
        print(f"step {step}: G acc={a:.3f} sharp={q:.3f} | EMA G acc={a_ema:.3f} sharp={q_ema:.3f}")
```

What you should see: before training the class accuracy is `0.047` and no sample is sharp. By step 500 the accuracy is already `1.000` for both generators — the label alone tells $G$ where to go, which is the stabilising effect of conditioning — and the remaining work is sharpness: at step 1000 the raw generator places `94.8%` of samples within $3\sigma$ of their class centre while the EMA generator reaches `99.3%`; at step 1500 the figures are `0.984` and `0.995`. The EMA copy averages out the oscillation of the last few hundred updates, which is why published GAN results are almost always reported for the EMA generator.

!!! warning "Pitfalls"
    * **EMA with BatchNorm**: `AveragedModel` averages parameters but, by default, not buffers; pass `use_buffers=True` or recompute BN statistics before evaluating `G_ema`.
    * **Label leakage via BatchNorm in $D$**: if each minibatch contains one class only, BN statistics identify the class; shuffle labels within batches.
    * **Smoothing the fake label** (e.g. target $0.1$ for fakes) rewards the generator for staying where $D$ is uncertain, reinforcing bad samples. Smooth only the real side.

---
## 19.9 Normalizing flows: change of variables and coupling layers

**Change of variables.** Let $f:\mathbb{R}^d\to\mathbb{R}^d$ be a differentiable bijection with differentiable inverse, mapping data $\mathbf{x}$ to latent $\mathbf{z}=f(\mathbf{x})$ with base density $p_Z$ (usually $\mathcal{N}(0,I)$). Probability mass is conserved, $p_X(\mathbf{x})\,|d\mathbf{x}|=p_Z(\mathbf{z})\,|d\mathbf{z}|$, so
$$
\log p_X(\mathbf{x})=\log p_Z\big(f(\mathbf{x})\big)+\log\Big|\det\frac{\partial f(\mathbf{x})}{\partial\mathbf{x}}\Big|.
$$
For a composition $f=f_K\circ\cdots\circ f_1$ with intermediate $\mathbf{h}_k=f_k(\mathbf{h}_{k-1})$, the log-determinants add: $\log|\det J_f|=\sum_k\log|\det J_{f_k}(\mathbf{h}_{k-1})|$. A **normalizing flow** is such a composition of learnable bijections; the name comes from the direction data $\to$ normal. Sampling runs the other way: $\mathbf{z}\sim p_Z$, $\mathbf{x}=f^{-1}(\mathbf{z})$.

Three requirements drive every flow design: (1) $f$ must be invertible, (2) $\log|\det J|$ must be cheap (a general $d\times d$ determinant costs $O(d^3)$), and (3) $f$ must be expressive. A quick numerical check of the formula in 1-D: if $z\sim\mathcal{N}(0,1)$ and $x=e^{z}$ then $f(x)=\log x$, $f'(x)=1/x$, and the formula must reproduce the log-normal density.

```python
import math
import torch
from scipy import stats

x = torch.tensor([0.2, 1.0, 3.0], dtype=torch.float64)
z = torch.log(x)                                           # f(x) = log x maps data -> latent
log_pz = -0.5 * z ** 2 - 0.5 * math.log(2 * math.pi)
log_det = -torch.log(x)                                    # log |f'(x)| = log(1/x)
log_px = log_pz + log_det
print("change of variables:", log_px.numpy().round(6))
print("scipy lognorm      :", stats.lognorm(s=1.0).logpdf(x.numpy()).round(6))
```

What you should see: the two rows are identical, `[-0.604646 -0.918939 -2.621025]`: the base log-density of $z=\log x$ plus $\log|f'(x)|=-\log x$ is exactly the log-normal log-density. At $x=1$ the correction is zero and the value is $-\tfrac12\log 2\pi=-0.918939$.

**Affine coupling (NICE, RealNVP).** Dinh et al. (2015, 2017) found a layer that meets all three requirements. Split the coordinates with a binary mask $\mathbf{m}$ into a part that is copied and a part that is transformed using functions of the copied part:
$$
\mathbf{y}=\mathbf{m}\odot\mathbf{x}+(1-\mathbf{m})\odot\Big(\mathbf{x}\odot e^{\mathbf{s}(\mathbf{m}\odot\mathbf{x})}+\mathbf{t}(\mathbf{m}\odot\mathbf{x})\Big).
$$
* **Inverse** is free: the copied part $\mathbf{m}\odot\mathbf{y}=\mathbf{m}\odot\mathbf{x}$ is known, so $\mathbf{s},\mathbf{t}$ can be recomputed and $\mathbf{x}=\mathbf{m}\odot\mathbf{y}+(1-\mathbf{m})\odot(\mathbf{y}-\mathbf{t})\odot e^{-\mathbf{s}}$.
* **Jacobian** is triangular (after permuting coordinates): the copied block has identity, the transformed block depends on itself only through the diagonal factor $e^{s_i}$. So $\log|\det J|=\sum_i(1-m_i)s_i$ — **one sum**, no determinant.
* **Expressiveness** comes from $\mathbf{s},\mathbf{t}$ being arbitrary networks; they never need to be inverted. Alternating the mask between layers lets every coordinate be transformed.

NICE is the special case $\mathbf{s}=0$ (volume preserving, $\log|\det J|=0$). Practical details: zero-initialise the last layer of the $\mathbf{s},\mathbf{t}$ network so each layer starts as the identity, and bound the scale, e.g. $\mathbf{s}=\tanh(\cdot)$ or $\mathbf{s}=a\tanh(\cdot/a)$, to avoid exploding $e^{s}$.

```python
import torch
import torch.nn as nn
from torch.autograd.functional import jacobian

torch.manual_seed(0)

class AffineCoupling(nn.Module):
    def __init__(self, mask, hidden=32):
        super().__init__()
        self.register_buffer("mask", mask)                  # buffer: moves with .to(), saved in state_dict
        d = mask.numel()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 2 * d))
    def _s_t(self, x_masked):
        s, t = self.net(x_masked).chunk(2, dim=-1)
        return torch.tanh(s) * (1 - self.mask), t * (1 - self.mask)
    def forward(self, x):                                   # x -> y, log|det dy/dx|
        s, t = self._s_t(x * self.mask)
        y = x * self.mask + (1 - self.mask) * (x * torch.exp(s) + t)
        return y, s.sum(-1)
    def inverse(self, y):
        s, t = self._s_t(y * self.mask)
        return y * self.mask + (1 - self.mask) * ((y - t) * torch.exp(-s))

layer = AffineCoupling(torch.tensor([1., 0., 1., 0.]))
x = torch.randn(5, 4)
y, logdet = layer(x)
print("max |x - inverse(forward(x))| :", (layer.inverse(y) - x).abs().max().item())
print("copied coordinates unchanged  :", torch.equal(y[:, [0, 2]], x[:, [0, 2]]))
J = jacobian(lambda v: layer(v.unsqueeze(0))[0].squeeze(0), x[0])
print("Jacobian of sample 0:\n", J.detach().numpy().round(3))
print("log|det J| brute force        :", torch.linalg.slogdet(J).logabsdet.item())
print("log|det J| from the layer     :", logdet[0].item())
```

What you should see: the inverse reproduces the input to `2.4e-07` (float32 round-off) and the masked coordinates 0 and 2 are copied exactly. The brute-force Jacobian of sample 0 has identity rows for the copied coordinates (rows 0 and 2) and a diagonal of `0.902` and `0.929` (these are $e^{s_1}$ and $e^{s_3}$) in the transformed rows; its off-diagonal entries `0.229`, `-0.115`, `0.064`, `0.086` are derivatives with respect to the copied inputs; because the copied rows are rows of the identity, expanding the determinant along them leaves only the product of the transformed diagonal entries, so those off-diagonal values never enter it. `slogdet` gives $-0.176824$ and the layer's cheap sum gives the same value to seven digits.

!!! warning "Pitfalls"
    * **Store masks as buffers**, not plain attributes: otherwise `model.to(device)` leaves them behind and `state_dict` does not save them.
    * **The log-determinant must be per sample** (shape `(batch,)`), summed over features only. Summing over the batch as well is a common bug that makes the likelihood scale with batch size.
    * **Mind the direction.** Some codebases define `forward` as latent $\to$ data (sampling) and others as data $\to$ latent (density). The sign of the log-determinant flips between the two; write the convention at the top of the class.
    * **Unbounded scales** ($e^{s}$ with raw $s$) blow up within a few steps. Use `tanh` or a soft clamp.

---

## 19.10 Training RealNVP on two moons by maximum likelihood

Training is plain maximum likelihood: minimise $-\frac1B\sum_b\log p_X(\mathbf{x}_b)$ with the formula above. Because the density is exact, the loss is an honest number — held-out negative log-likelihood (NLL) in nats can be compared across models, unlike GAN losses. Six coupling layers with alternating masks suffice for two moons.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)

def moons(n, noise=0.05):
    t = torch.rand(n) * math.pi
    up = torch.rand(n) < 0.5
    x = torch.where(up, torch.cos(t), 1 - torch.cos(t))
    y = torch.where(up, torch.sin(t), 0.5 - torch.sin(t))
    return torch.stack([x, y], 1) + noise * torch.randn(n, 2)

class Coupling(nn.Module):
    def __init__(self, mask, h=64):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(2, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 4))
        nn.init.zeros_(self.net[-1].weight)                 # each layer starts as the identity map
        nn.init.zeros_(self.net[-1].bias)
    def _s_t(self, xm):
        s, t = self.net(xm).chunk(2, dim=1)
        return torch.tanh(s) * (1 - self.mask), t * (1 - self.mask)
    def forward(self, x):
        s, t = self._s_t(x * self.mask)
        return x * self.mask + (1 - self.mask) * (x * torch.exp(s) + t), s.sum(1)
    def inverse(self, y):
        s, t = self._s_t(y * self.mask)
        return y * self.mask + (1 - self.mask) * ((y - t) * torch.exp(-s))

class RealNVP(nn.Module):
    def __init__(self, n_layers=6):
        super().__init__()
        masks = [torch.tensor([1., 0.]), torch.tensor([0., 1.])]
        self.layers = nn.ModuleList(Coupling(masks[i % 2]) for i in range(n_layers))
    def forward(self, x):                                   # data -> latent
        logdet = torch.zeros(x.size(0))
        for layer in self.layers:
            x, ld = layer(x)
            logdet = logdet + ld
        return x, logdet
    def log_prob(self, x):
        z, logdet = self(x)
        return -0.5 * (z ** 2).sum(1) - math.log(2 * math.pi) + logdet
    @torch.no_grad()
    def sample(self, n):
        x = torch.randn(n, 2)
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x

flow = RealNVP()
opt = torch.optim.Adam(flow.parameters(), lr=2e-3)
test = moons(4000)
with torch.no_grad():
    print(f"init: test NLL = {-flow.log_prob(test).mean():.3f} nats")
for step in range(1, 1501):
    loss = -flow.log_prob(moons(256)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        with torch.no_grad():
            print(f"step {step}: train NLL = {loss.item():.3f}, test NLL = {-flow.log_prob(test).mean():.3f}")

with torch.no_grad():
    s = flow.sample(4000)
    z, _ = flow(test)
    print("sample mean", [round(v, 3) for v in s.mean(0).tolist()], " data mean", [round(v, 3) for v in test.mean(0).tolist()])
    print("latent of test data: mean", [round(v, 3) for v in z.mean(0).tolist()], "std", [round(v, 3) for v in z.std(0).tolist()])
    probe = torch.tensor([[0.0, 1.0], [0.5, 0.25], [1.0, -0.5]])  # on upper moon, in the gap, on lower moon
    print("log p at (0,1), (0.5,0.25), (1,-0.5):", [round(v, 2) for v in flow.log_prob(probe).tolist()])
```

What you should see: the untrained flow (identity map) has test NLL `2.500` nats; after 500 steps it is `0.459`, after 1000 `0.421` and after 1500 `0.391` (the train NLL on a single minibatch is noisier: `0.499`, `0.394`, `0.440`). The samples' mean `[0.458, 0.251]` is close to the data's `[0.498, 0.264]`, and pushing test data through the flow gives latents with mean `[0.106, -0.104]` and std `[0.977, 1.024]`, close to the standard normal the flow is trained to produce. The log-density is `0.27` on the upper moon, `-0.01` on the lower moon and `-15.62` in the gap between them.

**Dequantization.** Real data are often discrete (8-bit pixels). A continuous density can put infinite mass on a discrete point, so the likelihood is unbounded. The fix is to add uniform noise $\mathbf{u}\sim U[0,1)^d$ to integer pixel values and divide by 256; the continuous NLL then lower-bounds the discrete one, and is reported as **bits per dimension**, $\text{bpd}=\frac{\text{NLL}_{\text{nats}}}{d\ln2}+8$ (the $+8$ accounts for the $1/256$ scaling: $\log_2 256=8$ bits). Variational dequantization (Flow++) learns the noise distribution.

!!! warning "Pitfalls"
    * **High likelihood does not mean good samples.** Flows can assign higher likelihood to out-of-distribution data than to in-distribution data (Nalisnick et al. 2019); likelihood is dominated by low-level statistics.
    * **Topology.** A flow is a diffeomorphism of $\mathbb{R}^d$, so it can never split one Gaussian blob into two disconnected moons exactly; it must keep a connected band of (possibly tiny) density between them. Above, the flow squeezes that band so hard that the gap point $(0.5,0.25)$ gets $\log p\approx-15.6$; the price is very large local Jacobians, which is one reason deep flows are numerically delicate.
    * **Always evaluate `log_prob` on held-out data** and under `torch.no_grad()`; differences of 0.01 nats are noise at a few thousand samples.

---

## 19.11 Beyond RealNVP: Glow, autoregressive, spline and continuous flows

**Glow** (Kingma & Dhariwal 2018) organises an image flow into steps of three bijections:

1. **ActNorm**: per-channel affine $y=s\odot x+b$, *data-dependently initialised* so the first minibatch has zero mean and unit variance per channel (a BatchNorm replacement that is an exact bijection with $\log|\det|=H W\sum_c\log|s_c|$).
2. **Invertible $1\times1$ convolution**: a learned $C\times C$ matrix $W$ applied at every pixel, a generalisation of the fixed channel permutation. $\log|\det|=HW\log|\det W|$. Glow parametrises $W=PL(U+\mathrm{diag}(\mathbf{s}))$ with $P$ a fixed permutation, $L$ unit lower triangular and $U$ strictly upper triangular, so $\log|\det W|=\sum\log|s_i|$ costs $O(C)$.
3. **Affine coupling** with a convolutional $\mathbf{s},\mathbf{t}$ network.

Image flows also use a **squeeze** operation ($C\times H\times W\to4C\times\frac H2\times\frac W2$, `F.pixel_unshuffle`) and a multi-scale architecture that factors out half the channels at each scale.

**Autoregressive flows.** With $z_i=(x_i-\mu_i(\mathbf{x}_{<i}))e^{-\alpha_i(\mathbf{x}_{<i})}$ the Jacobian is triangular with $\log|\det|=-\sum_i\alpha_i$. MAF (Papamakarios et al. 2017) computes all $\mu_i,\alpha_i$ in one pass with a **masked** network (MADE) — fast density, slow ($d$ sequential passes) sampling. IAF (Kingma et al. 2016) is the reverse: fast sampling, slow density. A coupling layer is the special case with two blocks.

**Neural spline flows** (Durkan et al. 2019) replace the affine map by a monotone rational-quadratic spline per coordinate, far more expressive at the same depth.

**Continuous normalizing flows** (Chen et al. 2018; FFJORD, Grathwohl et al. 2019) define $f$ as the solution of an ODE $\dot{\mathbf{x}}=v_\theta(\mathbf{x},t)$; the log-density obeys the instantaneous change of variables $\frac{d}{dt}\log p(\mathbf{x}(t))=-\operatorname{tr}\frac{\partial v}{\partial\mathbf{x}}$, and the trace is estimated without building the Jacobian by **Hutchinson's estimator** $\operatorname{tr}A=\mathbb{E}_{\boldsymbol\epsilon}[\boldsymbol\epsilon^\top A\boldsymbol\epsilon]$ with one vector–Jacobian product. Training CNFs by maximum likelihood requires solving the ODE inside the loss; **flow matching** ([Chapter 20](20-diffusion-flow-matching.md)) trains the same kind of model by simple regression instead.

The code verifies the two computational tricks: the LU-parametrised $1\times1$ convolution's log-determinant, and Hutchinson's trace estimator through `torch.autograd.grad`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class InvConv1x1LU(nn.Module):
    def __init__(self, C):
        super().__init__()
        W0 = torch.linalg.qr(torch.randn(C, C))[0]          # random rotation: a good invertible start
        P, L, U = torch.linalg.lu(W0)
        s = torch.diagonal(U)
        self.register_buffer("P", P)
        self.register_buffer("sign_s", torch.sign(s))
        self.register_buffer("l_mask", torch.tril(torch.ones(C, C), -1))
        self.L = nn.Parameter(L)
        self.U = nn.Parameter(torch.triu(U, 1))
        self.log_s = nn.Parameter(torch.log(s.abs()))
    def weight(self):
        C = self.L.size(0)
        L = self.L * self.l_mask + torch.eye(C)
        U = self.U * self.l_mask.T + torch.diag(self.sign_s * torch.exp(self.log_s))
        return self.P @ L @ U
    def forward(self, x):                                    # x: (B, C, H, W)
        W = self.weight()
        y = F.conv2d(x, W.view(*W.shape, 1, 1))
        logdet = x.shape[2] * x.shape[3] * self.log_s.sum()
        return y, logdet.expand(x.size(0))
    def inverse(self, y):
        W_inv = torch.linalg.inv(self.weight())
        return F.conv2d(y, W_inv.view(*W_inv.shape, 1, 1))

conv = InvConv1x1LU(6)
with torch.no_grad():                                        # pretend we trained it: move away from a rotation
    for p in conv.parameters():
        p.add_(0.3 * torch.randn_like(p))
x = torch.randn(2, 6, 5, 5)
y, logdet = conv(x)
print("inverse error         :", (conv.inverse(y) - x).abs().max().item())
print("logdet via LU (O(C))  :", logdet[0].item())
print("H*W*slogdet(W) (O(C^3)):", 25 * torch.linalg.slogdet(conv.weight()).logabsdet.item())

# Hutchinson trace estimator for the divergence of a vector field v(x)
v = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 5))
x0 = torch.randn(1, 5, requires_grad=True)
out = v(x0)
J = torch.autograd.functional.jacobian(lambda a: v(a), x0).reshape(5, 5)
estimates = []
for _ in range(2000):
    eps = torch.randint(0, 2, (1, 5)).float() * 2 - 1        # Rademacher noise: lower variance than Gaussian
    vjp, = torch.autograd.grad(out, x0, grad_outputs=eps, retain_graph=True)   # eps^T J
    estimates.append((vjp * eps).sum())
est = torch.stack(estimates)
print(f"exact trace {torch.trace(J).item():.4f}   Hutchinson mean {est.mean().item():.4f} "
      f"+- {est.std().item() / len(est) ** 0.5:.4f} (one-sample std {est.std().item():.3f})")
```

What you should see: after the random perturbation the inverse is still exact to `5e-07`, and the $O(C)$ log-determinant `4.467771` equals $HW\cdot\log|\det W|=25\times$ `slogdet` (`4.467770`). For the divergence, the exact trace of the $5\times5$ Jacobian is `-0.4302`; the mean of 2,000 one-vector Hutchinson estimates is `-0.4451 ± 0.0136`, consistent with it within about one standard error, while a *single* estimate has standard deviation `0.608` — the noise a CNF must live with when it uses one probe vector per step.

!!! warning "Pitfalls"
    * Without the LU trick, `torch.linalg.slogdet` on a $C\times C$ matrix is $O(C^3)$ per step and its gradient needs $W^{-1}$, which is unstable when $W$ is near-singular.
    * ActNorm's data-dependent initialisation must run exactly once, on a real minibatch, before training — and must not re-run when you reload a checkpoint (keep an `initialized` buffer).
    * A Hutchinson estimate is unbiased for the trace but the **log-likelihood** it feeds into is estimated with variance; report exact traces at evaluation time in low dimension.

---

## 19.12 Science angle: Boltzmann generators

In statistical physics we often know an **energy** $U(\mathbf{x})$ but no samples: the target is the Boltzmann distribution $p(\mathbf{x})=e^{-U(\mathbf{x})/k_BT}/Z$ with unknown partition function $Z$. Molecular dynamics and MCMC sample it slowly, especially across energy barriers. Noé et al. (2019) proposed **Boltzmann generators**: train a flow $q_\theta$ to match $p$ and then draw independent samples in one pass.

Since we have the energy but no data, we minimise the **reverse KL**, which only needs samples from the flow itself:
$$
\mathrm{KL}(q_\theta\|p)=\mathbb{E}_{\mathbf{x}\sim q_\theta}\big[\log q_\theta(\mathbf{x})+U(\mathbf{x})/k_BT\big]+\log Z.
$$
Here the flow runs latent $\to$ data: $\mathbf{x}=g_\theta(\mathbf{z})$, $\log q_\theta(\mathbf{x})=\log p_Z(\mathbf{z})-\log|\det J_g(\mathbf{z})|$, and the expectation is differentiated with the reparameterization trick, exactly as in the VAE ([Chapter 18](18-autoencoders-vaes.md)). The loss is bounded below by $-\log Z$, so its value at convergence estimates the free energy.

Because $q_\theta$ is not exactly $p$, unbiased averages use **importance weights** $w(\mathbf{x})\propto e^{-U(\mathbf{x})/k_BT}/q_\theta(\mathbf{x})$, and their quality is summarised by the normalised **effective sample size** $\mathrm{ESS}=\frac{(\sum_i w_i)^2}{N\sum_iw_i^2}\in(0,1]$. The same weights give an estimate of $\log Z$, which we check against numerical quadrature for a 2-D double well $U(x_1,x_2)=3(x_1^2-1)^2+\tfrac12x_2^2$ (in units of $k_BT$).

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)

def energy(x, a=3.0):                       # double well along x1, harmonic along x2, in units of kT
    return a * (x[:, 0] ** 2 - 1) ** 2 + 0.5 * x[:, 1] ** 2

class Coupling(nn.Module):                  # latent -> data direction this time
    def __init__(self, mask, h=64):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(2, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, z):
        s, t = self.net(z * self.mask).chunk(2, 1)
        s, t = torch.tanh(s) * (1 - self.mask), t * (1 - self.mask)
        return z * self.mask + (1 - self.mask) * (z * torch.exp(s) + t), s.sum(1)

layers = nn.ModuleList(Coupling(torch.tensor([0., 1.]) if i % 2 == 0 else torch.tensor([1., 0.])) for i in range(8))

def sample(n):
    z = torch.randn(n, 2)
    log_q = -0.5 * (z ** 2).sum(1) - math.log(2 * math.pi)
    for layer in layers:
        z, ld = layer(z)
        log_q = log_q - ld                  # density decreases where the map expands volume
    return z, log_q

# reference log Z by quadrature on a fine grid
g = torch.linspace(-3, 3, 1201)
X, Y = torch.meshgrid(g, g, indexing="ij")
grid = torch.stack([X.flatten(), Y.flatten()], 1)
log_Z = (torch.logsumexp(-energy(grid), 0) + 2 * math.log(g[1] - g[0])).item()

opt = torch.optim.Adam(layers.parameters(), lr=1e-3)
for step in range(1, 1001):
    x, log_q = sample(512)
    loss = (log_q + energy(x)).mean()       # reverse KL minus log Z
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 250 == 0:
        print(f"step {step}: reverse-KL loss = {loss.item():.3f}   (lower bound -log Z = {-log_Z:.3f})")

with torch.no_grad():
    x, log_q = sample(20000)
    log_w = -energy(x) - log_q
    w = torch.softmax(log_w, 0)
    ess = 1.0 / (w ** 2).sum().item() / len(w)
    log_Z_is = (torch.logsumexp(log_w, 0) - math.log(len(w))).item()
    print(f"fraction of flow samples with x1 > 0: {(x[:, 0] > 0).float().mean():.3f}  "
          f"reweighted: {(w * (x[:, 0] > 0)).sum():.3f}  (exact 0.5 by symmetry)")
    print(f"ESS = {ess:.3f}    log Z: quadrature {log_Z:.4f}, importance sampling {log_Z_is:.4f}")
```

What you should see: the reverse-KL loss drops from `-0.958` at step 250 to `-1.023` at step 1000, just above the lower bound $-\log Z=-1.030$ (the gap is the remaining KL divergence). The flow puts `49.1%` of its samples in the right-hand well, reweighting moves this to `0.498` (exact: 0.5), the normalised ESS is `0.959` (the flow is an excellent proposal), and importance sampling gives $\log Z=1.0333$ against `1.0303` from quadrature.

!!! warning "Pitfalls: reverse KL is mode-seeking"
    $\mathrm{KL}(q\|p)$ is huge where $q>0$ and $p\approx0$ but cheap where $q\approx0$ and $p>0$, so the flow is rewarded for covering *one* well perfectly and ignoring the other. Our symmetric zero-initialised flow happened to start on the barrier and split evenly; start it off-centre or raise the barrier and it will often pick one well (Exercise 19.14). Remedies used in practice: combine reverse KL with forward KL on a few MD samples, anneal the temperature, or use the importance weights to detect missing mass (ESS collapses).

---
## 19.13 Worked examples

### Worked example 19.1 — Unit-testing a GAN training step

GAN bugs rarely crash; they make training "a bit worse". The cheapest defence is a test that checks *which parameters receive gradients in which step*. We write the step as a function, run it once on tiny networks, and assert three invariants: (1) after the discriminator step, the generator's parameters are unchanged and have no gradient; (2) after the generator step, the discriminator's parameters are unchanged; (3) the losses are finite. Then we introduce the most common bug — no `detach()` and a single `zero_grad` call in the wrong place — and watch the test catch it.

```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(0)

def make():
    G = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
    D = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    return G, D, torch.optim.SGD(G.parameters(), lr=0.1), torch.optim.SGD(D.parameters(), lr=0.1)

bce = nn.BCEWithLogitsLoss()

def correct_step(G, D, opt_G, opt_D, x, z):
    fake = G(z)
    loss_D = bce(D(x), torch.ones(len(x), 1)) + bce(D(fake.detach()), torch.zeros(len(x), 1))
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()
    snapshot = {"G_grad_after_D": [p.grad for p in G.parameters()]}
    loss_G = bce(D(fake), torch.ones(len(x), 1))
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()
    return snapshot

def buggy_step(G, D, opt_G, opt_D, x, z):
    opt_G.zero_grad()                              # BUG: G's grads are zeroed only once, too early
    fake = G(z)
    loss_D = bce(D(x), torch.ones(len(x), 1)) + bce(D(fake), torch.zeros(len(x), 1))   # BUG: no detach
    opt_D.zero_grad(); loss_D.backward(retain_graph=True); opt_D.step()
    snapshot = {"G_grad_after_D": [None if p.grad is None else p.grad.clone() for p in G.parameters()]}
    loss_G = bce(D(fake), torch.ones(len(x), 1))
    loss_G.backward(); opt_G.step()                # G steps on (grad of L_G) + (grad of L_D)
    return snapshot

torch.manual_seed(0); G0, D0, _, _ = make()
make_state = {"G": copy.deepcopy(G0.state_dict()), "D": copy.deepcopy(D0.state_dict())}

for name, fn in [("correct", correct_step), ("buggy", buggy_step)]:
    torch.manual_seed(0)
    G, D, opt_G, opt_D = make()
    G.load_state_dict(make_state["G"]); D.load_state_dict(make_state["D"])
    x, z = torch.randn(8, 2), torch.randn(8, 4)
    G_before = [p.detach().clone() for p in G.parameters()]
    snap = fn(G, D, opt_G, opt_D, x, z)
    leaked = sum(int(g is not None and g.abs().sum() > 0) for g in snap["G_grad_after_D"])
    moved = sum((p.detach() - q).abs().sum().item() for p, q in zip(G.parameters(), G_before))
    print(f"{name:8s}: G tensors with gradient after the D step = {leaked}/4,  total |dG| = {moved:.4f}")

# what the generator update *should* be: only the gradient of L_G
torch.manual_seed(0)
G, D, opt_G, opt_D = make()
G.load_state_dict(make_state["G"]); D.load_state_dict(make_state["D"])
x, z = torch.randn(8, 2), torch.randn(8, 4)
G_before = [p.detach().clone() for p in G.parameters()]
correct_step(G, D, opt_G, opt_D, x, z)
print("reference total |dG| =", round(sum((p.detach() - q).abs().sum().item() for p, q in zip(G.parameters(), G_before)), 4))
```

What you should see: the correct step leaves **no** gradient on the generator after the discriminator step (`0/4` tensors) and moves the generator by `0.0706` (sum of absolute parameter changes). The buggy step leaves gradients on all 4 generator tensors after the discriminator step, and its generator update (`0.0153`) is not the reference update (`0.0706`): the leaked $\nabla_G L_D$ partly cancels $\nabla_G L_G$, because $L_D$ wants fakes to look fake. Nothing crashes, which is why a test is needed.

The pattern is general: snapshot the state, run one step, compare. In a real project put this in a `pytest` test that runs in under a second, so it guards every refactor of the training loop ([Chapter 31](31-research-engineering.md)).

### Worked example 19.2 — Mode-seeking versus mass-covering, in closed form

Why do GANs with the non-saturating loss and Boltzmann generators trained by reverse KL tend to drop modes, while maximum-likelihood flows tend to over-spread? The cleanest demonstration fits the simplest possible "flow" — an affine map of a standard normal, i.e. a single Gaussian $q=\mathcal{N}(\mu,\sigma^2)$ — to a bimodal target $p=\tfrac12\mathcal{N}(-2,0.5^2)+\tfrac12\mathcal{N}(2,0.5^2)$, once by **forward KL** $\mathrm{KL}(p\|q)$ (maximum likelihood on samples from $p$) and once by **reverse KL** $\mathrm{KL}(q\|p)$ (reparameterised samples from $q$, as for a Boltzmann generator).

For forward KL the answer is known in closed form: maximum likelihood for a Gaussian matches moments, so $\mu=0$ and $\sigma^2=\mathrm{Var}_p=0.25+4=4.25$, $\sigma\approx2.06$: one wide Gaussian that covers both modes and puts its peak where $p$ has almost no mass. For reverse KL we optimise numerically from several starting points.

```python
import math
import torch

torch.manual_seed(0)

def log_p(x):                                    # bimodal target
    comp = torch.stack([-0.5 * ((x + 2) / 0.5) ** 2, -0.5 * ((x - 2) / 0.5) ** 2])
    return torch.logsumexp(comp, 0) - math.log(2) - math.log(0.5 * math.sqrt(2 * math.pi))

def sample_p(n):
    return torch.where(torch.rand(n) < 0.5, -2.0, 2.0) + 0.5 * torch.randn(n)

def fit(kind, mu0, steps=1500):
    mu = torch.tensor(mu0, requires_grad=True)
    log_sigma = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([mu, log_sigma], lr=0.02)
    for _ in range(steps):
        sigma = log_sigma.exp()
        if kind == "forward":                    # maximise E_p[log q]
            x = sample_p(512)
            loss = -(-0.5 * ((x - mu) / sigma) ** 2 - log_sigma).mean()
        else:                                    # minimise E_q[log q - log p] via reparameterisation
            eps = torch.randn(512)
            x = mu + sigma * eps
            log_q = -0.5 * eps ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)
            loss = (log_q - log_p(x)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return mu.item(), log_sigma.exp().item()

for kind, mu0 in [("forward", 1.0), ("reverse", 1.0), ("reverse", -1.0), ("reverse", 0.0)]:
    mu, sigma = fit(kind, mu0)
    print(f"{kind:7s} KL from mu0={mu0:+.1f}:  mu={mu:+.3f}  sigma={sigma:.3f}")
print("closed-form forward-KL optimum: mu=0, sigma=", round(math.sqrt(0.25 + 4), 3))
```

What you should see: forward KL from $\mu_0=1$ ends at $\mu=-0.015$, $\sigma=2.063$ — the closed-form moment-matching answer ($\sigma=2.062$). Reverse KL from $\mu_0=+1$ locks onto the right mode ($\mu=2.004$, $\sigma=0.506$) and from $\mu_0=-1$ onto the left one ($\mu=-1.989$, $\sigma=0.495$): each run reproduces one component almost exactly and ignores the other. Started exactly on the symmetry axis ($\mu_0=0$), reverse KL stalls at a wide compromise ($\mu=0.036$, $\sigma=1.768$): that symmetric point is a saddle, and a slight push either way sends the fit into one mode.

The lesson transfers directly. The non-saturating GAN objective behaves like a reverse-KL-type divergence (Section 19.2 note), so a generator under pressure sacrifices modes rather than producing samples in the gaps; a maximum-likelihood flow does the opposite and produces some samples between modes. Neither is "wrong" — they are different trade-offs between precision and recall, the two numbers of Section 19.7.

### Worked example 19.3 — A flow as a density model for thermal phase space

A physics data set: positions and momenta $(x,p)$ of a particle in the quartic double well $U(x)=x^4-2x^2$ at temperature $k_BT=0.5$, $m=1$. The exact Boltzmann density factorises, $\rho(x,p)\propto e^{-U(x)/k_BT}e^{-p^2/2k_BT}$, so we can draw exact samples (inverse CDF on a fine grid for $x$, Gaussian for $p$) and we know the exact log-density including its normalisation (by quadrature). We train a RealNVP by maximum likelihood on 4,000 samples and compare its log-density with the truth on fresh points.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
kT = 0.5
U = lambda x: x ** 4 - 2 * x ** 2

# exact sampler for x by inverse CDF on a grid, and the exact normaliser
grid = torch.linspace(-2.5, 2.5, 20001, dtype=torch.float64)
w = torch.exp(-U(grid) / kT)
dxg = grid[1] - grid[0]
Zx = (w * dxg).sum()
cdf = torch.cumsum(w, 0) / w.sum()

def sample_phase_space(n):
    x = grid[torch.searchsorted(cdf, torch.rand(n, dtype=torch.float64)).clamp(max=len(grid) - 1)]
    x = x + dxg * (torch.rand(n, dtype=torch.float64) - 0.5)   # jitter within a grid cell
    p = math.sqrt(kT) * torch.randn(n, dtype=torch.float64)
    return torch.stack([x, p], 1).float()

def true_log_density(xp):
    x, p = xp[:, 0].double(), xp[:, 1].double()
    return (-U(x) / kT - torch.log(Zx) - p ** 2 / (2 * kT) - 0.5 * math.log(2 * math.pi * kT)).float()

class Coupling(nn.Module):
    def __init__(self, mask, h=48):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(2, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 4))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, x):
        s, t = self.net(x * self.mask).chunk(2, 1)
        s, t = 2 * torch.tanh(s / 2) * (1 - self.mask), t * (1 - self.mask)
        return x * self.mask + (1 - self.mask) * (x * torch.exp(s) + t), s.sum(1)

layers = nn.ModuleList(Coupling(torch.tensor([1., 0.]) if i % 2 else torch.tensor([0., 1.])) for i in range(6))

def log_prob(x):
    ld = torch.zeros(len(x))
    for layer in layers:
        x, d = layer(x)
        ld = ld + d
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi) + ld

train, test = sample_phase_space(4000), sample_phase_space(2000)
opt = torch.optim.Adam(layers.parameters(), lr=3e-3)
for epoch in range(1, 41):
    for idx in torch.randperm(4000).split(256):
        loss = -log_prob(train[idx]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 10 == 0:
        with torch.no_grad():
            print(f"epoch {epoch}: test NLL flow = {-log_prob(test).mean():.4f}   "
                  f"exact (entropy) = {-true_log_density(test).mean():.4f}")
with torch.no_grad():
    lp, lt = log_prob(test), true_log_density(test)
    print(f"mean |log q - log p| on test points = {(lp - lt).abs().mean():.3f}, "
          f"correlation = {torch.corrcoef(torch.stack([lp, lt]))[0, 1]:.4f}")
    probes = torch.tensor([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    print("log q at well/barrier/well:", [round(v, 2) for v in log_prob(probes).tolist()],
          " exact:", [round(v, 2) for v in true_log_density(probes).tolist()])
```

What you should see: the test NLL falls from `2.4230` (epoch 10) to `2.0174` (epoch 40), against the exact entropy `1.9596`, so the remaining KL divergence is about 0.06 nats. On test points the learned and exact log-densities have mean absolute difference `0.222` and correlation `0.9529`. At the probes the flow gives `[-0.98, -2.92, -0.84]` against the exact `[-0.92, -2.92, -0.92]`: right at the barrier top, slightly off and asymmetric in the wells (more training removes this).

Three things to notice. First, the exact test NLL equals the **differential entropy** of the Boltzmann distribution, so the gap between the two printed columns is the KL divergence from the true density to the flow — a number no GAN can give. Second, the error is concentrated where data are rare (the barrier at $x=0$): the flow is trained by forward KL, which only constrains it where samples are. Third, the same trained flow can be used as an importance-sampling proposal (Section 19.12) — swap the roles of data and energy and you have a Boltzmann generator with a forward-KL warm start, which is exactly the training recipe of Noé et al. (2019).

---

## 19.14 Exercises with full solutions

**Exercise 19.1 (★).** For $p_{\text{data}}=\mathcal{N}(0,1)$ and $p_g=\mathcal{N}(1,1)$, show that the optimal discriminator is a logistic function of $x$, $D^*(x)=\sigma(a x+b)$, find $a$ and $b$, and verify numerically.

<details markdown="1"><summary>Solution</summary>

$D^*=p_{\text{data}}/(p_{\text{data}}+p_g)=1/(1+p_g/p_{\text{data}})=\sigma(\log p_{\text{data}}-\log p_g)$. The log-ratio is $-\tfrac12x^2+\tfrac12(x-1)^2=-x+\tfrac12$, so $a=-1$, $b=\tfrac12$: the optimal logit is the **log density ratio**. This is why a discriminator is also a density-ratio estimator.

```python
import torch

x = torch.linspace(-3, 3, 7)
p_data = torch.exp(-0.5 * x ** 2)
p_g = torch.exp(-0.5 * (x - 1) ** 2)                      # common constants cancel in the ratio
D_star = p_data / (p_data + p_g)
print(torch.allclose(D_star, torch.sigmoid(-x + 0.5)))
print(D_star.numpy().round(4))
```

Line by line: we evaluate both unnormalised densities on a grid (the $1/\sqrt{2\pi}$ cancels), form the optimal discriminator, and compare with $\sigma(-x+\tfrac12)$. It prints `True` and the values `[0.9707 0.9241 0.8176 0.6225 0.3775 0.1824 0.0759]`, crossing $0.5$ at $x=\tfrac12$, halfway between the two means.

</details>

**Exercise 19.2 (★).** Show that the non-saturating generator loss can be written in three equivalent ways — `BCEWithLogitsLoss` with target 1, `-F.logsigmoid(logits).mean()`, and `F.softplus(-logits).mean()` — and check that their gradients agree.

<details markdown="1"><summary>Solution</summary>

$-\log\sigma(\ell)=\log(1+e^{-\ell})=\mathrm{softplus}(-\ell)$, and BCE with target 1 is $-\log\sigma(\ell)$.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
logits = torch.randn(6, 1, requires_grad=True)
losses = [F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits)),
          -F.logsigmoid(logits).mean(),
          F.softplus(-logits).mean()]
grads = [torch.autograd.grad(l, logits)[0] for l in losses]
print([round(l.item(), 6) for l in losses])
print(all(torch.allclose(grads[0], g) for g in grads[1:]))
```

The three losses print the same value (`0.672977`) and the gradients agree (`True`). All three are numerically stable; `torch.log(torch.sigmoid(logits))` is the unstable fourth form to avoid (it returns `-inf` for logits below about $-104$ in float32).

</details>

**Exercise 19.3 (★).** Design a DCGAN generator that maps $\mathbf{z}\in\mathbb{R}^{32}$, reshaped to $(32,1,1)$, to a $(3,32,32)$ image using only `ConvTranspose2d` layers. Verify the shape.

<details markdown="1"><summary>Solution</summary>

From $1\times1$, a `ConvTranspose2d(k=4, s=1, p=0)` gives $(1-1)\cdot1+4=4$. Then three `(4, 2, 1)` layers double $4\to8\to16\to32$.

```python
import torch
import torch.nn as nn

G = nn.Sequential(
    nn.ConvTranspose2d(32, 128, 4, 1, 0, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),   # 1 -> 4
    nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),    # 4 -> 8
    nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),     # 8 -> 16
    nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh())                                          # 16 -> 32
z = torch.randn(5, 32, 1, 1)
h = z
for layer in G:
    h = layer(h)
    if isinstance(layer, nn.ConvTranspose2d):
        print(tuple(h.shape))
```

The printed shapes are `(5, 128, 4, 4)`, `(5, 64, 8, 8)`, `(5, 32, 16, 16)`, `(5, 3, 32, 32)`. The convolutions before BatchNorm have `bias=False` because BatchNorm's own shift makes a bias redundant.

</details>

**Exercise 19.4 (★).** Count, by hand, the parameters of `nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False)` and of `nn.Conv2d(32, 64, 4, 2, 1)`, and explain why the weight shapes look "transposed".

<details markdown="1"><summary>Solution</summary>

`ConvTranspose2d(in=64, out=32, k=4)` stores its weight as `(in, out, k, k)=(64, 32, 4, 4)`: $64\cdot32\cdot16=32{,}768$ parameters. `Conv2d(in=32, out=64, k=4)` stores `(out, in, k, k)=(64, 32, 4, 4)`, the **same shape**, plus 64 biases: $32{,}832$. The transposed convolution reuses the convolution's weight layout because it *is* that convolution's adjoint (Section 19.5).

```python
import torch.nn as nn

t = nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False)
c = nn.Conv2d(32, 64, 4, 2, 1)
print(tuple(t.weight.shape), sum(p.numel() for p in t.parameters()))
print(tuple(c.weight.shape), sum(p.numel() for p in c.parameters()))
```

It prints `(64, 32, 4, 4) 32768` and `(64, 32, 4, 4) 32832`.

</details>

**Exercise 19.5 (★★).** Estimate the Wasserstein-1 distance between $\mathcal{N}(0,1)$ and $\mathcal{N}(2,1)$ with a WGAN-GP critic (no generator: both distributions are fixed). The true value is $W_1=2$ (a pure shift). How close does the critic get?

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
f = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
opt = torch.optim.Adam(f.parameters(), lr=2e-3)
for step in range(1, 801):
    a, b = torch.randn(256, 1), torch.randn(256, 1) + 2.0
    eps = torch.rand(256, 1)
    xh = (eps * a + (1 - eps) * b).requires_grad_(True)
    g, = torch.autograd.grad(f(xh).sum(), xh, create_graph=True)
    w_hat = f(b).mean() - f(a).mean()
    loss = -w_hat + 10 * ((g.norm(dim=1) - 1) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    a, b = torch.randn(100_000, 1), torch.randn(100_000, 1) + 2.0
    print(f"critic estimate of W1 = {(f(b).mean() - f(a).mean()).item():.3f} (true 2)")
    xs = torch.linspace(-2, 4, 7).unsqueeze(1)
    print("critic slope between grid points:", ((f(xs[1:]) - f(xs[:-1])).squeeze() / 1.0).numpy().round(3))
```

The loop: draw both samples, form interpolates, compute the input gradient with `create_graph=True`, maximise $\hat W$ minus the penalty. The estimate comes out at `2.205`, *above* the true value 2, and the printed slopes are `1.09`–`1.19` rather than 1. That is not noise but a bias we can compute: for a critic of slope $k$ the objective is $k\,\Delta\mu-\lambda(k-1)^2$ with $\Delta\mu=2$, $\lambda=10$, maximised at $k=1+\Delta\mu/(2\lambda)=1.1$, giving $\hat W=2.2$. The soft penalty trades a little Lipschitz violation for a larger gap; the estimate is a smooth, monotone proxy for $W_1$, not an exact value (increase $\lambda$ and it moves towards 2).

</details>

**Exercise 19.6 (★★).** Implement spectral normalization yourself: power iteration for the largest singular value of a weight matrix, and compare with `torch.linalg.matrix_norm(W, ord=2)` after 1, 3 and 20 iterations.

<details markdown="1"><summary>Solution</summary>

Power iteration alternates $\mathbf{v}\leftarrow W^\top\mathbf{u}/\|W^\top\mathbf{u}\|$ and $\mathbf{u}\leftarrow W\mathbf{v}/\|W\mathbf{v}\|$; then $\hat\sigma=\mathbf{u}^\top W\mathbf{v}$ converges to $\sigma_{\max}$ at a rate set by $\sigma_2/\sigma_1$.

```python
import torch

torch.manual_seed(0)
W = torch.randn(30, 20)
true = torch.linalg.matrix_norm(W, ord=2).item()
u = torch.nn.functional.normalize(torch.randn(30), dim=0)
done = 0
for target in [1, 3, 20]:
    while done < target:
        v = torch.nn.functional.normalize(W.T @ u, dim=0)
        u = torch.nn.functional.normalize(W @ v, dim=0)
        done += 1
    sigma = (u @ W @ v).item()
    print(f"{target:2d} iterations: sigma_hat={sigma:.4f}  true={true:.4f}  "
          f"sigma_max(W/sigma_hat)={torch.linalg.matrix_norm(W / sigma, ord=2).item():.4f}")
```

The estimate approaches the true value from below (power iteration's Rayleigh quotient never exceeds $\sigma_{\max}$), so $W/\hat\sigma$ has spectral norm *above* 1 early on: `7.9036` after one iteration (normalised norm `1.2036`), `9.1737` after three, `9.2654` after twenty, against the true `9.5125`. For a random Gaussian matrix the top two singular values are close, so convergence is slow. PyTorch's implementation does one iteration per training forward and keeps `u` between calls; because $W$ changes slowly during training, the estimate is refined over thousands of steps and becomes accurate.

</details>

**Exercise 19.7 (★★).** Write the hinge discriminator loss and show (a) it is zero once real logits are $\ge1$ and fake logits $\le-1$, and (b) its gradient with respect to such "confident" logits is zero — unlike BCE.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

real = torch.tensor([1.5, 3.0, 0.5], requires_grad=True)
fake = torch.tensor([-2.0, -1.2, 0.0], requires_grad=True)
hinge = F.relu(1 - real).mean() + F.relu(1 + fake).mean()
hinge.backward()
print("hinge loss", round(hinge.item(), 4), "grad real", real.grad.tolist(), "grad fake", fake.grad.tolist())
real.grad = None; fake.grad = None
bce = F.softplus(-real).mean() + F.softplus(fake).mean()
bce.backward()
print("BCE grad real", [round(g, 4) for g in real.grad.tolist()], "BCE grad fake", [round(g, 4) for g in fake.grad.tolist()])
```

Hinge: only the real logit $0.5<1$ and the fake logit $0>-1$ contribute: $\frac{0.5}{3}+\frac{1}{3}=0.5$. The gradient is $-1/3$ for the real logit $0.5$, $+1/3$ for the fake logit $0$, and exactly $0$ for the confident ones. BCE keeps pushing confident logits further (small but non-zero gradients such as $-0.0607$ for logit 1.5), which lets $D$'s logits drift without bound; the hinge acts as a margin that stops that.

</details>

**Exercise 19.8 (★★).** For one-dimensional Gaussians the Fréchet distance reduces to $(\mu_1-\mu_2)^2+(\sigma_1-\sigma_2)^2$. Prove it from the general formula and check the `frechet_distance` function of Section 19.7 on large samples.

<details markdown="1"><summary>Solution</summary>

In 1-D, $\operatorname{tr}(\Sigma_1+\Sigma_2-2(\Sigma_1\Sigma_2)^{1/2})=\sigma_1^2+\sigma_2^2-2\sigma_1\sigma_2=(\sigma_1-\sigma_2)^2$. In $d$ dimensions with each dimension independent this sums over dimensions.

```python
import torch
from scipy import linalg

torch.manual_seed(0)

def frechet_distance(a, b):
    mu1, mu2 = a.mean(0).double(), b.mean(0).double()
    s1, s2 = torch.cov(a.T).double(), torch.cov(b.T).double()
    covmean = linalg.sqrtm((s1 @ s2).numpy()).real
    return ((mu1 - mu2).pow(2).sum() + torch.trace(s1 + s2) - 2 * float(covmean.trace())).item()

a = torch.randn(200_000, 2) * torch.tensor([1.0, 2.0])
b = torch.randn(200_000, 2) * torch.tensor([1.5, 2.0]) + torch.tensor([1.0, 0.0])
print("estimated:", round(frechet_distance(a, b), 4), "  closed form:", (1.0 - 0) ** 2 + (1.0 - 1.5) ** 2)
```

The estimate is `1.2516`, matching the closed form $1^2+0.5^2=1.25$ up to sampling noise (the second dimension contributes nothing because the Gaussians agree there).

</details>

**Exercise 19.9 (★★).** Implement ActNorm for vectors (per-feature scale and bias) with data-dependent initialisation that runs once, an exact inverse and a log-determinant. Verify the log-determinant with a brute-force Jacobian and that a second minibatch does not re-initialise it.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
from torch.autograd.functional import jacobian

torch.manual_seed(0)

class ActNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.register_buffer("initialized", torch.tensor(False))
    def forward(self, x):
        if not self.initialized:
            with torch.no_grad():
                self.bias.copy_(-x.mean(0))
                self.log_scale.copy_(-torch.log(x.std(0) + 1e-6))
                self.initialized.fill_(True)
        y = (x + self.bias) * torch.exp(self.log_scale)
        return y, self.log_scale.sum().expand(x.size(0))
    def inverse(self, y):
        return y * torch.exp(-self.log_scale) - self.bias

layer = ActNorm(3)
x = torch.randn(512, 3) * torch.tensor([5.0, 0.1, 2.0]) + torch.tensor([3.0, -1.0, 0.0])
y, logdet = layer(x)
print("after init: mean", y.mean(0).detach().numpy().round(4), "std", y.std(0).detach().numpy().round(4))
J = jacobian(lambda v: layer(v.unsqueeze(0))[0].squeeze(0), x[0])
print("logdet layer", round(logdet[0].item(), 4), " brute force", round(torch.linalg.slogdet(J).logabsdet.item(), 4))
print("inverse error", (layer.inverse(y) - x).abs().max().item())
y2, _ = layer(torch.randn(512, 3))
print("second batch did not re-initialise: initialized =", bool(layer.initialized), " bias", layer.bias.detach().numpy().round(3))
```

The first batch initialises the layer so its output has mean ≈ 0 and std ≈ 1 per feature; the log-determinant $\sum_i\log s_i$ matches `slogdet` of the diagonal Jacobian; the `initialized` buffer is saved in the `state_dict`, so a reloaded checkpoint will not be re-initialised either. Printed values: after initialisation the output mean is `[0, -0, 0]` and std `[1, 1, 1]`; the log-determinant is `-0.0835` by both methods; the inverse error is `1.9e-06`; and after a second batch `initialized` is still `True` with the bias unchanged at `[-3.148, 0.997, -0.133]` (minus the first batch's means).

</details>

**Exercise 19.10 (★★).** A flow reports a test NLL of $2{,}500$ nats on dequantised $16\times16\times3$ 8-bit images scaled to $[0,1)$. Convert to bits per dimension. What NLL in nats corresponds to 3.0 bpd?

<details markdown="1"><summary>Solution</summary>

$d=768$. The density was computed for data in $[0,1)$; the corresponding discrete-data code length per dimension is $\frac{\text{NLL}}{d\ln2}+\log_2256$.

```python
import math

d = 16 * 16 * 3
nll = 2500.0
bpd = nll / (d * math.log(2)) + 8
print(f"bpd = {bpd:.4f}")
nll_for_3bpd = (3.0 - 8) * d * math.log(2)
print(f"NLL (nats, [0,1) scale) for 3.0 bpd = {nll_for_3bpd:.1f}")
```

It prints `bpd = 12.6963` and `-2661.7`. A *negative* NLL on the $[0,1)$ scale is normal: densities of continuous variables on a small interval exceed 1. An NLL of $+2500$ nats means the model is worse than uniform (8 bpd) — a good sanity check when reading logs.

</details>

**Exercise 19.11 (★★).** Prove that a GAN discriminator trained to optimality gives a density ratio, and use it: train a logistic-regression "discriminator" between samples of $\mathcal{N}(0,1)$ and $\mathcal{N}(1,1)$ and recover the log density ratio $-x+\tfrac12$ from its logit.

<details markdown="1"><summary>Solution</summary>

From Exercise 19.1, the optimal logit is $\log p_{\text{data}}(x)-\log p_g(x)$. A logistic regression with input $x$ is exactly the right model class here.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
clf = nn.Linear(1, 1)
opt = torch.optim.Adam(clf.parameters(), lr=0.05)
bce = nn.BCEWithLogitsLoss()
for _ in range(300):
    a, b = torch.randn(256, 1), torch.randn(256, 1) + 1
    loss = bce(clf(a), torch.ones(256, 1)) + bce(clf(b), torch.zeros(256, 1))
    opt.zero_grad(); loss.backward(); opt.step()
print(f"learned logit: {clf.weight.item():.3f} * x + {clf.bias.item():.3f}   (exact: -1 * x + 0.5)")
```

The learned coefficients come out close to $-1$ and $0.5$: `-1.003 * x + 0.484`. This "classifier-based density ratio estimation" is used far beyond GANs, e.g. for likelihood-free inference in physics (Cranmer et al. 2015).

</details>

**Exercise 19.12 (★★★).** Implement a masked autoregressive affine layer (MAF) for $d=3$: a single MADE-style masked MLP outputs $(\mu_i,\alpha_i)$ that depend only on $x_{<i}$. Verify that the Jacobian of $z=(x-\mu)e^{-\alpha}$ is lower triangular and that the log-determinant is $-\sum_i\alpha_i$; implement the sequential inverse.

<details markdown="1"><summary>Solution</summary>

MADE masks: give input $i$ degree $i$ ($1..d$), hidden unit degree $m_k\in\{1,\dots,d-1\}$; a hidden unit may see inputs with degree $\le m_k$; output $i$ may see hidden units with $m_k<i$. Then output $i$ depends only on inputs $<i$.

```python
import torch
import torch.nn as nn
from torch.autograd.functional import jacobian

torch.manual_seed(0)
d, h = 3, 16

class MaskedLinear(nn.Linear):
    def __init__(self, i, o, mask):
        super().__init__(i, o)
        self.register_buffer("mask", mask)
    def forward(self, x):
        return nn.functional.linear(x, self.weight * self.mask, self.bias)

deg_in = torch.arange(1, d + 1)
deg_h = torch.arange(h) % (d - 1) + 1
m1 = (deg_h[:, None] >= deg_in[None, :]).float()                   # (h, d)
m2 = (deg_in[:, None] > deg_h[None, :]).float()                    # (d, h)
net1, net2 = MaskedLinear(d, h, m1), MaskedLinear(h, 2 * d, torch.cat([m2, m2]))

def mu_alpha(x):
    out = net2(torch.tanh(net1(x)))
    return out[..., :d], torch.tanh(out[..., d:])

def forward(x):                                                   # data -> latent, one pass
    mu, alpha = mu_alpha(x)
    return (x - mu) * torch.exp(-alpha), -alpha.sum(-1)

def inverse(z):                                                   # latent -> data, d sequential passes
    x = torch.zeros_like(z)
    for i in range(d):
        mu, alpha = mu_alpha(x)
        x = x.clone()
        x[..., i] = z[..., i] * torch.exp(alpha[..., i]) + mu[..., i]
    return x

x = torch.randn(4, d)
z, logdet = forward(x)
J = jacobian(lambda v: forward(v.unsqueeze(0))[0].squeeze(0), x[0])
print("Jacobian:\n", J.detach().numpy().round(3))
print("upper triangle is zero:", torch.all(torch.triu(J, 1) == 0).item())
print("logdet", round(logdet[0].item(), 5), " slogdet", round(torch.linalg.slogdet(J).logabsdet.item(), 5))
print("inverse error", (inverse(z) - x).abs().max().item())
```

The masked network makes $\mu_1,\alpha_1$ constants, $\mu_2,\alpha_2$ functions of $x_1$, and $\mu_3,\alpha_3$ functions of $x_1,x_2$. The Jacobian is lower triangular with diagonal $e^{-\alpha_i}$, so its log-determinant is $-\sum\alpha_i$; the inverse must fill in $x_1$, then $x_2$, then $x_3$, re-running the network each time — the reason MAF samples slowly. Printed: a lower-triangular Jacobian with diagonal `1.237, 1.061, 0.978`, `upper triangle is zero: True`, log-determinant `0.24941` from both formulas, and inverse error `1.2e-07`.

</details>

**Exercise 19.13 (★★★).** Implement a one-dimensional **piecewise-linear monotone bijection** of $[0,1]$ with $K$ learnable bins (the building block of neural importance sampling, Müller et al. 2019): the density on bin $k$ is constant, $q_k=\mathrm{softmax}(\mathbf{w})_k\cdot K$, and the map is its CDF. Implement forward, inverse and log-derivative, and check them.

<details markdown="1"><summary>Solution</summary>

With equal-width bins of width $1/K$ and bin probabilities $\pi_k$, the CDF is $F(x)=\sum_{j<b}\pi_j+\pi_b\,(Kx-b)$ for $x$ in bin $b=\lfloor Kx\rfloor$, and $F'(x)=K\pi_b$.

```python
import torch

torch.manual_seed(0)
K = 5
w = torch.randn(K, requires_grad=True)

def forward(x):
    pi = torch.softmax(w, 0)
    cum = torch.cat([torch.zeros(1), torch.cumsum(pi, 0)])
    b = torch.clamp((x * K).long(), max=K - 1)
    y = cum[b] + pi[b] * (x * K - b)
    return y, torch.log(K * pi[b])

def inverse(y):
    pi = torch.softmax(w, 0)
    cum = torch.cat([torch.zeros(1), torch.cumsum(pi, 0)])
    b = torch.clamp(torch.searchsorted(cum[1:].detach(), y, right=True), max=K - 1)
    return (b + (y - cum[b]) / pi[b]) / K

x = torch.rand(6)
y, logd = forward(x)
print("inverse error:", (inverse(y) - x).abs().max().item())
xr = x.clone().requires_grad_(True)
dy, = torch.autograd.grad(forward(xr)[0].sum(), xr)
print("log dF/dx autograd :", torch.log(dy).detach().numpy().round(4))
print("log dF/dx formula  :", logd.detach().numpy().round(4))
print("F(0), F(1):", forward(torch.tensor([0.0, 1.0 - 1e-7]))[0].detach().numpy().round(5))
```

The inverse uses `torch.searchsorted` on the cumulative bin edges to find each $y$'s bin, then inverts the linear piece. The autograd derivative and the formula agree, and $F$ maps $[0,1]$ onto $[0,1]$. Gradients flow into `w` from both the value and the log-derivative, so a network can output `w` conditioned on other coordinates exactly as in a coupling layer. Printed: inverse error `3.6e-07`; the two log-derivative rows are identical (`[1.1181 1.1181 -0.7163 -2.6017 0.1456 -1.5074]`, constant within a bin, which is why two values repeat); and `F(0), F(1) = [0. 1.]`.

</details>

**Exercise 19.14 (★★★).** Demonstrate the mode-seeking behaviour of reverse KL for a Boltzmann generator: fit an affine flow $\mathbf{x}=\boldsymbol\mu+\mathrm{diag}(e^{\boldsymbol\ell})\mathbf{z}$ by reverse KL to the double well of Section 19.12 with a high barrier ($a=8$), starting from $\mu_1=+0.5$, $\sigma_1=0.3$. Report which well it chooses, the ESS, and what importance reweighting can and cannot fix.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
energy = lambda x, a=8.0: a * (x[:, 0] ** 2 - 1) ** 2 + 0.5 * x[:, 1] ** 2
mu = torch.tensor([0.5, 0.0], requires_grad=True)          # start slightly to the right of the barrier
log_s = torch.tensor([math.log(0.3), 0.0], requires_grad=True)
opt = torch.optim.Adam([mu, log_s], lr=0.01)
for _ in range(1500):
    z = torch.randn(512, 2)
    x = mu + torch.exp(log_s) * z
    log_q = -0.5 * (z ** 2).sum(1) - log_s.sum() - math.log(2 * math.pi)
    loss = (log_q + energy(x)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    z = torch.randn(100_000, 2)
    x = mu + torch.exp(log_s) * z
    log_q = -0.5 * (z ** 2).sum(1) - log_s.sum() - math.log(2 * math.pi)
    w = torch.softmax(-energy(x) - log_q, 0)
    print("mu =", mu.numpy().round(3), " sigma =", torch.exp(log_s).numpy().round(3))
    print(f"fraction with x1>0: {(x[:, 0] > 0).float().mean():.4f}   reweighted: {(w * (x[:, 0] > 0)).sum():.4f}"
          f"   ESS = {1 / (w ** 2).sum().item() / len(w):.3f}")
```

The flow settles in the right-hand well (it started there) with a narrow $\sigma_1$ and the correct $\sigma_2\approx1$. The ESS is high, because *within* the covered well the proposal is good — so the ESS gives **no warning** about the missing well, and reweighting cannot recover mass that is never sampled: the reweighted fraction stays near 1 instead of the true 0.5. Printed: `mu = [0.979 0.021]`, `sigma = [0.128 1.003]`, fraction with $x_1>0$ equal to `1.0000` both before and after reweighting, and `ESS = 0.924`. This is the central practical danger of Boltzmann generators; mixing in forward-KL training on a few known configurations from each state is the standard cure.

</details>

**Exercise 19.15 (★★★).** Check, in float64 with finite differences, that the gradient of the WGAN-GP penalty with respect to the critic's parameters computed by `loss.backward()` (through `create_graph=True`) is correct. Then show what happens with `create_graph=False`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
critic = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)).double()
real, fake = torch.randn(16, 2, dtype=torch.float64), torch.randn(16, 2, dtype=torch.float64) + 1
eps = torch.rand(16, 1, dtype=torch.float64)

def gp(create_graph=True):
    xh = (eps * real + (1 - eps) * fake).requires_grad_(True)
    g, = torch.autograd.grad(critic(xh).sum(), xh, create_graph=create_graph)
    return ((g.norm(dim=1) - 1) ** 2).mean()

critic.zero_grad()
gp().backward()
W = critic[0].weight
analytic = W.grad[0, 0].item()
h = 1e-6
with torch.no_grad():
    W[0, 0] += h
up = gp().item()                       # gp itself needs autograd, so it runs outside no_grad
with torch.no_grad():
    W[0, 0] -= 2 * h
down = gp().item()
with torch.no_grad():
    W[0, 0] += h
print(f"backward through create_graph: {analytic:.8f}   finite difference: {(up - down) / (2 * h):.8f}")
try:
    critic.zero_grad()
    gp(create_graph=False).backward()
except RuntimeError as e:
    print("create_graph=False ->", type(e).__name__, ":", str(e).split(".")[0])
```

With `create_graph=True` the analytic and finite-difference derivatives agree to about eight digits. With `create_graph=False` the returned input-gradient has no graph, so the penalty does not depend on any parameter and `backward()` raises "element 0 of tensors does not require grad". (If the penalty is *added* to a loss that does have a graph, no error is raised and the penalty is silently ignored — the more dangerous version of this bug.) Printed: `-0.02743549` from backward and `-0.02743549` from finite differences, then `RuntimeError : element 0 of tensors does not require grad and does not have a grad_fn`.

</details>

---

## 19.15 Projects

!!! example "Project 19.1 — A StyleGAN-lite on synthetic textures"
    Build a generator with a **mapping network** ($\mathbf{z}\to\mathbf{w}$, 4 layers), **modulated convolutions** (per-sample scaling of conv weights by an affine function of $\mathbf{w}$, followed by demodulation), constant $4\times4$ input, and per-pixel noise inputs. Train with the non-saturating loss, lazy $R_1$, and an EMA generator on procedurally generated $32\times32$ textures (stripes with random orientation and frequency, checkerboards, blobs). Deliverables: an ablation table (with and without each component) using precision/recall on hand-crafted features (dominant frequency, orientation, mean intensity), and latent-space interpolations in $\mathcal{Z}$ vs $\mathcal{W}$.

!!! example "Project 19.2 — Boltzmann generator for the Müller–Brown potential (science)"
    The Müller–Brown potential is a standard 2-D model of a chemical reaction with three minima. (1) Generate reference samples with a long Metropolis or Langevin run and estimate free-energy differences between basins. (2) Train a RealNVP or spline flow by (a) reverse KL only, (b) forward KL on 1,000 MD samples only, (c) a weighted combination. (3) Report basin populations with and without importance reweighting, the ESS, and $\Delta F$ estimates with bootstrap error bars, at several temperatures. Which training objective gives unbiased free energies at the lowest cost in energy evaluations?

!!! example "Project 19.3 — Flows for detector-style fast simulation (science)"
    In particle and materials physics, expensive simulators are replaced by conditional generative surrogates. Write a cheap "simulator" that maps a parameter $\theta$ (e.g. incident energy) to a 5-D response vector with correlated, non-Gaussian noise. Train (a) a conditional RealNVP (condition the $\mathbf{s},\mathbf{t}$ networks on $\theta$) and (b) a conditional WGAN-GP, and compare marginals, correlations and a classifier two-sample test (train a classifier to separate surrogate from simulator; AUC near 0.5 is good). Discuss which model is better at the tails, and why the flow's exact likelihood helps in downstream inference.

!!! example "Project 19.4 — A small benchmark of GAN objectives"
    On ring-8, ring-25 (a $5\times5$ grid) and spirals, compare the minimax, non-saturating, least-squares, hinge, WGAN-GP and $R_1$-regularised objectives across 10 seeds each. Report mode coverage, high-quality fraction, precision/recall and wall-clock time, with mean ± standard error and a significance test between the top two ([Chapter 31](31-research-engineering.md)). Which conclusions survive the seed variance?

---

## 19.16 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Convergence guarantees for GAN training beyond local analysis | Game-theoretic optimisation (extragradient, optimistic methods, consensus), Lyapunov analysis of regularised dynamics | NeurIPS, ICML, COLT |
| GANs that scale like diffusion models for text-to-image | Large conditional GANs (GigaGAN), adversarial distillation of diffusion models into one-step generators | CVPR, ICCV, NeurIPS |
| Flows that are expressive yet stable in high dimension | Transformer-based autoregressive flows (TarFlow), free-form flows, spline couplings with learned permutations | ICML, NeurIPS, ICLR |
| Unbiased sampling of many-body systems with flows | Equivariant flows, annealed importance sampling with flows, flows + MCMC hybrids, lattice field theory flows | PRL, PRX, Nature Machine Intelligence, NeurIPS |
| Reliable evaluation of generative models | Feature-space choice (DINOv2 vs Inception), precision/recall/density/coverage, memorization tests, human-aligned metrics | NeurIPS Datasets & Benchmarks, ICLR |

---

## 19.17 Summary

* A **GAN** trains a generator against a discriminator; with an optimal discriminator the minimax objective is $-\log4+2\,\mathrm{JS}$, and the optimal logit is the log density ratio.
* Use the **non-saturating** generator loss, raw logits with `BCEWithLogitsLoss`, two optimizers, `detach()` in the discriminator step, and $\beta_1\le0.5$.
* GAN training is a **game**: simultaneous gradient steps rotate around (or spiral away from) the equilibrium. Damping via **gradient penalties** ($R_1$, WGAN-GP) and **spectral normalization** stabilises it; mode collapse is diagnosed with coverage/recall metrics, not losses.
* **DCGAN** rules: strided (transposed) convolutions, BatchNorm, ReLU/LeakyReLU, Tanh output, $\mathcal{N}(0,0.02^2)$ init; `ConvTranspose2d(4,2,1)` doubles the resolution.
* **Wasserstein** critics give a meaningful progress signal; gradient penalties need `autograd.grad(..., create_graph=True)`.
* **Evaluation:** FID compares Gaussian fits of features and misses some failures; precision measures quality, recall measures coverage; unbiased MMD is a proper two-sample statistic.
* **Normalizing flows** use invertible maps with tractable log-determinants; **affine coupling** layers have free inverses and triangular Jacobians; train by maximum likelihood and report NLL or bits per dimension.
* Glow (ActNorm, LU-parametrised $1\times1$ convolutions), MAF/IAF, spline flows and continuous flows extend the toolbox; continuous flows lead to flow matching in [Chapter 20](20-diffusion-flow-matching.md).
* **Boltzmann generators** train flows by reverse KL against an energy and correct the bias with importance weights; beware of reverse KL's mode-seeking.

**Quiz:** [100 questions on this chapter](../quizzes/19-gans-flows-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.ConvTranspose2d`, `torch.nn.utils.parametrizations.spectral_norm`, `torch.autograd.grad`, `torch.optim.swa_utils.AveragedModel` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html); the official DCGAN tutorial at [pytorch.org/tutorials](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html).
* I. Goodfellow et al., "Generative Adversarial Nets", NeurIPS 2014.
* A. Radford, L. Metz, S. Chintala, "Unsupervised Representation Learning with Deep Convolutional GANs", ICLR 2016.
* M. Arjovsky, S. Chintala, L. Bottou, "Wasserstein GAN", ICML 2017; I. Gulrajani et al., "Improved Training of Wasserstein GANs", NeurIPS 2017.
* L. Mescheder, A. Geiger, S. Nowozin, "Which Training Methods for GANs do actually Converge?", ICML 2018.
* T. Miyato et al., "Spectral Normalization for Generative Adversarial Networks", ICLR 2018.
* M. Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (FID, TTUR), NeurIPS 2017; T. Kynkäänniemi et al., "Improved Precision and Recall Metric for Assessing Generative Models", NeurIPS 2019.
* T. Karras et al., "A Style-Based Generator Architecture for GANs" (2019) and "Analyzing and Improving the Image Quality of StyleGAN" (2020).
* L. Dinh, D. Krueger, Y. Bengio, "NICE" (2015); L. Dinh, J. Sohl-Dickstein, S. Bengio, "Density estimation using Real NVP", ICLR 2017; D. Kingma, P. Dhariwal, "Glow", NeurIPS 2018.
* G. Papamakarios et al., "Normalizing Flows for Probabilistic Modeling and Inference", JMLR 2021 (the standard review).
* C. Durkan et al., "Neural Spline Flows", NeurIPS 2019; W. Grathwohl et al., "FFJORD", ICLR 2019.
* F. Noé, S. Olsson, J. Köhler, H. Wu, "Boltzmann generators: Sampling equilibrium states of many-body systems with deep learning", Science 2019.
