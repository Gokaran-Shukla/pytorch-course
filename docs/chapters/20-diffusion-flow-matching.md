# Chapter 20 — Diffusion models and flow matching

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Write the forward (noising) process of a diffusion model in closed form, compare noise schedules through $\bar\alpha_t$ and the signal-to-noise ratio, and derive the Gaussian posterior $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)$.
    2. Derive the DDPM training objective from the ELBO, convert between $\boldsymbol\epsilon$-, $\mathbf{x}_0$- and $\mathbf{v}$-prediction, and implement DDPM training and ancestral sampling in PyTorch.
    3. Explain score matching, denoising score matching, Tweedie's formula and Langevin dynamics, and the identity $\boldsymbol\epsilon=-\sigma_t\nabla\log p_t$ that links them to DDPM.
    4. Use the SDE view (forward SDE, reverse SDE, probability-flow ODE) and implement DDPM, DDIM, Euler and Heun samplers, measuring their discretisation error against an exact denoiser.
    5. Implement classifier-free guidance (label dropout, null token, guidance scale) and quantify its fidelity–diversity trade-off.
    6. Implement conditional flow matching and rectified flow with reflow, and explain why straighter paths allow fewer sampling steps.
    7. Build a small time-conditioned U-Net for images, and use a diffusion prior to solve a linear inverse problem.

**Prerequisites:** [Chapter 5](05-autograd-advanced.md) (autograd), [Chapter 8](08-losses-optimizers.md), [Chapter 11](11-init-norm-regularization.md) (normalization, EMA), [Chapter 13](13-cnns.md) (convolutions), [Chapter 18](18-autoencoders-vaes.md) (ELBO, reparameterization) and [Chapter 19](19-gans-flows.md) (generative-model evaluation, normalizing flows).

---

## 20.1 The idea: destroy structure slowly, learn to undo it

GANs ([Chapter 19](19-gans-flows.md)) learn a one-shot map from noise to data through an unstable game; flows learn an invertible map but are constrained by invertibility. **Diffusion models** (Sohl-Dickstein et al. 2015; Ho et al. 2020; Song et al. 2021) take another route: define a fixed process that *gradually* turns data into Gaussian noise, and train a network to reverse each small step. Each reverse step is a simple regression problem, so training is as stable as supervised learning, and the price is paid at sampling time (many network evaluations).

**The forward process.** Choose a variance schedule $\beta_1,\dots,\beta_T\in(0,1)$ and define a Markov chain
$$
q(\mathbf{x}_t\mid\mathbf{x}_{t-1})=\mathcal{N}\big(\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\,\beta_tI\big).
$$
With $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{s=1}^t\alpha_s$, composing Gaussians gives the **closed form**
$$
q(\mathbf{x}_t\mid\mathbf{x}_0)=\mathcal{N}\big(\sqrt{\bar\alpha_t}\,\mathbf{x}_0,\,(1-\bar\alpha_t)I\big)\quad\Longleftrightarrow\quad \mathbf{x}_t=\sqrt{\bar\alpha_t}\,\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,\ \ \boldsymbol\epsilon\sim\mathcal{N}(0,I).
$$
*Proof by induction:* if $\mathbf{x}_{t-1}=\sqrt{\bar\alpha_{t-1}}\mathbf{x}_0+\sqrt{1-\bar\alpha_{t-1}}\boldsymbol\epsilon'$, then $\mathbf{x}_t=\sqrt{\alpha_t}\mathbf{x}_{t-1}+\sqrt{\beta_t}\boldsymbol\epsilon''=\sqrt{\bar\alpha_t}\mathbf{x}_0+\big(\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\boldsymbol\epsilon'+\sqrt{\beta_t}\boldsymbol\epsilon''\big)$, and the bracket is Gaussian with variance $\alpha_t-\bar\alpha_t+1-\alpha_t=1-\bar\alpha_t$. The coefficients satisfy $(\sqrt{\bar\alpha_t})^2+(\sqrt{1-\bar\alpha_t})^2=1$: this is a **variance-preserving** (VP) process — unit-variance data stay unit-variance at every $t$.

Because of the closed form, training never simulates the chain: pick $t$ at random, add the right amount of noise in one line, regress. The schedule matters through $\bar\alpha_t$ alone, best summarised by the **signal-to-noise ratio**
$$
\mathrm{SNR}(t)=\frac{\bar\alpha_t}{1-\bar\alpha_t},
$$
which must decrease from very large ($\mathbf{x}_1\approx\mathbf{x}_0$) to nearly zero ($\mathbf{x}_T\approx$ pure noise). Two common schedules:

* **Linear** (Ho et al. 2020): $\beta_t$ linear from $10^{-4}$ to $0.02$ with $T=1000$.
* **Cosine** (Nichol & Dhariwal 2021): $\bar\alpha_t=f(t)/f(0)$, $f(t)=\cos^2\!\big(\frac{t/T+s}{1+s}\cdot\frac\pi2\big)$, $s=0.008$, with $\beta_t=1-\bar\alpha_t/\bar\alpha_{t-1}$ clipped at $0.999$. It destroys information more evenly in log-SNR, so fewer steps are "wasted" at almost-pure noise.

```python
import math
import torch

torch.manual_seed(0)

def linear_schedule(T, beta_1=1e-4, beta_T=0.02):
    betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    return torch.cumprod(1 - betas, 0)

def cosine_schedule(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0)

T = 1000
for name, abar in [("linear", linear_schedule(T)), ("cosine", cosine_schedule(T))]:
    snr = abar / (1 - abar)
    idx = [0, 249, 499, 749, 999]
    print(f"{name:6s} abar  :", [f"{abar[i].item():.4f}" for i in idx])
    print(f"{name:6s} logSNR:", [f"{torch.log(snr[i]).item():+.2f}" for i in idx])

# Monte Carlo check of the closed form: iterate the chain vs jump directly
abar = linear_schedule(T)
betas = 1 - abar / torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
x0 = torch.full((200_000,), 1.5, dtype=torch.float64)
x = x0.clone()
for t in range(500):
    x = torch.sqrt(1 - betas[t]) * x + torch.sqrt(betas[t]) * torch.randn_like(x)
print(f"after 500 steps: mean {x.mean().item():.4f} (closed form {math.sqrt(abar[499]) * 1.5:.4f}), "
      f"var {x.var().item():.4f} (closed form {1 - abar[499].item():.4f})")
```

What you should see: with $T=1000$ the linear schedule has $\bar\alpha=0.5241$ a quarter of the way in, $0.0786$ at the half-way point and $0.0034$ at three quarters, so the last quarter of the chain (log-SNR from $-5.7$ to $-10.1$) is spent on nearly pure noise. The cosine schedule keeps $\bar\alpha=0.8470$, $0.4938$, $0.1443$ at the same points: its log-SNR passes $0$ exactly in the middle ($-0.02$) and falls roughly linearly in between, which is what "destroying information evenly" means. Both end at $\bar\alpha_T\approx0$ (cosine reaches log-SNR $-19.8$). Iterating the chain 500 times from $x_0=1.5$ gives mean `0.4162` and variance `0.9236` against the closed-form `0.4205` and `0.9214` — agreement within Monte Carlo error for 200,000 samples (standard error of the mean ≈ 0.002).

!!! warning "Pitfalls"
    * **Off-by-one indexing.** Papers index $t=1..T$; Python arrays index $0..T-1$. Pick one convention (here: array index `t` holds $\bar\alpha_{t+1}$) and use it everywhere, including in the sampler.
    * **The final $\bar\alpha_T$ must be tiny.** If $\bar\alpha_T$ is not close to 0, the sampler's starting point $\mathcal{N}(0,I)$ does not match $q(\mathbf{x}_T)$ and samples are biased. Lin et al. (2024) showed common schedules have non-zero terminal SNR, causing brightness bias in images.
    * **Data scale matters.** The process assumes data of roughly unit variance. Standardise (or scale images to $[-1,1]$) before diffusion; a dataset with standard deviation 50 would never be "destroyed".

---

## 20.2 The reverse process and the DDPM objective

**The posterior is Gaussian.** We cannot compute $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$ (it requires the data distribution), but conditioned on $\mathbf{x}_0$ it is tractable by Bayes' rule on Gaussians:
$$
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)=\mathcal{N}\big(\tilde{\boldsymbol\mu}_t(\mathbf{x}_t,\mathbf{x}_0),\tilde\beta_tI\big),\quad
\tilde{\boldsymbol\mu}_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}\mathbf{x}_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\mathbf{x}_t,\quad
\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
$$
**The ELBO.** As for the VAE ([Chapter 18](18-autoencoders-vaes.md)), $-\log p_\theta(\mathbf{x}_0)\le\mathbb{E}_q\big[\sum_{t>1}\mathrm{KL}\big(q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)\,\|\,p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)\big)\big]+\dots$, with a reverse model $p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)=\mathcal{N}(\boldsymbol\mu_\theta(\mathbf{x}_t,t),\sigma_t^2I)$. A KL between Gaussians with equal fixed variances is a scaled squared difference of means, $\frac{1}{2\sigma_t^2}\|\tilde{\boldsymbol\mu}_t-\boldsymbol\mu_\theta\|^2$.

**The $\boldsymbol\epsilon$-parameterization.** Substitute $\mathbf{x}_0=(\mathbf{x}_t-\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon)/\sqrt{\bar\alpha_t}$ into $\tilde{\boldsymbol\mu}_t$:
$$
\tilde{\boldsymbol\mu}_t=\frac{1}{\sqrt{\alpha_t}}\Big(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon\Big).
$$
So we let the network predict the noise, $\boldsymbol\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)\big)$, and each KL term becomes $\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta\|^2$. Ho et al. found that **dropping the weights** works better for sample quality:
$$
L_{\text{simple}}=\mathbb{E}_{t\sim U\{1..T\},\,\mathbf{x}_0,\,\boldsymbol\epsilon}\big\|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta(\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon,\ t)\big\|^2.
$$
**Three equivalent targets.** Given $\mathbf{x}_t$ and $t$, any one of $\boldsymbol\epsilon$, $\mathbf{x}_0$ or the **velocity** $\mathbf{v}=\sqrt{\bar\alpha_t}\boldsymbol\epsilon-\sqrt{1-\bar\alpha_t}\mathbf{x}_0$ (Salimans & Ho 2022) determines the others. They differ in the implied loss weighting over $t$: $\|\hat{\mathbf{x}}_0-\mathbf{x}_0\|^2=\frac{1-\bar\alpha_t}{\bar\alpha_t}\|\hat{\boldsymbol\epsilon}-\boldsymbol\epsilon\|^2=\mathrm{SNR}^{-1}\|\cdot\|^2$, and $\|\hat{\mathbf{v}}-\mathbf{v}\|^2=\frac{1}{\bar\alpha_t}\|\hat{\boldsymbol\epsilon}-\boldsymbol\epsilon\|^2$. $\mathbf{v}$-prediction stays well-conditioned at both ends of the schedule and is the default in many recent models.

The code checks the posterior formula against brute-force Gaussian conditioning (for a fixed $\mathbf{x}_0$, $(\mathbf{x}_{t-1},\mathbf{x}_t)$ is jointly Gaussian) and the conversions between parameterizations.

```python
import torch

torch.manual_seed(0)
T = 50
betas = torch.linspace(1e-3, 0.2, T, dtype=torch.float64)
alphas = 1 - betas
abar = torch.cumprod(alphas, 0)

t = 30                                         # array index: x_t uses abar[t], x_{t-1} uses abar[t-1]
x0, xt = 0.7, -0.4
# formula
coef0 = abar[t - 1].sqrt() * betas[t] / (1 - abar[t])
coeft = alphas[t].sqrt() * (1 - abar[t - 1]) / (1 - abar[t])
mu_formula = coef0 * x0 + coeft * xt
var_formula = (1 - abar[t - 1]) / (1 - abar[t]) * betas[t]
# brute force: joint Gaussian of (x_{t-1}, x_t) given x0, then condition on x_t
m1, v1 = abar[t - 1].sqrt() * x0, 1 - abar[t - 1]          # x_{t-1} | x0
m2 = alphas[t].sqrt() * m1                                  # x_t = sqrt(alpha_t) x_{t-1} + sqrt(beta_t) eps
v2 = alphas[t] * v1 + betas[t]
c12 = alphas[t].sqrt() * v1                                 # Cov(x_{t-1}, x_t)
mu_bf = m1 + c12 / v2 * (xt - m2)
var_bf = v1 - c12 ** 2 / v2
print(f"posterior mean:  formula {mu_formula.item():.6f}   brute force {mu_bf.item():.6f}")
print(f"posterior var :  formula {var_formula.item():.6f}   brute force {var_bf.item():.6f}")

# conversions between eps-, x0- and v-prediction
x0v = torch.randn(4, 2, dtype=torch.float64)
eps = torch.randn(4, 2, dtype=torch.float64)
a, s = abar[t].sqrt(), (1 - abar[t]).sqrt()
x_t = a * x0v + s * eps
v = a * eps - s * x0v
x0_from_eps = (x_t - s * eps) / a
x0_from_v = a * x_t - s * v
eps_from_v = s * x_t + a * v
print("x0 from eps ok:", torch.allclose(x0_from_eps, x0v), "| x0 from v ok:", torch.allclose(x0_from_v, x0v),
      "| eps from v ok:", torch.allclose(eps_from_v, eps))
print(f"SNR at t: {abar[t].item() / (1 - abar[t]).item():.4f};  x0-loss / eps-loss weight = 1/SNR = "
      f"{((1 - abar[t]) / abar[t]).item():.4f}")
```

What you should see: the posterior mean ($-0.327522$) and variance ($0.120159$) from the closed-form expressions agree with brute-force Gaussian conditioning to all printed digits. The conversions between $\boldsymbol\epsilon$, $\mathbf{x}_0$ and $\mathbf{v}$ all print `True`. At this $t$ the SNR is `0.1557`, so an $\mathbf{x}_0$-loss weights this time step $1/\mathrm{SNR}=6.42$ times more than the $\boldsymbol\epsilon$-loss — the parameterization silently changes the weighting over noise levels.

!!! warning "Pitfalls"
    * **Reverse variance.** Two choices of $\sigma_t^2$ are standard, $\beta_t$ (upper bound) and $\tilde\beta_t$ (lower bound); they coincide for large $T$ and differ for few steps. Learned variances (Nichol & Dhariwal 2021) need the full ELBO term, not $L_{\text{simple}}$.
    * **Do not clip $\boldsymbol\epsilon$; clip $\hat{\mathbf{x}}_0$.** For images in $[-1,1]$ a common stabiliser is to compute $\hat{\mathbf{x}}_0$ from $\boldsymbol\epsilon_\theta$, clamp it to $[-1,1]$, and form the posterior mean from it.
    * **$t=0$ edge case.** $\bar\alpha_{t-1}$ for the first step is $1$ by convention; handle it explicitly rather than indexing `abar[-1]` (which in Python silently returns the *last* element).

---

## 20.3 DDPM on two moons: time embedding, training and ancestral sampling

**Conditioning on time.** The same network must denoise at every noise level, so it receives $t$ as input. Scalars are poor inputs for MLPs; we use the transformer's **sinusoidal embedding** ([Chapter 15](15-attention-transformers.md)), $\mathrm{emb}(t)=[\sin(t\omega_1),\dots,\sin(t\omega_{d/2}),\cos(t\omega_1),\dots]$ with geometrically spaced frequencies, often followed by a small MLP. In convolutional networks the embedding is projected and *added* to feature maps or used as a FiLM scale/shift (Section 20.10).

**Ancestral sampling.** Starting from $\mathbf{x}_T\sim\mathcal{N}(0,I)$, for $t=T,\dots,1$:
$$
\mathbf{x}_{t-1}=\frac{1}{\sqrt{\alpha_t}}\Big(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)\Big)+\sigma_t\mathbf{z},\quad\mathbf{z}\sim\mathcal{N}(0,I),
$$
with no noise added at the last step. We evaluate with the unbiased MMD² of [Chapter 19](19-gans-flows.md) against fresh data, and calibrate it with two references: a second sample of real data (should give ≈ 0) and a standard Gaussian (clearly bad).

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
    return (torch.stack([x, y], 1) + noise * torch.randn(n, 2) - torch.tensor([0.5, 0.25])) / 0.5  # ~unit scale

def cosine_abar(T, s=0.008):
    t = torch.arange(T + 1)
    f = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - (f[1:] / f[0]) / (f[:-1] / f[0])).clamp(max=0.999)
    return betas

T = 100
betas = cosine_abar(T)
alphas = 1 - betas
abar = torch.cumprod(alphas, 0)

def time_embedding(t, dim=32, max_period=1000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], 1)

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t):
        return self.net(torch.cat([x, time_embedding(t)], 1))

def mmd2(x, y, bw=0.3):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

net = Denoiser()
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for step in range(1, 3001):
    x0 = moons(256)
    t = torch.randint(0, T, (256,))
    eps = torch.randn_like(x0)
    xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps
    loss = ((net(xt, t) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0:
        print(f"step {step}: loss {loss.item():.4f}")

@torch.no_grad()
def ddpm_sample(n):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        eps_hat = net(x, torch.full((n,), t))
        mean = (x - betas[t] / (1 - abar[t]).sqrt() * eps_hat) / alphas[t].sqrt()
        x = mean + betas[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    return x

ref = moons(2000)
print(f"abar_T = {abar[-1].item():.2e}")
print(f"MMD2  DDPM samples: {mmd2(ddpm_sample(2000), ref):.5f}   fresh data: {mmd2(moons(2000), ref):.5f}   "
      f"N(0,I): {mmd2(torch.randn(2000, 2), ref):.5f}")
```

What you should see: the training loss hovers around $0.44$–$0.47$ (it does not go to zero; see below). The cosine schedule gives $\bar\alpha_T=2.4\times10^{-7}$, so starting the sampler from $\mathcal{N}(0,I)$ is accurate. The MMD² of the 2,000 DDPM samples against fresh data is `0.00462`, an order of magnitude below the Gaussian baseline `0.04768` but above the data-vs-data value `0.00045`: the samples trace both moons with a slightly wider spread. Longer training and an EMA of the weights close most of the remaining gap.

**Why the loss stays high.** At large $t$ the noisy input carries almost no information about $\boldsymbol\epsilon$, so even the optimal denoiser has error close to $1$ per coordinate there; at small $t$ the error is tiny. The average over uniform $t$ therefore plateaus at a value set by the schedule, not by model quality. To monitor training, track the loss **per time-bin**, or better, sample quality (MMD, FID) at a few checkpoints.

!!! warning "Pitfalls"
    * **Integer `t` into a float network.** Passing raw `t` as a feature (values up to 1000) blows up activations; always embed or rescale it.
    * **Forgetting `torch.no_grad()` in the sampler.** Sampling runs $T$ network evaluations; with autograd on, every intermediate activation is stored, and memory grows linearly with $T$.
    * **Using the same noise for training and sampling seeds** is harmless, but sampling with `net.train()` when the network has dropout or BatchNorm is not — call `net.eval()` (or keep such layers out of denoisers).

---

## 20.4 Score matching, Tweedie's formula and Langevin dynamics

**The score.** For a density $p(\mathbf{x})$ the score is $\mathbf{s}(\mathbf{x})=\nabla_{\mathbf{x}}\log p(\mathbf{x})$. It points towards higher density and does **not** depend on the normalising constant, since $\nabla\log(\tilde p/Z)=\nabla\log\tilde p$. If we know the score we can sample with **Langevin dynamics**:
$$
\mathbf{x}_{k+1}=\mathbf{x}_k+\frac{\eta}{2}\mathbf{s}(\mathbf{x}_k)+\sqrt{\eta}\,\mathbf{z}_k,\qquad \mathbf{z}_k\sim\mathcal{N}(0,I),
$$
which samples $p$ as $\eta\to0$, $k\to\infty$.

**Denoising score matching** (Vincent 2011). We cannot regress on the unknown $\nabla\log p_{\text{data}}$, but we can regress on the score of the *noising kernel*: for $\tilde{\mathbf{x}}=\mathbf{x}+\sigma\boldsymbol\epsilon$,
$$
\min_\theta\ \mathbb{E}\big\|\mathbf{s}_\theta(\tilde{\mathbf{x}})-\nabla_{\tilde{\mathbf{x}}}\log q(\tilde{\mathbf{x}}\mid\mathbf{x})\big\|^2,\qquad\nabla_{\tilde{\mathbf{x}}}\log q(\tilde{\mathbf{x}}\mid\mathbf{x})=-\frac{\tilde{\mathbf{x}}-\mathbf{x}}{\sigma^2}=-\frac{\boldsymbol\epsilon}{\sigma},
$$
whose minimiser is the score of the *noised* data distribution, $\mathbf{s}^*(\tilde{\mathbf{x}})=\nabla\log p_\sigma(\tilde{\mathbf{x}})$. For the VP process, $\mathbf{x}_t=\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon$, the same argument gives the key identity
$$
\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t)=-\frac{\mathbb{E}[\boldsymbol\epsilon\mid\mathbf{x}_t]}{\sqrt{1-\bar\alpha_t}}\approx-\frac{\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)}{\sqrt{1-\bar\alpha_t}}.
$$
**A DDPM noise predictor is a scaled score model.** Equivalently, **Tweedie's formula** gives the optimal denoiser: $\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]=\big(\mathbf{x}_t+(1-\bar\alpha_t)\nabla\log p_t(\mathbf{x}_t)\big)/\sqrt{\bar\alpha_t}$.

**An exact test bed.** For a Gaussian-mixture data distribution $p_0=\sum_k\pi_k\mathcal{N}(\boldsymbol\mu_k,s^2I)$, the noised distribution is again a mixture, $p_t=\sum_k\pi_k\mathcal{N}(\sqrt{\bar\alpha_t}\boldsymbol\mu_k,(\bar\alpha_ts^2+1-\bar\alpha_t)I)$, whose score is available in closed form via `torch.func`/autograd of a `logsumexp`. This **exact score** lets us study samplers without any training error — we use it in this and the next two sections.

Song & Ermon (2019) pointed out two failures of plain Langevin dynamics with the clean-data score: in low-density regions the score is poorly estimated, and between separated modes Langevin mixes so slowly that **mode weights come out wrong**. Their fix, **annealed Langevin**, runs Langevin at a sequence of decreasing noise levels using the noised scores — the conceptual ancestor of diffusion sampling. We reproduce the mode-weight failure with an exact score.

```python
import torch

torch.manual_seed(0)
mus = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
log_w = torch.log(torch.tensor([0.8, 0.2]))           # unequal mixture weights
s = 0.3

def log_p(x, var):                                   # log density of the mixture with component variance var
    d = ((x[:, None, :] - mus[None]) ** 2).sum(-1)
    return torch.logsumexp(log_w - 0.5 * d / var - torch.log(2 * torch.pi * var), 1)

def score(x, var):
    x = x.detach().requires_grad_(True)
    g, = torch.autograd.grad(log_p(x, torch.tensor(var)).sum(), x)
    return g

def langevin(x, var, steps, eta):
    for _ in range(steps):
        x = x + 0.5 * eta * score(x, var) + eta ** 0.5 * torch.randn_like(x)
    return x

x_init = torch.randn(2000, 2) * 3                    # broad start covering both modes
plain = langevin(x_init.clone(), s ** 2, steps=600, eta=0.01)
annealed = x_init.clone()
for sigma in torch.logspace(0.5, -0.5, 10):          # noise levels from ~3.16 down to ~0.32
    var = s ** 2 + sigma.item() ** 2                 # score of data convolved with N(0, sigma^2)
    annealed = langevin(annealed, var, steps=60, eta=0.01 * var / s ** 2)
annealed = langevin(annealed, s ** 2, steps=60, eta=0.01)
print(f"true weight of left mode: 0.800")
print(f"plain Langevin   : left fraction {(plain[:, 0] < 0).float().mean():.3f}")
print(f"annealed Langevin: left fraction {(annealed[:, 0] < 0).float().mean():.3f}")
x_check = torch.tensor([[1.0, 0.5]])
v = torch.tensor(s ** 2)
fd = torch.tensor([(log_p(x_check + torch.tensor([[1e-3, 0]]), v) - log_p(x_check - torch.tensor([[1e-3, 0]]), v)).item() / 2e-3])
print("autograd score at (1, 0.5):", score(x_check, s ** 2).numpy().round(4), " finite-diff x-component:", fd.numpy().round(4))
```

What you should see: with mixture weights $0.8/0.2$, plain Langevin with the clean score ends with only `0.527` of the samples in the left mode: the chain started from a broad cloud, each particle fell into the nearer mode, and 600 steps are far too few to hop the barrier, so the initial split (about half and half) is frozen in. Annealed Langevin gets `0.775`, close to the true `0.800`, because at large noise levels the two modes merge into one broad bump whose score *does* reflect the weights. The autograd score at $(1,0.5)$ is $(11.11,-5.56)$, i.e. $-(\mathbf{x}-\boldsymbol\mu_2)/s^2$ for the nearby right-hand mode, and the finite-difference check agrees (`11.1108`).

!!! warning "Pitfalls"
    * **Scores of normalised vs unnormalised densities are identical** — useful, but it also means a score model cannot tell you the relative weights of separated modes unless something connects them (noise does).
    * **Step size scaling.** Langevin with step $\eta$ is stable only if $\eta$ is small relative to the local variance; in annealed Langevin scale $\eta\propto\sigma^2$, as above.
    * **Sign conventions.** $\boldsymbol\epsilon_\theta$ points *away* from the data (it is the noise that was added), the score points *towards* it: $\mathbf{s}=-\boldsymbol\epsilon/\sqrt{1-\bar\alpha_t}$. Mixing them up makes a sampler run backwards and explode.

---
## 20.5 The SDE view: reverse-time SDE and the probability-flow ODE

Song et al. (2021) took $T\to\infty$. With a continuous time $t\in[0,1]$ and a rate $\beta(t)$, the VP forward process becomes the stochastic differential equation
$$
d\mathbf{x}=-\tfrac12\beta(t)\,\mathbf{x}\,dt+\sqrt{\beta(t)}\,d\mathbf{W},\qquad \bar\alpha(t)=\exp\Big(-\int_0^t\beta(s)\,ds\Big),
$$
whose marginals are exactly $\mathcal{N}(\sqrt{\bar\alpha(t)}\mathbf{x}_0,(1-\bar\alpha(t))I)$ — the continuous version of Section 20.1 (the usual choice is $\beta(t)$ linear from $0.1$ to $20$). The **variance-exploding** (VE) alternative $d\mathbf{x}=\sqrt{d\sigma^2(t)/dt}\,d\mathbf{W}$ just adds noise, $\mathbf{x}_t=\mathbf{x}_0+\sigma(t)\boldsymbol\epsilon$ (the NCSN and EDM family).

Two facts make this view powerful:

1. **Reverse-time SDE** (Anderson 1982). The time reversal of $d\mathbf{x}=\mathbf{f}(\mathbf{x},t)dt+g(t)d\mathbf{W}$ is
$$
d\mathbf{x}=\big[\mathbf{f}(\mathbf{x},t)-g(t)^2\nabla_{\mathbf{x}}\log p_t(\mathbf{x})\big]dt+g(t)\,d\bar{\mathbf{W}},
$$
run from $t=1$ to $0$. Only the **score** of the noised marginals is unknown — exactly what denoising score matching learns. DDPM's ancestral sampler is a particular discretisation of this SDE.
2. **Probability-flow ODE.** The deterministic ODE
$$
\frac{d\mathbf{x}}{dt}=\mathbf{f}(\mathbf{x},t)-\tfrac12g(t)^2\nabla_{\mathbf{x}}\log p_t(\mathbf{x})
$$
has the **same marginals** $p_t$ as the SDE (it transports probability along the same density path, via the continuity equation). It turns a diffusion model into a continuous normalizing flow ([Chapter 19](19-gans-flows.md)): sampling is deterministic, the map noise ↔ data is invertible (useful for encoding and editing), and exact likelihoods are available through the instantaneous change of variables.

We compare the reverse SDE (Euler–Maruyama) and the probability-flow ODE (Euler and Heun) using the **exact** score of a noised Gaussian mixture, so every error we see is discretisation error. The data are an 8-Gaussian ring of radius 2 with $s=0.1$, and we report MMD² against true samples.

```python
import math
import torch

torch.manual_seed(0)
K, R, S = 8, 2.0, 0.1
ang = torch.arange(K) * 2 * math.pi / K
MU = R * torch.stack([ang.cos(), ang.sin()], 1)

def data(n):
    return MU[torch.randint(0, K, (n,))] + S * torch.randn(n, 2)

beta = lambda t: 0.1 + 19.9 * t                                  # beta(t), t in [0, 1]
abar = lambda t: torch.exp(-(0.1 * t + 0.5 * 19.9 * t ** 2))

def score(x, t):                                                 # exact score of the noised mixture
    a = abar(t)
    var = a * S ** 2 + 1 - a
    diff = x[:, None, :] - a.sqrt() * MU[None]                   # (n, K, 2)
    logits = -(diff ** 2).sum(-1) / (2 * var)
    r = torch.softmax(logits, 1)                                 # responsibilities
    return -(r[..., None] * diff).sum(1) / var

def reverse_sde(n, steps, eps=1e-3):
    x = torch.randn(n, 2)
    ts = torch.linspace(1, eps, steps + 1)
    for i in range(steps):
        t, dt = ts[i], ts[i] - ts[i + 1]                         # dt > 0, we move backwards in time
        b = beta(t)
        x = x + (0.5 * b * x + b * score(x, t)) * dt + (b * dt).sqrt() * torch.randn_like(x)
    return x

def pf_ode(x, steps, t0=1.0, t1=1e-3, heun=False):
    drift = lambda x, t: -0.5 * beta(t) * (x + score(x, t))
    ts = torch.linspace(t0, t1, steps + 1)
    for i in range(steps):
        t, h = ts[i], ts[i + 1] - ts[i]                          # h < 0 going down, > 0 going up
        d1 = drift(x, t)
        if heun:
            x_pred = x + h * d1
            x = x + 0.5 * h * (d1 + drift(x_pred, ts[i + 1]))
        else:
            x = x + h * d1
    return x

def mmd2(x, y, bw=0.2):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

ref = data(2000)
print(f"reference (fresh data): {mmd2(data(2000), ref):.5f}")
for steps in [10, 30, 100, 300]:
    z = torch.randn(2000, 2)
    print(f"steps={steps:3d}  reverse SDE {mmd2(reverse_sde(2000, steps), ref):.5f}   "
          f"PF-ODE Euler {mmd2(pf_ode(z, steps), ref):.5f}   PF-ODE Heun {mmd2(pf_ode(z, steps, heun=True), ref):.5f}")

# the ODE is (numerically) invertible: data -> noise -> data
x0 = data(5)
z = pf_ode(x0, 300, t0=1e-3, t1=1.0, heun=True)
x_back = pf_ode(z, 300, heun=True)
print("encode/decode round-trip error:", (x_back - x0).abs().max().item())
```

What you should see: fresh data scores $-0.00046$, which sets the noise floor of MMD² at 2,000 samples (differences below about $0.001$ are not significant). With 10 steps the reverse SDE is poor (`0.06364`) while the probability-flow ODE is already decent (Euler `0.01110`, Heun `0.00848`); at 30 steps the ODE is at the noise floor (`0.00036`, `0.00014`) and the SDE (`0.00636`) still lags; from 100 steps on all three are indistinguishable from data. The deterministic ODE wins at small step counts because the SDE's injected noise must be averaged out by many small steps. Finally, integrating the ODE forwards (data → noise) and backwards returns the original points to `7e-06`: the map is invertible, as for a flow.

!!! warning "Pitfalls"
    * **Never integrate down to exactly $t=0$.** The score of a nearly clean, thin distribution blows up; stop at a small $\epsilon$ ($10^{-3}$ for VP, $\sigma_{\min}$ for VE).
    * **Signs and directions.** The reverse SDE subtracts $g^2\nabla\log p$ in the drift *and* runs with $dt<0$. Writing the update with a positive step size, as above, avoids double negatives.
    * **ODE vs SDE.** The stochastic sampler can correct earlier errors (noise "forgets" mistakes); the deterministic sampler cannot, but it is smoother and converges with fewer steps when paired with a higher-order solver. Karras et al. (2022) combine both ("churn").

---

## 20.6 DDIM and fast deterministic samplers

**DDIM** (Song, Meng & Ermon 2021) observes that $L_{\text{simple}}$ only depends on the marginals $q(\mathbf{x}_t\mid\mathbf{x}_0)$, not on the Markov chain. Many non-Markovian processes share those marginals; choosing one gives the update, for any earlier time $s<t$ (not necessarily $t-1$):
$$
\hat{\mathbf{x}}_0=\frac{\mathbf{x}_t-\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon_\theta}{\sqrt{\bar\alpha_t}},\qquad
\mathbf{x}_s=\sqrt{\bar\alpha_s}\,\hat{\mathbf{x}}_0+\sqrt{1-\bar\alpha_s-\sigma^2}\,\boldsymbol\epsilon_\theta+\sigma\mathbf{z},\qquad
\sigma=\eta\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}.
$$
* $\eta=1$ with $s=t-1$ recovers DDPM's ancestral sampler (with $\sigma_t^2=\tilde\beta_t$).
* $\eta=0$ is **deterministic**: it is a first-order discretisation of the probability-flow ODE in the variables $(\mathbf{x}/\sqrt{\bar\alpha},\sqrt{1-\bar\alpha}/\sqrt{\bar\alpha})$, which is why it tolerates large jumps.
* The **same trained network** works with any subsequence of time steps — no retraining.

Higher-order solvers designed for this ODE (DPM-Solver, DPM-Solver++, UniPC; Heun in EDM) reach good quality in 10–25 evaluations. The experiment below uses the exact $\boldsymbol\epsilon^*=-\sqrt{1-\bar\alpha_t}\nabla\log p_t$ of the ring with a discrete cosine schedule ($T=1000$) and compares $\eta=1$ and $\eta=0$ on strided subsequences.

```python
import math
import torch

torch.manual_seed(0)
K, R, S = 8, 2.0, 0.1
ang = torch.arange(K) * 2 * math.pi / K
MU = R * torch.stack([ang.cos(), ang.sin()], 1)
data = lambda n: MU[torch.randint(0, K, (n,))] + S * torch.randn(n, 2)

T = 1000
t_ = torch.arange(T + 1, dtype=torch.float64)
f = torch.cos((t_ / T + 0.008) / 1.008 * math.pi / 2) ** 2
abar = (f[1:] / f[0]).clamp(min=1e-12).float()                 # abar[t] for t = 0..T-1

def eps_star(x, t):                                             # exact noise predictor
    a = abar[t]
    var = a * S ** 2 + 1 - a
    diff = x[:, None, :] - a.sqrt() * MU[None]
    r = torch.softmax(-(diff ** 2).sum(-1) / (2 * var), 1)
    score = -(r[..., None] * diff).sum(1) / var
    return -(1 - a).sqrt() * score

def ddim(n, steps, eta):
    ts = torch.linspace(T - 1, 0, steps).round().long()
    x = torch.randn(n, 2)
    for i, t in enumerate(ts):
        e = eps_star(x, t)
        x0_hat = (x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt()
        if i == len(ts) - 1:
            return x0_hat
        s = ts[i + 1]
        sigma = eta * ((1 - abar[s]) / (1 - abar[t]) * (1 - abar[t] / abar[s])).sqrt()
        x = abar[s].sqrt() * x0_hat + (1 - abar[s] - sigma ** 2).sqrt() * e + sigma * torch.randn_like(x)

def mmd2(x, y, bw=0.2):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

ref = data(2000)
print(f"fresh data: {mmd2(data(2000), ref):.5f}")
for steps in [5, 10, 20, 50, 200]:
    print(f"{steps:3d} steps:  DDIM eta=0 {mmd2(ddim(2000, steps, 0.0), ref):.5f}   "
          f"eta=1 (DDPM-like) {mmd2(ddim(2000, steps, 1.0), ref):.5f}")
```

What you should see: with only 5 steps both samplers are visibly off (`0.01456` deterministic, `0.01586` stochastic); at 10 steps DDIM with $\eta=0$ is at `0.00254` and at 20 steps `0.00138`, always slightly better than $\eta=1$ at the same budget; by 50 steps both are within the noise floor of the fresh-data value (`-0.00046`). Since the denoiser is exact, these numbers isolate pure discretisation error: deterministic DDIM converges faster in the number of steps, and the stochastic version needs more steps to average out its noise — the same pattern as the SDE vs ODE comparison above.

!!! warning "Pitfalls"
    * **Strided DDPM is not "DDPM with fewer steps".** Plugging a skipped step into the *ancestral* formula with $\beta_t$ of a single step is wrong; use the DDIM formula with $\eta=1$ (or recompute the effective $\beta$ between the chosen steps).
    * **The final step returns $\hat{\mathbf{x}}_0$**, not another noisy iterate. Forgetting it leaves residual noise of size $\sqrt{1-\bar\alpha_{t_{\min}}}$.
    * **Time grids matter as much as the solver.** Uniform steps in $t$ waste evaluations; EDM's grid (uniform in $\sigma^{1/\rho}$, $\rho=7$) or uniform log-SNR spacing usually does better.

---

## 20.7 Conditioning and guidance

To generate *given* a condition $c$ (a class, a text embedding, a measurement), train $\boldsymbol\epsilon_\theta(\mathbf{x}_t,t,c)$ with the condition as an extra input. Two guidance methods sharpen the conditional distribution at sampling time.

**Classifier guidance** (Dhariwal & Nichol 2021). Bayes' rule for scores: $\nabla\log p_t(\mathbf{x}\mid c)=\nabla\log p_t(\mathbf{x})+\nabla\log p_t(c\mid\mathbf{x})$. Train a classifier on *noisy* inputs and add $w\,\nabla\log p_\phi(c\mid\mathbf{x}_t)$ to the score, which samples from $\propto p_t(\mathbf{x})\,p_t(c\mid\mathbf{x})^{w}$ (a sharpened posterior).

**Classifier-free guidance (CFG)** (Ho & Salimans 2021). Train **one** network both conditionally and unconditionally by replacing $c$ with a learned **null token** $\varnothing$ with probability $p_{\text{uncond}}$ (typically 0.1–0.2). At sampling time combine
$$
\tilde{\boldsymbol\epsilon}=(1+w)\,\boldsymbol\epsilon_\theta(\mathbf{x}_t,t,c)-w\,\boldsymbol\epsilon_\theta(\mathbf{x}_t,t,\varnothing),
$$
which corresponds to the score $\nabla\log p(\mathbf{x}\mid c)+w\,\nabla\log p(c\mid\mathbf{x})$ with an *implicit* classifier. $w=0$ is plain conditional sampling; larger $w$ trades diversity for fidelity. (Some codebases write $\tilde{\boldsymbol\epsilon}=\boldsymbol\epsilon_\varnothing+\gamma(\boldsymbol\epsilon_c-\boldsymbol\epsilon_\varnothing)$ with $\gamma=1+w$; "guidance scale 7.5" in text-to-image tools uses that convention.) Each guided step costs two network evaluations, usually batched together.

Our test case makes the trade-off measurable: two **overlapping** classes, $\mathcal{N}((-1,0),I)$ and $\mathcal{N}((1,0),I)$. Without guidance about 84% of class-0 samples fall on the class's own side ($x_1<0$); guidance should increase that fraction and shrink the spread.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
T = 50
f = torch.cos((torch.arange(T + 1) / T + 0.008) / 1.008 * math.pi / 2) ** 2
betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)

def data(n):
    c = torch.randint(0, 2, (n,))
    return torch.randn(n, 2) + torch.stack([2.0 * c - 1, torch.zeros(n)], 1), c

NULL = 2                                                        # index of the null token

class CondDenoiser(nn.Module):
    def __init__(self, h=96):
        super().__init__()
        self.cls = nn.Embedding(3, 16)                          # classes 0, 1 and the null token
        self.net = nn.Sequential(nn.Linear(2 + 16 + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, 2))
    def forward(self, x, t, c):
        freqs = torch.exp(-math.log(100.0) * torch.arange(8) / 8)
        te = torch.cat([(t[:, None] * freqs).sin(), (t[:, None] * freqs).cos()], 1)
        return self.net(torch.cat([x, te, self.cls(c)], 1))

net = CondDenoiser()
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for step in range(2500):
    x0, c = data(256)
    c = torch.where(torch.rand(256) < 0.2, torch.full_like(c, NULL), c)   # label dropout, p_uncond = 0.2
    t = torch.randint(0, T, (256,))
    eps = torch.randn_like(x0)
    xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps
    loss = ((net(xt, t.float(), c) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

@torch.no_grad()
def sample(n, label, w):
    x = torch.randn(n, 2)
    c = torch.full((n,), label)
    null = torch.full((n,), NULL)
    for t in reversed(range(T)):
        tt = torch.full((n,), float(t))
        e_both = net(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([c, null]))   # one batched call
        e_c, e_u = e_both[:n], e_both[n:]
        e = (1 + w) * e_c - w * e_u
        mean = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
        x = mean + betas[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    return x

torch.manual_seed(1)
for w in [0.0, 1.0, 3.0]:
    xs = sample(4000, label=0, w=w)
    print(f"w={w}: class-0 samples with x1<0: {(xs[:, 0] < 0).float().mean():.3f}   "
          f"mean x1 {xs[:, 0].mean():+.3f}   std x1 {xs[:, 0].std():.3f}   std x2 {xs[:, 1].std():.3f}")
print("true class 0 (w=0 target): x1<0 fraction 0.841, mean x1 -1.000, std 1.000")
```

What you should see: at $w=0$ the class-0 samples match the true class distribution closely: `0.853` of them have $x_1<0$ (true `0.841`), mean $x_1=-1.035$ (true $-1$), standard deviation `0.982` (true 1). With $w=1$ the fraction on the correct side jumps to `0.983`, the mean moves to `-1.639` and the spread in $x_1$ shrinks to `0.766`; with $w=3$ every sample is on the correct side, the mean is `-2.019` and the spread `0.544`. The spread in $x_2$ (`1.03`–`1.07`) barely changes, because the class information lives only in $x_1$: guidance sharpens exactly along the direction that discriminates classes, buying fidelity with diversity.

!!! warning "Pitfalls"
    * **Forgetting label dropout.** Without it the network never learns $\boldsymbol\epsilon_\theta(\cdot,\varnothing)$, and CFG combines a trained output with an untrained one.
    * **The null token must be a separate index** (or a zero embedding used consistently), not a real class.
    * **Large $w$ produces over-saturated, low-diversity samples** and can push samples off the data manifold; dynamic thresholding (Saharia et al. 2022) or guidance only in a middle range of noise levels (Kynkäänniemi et al. 2024) mitigate this.
    * **Guidance in distillation/one-step models** must be baked in at training time; there is no second network evaluation to combine.

---

## 20.8 Flow matching

Diffusion models get their sampler from a stochastic process. **Flow matching** (Lipman et al. 2023; Liu et al. 2023; Albergo & Vanden-Eijnden 2023) starts directly from the ODE: learn a time-dependent velocity field $\mathbf{v}_\theta(\mathbf{x},t)$ whose flow transports a source distribution $p_0$ (noise) at $t=0$ to the data $p_1$ at $t=1$, i.e. a continuous normalizing flow — but trained by **regression**, with no ODE solve inside the loss.

**Conditional flow matching.** Pick a simple path between a noise sample $\mathbf{x}_0$ and a data sample $\mathbf{x}_1$; the linear (optimal-transport, "rectified") path is
$$
\mathbf{x}_t=(1-t)\,\mathbf{x}_0+t\,\mathbf{x}_1,\qquad \frac{d\mathbf{x}_t}{dt}=\mathbf{x}_1-\mathbf{x}_0.
$$
The marginal velocity field that generates the mixture of all these paths is $\mathbf{u}(\mathbf{x},t)=\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]$ — unknown, but as for denoising score matching, regressing on the *conditional* target has the same minimiser:
$$
L_{\text{CFM}}=\mathbb{E}_{t\sim U[0,1],\,\mathbf{x}_0\sim p_0,\,\mathbf{x}_1\sim p_1}\big\|\mathbf{v}_\theta(\mathbf{x}_t,t)-(\mathbf{x}_1-\mathbf{x}_0)\big\|^2,
$$
because $L_{\text{CFM}}$ and the (intractable) marginal loss differ by a constant independent of $\theta$. Sampling integrates $\dot{\mathbf{x}}=\mathbf{v}_\theta(\mathbf{x},t)$ from $t=0$ to $1$ with any ODE solver.

**Relation to diffusion.** A Gaussian path $\mathbf{x}_t=a_t\mathbf{x}_1+b_t\boldsymbol\epsilon$ with diffusion-like $a_t,b_t$ gives back the probability-flow ODE, and the optimal velocity is a fixed linear combination of the optimal $\boldsymbol\epsilon$ and $\mathbf{x}_1$ predictors; with the linear path, $\mathbf{v}^*=\mathbb{E}[\mathbf{x}_1\mid\mathbf{x}_t]-\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]$, which is $\mathbf{v}$-prediction in disguise. The linear path is popular (Stable Diffusion 3, Flux, many science models) because it is simple and its trajectories are straighter.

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
    return (torch.stack([x, y], 1) + noise * torch.randn(n, 2) - torch.tensor([0.5, 0.25])) / 0.5

def mmd2(x, y, bw=0.3):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

class Velocity(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t):
        return self.net(torch.cat([x, t[:, None]], 1))        # t in [0, 1] is already well scaled

v = Velocity()
opt = torch.optim.Adam(v.parameters(), lr=2e-3)
for step in range(1, 2001):
    x0, x1 = torch.randn(256, 2), moons(256)
    t = torch.rand(256)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    loss = ((v(xt, t) - (x1 - x0)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0:
        print(f"step {step}: CFM loss {loss.item():.4f}")

@torch.no_grad()
def euler(z, n_steps):
    x, dt = z.clone(), 1.0 / n_steps
    for i in range(n_steps):
        x = x + dt * v(x, torch.full((len(x),), i * dt))
    return x

ref, z = moons(2000), torch.randn(2000, 2)
print(f"fresh data MMD2: {mmd2(moons(2000), ref):.5f}")
for n_steps in [100, 10, 2, 1]:
    print(f"Euler with {n_steps:3d} steps: MMD2 {mmd2(euler(z, n_steps), ref):.5f}")
```

What you should see: the CFM loss stays near `1.79`–`1.92` (see the pitfall below). With 100 Euler steps the samples reach MMD² `0.00583` and with 10 steps `0.00702`, comparable to the DDPM of Section 20.3 that needed 100 steps; with 2 steps quality collapses (`0.08847`) and a single step gives `0.62317`, worse than plain Gaussian noise — the learned flow is curved, and one straight jump lands the samples near the centre of mass of the data, between the moons.

!!! warning "Pitfalls"
    * **The CFM loss does not go to zero.** Different $(\mathbf{x}_0,\mathbf{x}_1)$ pairs cross at the same $(\mathbf{x}_t,t)$ with different targets; the minimum is the conditional variance of $\mathbf{x}_1-\mathbf{x}_0$ given $\mathbf{x}_t$. As with diffusion, judge by samples.
    * **Which end is noise?** Papers disagree ($t=0$ noise in Lipman et al.; $t=1$ noise in rectified-flow and SD3 code). Mixing conventions flips the sign of $\mathbf{v}$.
    * **Time sampling.** Uniform $t$ is the baseline; SD3 samples $t$ from a logit-normal to emphasise intermediate times, which are hardest.

---

## 20.9 Rectified flow and reflow: straightening the paths

Even though each conditional path is straight, the **learned marginal** flow is curved: paths from different pairs cross, and the network averages their directions. Curvature is what forces many Euler steps (above: 100 steps fine, 1 step useless). **Rectified flow** (Liu, Gong & Liu 2023) straightens the flow with **reflow**:

1. Train a flow $\mathbf{v}^{(1)}$ with independent pairs $(\mathbf{x}_0,\mathbf{x}_1)$.
2. Generate new **coupled** pairs $(\mathbf{z},\hat{\mathbf{x}}=\mathrm{ODE}_{\mathbf{v}^{(1)}}(\mathbf{z}))$ by solving the ODE from noise.
3. Train $\mathbf{v}^{(2)}$ with flow matching on these pairs.

Because ODE trajectories never cross, the new pairs are "untangled": the straight lines between them rarely cross either, so the conditional and marginal velocities nearly agree and the new flow is almost straight. Liu et al. prove each reflow does not increase transport cost and decreases a **straightness** measure
$$
S(\mathbf{v})=\int_0^1\mathbb{E}\big\|\mathbf{v}(\mathbf{x}_t,t)-(\mathbf{x}_1-\mathbf{x}_0)\big\|^2dt,
$$
which is zero exactly when every trajectory is a straight line traversed at constant speed — then **one Euler step is exact**. A straight flow is also an ideal starting point for distillation into a one-step generator. Related ideas: minibatch optimal-transport coupling (OT-CFM; Tong et al. 2024; Pooladian et al. 2023) pairs noise and data inside each batch by solving a small assignment problem, giving straighter flows without a second training stage.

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
    return (torch.stack([x, y], 1) + noise * torch.randn(n, 2) - torch.tensor([0.5, 0.25])) / 0.5

def mmd2(x, y, bw=0.3):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

class Velocity(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t):
        return self.net(torch.cat([x, t[:, None]], 1))

def train_flow(sample_pairs, steps=2000):
    v = Velocity()
    opt = torch.optim.Adam(v.parameters(), lr=2e-3)
    for _ in range(steps):
        x0, x1 = sample_pairs(256)
        t = torch.rand(256)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        loss = ((v(xt, t) - (x1 - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return v

@torch.no_grad()
def euler(v, z, n_steps):
    x, dt = z.clone(), 1.0 / n_steps
    for i in range(n_steps):
        x = x + dt * v(x, torch.full((len(x),), i * dt))
    return x

@torch.no_grad()
def straightness(v, z, n_steps=100):
    x1 = euler(v, z, n_steps)
    x, dt, total = z.clone(), 1.0 / n_steps, 0.0
    for i in range(n_steps):
        u = v(x, torch.full((len(x),), i * dt))
        total += ((u - (x1 - z)) ** 2).sum(1).mean().item() * dt
        x = x + dt * u
    return total

v1 = train_flow(lambda n: (torch.randn(n, 2), moons(n)))          # 1-rectified flow: independent pairs
Z = torch.randn(20000, 2)
X = euler(v1, Z, 100)                                              # coupled pairs from the first flow
def coupled(n):
    i = torch.randint(0, len(Z), (n,))
    return Z[i], X[i]
v2 = train_flow(coupled)                                           # 2-rectified flow (reflow)

ref, z = moons(2000), torch.randn(2000, 2)
print(f"straightness S:  flow {straightness(v1, z):.4f}   reflow {straightness(v2, z):.4f}")
for n_steps in [100, 10, 2, 1]:
    print(f"{n_steps:3d} Euler steps:  MMD2 flow {mmd2(euler(v1, z, n_steps), ref):.5f}   "
          f"reflow {mmd2(euler(v2, z, n_steps), ref):.5f}")
```

What you should see: the straightness of the first flow is `1.1729`; after one reflow it drops to `0.0054`, more than two hundred times smaller. The sample quality with many steps is essentially unchanged (`0.00548` vs `0.00599` at 100 steps), but with **2 steps** the reflowed model scores `0.00640` against `0.08601`, and with a **single step** `0.00811` against `0.62807`. One Euler step of the straightened flow is almost as good as 100 steps of the original: the cost of sampling has been moved into training.

!!! warning "Pitfalls"
    * **Reflow inherits the first flow's errors.** The new model learns to reproduce $\mathbf{v}^{(1)}$'s samples, not the data; if $\mathbf{v}^{(1)}$ misses a mode, so does $\mathbf{v}^{(2)}$. Generate the pairs with an accurate solver and many steps.
    * **Cost.** Reflow needs a large set of generated pairs (one full ODE solve each) — cheap here, expensive for images. Store them once; do not regenerate every step.
    * **Measure straightness with the same $\mathbf{z}$** for both models; it is a property of trajectories, not of the training loss.

---
## 20.10 Diffusion for images: a small U-Net, EMA and practical choices

On images the denoiser is almost always a **U-Net** (Ronneberger et al. 2015, adapted by Ho et al. 2020) or, at scale, a transformer over patches (DiT; Peebles & Xie 2023). The ingredients of a diffusion U-Net:

* **Residual blocks** with GroupNorm and SiLU (BatchNorm is avoided: the batch mixes noise levels, so batch statistics are meaningless).
* **Time conditioning** in every block: the time embedding passes through a small MLP and is injected as an additive bias or, better, a **FiLM** scale and shift, $\mathbf{h}\leftarrow\mathbf{h}\odot(1+\boldsymbol\gamma(t))+\boldsymbol\beta(t)$ (adaptive GroupNorm).
* **Down/up-sampling** with skip connections that concatenate encoder features into the decoder at the same resolution, so fine detail survives.
* **Self-attention** at low resolutions (e.g. $16\times16$, $8\times8$) for global coherence ([Chapter 15](15-attention-transformers.md)).
* **An EMA of the weights** (decay 0.999–0.9999 at scale; [Chapter 11](11-init-norm-regularization.md)), used for all sampling and evaluation.

Other choices that matter in practice:

| Choice | Options | Notes |
|---|---|---|
| Prediction target | $\boldsymbol\epsilon$, $\mathbf{x}_0$, $\mathbf{v}$ | $\mathbf{v}$ avoids blow-ups at both ends; $\boldsymbol\epsilon$ is the classic default |
| Loss weighting | uniform ($L_{\text{simple}}$), min-SNR-$\gamma$ (Hang et al. 2023), EDM weighting | min-SNR: weight $\min(\mathrm{SNR},\gamma)/\mathrm{SNR}$ on the $\boldsymbol\epsilon$-loss, $\gamma=5$, speeds convergence |
| Preconditioning | EDM (Karras et al. 2022): scale inputs/outputs by $c_{\text{in}},c_{\text{out}},c_{\text{skip}}$ | keeps network inputs and targets at unit variance for all $\sigma$ |
| Where to diffuse | pixels, or the **latent space of an autoencoder** (latent diffusion; Rombach et al. 2022) | latents are $8\times$ smaller per side; a VAE ([Chapter 18](18-autoencoders-vaes.md)) handles perceptual detail |
| Sampler | DDIM, DPM-Solver++, Heun/EDM | 20–50 steps typical; distillation for 1–4 |

The block below trains a small FiLM-conditioned U-Net on $8\times8$ binary "bar" images (one full horizontal or vertical line on a dark background, values in $\{-1,1\}$) and samples with 25-step DDIM, clipping $\hat{\mathbf{x}}_0$ to $[-1,1]$. A sample is **valid** if its brightest row or column has mean above $0.5$ and the overall mean is below $-0.5$ (one line, dark elsewhere).

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

torch.manual_seed(0)
torch.set_num_threads(1)

def bars(n, size=8):
    img = -torch.ones(n, 1, size, size)
    pos = torch.randint(0, size, (n,))
    horizontal = torch.rand(n) < 0.5
    for i in range(n):
        if horizontal[i]:
            img[i, 0, pos[i], :] = 1.0
        else:
            img[i, 0, :, pos[i]] = 1.0
    return img

def valid_fraction(x):
    x = x.squeeze(1)
    best_line = torch.maximum(x.mean(2).max(1).values, x.mean(1).max(1).values)
    return ((best_line > 0.5) & (x.mean((1, 2)) < -0.5)).float().mean().item()

T = 200
f = torch.cos((torch.arange(T + 1) / T + 0.008) / 1.008 * math.pi / 2) ** 2
abar = torch.cumprod(1 - (1 - f[1:] / f[:-1]).clamp(max=0.999), 0)

def time_embedding(t, dim=32):
    freqs = torch.exp(-math.log(1000.0) * torch.arange(dim // 2) / (dim // 2))
    ang = t.float()[:, None] * freqs
    return torch.cat([ang.sin(), ang.cos()], 1)

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim=32):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(c_in, c_out, 3, padding=1), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.norm1, self.norm2 = nn.GroupNorm(8, c_out), nn.GroupNorm(8, c_out)
        self.film = nn.Linear(t_dim, 2 * c_out)                  # time -> per-channel scale and shift
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
    def forward(self, x, temb):
        h = F.silu(self.norm1(self.conv1(x)))
        scale, shift = self.film(temb)[:, :, None, None].chunk(2, 1)
        h = h * (1 + scale) + shift
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)

class TinyUNet(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32))
        self.inp = nn.Conv2d(1, c, 3, padding=1)
        self.enc = ResBlock(c, c)
        self.down = nn.Conv2d(c, 2 * c, 4, 2, 1)                  # 8x8 -> 4x4
        self.mid = ResBlock(2 * c, 2 * c)
        self.up = nn.ConvTranspose2d(2 * c, c, 4, 2, 1)           # 4x4 -> 8x8
        self.dec = ResBlock(2 * c, c)                             # input: upsampled + skip
        self.out = nn.Conv2d(c, 1, 3, padding=1)
    def forward(self, x, t):
        temb = self.time_mlp(time_embedding(t))
        h_skip = self.enc(self.inp(x), temb)
        h = self.up(self.mid(self.down(h_skip), temb))
        return self.out(self.dec(torch.cat([h, h_skip], 1), temb))

net = TinyUNet()
ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.99))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
print("parameters:", sum(p.numel() for p in net.parameters()))
for step in range(1, 801):
    x0 = bars(32)
    t = torch.randint(0, T, (32,))
    eps = torch.randn_like(x0)
    a = abar[t][:, None, None, None]
    loss = ((net(a.sqrt() * x0 + (1 - a).sqrt() * eps, t) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    ema.update_parameters(net)
    if step % 400 == 0:
        print(f"step {step}: loss {loss.item():.4f}")

@torch.no_grad()
def ddim(model, n, steps=25):
    ts = torch.linspace(T - 1, 0, steps).round().long()
    x = torch.randn(n, 1, 8, 8)
    for i, t in enumerate(ts):
        e = model(x, t.repeat(n))
        x0 = ((x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt()).clamp(-1, 1)   # x0 clipping
        if i == len(ts) - 1:
            return x0
        s = ts[i + 1]
        x = abar[s].sqrt() * x0 + (1 - abar[s]).sqrt() * e

print(f"valid fraction  real: {valid_fraction(bars(500)):.3f}   clipped noise: "
      f"{valid_fraction(torch.randn(500, 1, 8, 8).clamp(-1, 1)):.3f}")
print(f"valid fraction  model: {valid_fraction(ddim(net, 500)):.3f}   EMA model: {valid_fraction(ddim(ema.module, 500)):.3f}")
```

What you should see: the U-Net has 53,937 parameters. The loss drops to `0.0491` by step 400 and `0.0153` by step 800 (bars are an easy, low-entropy distribution, so the floor is much lower than for the 2-D moons). Real bars are 100% valid and clipped noise 0%; after only 800 steps, 25-step DDIM samples are `0.954` valid for the raw network and `0.938` for the EMA copy. Here the EMA is slightly *worse*: with decay 0.99 it averages over the last ~100 steps, which still includes weights from earlier, worse parts of a very short run. In long runs the EMA wins clearly; see the pitfall on EMA warm-up below.

!!! warning "Pitfalls"
    * **GroupNorm groups must divide the channel count** (`GroupNorm(8, 16)` is fine, `GroupNorm(8, 12)` raises).
    * **EMA lags early in training.** With decay $\beta$ the EMA averages roughly the last $1/(1-\beta)$ steps; a decay of $0.9999$ is useless for a 1,000-step run. Some implementations warm up the decay, e.g. $\min(\beta,(1+n)/(10+n))$.
    * **Clipping $\hat{\mathbf{x}}_0$ is a sampler choice**, not part of the model; it helps pixel-space models with bounded data and must be disabled for unbounded latents.
    * **Odd image sizes break the U-Net's skip connections** (an $8\to4\to8$ path is fine, $7\to4\to8$ is not). Pad inputs or choose sizes divisible by $2^{\text{levels}}$.

---

## 20.11 Science angle: diffusion priors for inverse problems

Many scientific measurements are **linear inverse problems**: we observe $\mathbf{y}=A\mathbf{x}+\mathbf{n}$, $\mathbf{n}\sim\mathcal{N}(0,\sigma_y^2I)$, with $A$ singular or ill-conditioned (tomography, deblurring, sparse sensing, phase retrieval after linearisation, spectral unmixing). A diffusion model trained on plausible $\mathbf{x}$ is a **learned prior**, and the posterior score splits by Bayes' rule:
$$
\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t\mid\mathbf{y})=\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t)+\nabla_{\mathbf{x}_t}\log p_t(\mathbf{y}\mid\mathbf{x}_t).
$$
The first term is the trained model; the second is intractable because $\mathbf{y}$ depends on $\mathbf{x}_0$, not $\mathbf{x}_t$. **Diffusion posterior sampling (DPS)** (Chung et al. 2023) approximates $p(\mathbf{y}\mid\mathbf{x}_t)\approx p(\mathbf{y}\mid\hat{\mathbf{x}}_0(\mathbf{x}_t))$ with the Tweedie denoiser and takes a gradient step on $\|\mathbf{y}-A\hat{\mathbf{x}}_0(\mathbf{x}_t)\|^2$ after every reverse step — which requires differentiating *through the denoiser* with autograd. The step size $\zeta$ is a tuning knob, and DPS is known to be biased; that is exactly what we can measure here.

With the Gaussian-mixture ring as the prior and $A=[1\ \ 0]$ (we observe only $x_1$, with $\sigma_y=0.05$), the **exact posterior** is again a Gaussian mixture computable in closed form. Observing $y=1.3$ leaves two posterior modes (upper and lower), each with weight $\approx0.5$ and a narrow width in $x_1$.

```python
import math
import torch

torch.manual_seed(0)
K, R, S = 8, 2.0, 0.1
ang = torch.arange(K) * 2 * math.pi / K
MU = R * torch.stack([ang.cos(), ang.sin()], 1)
T = 100
f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + 0.008) / 1.008 * math.pi / 2) ** 2
betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)

def eps_prior(x, t):                                   # exact prior noise-predictor (differentiable in x)
    a = abar[t]
    var = a * S ** 2 + 1 - a
    diff = x[:, None, :] - a.sqrt() * MU[None]
    r = torch.softmax(-(diff ** 2).sum(-1) / (2 * var), 1)
    return (1 - a).sqrt() * (r[..., None] * diff).sum(1) / var

A, sigma_y, y = torch.tensor([[1.0, 0.0]]), 0.05, torch.tensor([1.3])

def exact_posterior(n):
    v = S ** 2 + sigma_y ** 2
    w = torch.softmax(-(y - MU[:, 0]) ** 2 / (2 * v), 0)           # component posterior weights
    k = torch.multinomial(w, n, replacement=True)
    pv = 1 / (1 / S ** 2 + 1 / sigma_y ** 2)                        # Gaussian conditioning in x1
    x1 = pv * (MU[k, 0] / S ** 2 + y / sigma_y ** 2) + pv ** 0.5 * torch.randn(n)
    x2 = MU[k, 1] + S * torch.randn(n)
    return torch.stack([x1, x2], 1), w

def dps(n, zeta):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        x = x.detach().requires_grad_(True)
        e = eps_prior(x, t)
        x0_hat = (x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt()            # Tweedie estimate
        residual = ((y - (x0_hat @ A.T).squeeze(1)) ** 2).sum()
        grad, = torch.autograd.grad(residual, x)                             # through the denoiser
        with torch.no_grad():
            mean = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
            x = mean + (betas[t].sqrt() * torch.randn_like(x) if t > 0 else 0.0) - zeta * grad
    return x.detach()

post, w = exact_posterior(4000)
print("posterior component weights:", [round(v, 3) for v in w.tolist()])
print(f"exact posterior : mean x1 {post[:, 0].mean():.3f}  std x1 {post[:, 0].std():.3f}  "
      f"upper-mode fraction {(post[:, 1] > 0).float().mean():.3f}")
for zeta in [0.0, 0.05, 0.2, 0.5]:
    xs = dps(1000, zeta)
    print(f"DPS zeta={zeta:4.2f}: mean x1 {xs[:, 0].mean():.3f}  std x1 {xs[:, 0].std():.3f}  "
          f"upper-mode fraction {(xs[:, 1] > 0).float().mean():.3f}  mean |y - x1| {(xs[:, 0] - y).abs().mean():.3f}")
```

What you should see: the exact posterior puts weight `0.5` on each of the two components nearest to $x_1=1.3$, with mean $x_1=1.321$ and a narrow standard deviation `0.044`. Without guidance ($\zeta=0$) DPS just samples the prior (mean $x_1\approx0$, spread `1.401`). A small step ($\zeta=0.05$) pulls samples towards the measurement but too weakly (mean `1.412`, spread `0.141`). $\zeta=0.2$ is close to the exact answer (mean `1.317`, spread `0.031` vs `0.044`): slightly over-confident. $\zeta=0.5$ collapses the spread to `0.002` — DPS then fits the noisy measurement exactly and ignores $\sigma_y$. In all cases the two modes keep roughly equal weight (`0.47`–`0.52`). DPS is a tunable approximation: no single $\zeta$ reproduces both the mean and the width of the true posterior.

**Beyond toy problems.** The same recipe — a learned diffusion prior plus a physics forward model inside the sampler — is used for black-hole and cosmological image reconstruction, cryo-EM, MRI, seismic inversion and crystal-structure determination. When the forward operator is linear, methods based on SVD/projection (DDRM, ΠGDM) are cheaper and less biased than DPS; when it is non-linear, DPS-type gradient guidance or sequential Monte Carlo corrections (twisted diffusion samplers) are used. Diffusion and flow-matching models also generate molecules, materials and protein structures directly; there the denoiser must respect symmetry (E(3)-equivariant networks for coordinates, [Chapter 17](17-graph-neural-networks.md); periodic boundary conditions and lattice diffusion for crystals).

!!! warning "Pitfalls"
    * **`requires_grad_` inside the sampler loop** must be applied to a *detached* copy each step; otherwise the graph grows across all $T$ steps and memory explodes.
    * **DPS is not a calibrated posterior sampler.** Report its bias against a ground truth on synthetic problems before trusting its uncertainty on real data.
    * **Noise level in the likelihood.** DPS's step size implicitly encodes $\sigma_y$; a step tuned for one noise level is wrong for another.

---

## 20.12 Worked examples

### Worked example 20.1 — Debugging a sampler with an exact denoiser

Sampler bugs are silent: the code runs and produces *something*. Because the Gaussian-mixture ring has an exact $\boldsymbol\epsilon^*$, we can test a sampler in isolation from any training error — a unit test for samplers. We implement a correct DDPM ancestral sampler and three classic bugs, and score each with MMD² against true samples.

1. **Off-by-one time index**: using $\bar\alpha_{t+1}$ where $\bar\alpha_t$ belongs.
2. **Score sign flipped**: adding the noise prediction instead of subtracting it.
3. **Missing $1/\sqrt{\alpha_t}$** rescaling in the mean.

```python
import math
import torch

torch.manual_seed(0)
K, R, S = 8, 2.0, 0.1
ang = torch.arange(K) * 2 * math.pi / K
MU = R * torch.stack([ang.cos(), ang.sin()], 1)
data = lambda n: MU[torch.randint(0, K, (n,))] + S * torch.randn(n, 2)
T = 200
f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + 0.008) / 1.008 * math.pi / 2) ** 2
betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)

def eps_star(x, t):
    a = abar[t]
    var = a * S ** 2 + 1 - a
    diff = x[:, None, :] - a.sqrt() * MU[None]
    r = torch.softmax(-(diff ** 2).sum(-1) / (2 * var), 1)
    return (1 - a).sqrt() * (r[..., None] * diff).sum(1) / var

def sampler(n, bug=None):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        t_eps = min(t + 1, T - 1) if bug == "off-by-one" else t
        e = eps_star(x, t_eps)
        sign = -1.0 if bug == "sign" else 1.0
        mean = x - sign * betas[t] / (1 - abar[t]).sqrt() * e
        if bug != "no-rescale":
            mean = mean / alphas[t].sqrt()
        x = mean + betas[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    return x

def mmd2(x, y, bw=0.2):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

ref = data(2000)
for bug in [None, "off-by-one", "sign", "no-rescale"]:
    xs = sampler(2000, bug)
    radius = xs.norm(dim=1)
    print(f"{str(bug):11s}: MMD2 {mmd2(xs, ref):8.5f}   mean radius {radius.mean():7.3f} (true 2.0)   "
          f"finite: {torch.isfinite(xs).all().item()}")
```

What you should see: the correct sampler gives MMD² `0.00010` and mean radius `1.999`. The off-by-one version is indistinguishable here (`-0.00005`, radius `1.999`). The sign bug is catastrophic: the samples run away to a mean radius of about $1.4\times10^{9}$ (still finite in float32, so a `isfinite` check alone would *not* have caught it). The missing rescaling is subtle: radius `1.958` instead of 2 and MMD² `0.00265`, about 25 times the correct value — easy to mistake for an undertrained network.

The lesson: an off-by-one error is invisible on a 200-step schedule (it shifts the noise level by one step), but it becomes a real error with 10–20 steps, so always run the sampler test with a *short* schedule as well. The sign bug is caught by any sanity check on the output scale; the rescaling bug only by a quantitative comparison with the truth — which is exactly what an exact denoiser provides. Keep this kind of exact-denoiser test next to every sampler you write.

### Worked example 20.2 — Learning a Boltzmann distribution with flow matching, and its exact likelihood

A physics data set as in [Chapter 19](19-gans-flows.md): configurations of a particle in a **tilted** double well $U(x_1,x_2)=(x_1^2-1)^2-0.3x_1+\tfrac12x_2^2$ at $k_BT=0.25$. The tilt makes the right well more populated; the exact population ratio follows from quadrature. We (1) draw exact samples, (2) train a flow-matching model on them, (3) check the generated population of the right well, and (4) compute the model's **exact log-likelihood** with the instantaneous change of variables,
$$
\log p_1(\mathbf{x}_1)=\log p_0(\mathbf{x}_0)-\int_0^1\nabla\cdot\mathbf{v}_\theta(\mathbf{x}_t,t)\,dt,
$$
integrating the ODE *backwards* from a data point to noise and accumulating the divergence (computed exactly with two autograd calls in 2-D).

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
kT = 0.25
U = lambda x1: (x1 ** 2 - 1) ** 2 - 0.3 * x1
g = torch.linspace(-2.5, 2.5, 20001, dtype=torch.float64)
w = torch.exp(-U(g) / kT)
dx = g[1] - g[0]
Z1 = (w * dx).sum()
cdf = torch.cumsum(w, 0) / w.sum()
p_right = (w[g > 0].sum() / w.sum()).item()

def sample(n):                                              # exact samples (inverse CDF in x1, Gaussian x2)
    x1 = g[torch.searchsorted(cdf, torch.rand(n, dtype=torch.float64)).clamp(max=len(g) - 1)]
    x1 = x1 + dx * (torch.rand(n, dtype=torch.float64) - 0.5)
    return torch.stack([x1, math.sqrt(kT) * torch.randn(n, dtype=torch.float64)], 1).float()

def exact_logp(x):
    x1, x2 = x[:, 0].double(), x[:, 1].double()
    return (-U(x1) / kT - torch.log(Z1) - x2 ** 2 / (2 * kT) - 0.5 * math.log(2 * math.pi * kT)).float()

v = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
vel = lambda x, t: v(torch.cat([x, t.expand(len(x), 1)], 1))
opt = torch.optim.Adam(v.parameters(), lr=2e-3)
train = sample(20000)
for step in range(2000):
    x1 = train[torch.randint(0, len(train), (256,))]
    x0, t = torch.randn(256, 2), torch.rand(256, 1)
    loss = ((v(torch.cat([(1 - t) * x0 + t * x1, t], 1)) - (x1 - x0)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    x = torch.randn(10000, 2)
    for i in range(50):
        x = x + vel(x, torch.tensor([[i / 50]])) / 50
print(f"right-well population: exact {p_right:.3f}  training data {(train[:, 0] > 0).float().mean():.3f}  "
      f"model {(x[:, 0] > 0).float().mean():.3f}")

def divergence(x, t):                                       # exact trace of the 2x2 Jacobian
    x = x.detach().requires_grad_(True)
    out = vel(x, t)
    d0, = torch.autograd.grad(out[:, 0].sum(), x, retain_graph=True)
    d1, = torch.autograd.grad(out[:, 1].sum(), x)
    return out.detach(), d0[:, 0] + d1[:, 1]

def model_logp(x1, steps=100):
    x, div_int = x1.clone(), torch.zeros(len(x1))
    for i in range(steps, 0, -1):                           # integrate from t=1 back to t=0
        t = torch.tensor([[i / steps]])
        u, div = divergence(x, t)
        x = x - u / steps
        div_int = div_int + div / steps
    log_p0 = -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi)
    return log_p0 - div_int

test = sample(500)
lm, le = model_logp(test), exact_logp(test)
print(f"test NLL: model {-lm.mean():.3f}   exact (entropy) {-le.mean():.3f}   "
      f"corr(log p_model, log p_exact) {torch.corrcoef(torch.stack([lm, le]))[0, 1]:.3f}")
```

What you should see: the exact right-well population is `0.903`; the 20,000 training samples have `0.904` and the flow-matching model generates `0.902`. On 500 test points the model's NLL is `0.843` nats against the exact entropy `0.810` (so the remaining KL divergence is about 0.03 nats), and the model's and exact log-densities have correlation `0.969`.

Two remarks. The population check is the physically meaningful one: a generative model of thermal configurations is only useful if it reproduces relative free energies, and here the error is within the sampling noise of the training set. The likelihood computation shows that a flow-matching model *is* a continuous normalizing flow: we never needed the divergence during training, but we can compute it afterwards to evaluate exact densities, reweight samples to the Boltzmann distribution, or compare with other models in nats.

### Worked example 20.3 — Classifier guidance with an exact classifier

Section 20.7 trained a network for classifier-free guidance. For the two overlapping Gaussian classes everything is analytic, so we can implement **classifier guidance** exactly and see what distribution guidance targets. The noised class-conditional densities are $\mathcal{N}(\sqrt{\bar\alpha_t}\boldsymbol\mu_c,I)$ (unit-variance classes stay unit variance under VP noise), so the noisy classifier is logistic, $\log p_t(c=0\mid\mathbf{x})-\log p_t(c=1\mid\mathbf{x})=-2\sqrt{\bar\alpha_t}\,x_1$, and its gradient is available in closed form. The guided score is $\nabla\log p_t(\mathbf{x}\mid c)+w\,\nabla\log p_t(c\mid\mathbf{x})$.

At $t=0$ the guided target for class 0 is $\propto\mathcal{N}(\mathbf{x};(-1,0),I)\,\sigma(-2x_1)^w$, a tilted distribution whose moments we can compute by quadrature and compare with the guided sampler and with the trained CFG numbers of Section 20.7.

```python
import math
import torch

torch.manual_seed(0)
T = 50
f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + 0.008) / 1.008 * math.pi / 2) ** 2
betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)
MU = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])

def guided_eps(x, t, c, w):
    a = abar[t]
    score_cond = -(x - a.sqrt() * MU[c])                            # unit variance at every t
    p0 = torch.sigmoid(-2 * a.sqrt() * x[:, 0])                     # p_t(c=0 | x)
    grad_log_cls = torch.zeros_like(x)
    grad_log_cls[:, 0] = -2 * a.sqrt() * ((1 - p0) if c == 0 else -p0)
    return -(1 - a).sqrt() * (score_cond + w * grad_log_cls)

def sample(n, c, w):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        e = guided_eps(x, t, c, w)
        mean = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
        x = mean + betas[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    return x

grid = torch.linspace(-8, 6, 20001, dtype=torch.float64)
for w in [0.0, 1.0, 3.0]:
    dens = torch.exp(-0.5 * (grid + 1) ** 2) * torch.sigmoid(-2 * grid) ** w      # tilted target, x1 marginal
    dens = dens / dens.sum()
    m = (grid * dens).sum()
    sd = (((grid - m) ** 2) * dens).sum().sqrt()
    left = dens[grid < 0].sum()
    xs = sample(20000, 0, w)
    print(f"w={w}: target  x1<0 {left:.3f} mean {m:+.3f} std {sd:.3f}  |  guided sampler  x1<0 "
          f"{(xs[:, 0] < 0).float().mean():.3f} mean {xs[:, 0].mean():+.3f} std {xs[:, 0].std():.3f}")
```

What you should see: at $w=0$ the sampler reproduces class 0 exactly (fraction `0.840` vs `0.841`, mean `-1.002`, std `1.010`). For $w=1$ the tilted target has fraction `0.940`, mean `-1.290`, std `0.863`, while the guided sampler gives `0.974`, `-1.495`, `0.822`; for $w=3$ the target has `0.989`, `-1.539`, `0.767` and the sampler `0.999`, `-1.941`, `0.733`. Guidance therefore *overshoots* the tilted target, increasingly with $w$.

Guidance is therefore not "conditioning harder" in a vague sense: it samples, approximately, a **tilted** distribution $p(\mathbf{x}\mid c)\,p(c\mid\mathbf{x})^w$. The approximation comes from guiding the noised marginals step by step, which is not the same as sampling the tilted clean distribution; the gap grows with $w$. Comparing with Section 20.7 (trained CFG at $w=1$: fraction `0.983`, mean `-1.639`, std `0.766`), the trained model lands close to the exact classifier-guided sampler (`0.974`, `-1.495`, `0.822`) and, like it, beyond the tilted target — as expected for an implicit classifier, up to training error.

---
## 20.13 Exercises with full solutions

**Exercise 20.1 (★).** For the linear schedule ($\beta$ from $10^{-4}$ to $0.02$, $T=1000$) compute $\bar\alpha_T$, $\sqrt{\bar\alpha_T}$ and the terminal log-SNR. Compare with $T=500$ and the same endpoints. What goes wrong with the shorter chain?

<details markdown="1"><summary>Solution</summary>

```python
import torch

for T in [1000, 500]:
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    abar_T = torch.prod(1 - betas)
    print(f"T={T}: abar_T={abar_T.item():.3e}  sqrt(abar_T)={abar_T.sqrt().item():.3e}  "
          f"log SNR_T={torch.log(abar_T / (1 - abar_T)).item():.2f}")
```

$\bar\alpha_T=\prod_t(1-\beta_t)\approx\exp(-\sum_t\beta_t)$, and $\sum\beta_t\approx T\cdot0.01$. With $T=1000$ this is $e^{-10}\approx4\times10^{-5}$, so $\sqrt{\bar\alpha_T}\approx0.006$ of the signal survives — negligible. With $T=500$ and the same endpoints, $\sum\beta_t$ halves, $\bar\alpha_T\approx6\times10^{-3}$, $\sqrt{\bar\alpha_T}\approx0.08$: 8% of the image survives at the "pure noise" end, and starting sampling from $\mathcal{N}(0,I)$ is biased. When changing $T$, rescale the $\beta$'s (or define the schedule through $\bar\alpha(t)$ in continuous time). Printed: `T=1000: abar_T=4.036e-05 sqrt(abar_T)=6.353e-03 log SNR_T=-10.12` and `T=500: abar_T=6.353e-03 sqrt(abar_T)=7.970e-02 log SNR_T=-5.05`.

</details>

**Exercise 20.2 (★).** Verify empirically that the forward process is variance preserving: start from data with unit variance but strongly non-Gaussian (a $\pm1$ coin) and show that $\mathrm{Var}(\mathbf{x}_t)=1$ at several $t$ while the distribution becomes Gaussian (check the excess kurtosis).

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
T = 1000
abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, T), 0)
x0 = torch.randint(0, 2, (200_000,)).float() * 2 - 1           # +-1: variance 1, kurtosis 1
for t in [0, 100, 300, 999]:
    xt = abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * torch.randn_like(x0)
    z = (xt - xt.mean()) / xt.std()
    print(f"t={t:4d}: var {xt.var().item():.4f}   excess kurtosis {(z ** 4).mean().item() - 3:+.3f}")
```

$\mathrm{Var}(\mathbf{x}_t)=\bar\alpha_t\mathrm{Var}(\mathbf{x}_0)+(1-\bar\alpha_t)=1$ whenever $\mathrm{Var}(\mathbf{x}_0)=1$. The excess kurtosis of a $\pm1$ coin is $-2$; it moves to $0$ (Gaussian) as the noise takes over. Printed: variances `1.0000`, `1.0026`, `0.9931`, `1.0004` at $t=0,100,300,999$, and excess kurtosis moving from `-2.000` through `-1.604` and `-0.307` to `+0.017`.

</details>

**Exercise 20.3 (★).** Implement the sinusoidal time embedding and show that nearby time steps have similar embeddings while distant ones do not (cosine similarity), so the network can interpolate between neighbouring noise levels.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

def time_embedding(t, dim=64, max_period=1000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], 1)

e = time_embedding(torch.tensor([100, 101, 110, 500, 900]))
cos = torch.nn.functional.cosine_similarity(e[0:1], e, dim=1)
print("cosine similarity of t=100 with t=100, 101, 110, 500, 900:", cos.numpy().round(3))
print("embedding norm:", e.norm(dim=1)[0].item(), "= sqrt(dim/2) =", math.sqrt(32))
```

Each frequency contributes a $(\sin,\cos)$ pair of unit length, so every embedding has norm $\sqrt{d/2}$; the inner product of two embeddings is $\sum_k\cos(\omega_k\Delta t)$, a function of the time difference only, close to the maximum for small $\Delta t$ and small for large $\Delta t$. Printed: cosine similarities `[1. 0.958 0.551 0.033 -0.069]` for $t=100,101,110,500,900$, and norm `5.65685` $=\sqrt{32}$.

</details>

**Exercise 20.4 (★).** Verify Tweedie's formula for one-dimensional Gaussian data $x_0\sim\mathcal{N}(m,s^2)$, where everything is analytic: $\mathbb{E}[x_0\mid x_t]$ by Gaussian conditioning versus $(x_t+(1-\bar\alpha)\,\partial_x\log p_t(x_t))/\sqrt{\bar\alpha}$.

<details markdown="1"><summary>Solution</summary>

$x_t=\sqrt{\bar\alpha}x_0+\sqrt{1-\bar\alpha}\epsilon$ has $p_t=\mathcal{N}(\sqrt{\bar\alpha}m,\ \bar\alpha s^2+1-\bar\alpha)$, so $\partial\log p_t=-(x-\sqrt{\bar\alpha}m)/v_t$ with $v_t=\bar\alpha s^2+1-\bar\alpha$. Gaussian conditioning: $\mathbb{E}[x_0\mid x_t]=m+\frac{\sqrt{\bar\alpha}s^2}{v_t}(x_t-\sqrt{\bar\alpha}m)$.

```python
import torch

m, s, abar = 1.5, 0.7, torch.tensor(0.3)
xt = torch.linspace(-2, 3, 5)
v = abar * s ** 2 + 1 - abar
conditioning = m + abar.sqrt() * s ** 2 / v * (xt - abar.sqrt() * m)
score = -(xt - abar.sqrt() * m) / v
tweedie = (xt + (1 - abar) * score) / abar.sqrt()
print(conditioning.numpy().round(5))
print(tweedie.numpy().round(5))
```

The two rows agree exactly; the algebra is $\frac{1}{\sqrt{\bar\alpha}}\big(x-\frac{(1-\bar\alpha)(x-\sqrt{\bar\alpha}m)}{v}\big)=\frac{1}{\sqrt{\bar\alpha}}\frac{\bar\alpha s^2x+(1-\bar\alpha)\sqrt{\bar\alpha}m}{v}$, which rearranges to the conditioning formula. Printed: two identical rows, `[0.60594 1.00202 1.3981 1.79418 2.19026]`.

</details>

**Exercise 20.5 (★★).** Show that DDIM with $\eta=1$ and consecutive steps ($s=t-1$) has $\sigma^2=\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$, and that its mean equals the DDPM posterior mean $\tilde{\boldsymbol\mu}_t$ when $\boldsymbol\epsilon_\theta$ is the true noise. Check numerically.

<details markdown="1"><summary>Solution</summary>

$\sigma^2=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\big(1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}\big)=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}(1-\alpha_t)=\tilde\beta_t$. For the mean, substitute $\hat{\mathbf{x}}_0$ and compare coefficients of $\mathbf{x}_t$ and $\boldsymbol\epsilon$ — easiest numerically:

```python
import torch

torch.manual_seed(0)
betas = torch.linspace(1e-3, 0.05, 100, dtype=torch.float64)
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)
t, s = 60, 59
x0, eps = torch.randn(3, dtype=torch.float64), torch.randn(3, dtype=torch.float64)
xt = abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * eps
sigma2 = (1 - abar[s]) / (1 - abar[t]) * (1 - abar[t] / abar[s])
beta_tilde = (1 - abar[s]) / (1 - abar[t]) * betas[t]
x0_hat = (xt - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()
ddim_mean = abar[s].sqrt() * x0_hat + (1 - abar[s] - sigma2).sqrt() * eps
ddpm_mean = abar[s].sqrt() * betas[t] / (1 - abar[t]) * x0 + alphas[t].sqrt() * (1 - abar[s]) / (1 - abar[t]) * xt
print(f"sigma^2 {sigma2.item():.8f}   beta_tilde {beta_tilde.item():.8f}")
print("means equal:", torch.allclose(ddim_mean, ddpm_mean))
```

Both checks pass, so $\eta=1$ DDIM with all steps *is* DDPM with the $\tilde\beta_t$ variance. Printed: `sigma^2 0.03010999   beta_tilde 0.03010999` and `means equal: True`.

</details>

**Exercise 20.6 (★★).** Implement the **min-SNR-$\gamma$** loss weight for $\boldsymbol\epsilon$-prediction, $w(t)=\min(\mathrm{SNR}(t),\gamma)/\mathrm{SNR}(t)$ with $\gamma=5$, for the cosine schedule with $T=1000$. At which times is the loss down-weighted, and what fraction of time steps keep weight 1?

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

T = 1000
t = torch.arange(T + 1, dtype=torch.float64)
f = torch.cos((t / T + 0.008) / 1.008 * math.pi / 2) ** 2
abar = torch.cumprod(1 - (1 - f[1:] / f[:-1]).clamp(max=0.999), 0)
snr = abar / (1 - abar)
w = torch.clamp(snr, max=5.0) / snr
print("weights at t = 0, 50, 100, 200, 500, 999:", [round(w[i].item(), 4) for i in [0, 50, 100, 200, 500, 999]])
print("fraction of steps with weight 1:", (w == 1).double().mean().item())
print("first t with weight 1:", int(torch.nonzero(w == 1)[0]))
```

For $\boldsymbol\epsilon$-prediction the effective $\mathbf{x}_0$-weight is $\mathrm{SNR}$, so very clean steps (huge SNR) dominate the gradient although they are easy. Min-SNR clips that weight at $\gamma$: steps with $\mathrm{SNR}>5$ (the first part of the schedule) are down-weighted by $5/\mathrm{SNR}$; all noisier steps keep weight 1. Hang et al. (2023) report 3.4× faster convergence from this one-line change. Printed: weights `[0.0002, 0.0417, 0.1463, 0.5694, 1.0, 1.0]` at $t=0,50,100,200,500,999$; `0.739` of the steps keep weight 1, starting at $t=261$.

</details>

**Exercise 20.7 (★★).** Write a **variance-exploding** sampler: data are the 8-Gaussian ring ($s=0.1$), $\mathbf{x}_\sigma=\mathbf{x}_0+\sigma\boldsymbol\epsilon$ with $\sigma$ from $\sigma_{\max}=10$ down to $\sigma_{\min}=0.01$ on a geometric grid; use the exact score and the probability-flow ODE $d\mathbf{x}/d\sigma=-\sigma\nabla\log p_\sigma(\mathbf{x})$ with Euler steps. Report MMD² for 20, 50 and 200 steps.

<details markdown="1"><summary>Solution</summary>

For VE, $p_\sigma=\sum_k\pi_k\mathcal{N}(\boldsymbol\mu_k,(s^2+\sigma^2)I)$ and the PF-ODE in the variable $\sigma$ is $d\mathbf{x}/d\sigma=-\sigma\nabla\log p_\sigma$ (EDM form).

```python
import math
import torch

torch.manual_seed(0)
K, R, S = 8, 2.0, 0.1
ang = torch.arange(K) * 2 * math.pi / K
MU = R * torch.stack([ang.cos(), ang.sin()], 1)
data = lambda n: MU[torch.randint(0, K, (n,))] + S * torch.randn(n, 2)

def score(x, sigma):
    var = S ** 2 + sigma ** 2
    diff = x[:, None, :] - MU[None]
    r = torch.softmax(-(diff ** 2).sum(-1) / (2 * var), 1)
    return -(r[..., None] * diff).sum(1) / var

def ve_ode(n, steps, s_max=10.0, s_min=0.01):
    sig = torch.exp(torch.linspace(math.log(s_max), math.log(s_min), steps + 1))
    x = s_max * torch.randn(n, 2)                 # p_sigma_max is ~ N(0, s_max^2 I)
    for i in range(steps):
        x = x + (sig[i + 1] - sig[i]) * (-sig[i] * score(x, sig[i]))
    return x

def mmd2(x, y, bw=0.2):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    m, n = len(x), len(y)
    return ((k(x, x).sum() - m) / (m * (m - 1)) + (k(y, y).sum() - n) / (n * (n - 1)) - 2 * k(x, y).mean()).item()

ref = data(2000)
for steps in [20, 50, 200]:
    print(f"VE PF-ODE, {steps:3d} Euler steps: MMD2 {mmd2(ve_ode(2000, steps), ref):.5f}")
```

The VE process never shrinks the data; instead $\sigma_{\max}$ must be large compared with the data's extent (here 10 vs radius 2) so that the start distribution $\mathcal{N}(0,\sigma_{\max}^2I)$ is accurate. The geometric grid spends equal effort per decade of $\sigma$. Printed: MMD² `0.00075` with 20 steps, `0.00004` with 50 and `-0.00006` with 200 (the last two are at the noise floor).

</details>

**Exercise 20.8 (★★).** For the two Gaussian classes of Section 20.7 (at $t=0$), verify that the classifier-free guided score $(1+w)\nabla\log p(\mathbf{x}\mid c)-w\nabla\log p(\mathbf{x})$ equals $\nabla\log p(\mathbf{x}\mid c)+w\nabla\log p(c\mid\mathbf{x})$ at a few points, using autograd on the exact log-densities.

<details markdown="1"><summary>Solution</summary>

Bayes: $\log p(c\mid\mathbf{x})=\log p(\mathbf{x}\mid c)+\log p(c)-\log p(\mathbf{x})$, so $\nabla\log p(c\mid\mathbf{x})=\nabla\log p(\mathbf{x}\mid c)-\nabla\log p(\mathbf{x})$; substituting gives the identity.

```python
import torch

MU = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
log_cond = lambda x, c: -0.5 * ((x - MU[c]) ** 2).sum(1)
log_marg = lambda x: torch.logsumexp(torch.stack([log_cond(x, 0), log_cond(x, 1)]), 0)
log_cls = lambda x, c: log_cond(x, c) - log_marg(x)          # uniform class prior cancels

grad = lambda fn, x: torch.autograd.grad(fn(x).sum(), x)[0]
x = torch.tensor([[0.3, -1.0], [-2.0, 0.5], [1.5, 1.5]], requires_grad=True)
w, c = 2.0, 0
cfg = (1 + w) * grad(lambda z: log_cond(z, c), x) - w * grad(log_marg, x)
cls = grad(lambda z: log_cond(z, c), x) + w * grad(lambda z: log_cls(z, c), x)
print(cfg.numpy().round(5))
print("identical:", torch.allclose(cfg, cls))
```

The identity holds exactly at the clean level; in a diffusion model it holds for each noised marginal $p_t$, which is why CFG needs no separate classifier. Printed: the guided scores `[[-3.88262 1.] [0.92806 -0.5] [-6.3103 -1.5]]` and `identical: True`.

</details>

**Exercise 20.9 (★★).** For 1-D flow matching with source $\mathcal{N}(0,1)$, target $\mathcal{N}(m,s^2)$ and the linear path, derive the optimal velocity $u(x,t)=\mathbb{E}[x_1-x_0\mid x_t=x]$ in closed form and check it against a Monte Carlo estimate (binning) at $t=0.5$.

<details markdown="1"><summary>Solution</summary>

$(x_t,\ x_1-x_0)$ is jointly Gaussian: $x_t=(1-t)x_0+tx_1$ has mean $tm$ and variance $V=(1-t)^2+t^2s^2$; $d=x_1-x_0$ has mean $m$; $\mathrm{Cov}(x_t,d)=-(1-t)+ts^2$. Hence $u(x,t)=m+\frac{ts^2-(1-t)}{V}(x-tm)$ — linear in $x$, so the flow between Gaussians is exactly solvable.

```python
import torch

torch.manual_seed(0)
m, s, t = 2.0, 0.5, 0.5
x0, x1 = torch.randn(2_000_000), m + s * torch.randn(2_000_000)
xt, d = (1 - t) * x0 + t * x1, x1 - x0
V = (1 - t) ** 2 + t ** 2 * s ** 2
u = lambda x: m + (t * s ** 2 - (1 - t)) / V * (x - t * m)
for centre in [0.0, 1.0, 2.0]:
    sel = (xt - centre).abs() < 0.02
    print(f"x={centre}: Monte Carlo E[d|x_t] = {d[sel].mean().item():.4f}   closed form = {u(torch.tensor(centre)).item():.4f}")
```

The binned conditional means match the formula to two or three decimals. This closed form is also a convenient unit test for a flow-matching training loop on Gaussian data. Printed: `3.1952` vs `3.2000` at $x=0$, `2.0005` vs `2.0000` at $x=1$, `0.7961` vs `0.8000` at $x=2$.

</details>

**Exercise 20.10 (★★).** Count the **number of function evaluations** (NFE) for: DDPM with 1000 steps; DDIM with 50 steps; Heun with 18 steps (EDM; the last step is Euler); each of these with classifier-free guidance. Why do people report NFE rather than steps?

<details markdown="1"><summary>Solution</summary>

```python
samplers = {"DDPM 1000 steps": 1000, "DDIM 50 steps": 50, "Heun 18 steps (EDM)": 2 * 18 - 1}
for name, nfe in samplers.items():
    print(f"{name:20s} NFE={nfe:5d}   with CFG: {2 * nfe:5d} (or {nfe} batched calls of double size)")
```

Heun uses two evaluations per step except the final one (35 for 18 steps); guidance doubles the evaluations (conditional and unconditional), though both are usually computed in one batched call. NFE, not step count, measures compute — a 10-step second-order sampler can cost as much as a 20-step first-order one. Printed: NFE 1000, 50 and 35, doubling to 2000, 100 and 70 with CFG.

</details>

**Exercise 20.11 (★★).** For the linear velocity field $\mathbf{v}(\mathbf{x})=A\mathbf{x}$ the flow map after time 1 is $e^{A}$, so $\log|\det J|=\operatorname{tr}A$. Verify the instantaneous change of variables numerically: integrate $\mathbf{x}$ and $\int\nabla\cdot\mathbf{v}\,dt$ with Euler steps, computing the divergence with autograd, and compare the log-density change with $\operatorname{tr}A$ and with `slogdet(matrix_exp(A))`.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
A = torch.tensor([[0.3, -1.0], [0.5, -0.8]], dtype=torch.float64)
v = lambda x: x @ A.T

def divergence(x):
    x = x.detach().requires_grad_(True)
    out = v(x)
    return sum(torch.autograd.grad(out[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(2))

x = torch.randn(3, 2, dtype=torch.float64)
div_int, n = torch.zeros(3, dtype=torch.float64), 1000
for _ in range(n):
    div_int += divergence(x) / n
    x = x + v(x) / n
print("integrated divergence:", div_int.numpy().round(6))
print("trace A:", torch.trace(A).item(), "  logdet expm(A):", torch.linalg.slogdet(torch.linalg.matrix_exp(A)).logabsdet.item())
```

For a linear field the divergence is the constant $\operatorname{tr}A=-0.5$, and $\log|\det e^{A}|=\operatorname{tr}A$ (Jacobi's formula). The density of a transported point changes by $-\int\nabla\cdot\mathbf{v}\,dt$, the continuous analogue of a flow's log-determinant. Printed: `integrated divergence: [-0.5 -0.5 -0.5]`, `trace A: -0.5` and `logdet expm(A): -0.5000000000000004`.

</details>

**Exercise 20.12 (★★★).** Compute the "true ELBO" weights of the $\boldsymbol\epsilon$-loss, $\lambda_t=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}$ with $\sigma_t^2=\beta_t$, for the linear schedule ($T=1000$). Show which time steps dominate and explain why Ho et al. found $L_{\text{simple}}$ (all weights 1) better for sample quality but worse for likelihood.

<details markdown="1"><summary>Solution</summary>

With $\sigma_t^2=\beta_t$, $\lambda_t=\frac{\beta_t}{2\alpha_t(1-\bar\alpha_t)}$.

```python
import torch

T = 1000
betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)
lam = betas / (2 * alphas * (1 - abar))
print("lambda_t at t = 1, 10, 100, 500, 1000:", [f"{lam[i].item():.4f}" for i in [0, 9, 99, 499, 999]])
share = lam[:10].sum() / lam.sum()
print(f"share of total weight in the first 10 of 1000 steps: {share.item():.3f}")
```

$\lambda_t$ is $0.5$ at $t=1$, $0.07$ at $t=10$ and about $0.005$–$0.01$ for the rest of the chain, so the first 10 of 1000 steps carry 17% of the total weight: the ELBO concentrates on the first few, nearly noise-free steps — the ones that determine fine, imperceptible detail and dominate log-likelihood. $L_{\text{simple}}$ re-weights towards larger $t$, where the global structure of a sample is decided, improving FID at the cost of NLL. Improved DDPM (Nichol & Dhariwal 2021) and VDM (Kingma et al. 2021) recover good likelihoods with learned variances or learned schedules. Printed: `['0.5001', '0.0737', '0.0101', '0.0055', '0.0102']` and a share of `0.173`.

</details>

**Exercise 20.13 (★★★).** **Minibatch optimal-transport coupling.** For batches of 256 Gaussian noise points and 256 two-moons points, compare the mean squared pairing distance $\mathbb{E}\|\mathbf{x}_1-\mathbf{x}_0\|^2$ under random pairing and under the optimal assignment (`scipy.optimize.linear_sum_assignment`), and count how many pairs of straight segments cross in 2-D. Why does a better coupling give straighter learned flows?

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
from scipy.optimize import linear_sum_assignment

torch.manual_seed(0)

def moons(n, noise=0.05):
    t = torch.rand(n) * math.pi
    up = torch.rand(n) < 0.5
    x = torch.where(up, torch.cos(t), 1 - torch.cos(t))
    y = torch.where(up, torch.sin(t), 0.5 - torch.sin(t))
    return (torch.stack([x, y], 1) + noise * torch.randn(n, 2) - torch.tensor([0.5, 0.25])) / 0.5

def crossings(a, b):                              # number of crossing segment pairs a_i -> b_i
    def orient(p, q, r):
        return torch.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    A, B = a[:, None], b[:, None]
    C, D = a[None], b[None]
    cross = (orient(A, B, C) != orient(A, B, D)) & (orient(C, D, A) != orient(C, D, B))
    return int(cross.triu(1).sum())

x0, x1 = torch.randn(256, 2), moons(256)
rows, cols = linear_sum_assignment(torch.cdist(x0, x1).pow(2).numpy())
x1_ot = x1[torch.as_tensor(cols)]
print(f"random pairing: mean |x1-x0|^2 = {(x1 - x0).pow(2).sum(1).mean():.3f}, crossings = {crossings(x0, x1)}")
print(f"OT pairing    : mean |x1-x0|^2 = {(x1_ot - x0).pow(2).sum(1).mean():.3f}, crossings = {crossings(x0, x1_ot)}")
```

The optimal assignment minimises the total squared distance, cutting it by a factor of almost five, and the number of crossing segment pairs collapses. For the squared cost, segments may still cross *in space* (swapping crossing endpoints need not lower the squared cost), but optimal-transport trajectories never pass through the same point *at the same time* (cyclical monotonicity), which is what matters for a time-dependent velocity field. When conditional paths do not collide, the marginal velocity at each point is (nearly) the conditional one, the CFM loss can approach zero, and the learned flow is (nearly) straight — the same effect reflow achieves with a second training run, here obtained per minibatch. Printed: random pairing: mean squared distance `5.438` and `6790` crossing pairs; OT pairing: `1.163` and `195`.

</details>

**Exercise 20.14 (★★★).** Show numerically that the probability-flow ODE preserves the marginals: for 1-D Gaussian data $\mathcal{N}(1.5,0.3^2)$ and the continuous VP SDE of Section 20.5, integrate the PF-ODE from $\mathcal{N}(0,1)$ at $t=1$ down to $t=0.5$ and $t=10^{-3}$, and compare the mean and standard deviation with the exact marginals.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
m, s = 1.5, 0.3
beta = lambda t: 0.1 + 19.9 * t
abar = lambda t: math.exp(-(0.1 * t + 0.5 * 19.9 * t ** 2))

def exact(t):
    a = abar(t)
    return math.sqrt(a) * m, math.sqrt(a * s ** 2 + 1 - a)

def score(x, t):
    mu, sd = exact(t)
    return -(x - mu) / sd ** 2

mu1, sd1 = exact(1.0)
x = mu1 + sd1 * torch.randn(100_000, dtype=torch.float64)   # exact p_1 (almost N(0,1))
ts = torch.linspace(1.0, 1e-3, 2001, dtype=torch.float64)
for i in range(2000):
    t, h = ts[i].item(), (ts[i + 1] - ts[i]).item()
    x = x + h * (-0.5 * beta(t) * (x + score(x, t)))
    if abs(ts[i + 1].item() - 0.5) < 2.5e-4 or i == 1999:
        tt = ts[i + 1].item()
        print(f"t={tt:.3f}: ODE mean {x.mean().item():.4f} std {x.std().item():.4f}   "
              f"exact mean {exact(tt)[0]:.4f} std {exact(tt)[1]:.4f}")
```

At both times the ODE's empirical mean and standard deviation match the exact marginals: the deterministic flow transports the whole distribution along the same path of marginals as the stochastic process, even though individual trajectories are completely different. Printed: at $t=0.5$ the ODE gives mean `0.4208`, std `0.9676` against the exact `0.4218`, `0.9634`; at $t=0.001$ it gives `1.5001`, `0.3012` against `1.4999`, `0.3002`.

</details>

**Exercise 20.15 (★★★).** **Inpainting by replacement.** With the exact ring prior, condition on a *known* coordinate $x_1=1.3$ (no noise) by replacing, after every reverse DDPM step, the first coordinate of $\mathbf{x}_{t-1}$ with a correctly noised version of the known value, $\sqrt{\bar\alpha_{t-1}}\,1.3+\sqrt{1-\bar\alpha_{t-1}}\,\epsilon$. Compare the resulting distribution of $x_2$ with the exact conditional, which puts half its mass near each of $x_2=\pm\sqrt2$ (the centres of the two ring components nearest to $x_1=1.3$).

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
K, R, S = 8, 2.0, 0.1
ang = torch.arange(K) * 2 * math.pi / K
MU = R * torch.stack([ang.cos(), ang.sin()], 1)
T = 200
f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + 0.008) / 1.008 * math.pi / 2) ** 2
betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
alphas, abar = 1 - betas, torch.cumprod(1 - betas, 0)

def eps_star(x, t):
    a = abar[t]
    var = a * S ** 2 + 1 - a
    diff = x[:, None, :] - a.sqrt() * MU[None]
    r = torch.softmax(-(diff ** 2).sum(-1) / (2 * var), 1)
    return (1 - a).sqrt() * (r[..., None] * diff).sum(1) / var

known, n = 1.3, 4000
x = torch.randn(n, 2)
for t in reversed(range(T)):
    e = eps_star(x, t)
    mean = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
    x = mean + betas[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    a_prev = abar[t - 1] if t > 0 else torch.tensor(1.0)
    x[:, 0] = a_prev.sqrt() * known + (1 - a_prev).sqrt() * torch.randn(n)   # replace the known coordinate
print(f"exact conditional: modes at x2 = +-{MU[1, 1].item():.3f}, weight 0.5 each, std {S}")
print(f"replacement: fraction x2>0 {(x[:, 1] > 0).float().mean():.3f}   mean |x2| {x[:, 1].abs().mean():.3f}   "
      f"std of |x2| {x[:, 1].abs().std():.3f}")
```

Replacement (the core of RePaint, Lugmayr et al. 2022) is cheap and keeps the known coordinate exact, but it is only approximately a conditional sampler: the unknown coordinate is generated without seeing the known one at full resolution, so harmonisation errors appear; RePaint adds "resampling" (jumping back and forth in $t$) to reduce them. Here the mode *weights* come out right (`0.495` of samples with $x_2>0$), but the shape is visibly wrong: the mean of $|x_2|$ is `1.266` instead of `1.414`, and its spread is `0.433` instead of `0.1`, because early in the reverse process the unknown coordinate was generated for a known coordinate it could not yet "see", and some samples never recover. Compare with DPS in Section 20.11, which uses the measurement through the gradient of the denoiser instead. Printed: `exact conditional: modes at x2 = +-1.414, weight 0.5 each, std 0.1` and `replacement: fraction x2>0 0.495   mean |x2| 1.266   std of |x2| 0.433`.

</details>

---

## 20.14 Projects

!!! example "Project 20.1 — A latent diffusion model end to end"
    Train a small convolutional VAE ([Chapter 18](18-autoencoders-vaes.md)) on procedurally generated $32\times32$ images (shapes with random colour, position, size), freeze it, and train a diffusion or flow-matching model in its $8\times8\times4$ latent space with classifier-free guidance on the shape class. Compare against pixel-space diffusion at equal compute: sample quality (precision/recall on hand-crafted features), training time per step, and sampling time. Ablate the latent scaling factor (normalise latents to unit variance — the "0.18215" of Stable Diffusion).

!!! example "Project 20.2 — Diffusion surrogate for a stochastic PDE (science)"
    Generate solutions of a 1-D or 2-D stochastic PDE (e.g. a stochastic heat equation or a Gaussian random field with a Matérn covariance at several correlation lengths) with a cheap numerical solver. Train a conditional diffusion or flow-matching model to produce new realisations given the physical parameters. Validate with physically meaningful statistics: the two-point correlation function, power spectrum and probability distribution of the field, compared with the solver and with the analytic covariance. Report where the generative model fails (tails, long-range correlations) and how the number of sampling steps affects each statistic.

!!! example "Project 20.3 — Posterior sampling for a deconvolution problem (science)"
    Choose a 1-D signal class from spectroscopy (sums of Lorentzian peaks on a smooth background). Train a diffusion prior on clean simulated spectra, then solve deconvolution and denoising problems $\mathbf{y}=A\mathbf{x}+\mathbf{n}$ with DPS, with an SVD-based method (DDRM-style) and with a classical baseline (Tikhonov or Richardson–Lucy). On held-out synthetic data with known ground truth, compare reconstruction error, peak-position accuracy and the calibration of posterior uncertainty (coverage of credible intervals).

!!! example "Project 20.4 — One-step generation by distillation"
    Starting from the flow-matching model of Section 20.8, compare three routes to one-step generation on two moons and the 8-Gaussian ring: (a) reflow (Section 20.9), (b) progressive distillation (Salimans & Ho 2022: repeatedly train a student to match two teacher steps with one), (c) consistency training/distillation (Song et al. 2023). Report MMD and mode coverage at 1, 2 and 4 steps, training cost, and failure modes.

---

## 20.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Few-step sampling without quality loss | Consistency models, rectified flow + distillation, adversarial distillation, shortcut models, higher-order ODE solvers | ICML, NeurIPS, ICLR |
| Theory: why diffusion models generalise rather than memorise | Score estimation error analysis, inductive biases of U-Nets/transformers, phase transitions with dataset size | NeurIPS, COLT, PNAS |
| Exact and calibrated posterior sampling for inverse problems | Sequential Monte Carlo with diffusion priors, twisted diffusion samplers, plug-and-play with guarantees | ICLR, NeurIPS, SIAM Imaging Sciences |
| Generative models for molecules and materials that respect physics | E(3)-equivariant diffusion, flow matching on manifolds (torsions, lattices), energy-guided sampling, Boltzmann emulators | Nature, Nature Machine Intelligence, ICML, PRL |
| Discrete and structured data | Masked/discrete diffusion for text and graphs, discrete flow matching, diffusion language models | ICML, NeurIPS, ACL |

---

## 20.16 Summary

* A diffusion model fixes a **forward process** $\mathbf{x}_t=\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon$ and learns to reverse it; the schedule matters through $\bar\alpha_t$ (or the SNR), whose terminal value must be near zero.
* The ELBO reduces to regressions; **$L_{\text{simple}}$** trains $\boldsymbol\epsilon_\theta$ by MSE at random $t$. $\boldsymbol\epsilon$-, $\mathbf{x}_0$- and $\mathbf{v}$-prediction are interconvertible and differ in implied weighting.
* An $\boldsymbol\epsilon$-predictor is a **score model**: $\nabla\log p_t=-\boldsymbol\epsilon/\sqrt{1-\bar\alpha_t}$; Tweedie gives the optimal denoiser; annealed noise levels fix Langevin's mode-weight problem.
* In continuous time, sampling solves the **reverse SDE** or the **probability-flow ODE**; the ODE is deterministic, invertible and converges in fewer steps. **DDIM** is the discrete ODE sampler and works with any step subsequence.
* **Classifier-free guidance** trains with label dropout and samples with $(1+w)\boldsymbol\epsilon_c-w\boldsymbol\epsilon_\varnothing$, approximately sampling $p(\mathbf{x}\mid c)p(c\mid\mathbf{x})^w$.
* **Flow matching** regresses a velocity field on $\mathbf{x}_1-\mathbf{x}_0$ along straight paths; **reflow** and OT couplings straighten the flow so 1–2 Euler steps suffice.
* For images use a time-conditioned U-Net (GroupNorm, FiLM, skips), EMA weights, $\hat{\mathbf{x}}_0$ clipping, and consider latent diffusion and min-SNR weighting.
* Diffusion priors plus physics forward models solve **inverse problems** (DPS and relatives); test such samplers against exact posteriors on synthetic problems first.
* Test every sampler with an **exact denoiser** (Gaussian mixtures) before blaming the network.

**Quiz:** [100 questions on this chapter](../quizzes/20-diffusion-flow-matching-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.GroupNorm`, `torch.nn.ConvTranspose2d`, `torch.optim.swa_utils.AveragedModel`, `torch.autograd.grad`, `torch.func` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
* J. Sohl-Dickstein et al., "Deep Unsupervised Learning using Nonequilibrium Thermodynamics", ICML 2015.
* J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020.
* Y. Song, S. Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution", NeurIPS 2019; Y. Song et al., "Score-Based Generative Modeling through Stochastic Differential Equations", ICLR 2021.
* J. Song, C. Meng, S. Ermon, "Denoising Diffusion Implicit Models", ICLR 2021.
* A. Nichol, P. Dhariwal, "Improved Denoising Diffusion Probabilistic Models", ICML 2021; P. Dhariwal, A. Nichol, "Diffusion Models Beat GANs on Image Synthesis", NeurIPS 2021.
* J. Ho, T. Salimans, "Classifier-Free Diffusion Guidance", 2021/2022.
* T. Karras, M. Aittala, T. Aila, S. Laine, "Elucidating the Design Space of Diffusion-Based Generative Models" (EDM), NeurIPS 2022.
* R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022; W. Peebles, S. Xie, "Scalable Diffusion Models with Transformers", ICCV 2023.
* Y. Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023; X. Liu, C. Gong, Q. Liu, "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", ICLR 2023; M. Albergo, E. Vanden-Eijnden, "Building Normalizing Flows with Stochastic Interpolants", ICLR 2023; A. Tong et al., "Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport", TMLR 2024.
* T. Salimans, J. Ho, "Progressive Distillation for Fast Sampling of Diffusion Models", ICLR 2022; Y. Song et al., "Consistency Models", ICML 2023.
* H. Chung et al., "Diffusion Posterior Sampling for General Noisy Inverse Problems", ICLR 2023.
* T. Hang et al., "Efficient Diffusion Training via Min-SNR Weighting Strategy", ICCV 2023.
