# Chapter 18 — Autoencoders and variational autoencoders

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Build undercomplete, deep and convolutional autoencoders in PyTorch, and prove numerically that a linear autoencoder learns the PCA subspace.
    2. Use denoising, sparse and contractive regularization, and compute Jacobian penalties with autograd.
    3. Derive the evidence lower bound (ELBO) and the closed-form Gaussian KL divergence, and verify them with `torch.distributions`.
    4. Explain the reparameterization trick, distinguish `rsample` from `sample`, and compare pathwise and score-function gradient estimators.
    5. Implement and train a VAE with correct loss reductions; diagnose posterior collapse with active units, and fix it with KL annealing or free bits.
    6. Train $\beta$-VAEs and conditional VAEs, read the rate–distortion trade-off, and analyze latent spaces (interpolation, traversals, aggregated posterior, importance-weighted likelihood estimates).
    7. Implement a VQ-VAE quantizer with the straight-through estimator, and use autoencoders for anomaly detection and inverse problems in science.

**Prerequisites:** [Chapter 5](05-autograd-advanced.md) (Jacobians, `torch.func`), [Chapter 6](06-numerics-linalg.md) (SVD, random numbers, numerical stability), [Chapter 8](08-losses-optimizers.md) (losses and reductions), [Chapter 13](13-cnns.md) (convolutions and transposed convolutions). Generative models that build on this chapter: GANs and normalizing flows in [Chapter 19](19-gans-flows.md), diffusion models in [Chapter 20](20-diffusion-flow-matching.md).

Throughout the chapter we use synthetic data whose **true generative factors we know**, so every claim about latent spaces can be checked: 1-D "spectra" (a single peak with a random position, width and amplitude, sampled on 64 points), and 16×16 images of a disk with random position and radius.

---

## 18.1 Autoencoders and their relation to PCA

An **autoencoder** (AE) is a pair of maps: an **encoder** $f_\phi:\mathbb R^D\to\mathbb R^k$ producing a code $\mathbf z=f_\phi(\mathbf x)$, and a **decoder** $g_\theta:\mathbb R^k\to\mathbb R^D$ producing a reconstruction $\hat{\mathbf x}=g_\theta(\mathbf z)$, trained to minimize a reconstruction loss such as $\frac1N\sum_n\|\mathbf x_n-g_\theta(f_\phi(\mathbf x_n))\|^2$. With $k<D$ (**undercomplete**), the bottleneck forces the network to keep only the information needed to rebuild the input: a learned, nonlinear compression.

**The linear case is PCA.** If encoder and decoder are linear, $\hat{\mathbf x}=W_d W_e\mathbf x$ (centered data), the product $W_dW_e$ has rank at most $k$, and by the Eckart–Young theorem the best rank-$k$ approximation of the data matrix in Frobenius norm is its truncated SVD. Hence the optimal linear AE spans the same subspace as the top-$k$ principal components (Baldi and Hornik, 1989). It does **not** in general recover the principal directions themselves: any invertible $k\times k$ matrix $M$ gives the same reconstruction with $W_e\to MW_e$, $W_d\to W_dM^{-1}$. Only the subspace is identified, a first example of the non-identifiability of latent representations.

To compare subspaces we use **principal angles**: if $Q_1,Q_2$ are orthonormal bases, the singular values of $Q_1^\top Q_2$ are the cosines of the angles between the subspaces; all cosines equal to 1 means identical subspaces.

```python
import torch, torch.nn as nn
torch.manual_seed(0)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

X, factors = make_spectra(2000)
mean = X.mean(0)
Xc = X - mean
k = 3

# PCA via SVD of the centered data
U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
Vk = Vh[:k].T                                            # (64, k) principal directions
pca_err = ((Xc - Xc @ Vk @ Vk.T) ** 2).mean().item()
print(f"explained variance of first {k} PCs: {(S[:k]**2).sum() / (S**2).sum():.3f}")
print(f"PCA reconstruction MSE (k={k}): {pca_err:.6f}")

# linear autoencoder trained by gradient descent
enc, dec = nn.Linear(64, k, bias=False), nn.Linear(k, 64, bias=False)
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-2)
for step in range(1500):
    loss = ((dec(enc(Xc)) - Xc) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"linear AE reconstruction MSE:  {loss.item():.6f}")

# compare subspaces: decoder columns vs principal directions
Q_ae, _ = torch.linalg.qr(dec.weight.detach())          # orthonormal basis of the AE subspace
cosines = torch.linalg.svdvals(Q_ae.T @ Vk)
print("cosines of principal angles:", [round(c, 4) for c in cosines.tolist()])
print("decoder columns orthonormal?", torch.allclose(dec.weight.T @ dec.weight, torch.eye(k), atol=1e-2))
```

**What you should see.** The first three principal components explain 79.5% of the variance, and PCA with $k=3$ has a reconstruction MSE of 0.009173. The linear AE, trained by Adam from a random start, reaches the same 0.009173. All three cosines of the principal angles are 1.0: the AE found exactly the PCA subspace. Its decoder columns, however, are **not** orthonormal (`False`): it found a different basis of the same subspace, as the non-identifiability argument predicts.

!!! warning "Center your data, or use biases"
    PCA works on centered data. A linear AE without biases applied to uncentered data must spend one of its $k$ directions on the mean; with biases (the default in `nn.Linear`) it can learn the offset itself. In either case, compare like with like.

---

## 18.2 Deep and convolutional autoencoders

Replacing the linear maps by MLPs lets the AE follow a **curved** low-dimensional manifold. Our spectra are generated by 3 factors, but the map from factors to the 64-dimensional spectrum is very nonlinear (moving a narrow peak is not a linear operation on the samples), so linear methods need many components while a nonlinear AE can in principle succeed with $k=3$.

```python
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

X, _ = make_spectra(4000, seed=0); Xte, _ = make_spectra(1000, seed=1)
mean = X.mean(0)
_, S, Vh = torch.linalg.svd(X - mean, full_matrices=False)
for k in [3, 6, 12]:
    V = Vh[:k].T
    err = (((Xte - mean) @ V @ V.T + mean - Xte) ** 2).mean().item()
    print(f"PCA k={k:2d}: test MSE {err:.5f}")

class AE(nn.Module):
    def __init__(self, k=3, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 64))
    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z

model = AE()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500)
for step in range(1500):
    xb = X[torch.randint(len(X), (128,))]
    loss = ((model(xb)[0] - xb) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
with torch.no_grad():
    rec, z = model(Xte)
print(f"deep AE k= 3: test MSE {((rec - Xte) ** 2).mean().item():.5f}")
print("code shape:", tuple(z.shape))
```

**What you should see.** PCA needs many components for this curved manifold: test MSE 0.00903 with 3 components, 0.00203 with 6 and 0.00011 with 12. The deep AE with a **3-dimensional** code reaches 0.00036, about 25 times better than 3-component PCA, which matches the true number of factors. The code has shape `(1000, 3)`.

### Convolutional autoencoders and transposed convolutions

For images, encoders use strided convolutions and decoders use **transposed convolutions** (`nn.ConvTranspose2d`), the adjoint of a convolution with respect to its input: where a stride-2 convolution maps each output pixel from a $3\times3$ input patch, a stride-2 transposed convolution spreads each input pixel onto a $3\times3$ output patch. Their output size is

$$
H_{\text{out}}=(H_{\text{in}}-1)\,s-2p+d\,(k-1)+\text{output\_padding}+1,
$$

and `output_padding` resolves the ambiguity that several input sizes map to the same strided-conv output size. Transposed convolutions with kernel size not divisible by the stride produce **checkerboard artifacts** (uneven overlap); a common alternative is nearest-neighbor upsampling followed by an ordinary convolution.

For data in $[0,1]$, a sigmoid output with binary cross-entropy is a common choice (a Bernoulli likelihood, 18.6); for real-valued data, a linear output with MSE (a Gaussian likelihood).

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

def make_disks(n, seed=0, size=16):
    g = torch.Generator().manual_seed(seed)
    cx, cy = 4 + 8 * torch.rand(n, generator=g), 4 + 8 * torch.rand(n, generator=g)
    r = 1.5 + 2.5 * torch.rand(n, generator=g)
    yy, xx = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij")
    d = ((xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2).sqrt()
    img = torch.sigmoid(3.0 * (r[:, None, None] - d))          # soft-edged disk in [0, 1]
    return img.unsqueeze(1), torch.stack([cx, cy, r], 1)

X, _ = make_disks(2000)
enc = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.SiLU(),     # 16 -> 8
                    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),    # 8 -> 4
                    nn.Flatten(), nn.Linear(32 * 4 * 4, 3))
dec = nn.Sequential(nn.Linear(3, 32 * 4 * 4), nn.SiLU(), nn.Unflatten(1, (32, 4, 4)),
                    nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.SiLU(),  # 4 -> 8
                    nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1))              # 8 -> 16
x = X[:4]
print("encoder:", tuple(x.shape), "->", tuple(enc(x).shape), "| decoder ->", tuple(dec(enc(x)).shape))
print("without output_padding:", tuple(nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1)(torch.zeros(1, 16, 8, 8)).shape))

opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=3e-3)
for step in range(300):
    xb = X[torch.randint(len(X), (64,))]
    logits = dec(enc(xb))
    loss = F.binary_cross_entropy_with_logits(logits, xb)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    xb = X[:500]
    rec = torch.sigmoid(dec(enc(xb)))
    floor = F.binary_cross_entropy(xb, xb).item()       # BCE of a perfect reconstruction (data entropy)
print(f"BCE after 300 steps: {loss.item():.4f} (perfect reconstruction would give {floor:.4f}); "
      f"pixel MSE {((rec - xb) ** 2).mean().item():.4f}")
```

**What you should see.** The encoder maps `(4, 1, 16, 16)` to `(4, 3)` and the decoder maps back to `(4, 1, 16, 16)`. Without `output_padding`, the transposed convolution maps 8×8 to 15×15, not 16×16. After 300 steps the BCE is 0.0914, compared with the floor of 0.0735 that a perfect reconstruction of these soft-edged images would achieve, and the pixel MSE is 0.0039.

!!! warning "BCE with soft targets does not go to zero"
    With targets in $(0,1)$ (soft edges here, or grayscale images), binary cross-entropy is minimized at $\hat x=x$ but its minimum value is the entropy $-x\log x-(1-x)\log(1-x)>0$, not 0. Compare BCE values with this floor, or report MSE alongside. Also use `binary_cross_entropy_with_logits` on raw decoder outputs rather than `sigmoid` followed by `binary_cross_entropy`: the fused version is numerically stable for large logits.

---

## 18.3 Regularized autoencoders: denoising, sparse, contractive

An overcomplete or very flexible AE can learn the identity map and nothing useful. Three classical regularizers force it to capture structure instead.

**Denoising AE** (DAE; Vincent et al., 2008): corrupt the input $\tilde{\mathbf x}\sim C(\tilde{\mathbf x}\mid\mathbf x)$ (Gaussian noise, masking, salt-and-pepper) and train to reconstruct the **clean** $\mathbf x$. The network must learn the data manifold to undo the corruption. For small Gaussian noise of variance $\sigma^2$, the optimal denoiser satisfies $r(\tilde{\mathbf x})-\tilde{\mathbf x}\approx\sigma^2\nabla_{\mathbf x}\log p(\tilde{\mathbf x})$: a DAE estimates the **score** of the data distribution (Alain and Bengio, 2014; Vincent, 2011). This observation is the seed of score-based diffusion models ([Chapter 20](20-diffusion-flow-matching.md)).

**Sparse AE**: add $\lambda\|\mathbf z\|_1$ (or a KL penalty on average activations) so that each input uses few code units, which can make an overcomplete code interpretable (a theme in modern interpretability with sparse autoencoders on LM activations).

**Contractive AE** (Rifai et al., 2011): penalize the Frobenius norm of the encoder Jacobian, $\lambda\,\|\partial f_\phi(\mathbf x)/\partial\mathbf x\|_F^2$, making the code insensitive to directions off the data manifold. Autograd computes it: with `torch.func.jacrev` and `vmap` we get per-example Jacobians of shape `(B, k, D)`.

```python
import torch, torch.nn as nn
from torch.func import jacrev, vmap, functional_call
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

X, _ = make_spectra(4000, seed=0)
Xte, _ = make_spectra(500, seed=1)
sigma = 0.1
Xte_noisy = Xte + sigma * torch.randn_like(Xte)

def make_ae(k=8):
    return nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, k), nn.SiLU(),
                         nn.Linear(k, 128), nn.SiLU(), nn.Linear(128, 64))

results = {}
for name in ["plain", "denoising"]:
    torch.manual_seed(1)
    ae = make_ae()
    opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
    for step in range(800):
        xb = X[torch.randint(len(X), (128,))]
        inp = xb + sigma * torch.randn_like(xb) if name == "denoising" else xb
        loss = ((ae(inp) - xb) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        results[name] = ((ae(Xte_noisy) - Xte) ** 2).mean().item()
print(f"MSE of the noisy input itself:        {((Xte_noisy - Xte) ** 2).mean().item():.5f}")
for name, v in results.items():
    print(f"{name:9s} AE applied to noisy input: {v:.5f}")

# contractive penalty: per-example encoder Jacobians with torch.func
encoder = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 4))
params = dict(encoder.named_parameters())
def f_single(p, x):
    return functional_call(encoder, p, (x,))
J = vmap(jacrev(f_single, argnums=1), in_dims=(None, 0))(params, X[:16])
print("per-example Jacobian:", tuple(J.shape))
penalty = (J ** 2).sum((1, 2)).mean()
penalty.backward()                                     # differentiable w.r.t. encoder weights
print(f"contractive penalty {penalty.item():.4f}; grad norm of first layer {encoder[0].weight.grad.norm().item():.4f}")
```

**What you should see.** The noisy test input has an MSE of 0.01001 relative to the clean spectra ($\sigma^2=0.01$). The plain AE, applied to noisy inputs it never saw during training, already reduces this to 0.00154: projecting onto a learned low-dimensional manifold removes most off-manifold noise. The denoising AE, trained for exactly this, does better still: 0.00099. The per-example encoder Jacobians have shape `(16, 4, 64)`; the contractive penalty (0.4087 here) is an ordinary differentiable tensor, and its gradient reaches the first layer's weights (norm 0.7337).

---
## 18.4 Latent-variable models and the evidence lower bound

An AE gives codes but no way to **generate** new data: we do not know which codes are valid. A **latent-variable model** specifies a full probabilistic story:

$$
\mathbf z\sim p(\mathbf z)=\mathcal N(\mathbf 0,I),\qquad \mathbf x\mid\mathbf z\sim p_\theta(\mathbf x\mid\mathbf z),\qquad p_\theta(\mathbf x)=\int p_\theta(\mathbf x\mid\mathbf z)\,p(\mathbf z)\,d\mathbf z .
$$

Maximum likelihood needs $\log p_\theta(\mathbf x)$, an integral over $\mathbf z$ that is intractable when the decoder is a neural network. **Variational inference** introduces an approximate posterior $q_\phi(\mathbf z\mid\mathbf x)$ (the **encoder**, or inference network) and bounds the log-likelihood. For any $q$,

$$
\log p_\theta(\mathbf x)=\underbrace{\mathbb E_{q_\phi(\mathbf z\mid\mathbf x)}\big[\log p_\theta(\mathbf x\mid\mathbf z)\big]-D_{\mathrm{KL}}\big(q_\phi(\mathbf z\mid\mathbf x)\,\|\,p(\mathbf z)\big)}_{\text{ELBO }\mathcal L(\theta,\phi;\mathbf x)}+\;D_{\mathrm{KL}}\big(q_\phi(\mathbf z\mid\mathbf x)\,\|\,p_\theta(\mathbf z\mid\mathbf x)\big).
$$

*Derivation in three lines.* Write $\log p(\mathbf x)=\mathbb E_q[\log p(\mathbf x)]$ (it does not depend on $\mathbf z$); use $p(\mathbf x)=p(\mathbf x,\mathbf z)/p(\mathbf z\mid\mathbf x)$; multiply and divide by $q(\mathbf z\mid\mathbf x)$ inside the log and split: $\mathbb E_q[\log\frac{p(\mathbf x,\mathbf z)}{q}]+\mathbb E_q[\log\frac{q}{p(\mathbf z\mid\mathbf x)}]$. The second term is a KL divergence, hence $\ge0$, so the first term, the ELBO, is a lower bound; expanding $p(\mathbf x,\mathbf z)=p(\mathbf x\mid\mathbf z)p(\mathbf z)$ gives the "reconstruction minus KL" form.

Two readings of the ELBO:

- **Reconstruction − regularization**: the first term asks codes to reconstruct the input; the KL asks each posterior to stay close to the prior, so that the prior is a good place to sample from.
- **Compression**: in bits-back coding terms, the KL is the **rate** (information the code carries about $\mathbf x$) and the negative reconstruction term is the **distortion**. 18.8 makes this precise.

Maximizing the ELBO over $\phi$ tightens the bound (it reduces the KL to the true posterior); maximizing over $\theta$ increases the likelihood. A VAE (Kingma and Welling, 2014; Rezende, Mohamed and Wierstra, 2014) does both by stochastic gradient ascent.

**Closed-form KL for diagonal Gaussians.** With $q=\mathcal N(\boldsymbol\mu,\mathrm{diag}\,\boldsymbol\sigma^2)$ and $p=\mathcal N(\mathbf 0,I)$,

$$
D_{\mathrm{KL}}(q\|p)=\frac12\sum_{j=1}^{k}\Big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\Big),
$$

zero exactly when $\boldsymbol\mu=\mathbf 0,\boldsymbol\sigma=\mathbf 1$. Networks usually output $\log\sigma^2$ ("logvar") so that $\sigma^2=e^{\text{logvar}}$ is positive without constraints.

```python
import torch
from torch.distributions import Normal, Independent, kl_divergence
torch.manual_seed(0)

mu = torch.tensor([0.5, -1.0, 2.0])
logvar = torch.tensor([0.0, -2.0, 1.0])
std = (0.5 * logvar).exp()

closed = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum()
q = Independent(Normal(mu, std), 1)                  # treat the 3 dims as one event
p = Independent(Normal(torch.zeros(3), torch.ones(3)), 1)
lib = kl_divergence(q, p)
z = q.sample((200000,))
mc = (q.log_prob(z) - p.log_prob(z)).mean()
print(f"closed form {closed.item():.5f} | torch.distributions {lib.item():.5f} | Monte Carlo {mc.item():.5f}")
print("per-dimension KL:", (0.5 * (mu ** 2 + logvar.exp() - logvar - 1)).tolist())
print("event shape of q:", q.event_shape, "| batch shape:", q.batch_shape,
      "| log_prob of one sample has shape", tuple(q.log_prob(z[0]).shape))
```

**What you should see.** The closed form and `torch.distributions` agree exactly (3.55181 nats), and the Monte Carlo estimate from 200,000 samples gives 3.54007, within sampling error. The per-dimension KLs are 0.125 (only the mean differs from the prior), 1.068 and 2.359. With `Independent`, the event shape is `torch.Size([3])`, the batch shape is empty, and `log_prob` of one 3-vector returns a scalar.

!!! tip "`Independent` and event shapes"
    `Normal(mu, std)` with vector parameters is a *batch* of independent scalar distributions: its `log_prob` returns one value per dimension. Wrapping it in `Independent(..., 1)` reinterprets the last dimension as one multivariate event, so `log_prob` sums over it and `kl_divergence` returns one number per example. Mixing the two up is a common source of KL terms that are off by a factor of $k$ or have the wrong shape.

---

## 18.5 The reparameterization trick

The ELBO's reconstruction term is an expectation over $q_\phi(\mathbf z\mid\mathbf x)$, a distribution that depends on the parameters we differentiate. Naively sampling $\mathbf z$ and backpropagating fails: sampling is not a differentiable operation of $\phi$. Two estimators exist for $\nabla_\phi\mathbb E_{q_\phi}[f(\mathbf z)]$:

- **Pathwise (reparameterization)**: write $\mathbf z=\boldsymbol\mu_\phi+\boldsymbol\sigma_\phi\odot\boldsymbol\epsilon$ with $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,I)$ independent of $\phi$. Then $\mathbb E_q[f(\mathbf z)]=\mathbb E_{\boldsymbol\epsilon}[f(\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon)]$ and the gradient moves inside: $\mathbb E_{\boldsymbol\epsilon}[\nabla_\phi f(\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon)]$. Low variance, requires $f$ differentiable and a reparameterizable distribution.
- **Score function (REINFORCE)**: $\nabla_\phi\mathbb E_q[f]=\mathbb E_q[f(\mathbf z)\nabla_\phi\log q_\phi(\mathbf z)]$. Works for any $f$ and discrete $\mathbf z$, but has high variance ([Chapter 22](22-reinforcement-learning.md) uses it with baselines).

In `torch.distributions`, `dist.rsample()` draws a reparameterized sample through which gradients flow; `dist.sample()` draws a sample **detached** from the graph. `has_rsample` tells you whether a distribution supports it (Normal does; Bernoulli and Categorical do not, though their relaxed versions do).

```python
import torch
from torch.distributions import Normal
torch.manual_seed(0)

mu = torch.tensor(1.0, requires_grad=True)
sigma = torch.tensor(0.5)
q = Normal(mu, sigma)
print("rsample().requires_grad:", q.rsample().requires_grad, "| sample().requires_grad:", q.sample().requires_grad)

# Gradient of E[z^2] with respect to mu; exact answer: d/dmu (mu^2 + sigma^2) = 2 mu = 2
f = lambda z: z ** 2
n = 1000
grads_path, grads_score = [], []
for trial in range(200):
    z = Normal(mu, sigma).rsample((n,))
    (g,) = torch.autograd.grad(f(z).mean(), mu)
    grads_path.append(g.item())
    z = Normal(mu, sigma).sample((n,))                         # no gradient through z
    surrogate = (f(z) * Normal(mu, sigma).log_prob(z)).mean()  # score-function estimator
    (g,) = torch.autograd.grad(surrogate, mu)
    grads_score.append(g.item())
gp, gs = torch.tensor(grads_path), torch.tensor(grads_score)
print(f"pathwise:       mean {gp.mean():.4f}, std {gp.std():.4f}")
print(f"score function: mean {gs.mean():.4f}, std {gs.std():.4f}")
print(f"variance ratio (score / pathwise): {(gs.var() / gp.var()).item():.1f}")
```

**What you should see.** `rsample()` returns a tensor with `requires_grad=True`, `sample()` one with `requires_grad=False`. Both estimators are unbiased for the true gradient 2 (means 1.9983 and 1.9957), but the score-function estimator's standard deviation is 0.1509 versus 0.0306 for the pathwise one: a variance ratio of about 24 with the same number of samples. To match the pathwise accuracy, the score-function estimator would need about 24 times more samples.

!!! warning "`sample()` inside a VAE silently stops learning"
    Writing `z = q.sample()` (or `torch.normal(mu, std)`) in the forward pass of a VAE detaches $\mathbf z$ from $\boldsymbol\mu$ and $\boldsymbol\sigma$: the encoder then receives gradient only from the KL term, which pulls every posterior to the prior. Training runs without errors, the KL goes to zero and the reconstructions become the data mean. Always use `rsample()` or the explicit `mu + std * torch.randn_like(std)`.

---

## 18.6 Implementing a VAE

A VAE for real-valued data with a Gaussian decoder of fixed standard deviation $\sigma_x$:

1. Encoder network outputs $\boldsymbol\mu_\phi(\mathbf x)$ and $\log\boldsymbol\sigma^2_\phi(\mathbf x)$ (two heads, or one head split in two).
2. Sample $\mathbf z=\boldsymbol\mu+e^{\frac12\log\boldsymbol\sigma^2}\odot\boldsymbol\epsilon$.
3. Decoder outputs the mean $\hat{\mathbf x}=g_\theta(\mathbf z)$.
4. Negative ELBO per example:
$$
-\mathcal L=\underbrace{\frac{1}{2\sigma_x^2}\|\mathbf x-\hat{\mathbf x}\|^2+\frac D2\log(2\pi\sigma_x^2)}_{-\log p_\theta(\mathbf x\mid\mathbf z)}+\underbrace{\tfrac12\sum_j(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1)}_{\text{KL}}.
$$
**Sum** over data dimensions and latent dimensions, **average** over the batch. For binary or $[0,1]$ data, the Bernoulli decoder uses `binary_cross_entropy_with_logits(..., reduction="sum")` instead.

The decoder variance $\sigma_x^2$ is not a detail: it sets the relative weight of reconstruction and KL. Small $\sigma_x$ means "reconstruct precisely", large $\sigma_x$ means "stay close to the prior". It can also be learned (Exercise 18.5).

```python
import math
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

class VAE(nn.Module):
    def __init__(self, D=64, k=8, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, D))
    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)        # reparameterization
        return self.dec(z), mu, logvar

def neg_elbo(x, xhat, mu, logvar, sigma_x, beta=1.0):
    D = x.size(1)
    rec = ((x - xhat) ** 2).sum(1) / (2 * sigma_x ** 2) + 0.5 * D * math.log(2 * math.pi * sigma_x ** 2)
    kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)
    return (rec + beta * kl).mean(), rec.mean(), kl.mean()

X, F_true = make_spectra(4000, seed=0); Xte, Fte = make_spectra(1000, seed=1)
sigma_x = 0.05
model = VAE()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(1501):
    xb = X[torch.randint(len(X), (128,))]
    loss, rec, kl = neg_elbo(xb, *model(xb), sigma_x)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        print(f"step {step:4d}: -ELBO {loss.item():9.2f} = rec {rec.item():9.2f} + KL {kl.item():6.2f}")

model.eval()
with torch.no_grad():
    loss, rec, kl = neg_elbo(Xte, *model(Xte), sigma_x)
    mu = model.enc(Xte).chunk(2, -1)[0]
    print(f"test: -ELBO {loss.item():.2f} nats per spectrum, KL {kl.item():.2f} nats, "
          f"reconstruction MSE {((model.dec(mu) - Xte) ** 2).mean().item():.5f}")
    samples = model.dec(torch.randn(5, 8))                          # generation: z ~ prior
    print("generated spectra: max values", [round(v, 3) for v in samples.max(1).values.tolist()],
          "| argmax positions", samples.argmax(1).tolist())
```

**What you should see.** At step 0 the negative ELBO is 770.78 nats, almost all reconstruction (the untrained decoder outputs roughly zero, and each squared error is divided by $2\sigma_x^2=0.005$); the KL is 0.02 because the initial encoder outputs posteriors close to the prior. By step 1500 the negative ELBO is −114.11 (negative because a Gaussian density with $\sigma_x=0.05$ exceeds 1, so its log is positive: this is a density, not a probability), with the KL settling around 13.5 nats. On the test set: −ELBO = −113.61 nats per spectrum, KL 13.58 nats, and a reconstruction MSE (from the posterior mean) of 0.00020. Five spectra generated from the prior have peaks at grid positions 26–47, inside the training range of about 13–50, but several have maxima (0.174, 0.286, 0.359) below the smallest training amplitude of 0.5: parts of the prior that the encoder never uses decode to blends. Section 18.10 returns to these "holes".

!!! warning "The reduction trap: an accidental $\beta$"
    A very common bug is `F.mse_loss(xhat, x)` (mean over **all** elements) plus a KL summed over latent dimensions. The mean divides the reconstruction term by $D$ (and ignores $1/2\sigma_x^2$), which is equivalent to a $\beta$-VAE with $\beta=2\sigma_x^2 D$ relative to the intended model. With $D=784$ that is a huge KL weight, the posterior collapses and samples are blurry. Exercise 18.3 quantifies this. Write the likelihood explicitly, with sums over dimensions.

---

## 18.7 Posterior collapse, active units, annealing and free bits

**Posterior collapse** means $q_\phi(\mathbf z\mid\mathbf x)\approx p(\mathbf z)$ for some or all latent dimensions: they carry no information about $\mathbf x$ and the decoder ignores them. It happens when the KL "price" of using a dimension exceeds its reconstruction benefit: large $\beta$ or decoder variance, a decoder powerful enough to model $\mathbf x$ without $\mathbf z$ (autoregressive decoders, Chapter 16), or an optimization path where the KL wins early.

A simple diagnostic is the number of **active units** (Burda et al., 2016): dimension $j$ is active if $A_j=\mathrm{Cov}_{\mathbf x}\big(\mathbb E_{q}[z_j\mid\mathbf x]\big)>0.01$. Inactive dimensions have posterior means that do not vary across inputs, and per-dimension KL near zero.

Remedies:

- **KL annealing** (Bowman et al., 2016): multiply the KL by $\beta_t$ increasing from 0 to 1 during the first part of training, so the decoder learns to use $\mathbf z$ before the KL penalty bites.
- **Free bits** (Kingma et al., 2016): replace each dimension's KL by $\max(\lambda, \mathrm{KL}_j)$ (averaged over the batch), so the model is not penalized for using up to $\lambda$ nats per dimension.
- Weaker decoders, skip connections from $\mathbf z$, or a smaller decoder variance.

Our spectra have 3 true factors and the VAE has 8 latent dimensions. How many become active depends on how much the likelihood rewards precision, i.e. on $\sigma_x$:

```python
import math
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

class VAE(nn.Module):
    def __init__(self, D=64, k=8, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, D))
    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        return self.dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu)), mu, logvar

X, _ = make_spectra(4000, seed=0); Xte, _ = make_spectra(1000, seed=1)

def train(sigma_x, free_bits=0.0, anneal=0, steps=800):
    torch.manual_seed(1)
    m = VAE(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for step in range(steps):
        xb = X[torch.randint(len(X), (128,))]
        xhat, mu, logvar = m(xb)
        rec = ((xb - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2)
        kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)       # (k,) batch-averaged
        kl = torch.clamp(kl_dim, min=free_bits).sum()
        beta = min(1.0, step / anneal) if anneal else 1.0
        loss = rec + beta * kl
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _, mu, logvar = m(Xte)
        A = mu.var(0)                                                       # Cov_x(E[z|x])
        kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)
        mse = ((m.dec(mu) - Xte) ** 2).mean().item()
    return (A > 0.01).sum().item(), kl_dim, mse

for sigma_x in [0.02, 0.1, 0.5]:
    active, kl_dim, mse = train(sigma_x)
    print(f"sigma_x={sigma_x:4}: active units {active}/8, total KL {kl_dim.sum():6.2f} nats, "
          f"recon MSE {mse:.5f}, per-dim KL {[round(v, 2) for v in kl_dim.tolist()]}")
active, kl_dim, mse = train(0.5, free_bits=0.5)
print(f"sigma_x= 0.5 with free bits 0.5: active units {active}/8, total KL {kl_dim.sum():.2f}, recon MSE {mse:.5f}")
```

**What you should see.** With $\sigma_x=0.02$ all 8 units are active, the total KL is 32.87 nats spread over every dimension (3.3–5.1 each), and the reconstruction MSE is 0.00050. With $\sigma_x=0.1$ the KL drops to 8.22 nats and is concentrated in about five dimensions (two carry only 0.03 nats, though their means still vary enough to pass the 0.01 threshold); MSE 0.00140. With $\sigma_x=0.5$ the model collapses to **2** active units (two dimensions with 0.92 nats each, the rest exactly 0.0) for a 3-factor dataset, and the reconstruction MSE is 0.00586. Adding free bits of 0.5 nats per dimension at the same $\sigma_x=0.5$ makes all 8 units active again (total KL 3.73) and improves the MSE to 0.00372.

!!! note "Collapse is not always a bug"
    Switching off dimensions that are not worth their KL cost is the VAE doing **automatic relevance determination**, and how many dimensions are "worth it" depends on how precisely the likelihood asks for reconstruction: with a very sharp likelihood the VAE spreads information over all 8 dimensions, with a moderate one it concentrates it in a few. Collapse is a problem when dimensions you *need* are switched off: at $\sigma_x=0.5$ only 2 dimensions survive for 3 true factors, which shows up as poor reconstructions with a small total KL.

---
## 18.8 β-VAE, rate–distortion and disentanglement

The **$\beta$-VAE** (Higgins et al., 2017) multiplies the KL term by $\beta$:

$$
\mathcal L_\beta=\mathbb E_q[\log p_\theta(\mathbf x\mid\mathbf z)]-\beta\,D_{\mathrm{KL}}(q_\phi(\mathbf z\mid\mathbf x)\|p(\mathbf z)).
$$

$\beta=1$ is the ELBO; $\beta>1$ pressures the posterior toward the factorized prior, which was observed to encourage **disentangled** codes (each latent dimension tracking one generative factor) at the price of worse reconstructions; $\beta<1$ favors reconstruction.

**Rate–distortion view** (Alemi et al., 2018). Define the **rate** $R=\mathbb E_{\mathbf x}D_{\mathrm{KL}}(q(\mathbf z\mid\mathbf x)\|p(\mathbf z))$ (an upper bound on the mutual information between $\mathbf x$ and $\mathbf z$ under the encoder) and the **distortion** $D=-\mathbb E_{\mathbf x}\mathbb E_q\log p(\mathbf x\mid\mathbf z)$. Then $-\text{ELBO}=D+R$, and the $\beta$-VAE minimizes $D+\beta R$: a Lagrangian that traces out the rate–distortion curve. Many models with the *same* ELBO can sit at very different points on this curve (high rate with good reconstructions, or near-zero rate with an expressive decoder), which is why the ELBO alone does not tell you whether the latents are useful. Report $R$ and $D$ separately.

**Measuring disentanglement.** With known factors we can check directly: for each true factor, find the latent dimension whose posterior mean correlates most strongly with it. Scores such as MIG (mutual information gap) formalize this. Locatello et al. (2019) showed that without inductive biases or supervision, disentanglement is not identifiable in general: the success of $\beta$-VAEs depends on the data, the architecture and the random seed. Measure, do not assume.

```python
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

class VAE(nn.Module):
    def __init__(self, D=64, k=8, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, D))
    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        return self.dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu)), mu, logvar

X, _ = make_spectra(4000, seed=0); Xte, Fte = make_spectra(1000, seed=1)
sigma_x = 0.1

def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a.T @ b) / (a.norm(dim=0)[:, None] * b.norm(dim=0)[None, :])

for beta in [0.25, 1.0, 4.0]:
    torch.manual_seed(1)
    m = VAE(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for step in range(800):
        xb = X[torch.randint(len(X), (128,))]
        xhat, mu, logvar = m(xb)
        D = ((xb - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2)
        R = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1).mean()
        loss = D + beta * R
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        xhat, mu, logvar = m(Xte)
        D = ((Xte - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2)
        R = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1).mean()
        active = (mu.var(0) > 0.01).sum().item()
        C = corr(mu, Fte).abs()                                # (latent dims, 3 factors)
        best = C.max(0)
    print(f"beta={beta:4}: rate {R:6.2f} nats, distortion {D:7.2f}, D+R {D + R:7.2f}, active {active}, "
          f"best |corr| (pos, width, amp) = {[round(v, 2) for v in best.values.tolist()]} "
          f"in dims {best.indices.tolist()}")
```

**What you should see.** As $\beta$ grows the rate falls (16.33 → 8.22 → 4.12 nats) and the distortion rises (3.45 → 7.16 → 14.08 nats): the three runs are three points on the rate–distortion curve. The sum $D+R$, the negative ELBO, is smallest at $\beta=1$ (15.38 versus 19.78 and 18.19), as it must be, since $\beta=1$ is the objective that optimizes it. At $\beta=4$ only 2 of 8 units stay active. The correlations are sobering: no run gives a clean one-factor-per-dimension code. Position is best captured (|corr| 0.71–0.78 with a single dimension), but width and amplitude share one dimension at $\beta=0.25$ and $\beta=4$, and amplitude reaches at most 0.49. Larger $\beta$ did not produce disentanglement here, which is consistent with Locatello et al.: it is a property to measure, not a guarantee. Correlation also understates nonlinear relationships; mutual-information-based scores would be the next step.

---

## 18.9 Conditional VAEs

A **conditional VAE** (CVAE; Sohn, Lee and Yan, 2015) models $p_\theta(\mathbf x\mid\mathbf c)$ for a known condition $\mathbf c$ (class label, physical parameter, measurement setting): the encoder sees $(\mathbf x,\mathbf c)$, the decoder sees $(\mathbf z,\mathbf c)$, and the prior can be $p(\mathbf z)$ or a learned $p(\mathbf z\mid\mathbf c)$. Because $\mathbf c$ is given to the decoder for free, the latent code only needs to carry the information **not** explained by $\mathbf c$. Generation then chooses $\mathbf c$ explicitly: the same $\mathbf z$ decoded with different conditions gives "the same style, different class".

We use two classes of peak shape: Gaussian ($c=0$) and Lorentzian ($c=1$). A convenient shape statistic is the area divided by (height × full width at half maximum): $\sqrt{\pi/(4\ln2)}\approx1.064$ for a Gaussian and $\pi/2\approx1.571$ for a Lorentzian (slightly less on a finite window, because Lorentzian tails are cut off).

```python
import math
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

t = torch.linspace(0, 1, 64)
def make_shapes(n, seed):
    g = torch.Generator().manual_seed(seed)
    pos = 0.3 + 0.4 * torch.rand(n, 1, generator=g)
    w = 0.03 + 0.03 * torch.rand(n, 1, generator=g)          # half width at half maximum
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    c = torch.randint(2, (n,), generator=g)
    gauss = amp * torch.exp(-math.log(2) * ((t - pos) / w) ** 2)
    lor = amp / (1 + ((t - pos) / w) ** 2)
    return torch.where(c[:, None] == 0, gauss, lor), c

def shape_factor(y):
    dt = t[1] - t[0]
    h = y.max(1).values
    fwhm = (y >= h[:, None] / 2).sum(1) * dt
    return (y.sum(1) * dt) / (h * fwhm)

X, C = make_shapes(4000, 0)
print("shape factor of data: Gaussian %.3f, Lorentzian %.3f" %
      (shape_factor(X[C == 0]).mean(), shape_factor(X[C == 1]).mean()))

class CVAE(nn.Module):
    def __init__(self, k=4, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64 + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 64))
    def forward(self, x, c):
        oh = F.one_hot(c, 2).float()
        mu, logvar = self.enc(torch.cat([x, oh], 1)).chunk(2, -1)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.dec(torch.cat([z, oh], 1)), mu, logvar
    def generate(self, z, c):
        return self.dec(torch.cat([z, F.one_hot(c, 2).float()], 1))

sigma_x = 0.05
model = CVAE(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(1000):
    idx = torch.randint(len(X), (128,))
    xhat, mu, logvar = model(X[idx], C[idx])
    loss = ((X[idx] - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2) \
         + 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    z = torch.randn(500, 4)                                    # the same z for both classes
    g0 = model.generate(z, torch.zeros(500, dtype=torch.long))
    g1 = model.generate(z, torch.ones(500, dtype=torch.long))
    print("shape factor of samples: c=0 %.3f, c=1 %.3f" % (shape_factor(g0).mean(), shape_factor(g1).mean()))
    same_peak = (g0.argmax(1) - g1.argmax(1)).abs().float().mean()
    print(f"mean |peak position difference| between the two classes for the same z: {same_peak:.2f} grid points")
```

**What you should see.** The data have shape factors 1.073 (Gaussian) and 1.490 (Lorentzian, below $\pi/2$ because the window truncates the tails). Samples decoded from the **same** $\mathbf z$ with $c=0$ and $c=1$ have shape factors 1.116 and 1.428: the condition controls the line shape. Their peak positions differ by only 0.64 grid points on average: $\mathbf z$ encodes position (and width and amplitude), which are shared between the classes, while the class is supplied by $\mathbf c$.

---

## 18.10 Analyzing latent spaces

Once trained, a VAE offers several windows into what it learned.

**Interpolation.** To morph between $\mathbf x_a$ and $\mathbf x_b$, decode points between their posterior means. Linear interpolation (lerp) between two typical samples of a high-dimensional standard Gaussian passes through a region of unusually **small norm**: typical samples have $\|\mathbf z\|\approx\sqrt k$, while the midpoint of two independent ones has norm $\approx\sqrt{k/2}$. Spherical interpolation (slerp) keeps the norm in the typical shell:

$$
\mathrm{slerp}(\mathbf a,\mathbf b;t)=\frac{\sin((1-t)\Omega)}{\sin\Omega}\mathbf a+\frac{\sin(t\Omega)}{\sin\Omega}\mathbf b,\qquad\cos\Omega=\frac{\mathbf a\cdot\mathbf b}{\|\mathbf a\|\|\mathbf b\|}.
$$

**Traversals.** Fix all latent coordinates but one, sweep it, decode, and see which property of $\mathbf x$ changes.

**Aggregated posterior.** The distribution $q(\mathbf z)=\mathbb E_{\mathbf x}q(\mathbf z\mid\mathbf x)$ is what the decoder was actually trained on. If it does not match the prior $p(\mathbf z)$, sampling from the prior lands in **holes** that decode poorly (the faint peaks in 18.6). Comparing their moments is a quick check; remedies include learned priors (VampPrior, a second-stage VAE or flow on $\mathbf z$).

**Likelihood estimation.** The ELBO is a lower bound. The **importance-weighted** estimator (Burda, Grosse and Salakhutdinov, 2016)

$$
\log p(\mathbf x)\ \ge\ \mathcal L_K=\mathbb E\Big[\log\frac1K\sum_{k=1}^{K}\frac{p(\mathbf x\mid\mathbf z_k)p(\mathbf z_k)}{q(\mathbf z_k\mid\mathbf x)}\Big],\qquad\mathbf z_k\sim q(\mathbf z\mid\mathbf x),
$$

is tighter for larger $K$ ($\mathcal L_1$ is the ELBO, $\mathcal L_K\to\log p(\mathbf x)$ as $K\to\infty$). Computed with `torch.logsumexp`, it is the standard way to report VAE test log-likelihoods.

```python
import math
import torch, torch.nn as nn
from torch.distributions import Normal
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

class VAE(nn.Module):
    def __init__(self, D=64, k=4, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, D))
    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        return self.dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu)), mu, logvar

X, _ = make_spectra(4000, seed=0); Xte, Fte = make_spectra(500, seed=1)
sigma_x = 0.1
model = VAE(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(1000):
    xb = X[torch.randint(len(X), (128,))]
    xhat, mu, logvar = model(xb)
    loss = ((xb - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2) + 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()

@torch.no_grad()
def iwae(x, K):
    mu, logvar = model.enc(x).chunk(2, -1)
    q = Normal(mu, (0.5 * logvar).exp())
    z = q.sample((K,))                                          # (K, B, k)
    log_px_z = Normal(model.dec(z), sigma_x).log_prob(x).sum(-1)
    log_pz = Normal(0.0, 1.0).log_prob(z).sum(-1)
    log_w = log_px_z + log_pz - q.log_prob(z).sum(-1)          # (K, B)
    return (torch.logsumexp(log_w, 0) - math.log(K)).mean().item()

for K in [1, 10, 100, 1000]:
    print(f"importance-weighted bound, K={K:4d}: {iwae(Xte, K):8.3f} nats per spectrum")

with torch.no_grad():
    mu, logvar = model.enc(Xte).chunk(2, -1)
    active = mu.var(0) > 0.01
    print("active dims:", active.nonzero().flatten().tolist())
    agg_var = mu.var(0) + logvar.exp().mean(0)                 # variance of the aggregated posterior
    print("aggregated posterior: mean", [round(v, 2) for v in mu.mean(0).tolist()],
          "variance", [round(v, 2) for v in agg_var.tolist()])
    # traversal of the most active dimension: which factor does it control?
    j = mu.var(0).argmax().item()
    zt = torch.zeros(7, 4); zt[:, j] = torch.linspace(-2, 2, 7)
    peaks = model.dec(zt).argmax(1)
    print(f"traversal of dim {j}: peak positions {peaks.tolist()}")
    print("|corr| of each latent mean with (pos, width, amp):")
    for d in range(4):
        c = [abs(torch.corrcoef(torch.stack([mu[:, d], Fte[:, f]]))[0, 1].item()) for f in range(3)]
        print(f"  dim {d}: {[round(v, 2) for v in c]}")

# lerp vs slerp norms for k = 512
a, b = torch.randn(512), torch.randn(512)
omega = torch.arccos(a @ b / (a.norm() * b.norm()))
slerp = lambda t: (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)
print(f"k=512: |a| {a.norm():.1f}, |b| {b.norm():.1f}, |lerp midpoint| {(0.5 * (a + b)).norm():.1f}, "
      f"|slerp midpoint| {slerp(torch.tensor(0.5)).norm():.1f}")
```

**What you should see.** The importance-weighted bound tightens monotonically with $K$: 76.938 (the ELBO, $K=1$), 77.501, 77.609 and 77.666 nats per spectrum for $K=10, 100, 1000$. The gap between the ELBO and the large-$K$ estimate (about 0.7 nats) is the KL from the approximate to the true posterior, averaged over the data. All 4 latent dimensions are active. The aggregated posterior has means near zero but variances 1.03, 1.66, 0.81 and 1.42, so it does not match the unit-variance prior exactly. Dimension 1 is the most active and correlates with peak position (|corr| 0.88, and below 0.03 with width and amplitude); its traversal moves the peak from grid point 21 to 19 and then **jumps** to 40–42: the decoder maps the latent line onto the position range non-monotonically, a reminder that correlation is not a clean coordinate system. The other three dimensions mix width, amplitude and position. In 512 dimensions, the endpoints have norms 22.1 and 23.1, the lerp midpoint only 16.3 (close to $\sqrt{256}=16$), while the slerp midpoint keeps a typical norm of 22.6.

---

## 18.11 Discrete latents: VQ-VAE

The **vector-quantized VAE** (VQ-VAE; van den Oord, Vinyals and Kavukcuoglu, 2017) replaces the Gaussian latent with a choice from a learned **codebook** $\{\mathbf e_1,\dots,\mathbf e_K\}\subset\mathbb R^d$: the encoder output $\mathbf z_e$ is snapped to its nearest code $\mathbf e_{k^*}$, $k^*=\arg\min_k\|\mathbf z_e-\mathbf e_k\|$. Discrete codes are compact, avoid posterior collapse, and can be modeled afterwards by an autoregressive prior (a language model over code indices, [Chapter 16](16-language-models.md)); this two-stage recipe underlies many image, audio and speech tokenizers.

The arg-min has zero gradient almost everywhere, so training uses three ingredients:

- **Straight-through estimator**: in the forward pass use $\mathbf z_q=\mathbf e_{k^*}$; in the backward pass copy the gradient from $\mathbf z_q$ to $\mathbf z_e$ unchanged. In PyTorch: `z_q = z_e + (e - z_e).detach()`, whose value is `e` and whose gradient with respect to `z_e` is the identity.
- **Codebook loss** $\|\mathrm{sg}[\mathbf z_e]-\mathbf e_{k^*}\|^2$ moves codes toward the encoder outputs assigned to them (sg = stop-gradient, `.detach()`).
- **Commitment loss** $\beta\|\mathbf z_e-\mathrm{sg}[\mathbf e_{k^*}]\|^2$ (typically $\beta=0.25$) keeps encoder outputs from drifting away from the codes.

A common failure is **codebook collapse**: only a few codes are ever used. Monitor usage through the **perplexity** $\exp(H)$ of the code-assignment histogram; remedies include re-initializing dead codes from random encoder outputs, exponential-moving-average codebook updates, and lower-dimensional or normalized codes.

```python
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

class VectorQuantizer(nn.Module):
    def __init__(self, K=32, d=4, beta=0.25):
        super().__init__()
        self.codebook = nn.Embedding(K, d)
        nn.init.uniform_(self.codebook.weight, -1 / K, 1 / K)
        self.beta = beta
    def forward(self, z_e):                                    # z_e: (B, n_codes, d)
        flat = z_e.reshape(-1, z_e.size(-1))
        dist = torch.cdist(flat, self.codebook.weight)          # (B*n, K)
        idx = dist.argmin(1)
        e = self.codebook(idx).view_as(z_e)
        loss = ((z_e.detach() - e) ** 2).mean() + self.beta * ((z_e - e.detach()) ** 2).mean()
        z_q = z_e + (e - z_e).detach()                         # straight-through estimator
        return z_q, loss, idx.view(z_e.shape[:-1])

# the straight-through trick in isolation
vq = VectorQuantizer(K=8, d=2)
z_e = torch.randn(1, 3, 2, requires_grad=True)
z_q, _, idx = vq(z_e)
z_q.pow(2).sum().backward()
print("z_q equals its code:", torch.allclose(z_q, vq.codebook(idx)),
      "| grad wrt z_e equals 2*z_q:", torch.allclose(z_e.grad, 2 * z_q.detach()))

# a small VQ autoencoder: each spectrum -> 4 codes of dimension 4 from a codebook of 32
X, _ = make_spectra(4000, seed=0); Xte, _ = make_spectra(1000, seed=1)
enc = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 16), nn.Unflatten(1, (4, 4)))
dec = nn.Sequential(nn.Flatten(), nn.Linear(16, 128), nn.SiLU(), nn.Linear(128, 64))
vq = VectorQuantizer(K=32, d=4)
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), *vq.parameters()], lr=2e-3)
for step in range(1000):
    xb = X[torch.randint(len(X), (128,))]
    z_q, vq_loss, _ = vq(enc(xb))
    loss = ((dec(z_q) - xb) ** 2).mean() + vq_loss
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    z_q, _, idx = vq(enc(Xte))
    mse = ((dec(z_q) - Xte) ** 2).mean().item()
    counts = torch.bincount(idx.flatten(), minlength=32).float()
    p = counts / counts.sum()
    perplexity = torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()
print(f"test MSE {mse:.5f}; codes used {int((counts > 0).sum())}/32; perplexity {perplexity:.1f}; "
      f"bits per spectrum {4 * 5}")
```

**What you should see.** The quantized vector equals its code exactly, and the gradient reaching $\mathbf z_e$ is exactly the gradient with respect to $\mathbf z_q$ ($2\mathbf z_q$ for the loss $\|\mathbf z_q\|^2$): the straight-through estimator in action. The VQ autoencoder reaches a test MSE of 0.00075 using 31 of 32 codes, with a code perplexity of 25.0. Each spectrum is described by 4 indices of 5 bits each, **20 bits in total**, and is reconstructed better than by 6-component PCA (0.00203 in 18.2).

---
## 18.12 Worked examples

### Worked example 18.1 — A convolutional VAE on images, and what its latents mean

We train a convolutional VAE with a 3-dimensional latent space and a **Bernoulli** decoder on the 16×16 disk images, then check generation and the meaning of each latent dimension against the known factors (center $x$, center $y$, radius).

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

def make_disks(n, seed=0, size=16):
    g = torch.Generator().manual_seed(seed)
    cx, cy = 4 + 8 * torch.rand(n, generator=g), 4 + 8 * torch.rand(n, generator=g)
    r = 1.5 + 2.5 * torch.rand(n, generator=g)
    yy, xx = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij")
    d = ((xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2).sqrt()
    return torch.sigmoid(3.0 * (r[:, None, None] - d)).unsqueeze(1), torch.stack([cx, cy, r], 1)

class ConvVAE(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.SiLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Flatten(), nn.Linear(512, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k, 512), nn.SiLU(), nn.Unflatten(1, (32, 4, 4)),
                                 nn.ConvTranspose2d(32, 16, 3, 2, 1, output_padding=1), nn.SiLU(),
                                 nn.ConvTranspose2d(16, 1, 3, 2, 1, output_padding=1))
    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, -1)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.dec(z), mu, logvar

X, _ = make_disks(3000, 0); Xte, Fte = make_disks(500, 1)
model = ConvVAE(); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for step in range(800):
    xb = X[torch.randint(len(X), (64,))]
    logits, mu, logvar = model(xb)
    rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="sum") / xb.size(0)
    kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1).mean()
    loss = rec + kl
    opt.zero_grad(); loss.backward(); opt.step()

model.eval()
with torch.no_grad():
    logits, mu, logvar = model(Xte)
    rec = F.binary_cross_entropy_with_logits(logits, Xte, reduction="sum") / len(Xte)
    kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)
    floor = F.binary_cross_entropy(Xte, Xte, reduction="sum") / len(Xte)
    print(f"test: reconstruction {rec:.2f} nats (floor {floor:.2f}), KL per dim {[round(v, 2) for v in kl_dim.tolist()]}")
    C = torch.corrcoef(torch.cat([mu, Fte], 1).T)[:3, 3:].abs()
    for j in range(3):
        print(f"latent {j}: |corr| with (cx, cy, r) = {[round(v, 2) for v in C[j].tolist()]}")
    samples = torch.sigmoid(model.dec(torch.randn(1000, 3)))
    print(f"mean image intensity: data {Xte.mean():.3f}, samples from the prior {samples.mean():.3f}")
```

**What you should see.** The test reconstruction cost is 21.38 nats per image against a floor of 18.86 for a perfect decoder, and each of the three latent dimensions carries about 1.9–2.4 nats. The code is well aligned with the true factors: latent 0 tracks the center $x$ (|corr| 0.98), latent 1 the center $y$ (0.98), and latent 2 mostly the radius (0.79, with some mixing with $y$). Images sampled from the prior have a mean intensity of 0.143 versus 0.103 for real images: the samples are on average larger or blurrier disks, a sign that the aggregated posterior and the prior do not match perfectly.

With a Bernoulli likelihood the reconstruction term is in nats per image, like the KL, so the two are directly comparable; the floor (the entropy of the soft-edged targets) is what a perfect decoder would pay. Comparing latents to known factors is the most honest way to talk about "what the VAE learned": correlations near 1 for single factors mean a well-aligned code; mixtures mean the code is a rotated or curved version of the factor space, which is equally valid for generation.

### Worked example 18.2 — Anomaly detection in spectra (science)

A classic use of autoencoders in experimental science: train on **normal** data only, then flag inputs that the model reconstructs poorly. Here "normal" spectra have a single peak; anomalies carry an extra weak peak (an impurity line). We compare three anomaly scores by ROC-AUC: the AE reconstruction error, the PCA reconstruction error with the same number of components, and a naive "maximum intensity" score.

```python
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)
t = torch.linspace(0, 1, 64)

def peaks(n, g, amp_lo=0.5, amp_hi=1.0):
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = amp_lo + (amp_hi - amp_lo) * torch.rand(n, 1, generator=g)
    return amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)

g = torch.Generator().manual_seed(0)
noise = 0.02
X_train = peaks(4000, g) + noise * torch.randn(4000, 64, generator=g)
normal = peaks(500, g) + noise * torch.randn(500, 64, generator=g)
anomal = peaks(500, g) + peaks(500, g, 0.15, 0.3) + noise * torch.randn(500, 64, generator=g)
X_test = torch.cat([normal, anomal]); y_test = torch.cat([torch.zeros(500), torch.ones(500)])

ae = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 3), nn.SiLU(),
                   nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 64))
opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
for step in range(1500):
    xb = X_train[torch.randint(4000, (128,))]
    loss = ((ae(xb) - xb) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

mean = X_train.mean(0)
V = torch.linalg.svd(X_train - mean, full_matrices=False).Vh[:3].T
def auc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    return ((pos[:, None] > neg[None, :]).float().mean()).item()

with torch.no_grad():
    s_ae = ((ae(X_test) - X_test) ** 2).mean(1)
    s_pca = (((X_test - mean) @ V @ V.T + mean - X_test) ** 2).mean(1)
    s_max = X_test.max(1).values
    thr = torch.quantile(((ae(X_train) - X_train) ** 2).mean(1), 0.99)   # 1% false-alarm threshold
print(f"ROC-AUC: autoencoder {auc(s_ae, y_test):.3f} | PCA(3) {auc(s_pca, y_test):.3f} | max intensity {auc(s_max, y_test):.3f}")
print(f"at the training 99th-percentile threshold: detection rate {(s_ae[500:] > thr).float().mean():.3f}, "
      f"false alarm rate {(s_ae[:500] > thr).float().mean():.3f}")
```

**What you should see.** The autoencoder score separates normal and anomalous spectra with ROC-AUC 0.857, while PCA with 3 components reaches only 0.594 and the maximum intensity 0.610. At a threshold fixed at the 99th percentile of training scores, the AE flags 46.8% of the anomalies with a false-alarm rate of 0.4% on new normal spectra. (The anomalies are hard on purpose: extra peaks of amplitude 0.15–0.3 often overlap the main peak.)

Two practical lessons. First, the anomaly score is only as good as the model of normality: PCA's three linear components cannot represent *normal* spectra well, so normal and anomalous inputs both reconstruct poorly and the score barely separates them. Second, the threshold must be set on normal data alone (here the 99th percentile of training scores), because in real deployments labeled anomalies are rare or absent; the false-alarm rate on fresh normal data then checks the calibration. A VAE-based score (negative ELBO or IWAE estimate) is a principled alternative, but beware: likelihood-based detectors can assign *higher* likelihood to some out-of-distribution inputs than to training data (Nalisnick et al., 2019), so always validate on realistic anomalies.

### Worked example 18.3 — A VAE as a prior for an inverse problem (science)

Inverse problems recover a signal $\mathbf x$ from incomplete, noisy measurements $\mathbf y=M\mathbf x+\boldsymbol\eta$. With a trained decoder $g_\theta$ as a prior, we search the latent space for the **maximum a posteriori** code,

$$
\hat{\mathbf z}=\arg\min_{\mathbf z}\ \frac{1}{2\sigma_\eta^2}\|M g_\theta(\mathbf z)-\mathbf y\|^2+\frac12\|\mathbf z\|^2,\qquad \hat{\mathbf x}=g_\theta(\hat{\mathbf z}),
$$

with autograd and Adam, using several random restarts because the objective is non-convex in $\mathbf z$. Here we observe only every fourth point of each spectrum (16 of 64) with noise, and compare with linear interpolation of the observed points.

```python
import numpy as np
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

k, sigma_x = 4, 0.05
enc = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * k))
dec = nn.Sequential(nn.Linear(k, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 64))
X, _ = make_spectra(4000, seed=0)
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)
for step in range(1200):
    xb = X[torch.randint(4000, (128,))]
    mu, logvar = enc(xb).chunk(2, -1)
    xhat = dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu))
    loss = ((xb - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2) + 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
for p in dec.parameters():
    p.requires_grad_(False)                                   # the prior is fixed now

Xtrue, _ = make_spectra(20, seed=5)
obs = torch.arange(0, 64, 4)                                  # observe 16 of 64 points
sigma_eta = 0.03
y = Xtrue[:, obs] + sigma_eta * torch.randn(20, len(obs))

R = 8                                                         # random restarts per spectrum
z = torch.randn(20, R, k, requires_grad=True)
zopt = torch.optim.Adam([z], lr=0.05)
for it in range(300):
    pred = dec(z)[..., obs]                                   # (20, R, 16)
    obj = ((pred - y[:, None]) ** 2).sum(-1) / (2 * sigma_eta ** 2) + 0.5 * (z ** 2).sum(-1)
    zopt.zero_grad(); obj.sum().backward(); zopt.step()
with torch.no_grad():
    best = obj.argmin(1)                                      # keep the best restart per spectrum
    xhat = dec(z[torch.arange(20), best])
    t = torch.linspace(0, 1, 64)
    lin = torch.stack([torch.from_numpy(np.interp(t.numpy(), t[obs].numpy(), yi.numpy())).float() for yi in y])
    print(f"full-spectrum RMSE: VAE-prior MAP {((xhat - Xtrue) ** 2).mean().sqrt():.4f} | "
          f"linear interpolation {((lin - Xtrue) ** 2).mean().sqrt():.4f}")
    err_peak = (xhat.argmax(1) - Xtrue.argmax(1)).abs().float().mean()
    print(f"mean peak-position error of the MAP estimate: {err_peak:.2f} grid points")
```

**What you should see.** Over 20 test spectra, the MAP reconstruction with the VAE prior has a full-spectrum RMSE of 0.0238, against 0.0350 for linear interpolation of the 16 observed points, and it locates the peak maximum to within 0.25 grid points on average.

The prior does what interpolation cannot: it knows that spectra are single smooth peaks, so it fills the unobserved points with the most plausible peak shape, including the peak maximum that often falls between samples. The same recipe, with a VAE, GAN, flow or diffusion model as the prior, is used in compressed sensing, tomography and spectroscopy; its main risk is **hallucination**: if the measured system is not like the training data (say, a spectrum with two peaks), the prior will still return a single-peak answer with confidence. Always check the data misfit term against the noise level.

---
## 18.13 Exercises with full solutions

**Exercise 18.1 ★ — KL between two diagonal Gaussians.** Derive $D_{\mathrm{KL}}(\mathcal N(\boldsymbol\mu_1,\mathrm{diag}\,\boldsymbol\sigma_1^2)\,\|\,\mathcal N(\boldsymbol\mu_2,\mathrm{diag}\,\boldsymbol\sigma_2^2))$ and check it against `torch.distributions` (needed for learned priors and for conditional priors $p(\mathbf z\mid\mathbf c)$).

<details markdown="1"><summary>Solution</summary>

Per dimension, $D_{\mathrm{KL}}=\log\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12$; sum over dimensions. (Take $\mathbb E_1$ of $\log p_1-\log p_2$; the quadratic terms give $\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}$ and $-\frac12$.) With $\mu_2=0,\sigma_2=1$ it reduces to the formula of 18.4.

```python
import torch
from torch.distributions import Normal, Independent, kl_divergence
torch.manual_seed(0)
mu1, mu2 = torch.randn(5), torch.randn(5)
s1, s2 = torch.rand(5) + 0.5, torch.rand(5) + 0.5
mine = (torch.log(s2 / s1) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2 * s2 ** 2) - 0.5).sum()
lib = kl_divergence(Independent(Normal(mu1, s1), 1), Independent(Normal(mu2, s2), 1))
print(f"formula {mine.item():.6f} | torch.distributions {lib.item():.6f}")
print("KL(p||q) == KL(q||p)?", torch.isclose(lib, kl_divergence(Independent(Normal(mu2, s2), 1), Independent(Normal(mu1, s1), 1))).item())
```

Line by line: the formula is evaluated element-wise and summed; `Independent(..., 1)` makes `kl_divergence` sum over the 5 dimensions too. The two values agree to all printed digits, and swapping the arguments gives a different value (`False`), because KL is asymmetric.

</details>

**Exercise 18.2 ★ — Transposed-convolution sizes.** Using $H_{\text{out}}=(H_{\text{in}}-1)s-2p+d(k-1)+\text{output\_padding}+1$, predict the output sizes for an 8×8 input with (a) $k=3,s=2,p=1$; (b) the same with `output_padding=1`; (c) $k=4,s=2,p=1$. Check with PyTorch, and explain why (c) is popular.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
x = torch.zeros(1, 1, 8, 8)
for k, s, p, op in [(3, 2, 1, 0), (3, 2, 1, 1), (4, 2, 1, 0)]:
    pred = (8 - 1) * s - 2 * p + (k - 1) + op + 1
    out = nn.ConvTranspose2d(1, 1, k, s, p, output_padding=op)(x).shape[-1]
    print(f"k={k}, s={s}, p={p}, output_padding={op}: predicted {pred}, PyTorch {out}")
```

Line by line: (a) $7\cdot2-2+2+0+1=15$; (b) 16; (c) $14-2+3+1=16$. Kernel 4 with stride 2 doubles the size without `output_padding` and, because $k$ is divisible by $s$, every output pixel receives the same number of contributions, avoiding the checkerboard pattern that uneven overlap ($k=3,s=2$) can produce.

</details>

**Exercise 18.3 ★ — The accidental β.** A VAE on 28×28 images (D = 784) uses `F.mse_loss(xhat, x)` (mean over all elements) plus a KL summed over latents. Relative to a correct Gaussian likelihood with $\sigma_x=0.1$, what is the effective $\beta$? Verify numerically that the gradients of the two objectives with respect to the KL term differ by that factor.

<details markdown="1"><summary>Solution</summary>

The correct objective per example is $\frac{1}{2\sigma_x^2}\sum_d(x_d-\hat x_d)^2+\mathrm{KL}$. The buggy one is $\frac1D\sum_d(x_d-\hat x_d)^2+\mathrm{KL}=\frac{2\sigma_x^2}{D}\Big[\frac{1}{2\sigma_x^2}\sum_d(\cdot)^2+\frac{D}{2\sigma_x^2}\mathrm{KL}\Big]$, i.e. a scaled $\beta$-VAE with $\beta=D/(2\sigma_x^2)=784/0.02=39{,}200$.

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
D, sigma_x = 784, 0.1
x, xhat = torch.rand(8, D), torch.rand(8, D, requires_grad=True)
mu = torch.randn(8, 16, requires_grad=True)
kl = 0.5 * (mu ** 2).sum(1).mean()
buggy = F.mse_loss(xhat, x) + kl
correct = ((x - xhat) ** 2).sum(1).mean() / (2 * sigma_x ** 2) + kl
g_b = torch.autograd.grad(buggy, [xhat, mu], retain_graph=True)   # kl's graph is shared
g_c = torch.autograd.grad(correct, [xhat, mu])
ratio_rec = (g_c[0] / g_b[0]).mean().item()        # how much more the correct loss weights reconstruction
print(f"effective beta = D / (2 sigma^2) = {D / (2 * sigma_x ** 2):.0f}; measured ratio {ratio_rec:.0f}")
print("KL gradients identical:", torch.allclose(g_b[1], g_c[1]))
```

Line by line: the two objectives share the subgraph of `kl`, so the first `autograd.grad` call needs `retain_graph=True` (without it the second call raises "Trying to backward through the graph a second time"). Both objectives have the same KL gradient, but the reconstruction gradient of the correct loss is $D/(2\sigma_x^2)\cdot$ (batch-mean factor) larger. The measured ratio is 39,200, so relative to reconstruction the buggy loss weights the KL 39,200 times too strongly: posterior collapse and blurry samples follow.

</details>

**Exercise 18.4 ★ — Stable variance parameterizations.** Compare three ways for an encoder to output a standard deviation: `exp(0.5 * logvar)`, `softplus(raw) + 1e-4`, and `raw.abs()`. For raw outputs from −30 to 30, which give finite, positive standard deviations with finite gradients?

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn.functional as F
raw = torch.tensor([-30.0, -5.0, 0.0, 5.0, 30.0, 200.0], requires_grad=True)
for name, fn in [("exp(0.5*logvar)", lambda r: torch.exp(0.5 * r)),
                 ("softplus + 1e-4", lambda r: F.softplus(r) + 1e-4),
                 ("abs", lambda r: r.abs())]:
    s = fn(raw)
    (g,) = torch.autograd.grad(s.sum(), raw)
    print(f"{name:16s} std {[f'{v:.3g}' for v in s.tolist()]} grad {[f'{v:.3g}' for v in g.tolist()]}")
```

Line by line: `exp` is always positive but grows exponentially: at raw = 200 it overflows float32 to `inf` (and so does its gradient), and at −30 it gives $3\times10^{-7}$, which makes $\log\sigma$ and $1/\sigma^2$ terms huge. Softplus grows only linearly, has a floor from the added constant and a gradient bounded by 1 (though the gradient vanishes, $9\times10^{-14}$ at −30, deep in the flat region). `abs` gives exactly 0 at raw = 0 (a zero standard deviation, so infinite log-density terms) and a kink. In practice `logvar` with a clamp, e.g. `logvar.clamp(-10, 10)`, or softplus plus a floor, are the robust choices.

</details>

**Exercise 18.5 ★★ — Learning the decoder variance.** Make $\log\sigma_x$ a learnable scalar in the VAE of 18.6 and train. Show that the optimal $\sigma_x^2$ for a fixed decoder equals the mean squared reconstruction error, and that the learned value approaches it.

<details markdown="1"><summary>Solution</summary>

For fixed reconstructions, the Gaussian NLL $\frac{\mathrm{SSE}}{2\sigma^2}+\frac{ND}{2}\log\sigma^2$ is minimized at $\sigma^2=\mathrm{SSE}/(ND)$, the mean squared error (set the derivative with respect to $\sigma^2$ to zero).

```python
import math
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

X, _ = make_spectra(4000, noise=0.02)
k = 4
enc = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 2 * k))
dec = nn.Sequential(nn.Linear(k, 128), nn.SiLU(), nn.Linear(128, 64))
log_sigma = nn.Parameter(torch.tensor(0.0))                  # start at sigma_x = 1
opt = torch.optim.Adam([{"params": [*enc.parameters(), *dec.parameters()]},
                        {"params": [log_sigma], "lr": 2e-2}], lr=2e-3)   # faster lr for the scalar
for step in range(1000):
    xb = X[torch.randint(4000, (128,))]
    mu, logvar = enc(xb).chunk(2, -1)
    xhat = dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu))
    sse = ((xb - xhat) ** 2).sum(1)
    nll = sse / (2 * torch.exp(2 * log_sigma)) + 64 * log_sigma + 32 * math.log(2 * math.pi)
    loss = (nll + 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    mu, logvar = enc(X).chunk(2, -1)
    mse = ((dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu)) - X) ** 2).mean().item()
print(f"learned sigma_x^2 = {torch.exp(2 * log_sigma).item():.5f}, mean squared reconstruction error = {mse:.5f}")
print(f"data noise variance = {0.02 ** 2:.5f}")
```

Line by line: $\log\sigma_x$ is an unconstrained parameter; the NLL contains $D\log\sigma_x$ ($=64\log\sigma_x$), which prevents $\sigma_x\to\infty$, while the $\mathrm{SSE}/2\sigma_x^2$ term prevents $\sigma_x\to0$. The scalar gets its own, larger learning rate through a parameter group: with the network's $2\times10^{-3}$ it would need thousands of steps just to travel from $\sigma_x=1$ to the right scale. After training, the learned variance ($8.7\times10^{-4}$) and the measured MSE of sampled reconstructions ($8.5\times10^{-4}$) agree closely, both above the data's noise variance $4\times10^{-4}$, because the model also has reconstruction error of its own. Learning $\sigma_x$ (the "$\sigma$-VAE" of Rybkin et al., 2021) removes the need to hand-tune the reconstruction/KL balance.

</details>

**Exercise 18.6 ★★ — Relaxed discrete latents.** Use `torch.distributions.RelaxedOneHotCategorical` (Gumbel-softmax) with temperatures 5, 1 and 0.1 to draw reparameterized samples from a 4-way categorical with probabilities (0.1, 0.2, 0.3, 0.4). Report how "one-hot" the samples are and whether gradients flow to the logits.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.distributions import RelaxedOneHotCategorical
torch.manual_seed(0)
logits = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4])).requires_grad_(True)
for T in [5.0, 1.0, 0.1]:
    d = RelaxedOneHotCategorical(torch.tensor(T), logits=logits)
    s = d.rsample((20000,))
    freq = torch.bincount(s.argmax(1), minlength=4) / 20000
    (g,) = torch.autograd.grad((s[:, 3]).mean(), logits)
    print(f"T={T:4}: mean max entry {s.max(1).values.mean():.3f}, argmax frequencies {[round(v, 3) for v in freq.tolist()]}, "
          f"grad norm {g.norm():.3f}")
```

Line by line: a Gumbel-softmax sample is $\mathrm{softmax}((\log\boldsymbol\pi+\mathbf g)/T)$ with Gumbel noise $\mathbf g$; its arg-max is an exact sample from the categorical at every temperature (the Gumbel-max trick), which the frequencies confirm (about 0.1, 0.2, 0.3, 0.4). The temperature controls how close the relaxed vector is to one-hot: at $T=5$ the mean largest entry is far below 1, at $T=0.1$ it is almost 1. Gradients flow to the logits at all temperatures (`rsample`), but at low $T$ they become high-variance; a common schedule anneals $T$ from about 1 toward 0.5 during training.

</details>

**Exercise 18.7 ★★ — KL annealing schedules.** Implement linear and cyclical (Fu et al., 2019) β schedules and print β at steps 0, 250, 500, 999 of a 1000-step run with 4 cycles (ramp over the first half of each cycle).

<details markdown="1"><summary>Solution</summary>

```python
def linear_beta(step, warmup=500):
    return min(1.0, step / warmup)

def cyclical_beta(step, total=1000, n_cycles=4, ratio=0.5):
    period = total / n_cycles
    phase = (step % period) / period
    return min(1.0, phase / ratio)

for s in [0, 125, 250, 375, 500, 999]:
    print(f"step {s:4d}: linear {linear_beta(s):.3f}  cyclical {cyclical_beta(s):.3f}")
```

Line by line: the linear schedule rises from 0 to 1 over 500 steps and stays there. The cyclical schedule repeats: each 250-step cycle ramps β from 0 to 1 over its first 125 steps and holds it at 1 for the rest, then drops back to 0. Restarting at β = 0 lets the model re-learn to use latents that collapsed in the previous cycle. Either schedule multiplies the KL term only, never the reconstruction term.

</details>

**Exercise 18.8 ★★ — Slerp done right.** Implement batched slerp that falls back to lerp when the two vectors are nearly parallel, and show the fallback is needed.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def slerp(a, b, t, eps=1e-6):
    a_n, b_n = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
    cos = (a_n * b_n).sum(-1, keepdim=True).clamp(-1, 1)
    omega = torch.arccos(cos)
    so = torch.sin(omega)
    out = (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / so.clamp_min(eps)
    lerp = (1 - t) * a + t * b
    return torch.where(so < eps, lerp, out)

torch.manual_seed(0)
a, b = torch.randn(3, 64), torch.randn(3, 64)
b[2] = a[2] * 1.0                                     # an identical pair
mid = slerp(a, b, torch.tensor(0.5))
print("midpoint norms:", [round(v, 2) for v in mid.norm(dim=-1).tolist()],
      "| endpoint norms:", [round(v, 2) for v in a.norm(dim=-1).tolist()])
naive = (torch.sin(0.5 * torch.tensor(0.0)) * a[2]) / torch.sin(torch.tensor(0.0))
print("naive formula for identical vectors:", naive[:3].tolist())
```

Line by line: the angle comes from normalized vectors, clamped into $[-1,1]$ because rounding can push the cosine slightly above 1, where `arccos` returns NaN. For identical vectors $\Omega=0$ and the formula is $0/0$; the naive evaluation prints NaN, while the fallback returns the (correct) lerp. For the random pairs the slerp midpoints keep norms close to the endpoints' (about 8 in 64 dimensions).

</details>

**Exercise 18.9 ★★ — Active units and per-dimension KL.** Write a function that, given posterior means and log-variances on a dataset, returns the active-unit mask, the per-dimension KL, and the fraction of total KL carried by the top-3 dimensions. Test it on synthetic posteriors where 3 dimensions are informative and 5 have collapsed.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)

def latent_report(mu, logvar, thresh=0.01):
    active = mu.var(0) > thresh
    kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)
    top3 = kl_dim.sort(descending=True).values[:3].sum() / kl_dim.sum()
    return active, kl_dim, top3.item()

N = 1000
mu = torch.cat([torch.randn(N, 3) * 0.9, torch.randn(N, 5) * 0.01], 1)        # 3 informative, 5 collapsed
logvar = torch.cat([torch.full((N, 3), -3.0), torch.full((N, 5), -0.001)], 1)
active, kl_dim, top3 = latent_report(mu, logvar)
print("active:", active.tolist())
print("KL per dim:", [round(v, 3) for v in kl_dim.tolist()], f"| top-3 share {top3:.3f}")
```

Line by line: the activity statistic is the variance across data points of the posterior mean; collapsed dimensions have means pinned near 0 (variance $10^{-4}$) and variances near 1 (`logvar` ≈ 0), so their KL is almost exactly zero. The informative dimensions have spread-out means and narrow posteriors (`logvar` = −3), hence a KL of about 1.4 nats each, and the top-3 share is essentially 1.

</details>

**Exercise 18.10 ★★★ — Training with the IWAE objective.** Train the same small VAE with the ELBO ($K=1$) and with the importance-weighted bound $\mathcal L_K$ for $K=8$ as the training objective, then evaluate both models with $\mathcal L_{200}$ on test data. Which is better, and what happens to the KL term?

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch, torch.nn as nn
from torch.distributions import Normal
torch.manual_seed(0); torch.set_num_threads(1)

def make_spectra(n, seed=0, L=64, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    pos = 0.2 + 0.6 * torch.rand(n, 1, generator=g)
    width = 0.03 + 0.07 * torch.rand(n, 1, generator=g)
    amp = 0.5 + 0.5 * torch.rand(n, 1, generator=g)
    y = amp * torch.exp(-0.5 * ((t - pos) / width) ** 2)
    return y + noise * torch.randn(n, L, generator=g), torch.cat([pos, width, amp], 1)

X, _ = make_spectra(4000, seed=0); Xte, _ = make_spectra(500, seed=1)
sigma_x, k = 0.1, 4

def bound(enc, dec, x, K):
    mu, logvar = enc(x).chunk(2, -1)
    q = Normal(mu, (0.5 * logvar).exp())
    z = q.rsample((K,))
    log_w = Normal(dec(z), sigma_x).log_prob(x).sum(-1) + Normal(0., 1.).log_prob(z).sum(-1) - q.log_prob(z).sum(-1)
    return (torch.logsumexp(log_w, 0) - math.log(K)).mean(), (0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)).mean()

for K in [1, 8]:
    torch.manual_seed(1)
    enc = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 2 * k))
    dec = nn.Sequential(nn.Linear(k, 128), nn.SiLU(), nn.Linear(128, 64))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)
    for step in range(800):
        L, _ = bound(enc, dec, X[torch.randint(4000, (128,))], K)
        opt.zero_grad(); (-L).backward(); opt.step()
    with torch.no_grad():
        L200, kl = bound(enc, dec, Xte, 200)
        L1, _ = bound(enc, dec, Xte, 1)
    print(f"trained with K={K}: test L_200 = {L200.item():.3f}, test ELBO = {L1.item():.3f}, KL(q||p) = {kl.item():.2f}")
```

Line by line: `bound` computes $\mathcal L_K$ with reparameterized samples (`rsample`), so it is a valid training objective; `logsumexp` keeps the average of exponentiated log-weights stable. The model trained with $K=8$ typically reaches a better (higher) $\mathcal L_{200}$, the closer estimate of $\log p(\mathbf x)$, while its own ELBO is *worse* (73.565 versus 75.240) and its posterior is no longer tuned to minimize the KL to the prior (6.70 versus 8.35 nats here). The printed $\mathcal L_{200}$ values are 76.508 for $K=8$ versus 76.118 for $K=1$: the IWAE objective no longer forces $q$ to match the true posterior closely (Rainforth et al., 2018 show that larger $K$ helps the generative model but weakens the signal for the encoder). What you should optimize depends on whether you need the best density model or the best inference network.

</details>

**Exercise 18.11 ★★★ — A linear VAE is probabilistic PCA.** Probabilistic PCA (Tipping and Bishop, 1999) has $\mathbf x=W\mathbf z+\boldsymbol\mu+\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal N(0,\sigma^2I)$, with closed-form maximum-likelihood $\sigma^2=\frac{1}{D-k}\sum_{j>k}\lambda_j$ (mean of the discarded covariance eigenvalues). Train a VAE with linear encoder and decoder and a learned decoder variance, and compare its $\sigma^2$ and decoder subspace with the closed form.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)
D, k, N = 10, 2, 5000
W_true = torch.randn(D, k)
X = torch.randn(N, k) @ W_true.T + 0.3 * torch.randn(N, D)
Xc = X - X.mean(0)
evals, evecs = torch.linalg.eigh(Xc.T @ Xc / N)                 # ascending order
sigma2_ml = evals[:D - k].mean().item()
U = evecs[:, -k:]                                               # top-k eigenvectors

enc = nn.Linear(D, 2 * k); dec = nn.Linear(k, D)
log_s2 = nn.Parameter(torch.tensor(0.0))
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), log_s2], lr=1e-2)
for step in range(2000):
    xb = Xc[torch.randint(N, (256,))]
    mu, logvar = enc(xb).chunk(2, -1)
    xhat = dec(mu + (0.5 * logvar).exp() * torch.randn_like(mu))
    nll = ((xb - xhat) ** 2).sum(1) / (2 * log_s2.exp()) + 0.5 * D * log_s2
    loss = (nll + 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
Q, _ = torch.linalg.qr(dec.weight.detach())
print(f"sigma^2: closed-form PPCA {sigma2_ml:.4f}, linear VAE {log_s2.exp().item():.4f}, true 0.0900")
print("cosines of principal angles to the PPCA subspace:", [round(c, 3) for c in torch.linalg.svdvals(Q.T @ U).tolist()])
```

Line by line: the data are generated by a true PPCA model with noise variance $0.09$. The closed-form estimate averages the $D-k=8$ smallest covariance eigenvalues. The linear VAE with a learned noise variance converges to nearly the same $\sigma^2$, and its decoder spans the top-$k$ eigenvector subspace (cosines close to 1). Dai et al. (2018) and Lucas et al. (2019) used exactly this connection to analyze posterior collapse: in the linear case the ELBO's optimum coincides with the PPCA maximum likelihood, and dimensions whose eigenvalue falls below $\sigma^2$ collapse.

</details>

**Exercise 18.12 ★★★ — A mixture-of-Gaussians prior.** Replace the $\mathcal N(0,I)$ prior with a learnable mixture of 3 Gaussians. Since the KL is no longer analytic, estimate it by Monte Carlo with $\log q(\mathbf z\mid\mathbf x)-\log p(\mathbf z)$ at the reparameterized sample. Train on a 3-cluster dataset and report the learned mixture weights.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
from torch.distributions import Normal, Independent, MixtureSameFamily, Categorical
torch.manual_seed(0); torch.set_num_threads(1)
centers = torch.tensor([[2.0, 0.0, 0.0, 0.0], [-2.0, 1.0, 0.0, 0.0], [0.0, -2.0, 1.0, 0.0]]) * 1.5
labels = torch.randint(3, (3000,))
X = centers[labels] @ torch.randn(4, 16) * 0.5 + 0.1 * torch.randn(3000, 16)

k = 2
enc = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2 * k))
dec = nn.Sequential(nn.Linear(k, 64), nn.SiLU(), nn.Linear(64, 16))
mix_logits = nn.Parameter(torch.zeros(3))
comp_mu = nn.Parameter(torch.randn(3, k))
comp_logstd = nn.Parameter(torch.zeros(3, k))
def prior():
    comps = Independent(Normal(comp_mu, comp_logstd.exp()), 1)
    return MixtureSameFamily(Categorical(logits=mix_logits), comps)

opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), mix_logits, comp_mu, comp_logstd], lr=3e-3)
for step in range(1500):
    xb = X[torch.randint(3000, (128,))]
    mu, logvar = enc(xb).chunk(2, -1)
    q = Independent(Normal(mu, (0.5 * logvar).exp()), 1)
    z = q.rsample()
    kl_mc = q.log_prob(z) - prior().log_prob(z)               # single-sample KL estimate
    rec = ((dec(z) - xb) ** 2).sum(1) / (2 * 0.1 ** 2)
    loss = (rec + kl_mc).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print("learned mixture weights:", [round(v, 3) for v in torch.softmax(mix_logits, 0).tolist()])
with torch.no_grad():
    zmean = enc(X).chunk(2, -1)[0]
    comp = prior().component_distribution.log_prob(zmean.unsqueeze(1)).argmax(1)
    purity = sum(torch.bincount(labels[comp == c], minlength=3).max().item() for c in range(3) if (comp == c).any()) / len(X)
print(f"cluster purity of mixture assignments: {purity:.3f}")
```

Line by line: `MixtureSameFamily` combines a `Categorical` over components with a batch of 3 diagonal Gaussians (`Independent` makes each a 2-D event), and its `log_prob` is differentiable in all prior parameters. The single-sample KL estimate is unbiased; its noise averages out over the batch. The learned weights come out close to the true cluster proportions of about 1/3 each, and assigning each data point to its most likely mixture component recovers the clusters (purity printed above). A flexible prior closes the gap between aggregated posterior and prior (18.10), so samples from the prior land where the data are.

</details>

**Exercise 18.13 ★★★ — Score from a denoising autoencoder.** For one-dimensional data from $\mathcal N(0,1)$, train a small denoiser $r(\tilde x)$ with Gaussian corruption $\sigma=0.5$ and check that $(r(\tilde x)-\tilde x)/\sigma^2$ approximates the score of the *noisy* distribution, $\nabla\log\mathcal N(\tilde x;0,1+\sigma^2)=-\tilde x/(1+\sigma^2)$.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)
sigma = 0.5
net = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000)
for step in range(2000):
    x = torch.randn(2048, 1)
    xt = x + sigma * torch.randn_like(x)
    loss = ((net(xt) - x) ** 2).mean()                       # denoising objective
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
xt = torch.linspace(-2, 2, 5).unsqueeze(1)
with torch.no_grad():
    score_dae = (net(xt) - xt) / sigma ** 2
score_true = -xt / (1 + sigma ** 2)
for a, b, c in zip(xt.flatten().tolist(), score_dae.flatten().tolist(), score_true.flatten().tolist()):
    print(f"x~={a:+.1f}: DAE score {b:+.3f}, exact {c:+.3f}")
```

Line by line: the optimal denoiser under squared error is the posterior mean $\mathbb E[x\mid\tilde x]$, and Tweedie's formula gives $\mathbb E[x\mid\tilde x]=\tilde x+\sigma^2\nabla_{\tilde x}\log p_\sigma(\tilde x)$, where $p_\sigma$ is the noisy-data density, here $\mathcal N(0,1+\sigma^2)$. The rearranged DAE output therefore estimates the score exactly (not only for small $\sigma$), and the printed values follow the exact line $-\tilde x/1.25$ to within about 0.02. Note the division by $\sigma^2$: any error in $r$ is amplified fourfold here (and a hundredfold at $\sigma=0.1$), which is why we use large batches and a decaying learning rate; small-noise score estimates from a DAE are notoriously noisy. Training such denoisers at many noise levels and using the scores to sample is the core of diffusion models ([Chapter 20](20-diffusion-flow-matching.md)).

</details>

---
## 18.14 Projects

!!! example "Project 18.1 — A VAE that discovers an order parameter (science)"
    Generate configurations of the 2D Ising model on a 16×16 lattice at 20 temperatures across $T_c=2/\ln(1+\sqrt2)$ with your own Metropolis or Wolff sampler (vectorized checkerboard updates in PyTorch run fast on a CPU). Train a convolutional VAE with a 2-dimensional latent space on all configurations without temperature labels. Plot the latent means colored by temperature: does one latent direction track the magnetization $m$, and does the latent distribution split into two lobes ($\pm m$) below $T_c$? Estimate $T_c$ from the latent statistics (for example, the temperature where the bimodality appears) and compare with the exact value; repeat for $L=8,12,16$ and discuss finite-size effects.

!!! example "Project 18.2 — Disentanglement under the microscope"
    On the disk images (or a richer generator with color, shape and rotation), train $\beta$-VAEs over a grid of $\beta$ values and 5 seeds each. Implement two disentanglement metrics (MIG and a simple linear-probe score) and plot them against $\beta$ and seed. Then add weak supervision (pairs of images known to differ in only one factor) and test whether disentanglement becomes reliable, as theory predicts it should.

!!! example "Project 18.3 — A two-stage generative model: VQ-VAE + transformer prior"
    Build a VQ-VAE that maps 32×32 synthetic images (several shapes and colors) to a 8×8 grid of code indices. Fight codebook collapse with dead-code re-initialization and EMA updates, and report perplexity. Then train the GPT of [Chapter 16](16-language-models.md) on the flattened code sequences, sample new code grids with top-$p$ decoding, and decode them. Compare sample quality (with a classifier trained on the generator's labels) against a Gaussian VAE of similar size.

!!! example "Project 18.4 — Learned compression of scientific data"
    Take a family of physical fields you can generate cheaply (solutions of the 1D heat or Burgers equation with random initial conditions, or band structures of random 1D tight-binding chains). Train autoencoders with different bottleneck sizes, and a VAE with a learned decoder variance, and plot reconstruction error against code size together with PCA. Quantify how many latent dimensions the physics actually needs (compare with the number of parameters of the generator), and test whether downstream quantities (energies, conserved quantities) are preserved by the compression.

---

## 18.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Identifiable and disentangled representations | Weak supervision, auxiliary variables and nonlinear ICA theory, causal representation learning with interventions | NeurIPS, ICML, ICLR, UAI |
| Closing the gap between VAEs and state-of-the-art generators | Hierarchical VAEs (NVAE, VDVAE), learned priors (VampPrior, flow and diffusion priors), latent diffusion with VAE encoders | NeurIPS, ICLR, CVPR |
| Discrete tokenizers for images, audio and scientific data | Improved VQ (finite scalar quantization, residual VQ, lookup-free quantization), codebook utilization, rate–distortion–perception trade-offs | ICLR, NeurIPS, ICASSP |
| Trustworthy out-of-distribution and anomaly detection | Likelihood ratios and typicality tests, ensemble and Bayesian AEs, calibrated scores for detectors in physics experiments | NeurIPS, ICML, Mach. Learn.: Sci. Technol., JINST |
| Latent spaces for scientific discovery | VAEs for molecules and materials (inverse design in latent space), order-parameter discovery in many-body systems, physics-constrained decoders | Nature Comput. Sci., npj Comput. Mater., Phys. Rev. E, Phys. Rev. B, J. Chem. Inf. Model. |

---

## 18.16 Summary

- An autoencoder learns a compressing encoder and a decoder by minimizing reconstruction error; a linear AE recovers the PCA *subspace* (not the principal directions), and nonlinear AEs follow curved manifolds with far fewer dimensions.
- Convolutional decoders use `ConvTranspose2d` (watch output sizes, `output_padding`, checkerboard artifacts); use `binary_cross_entropy_with_logits` for $[0,1]$ data and remember its nonzero floor for soft targets.
- Denoising AEs learn the data manifold and estimate the score ($r(\tilde{\mathbf x})-\tilde{\mathbf x}\approx\sigma^2\nabla\log p$); sparse and contractive penalties are other ways to stop an AE from learning the identity.
- A VAE maximizes the ELBO $=\mathbb E_q[\log p(\mathbf x\mid\mathbf z)]-D_{\mathrm{KL}}(q\|p)$, a lower bound on $\log p(\mathbf x)$; for diagonal Gaussians the KL is $\tfrac12\sum(\mu^2+\sigma^2-\log\sigma^2-1)$.
- Gradients through sampling need the reparameterization trick (`rsample`); score-function estimators are unbiased but far noisier.
- Sum likelihood terms over data dimensions and KL over latent dimensions, average over the batch; a mean-reduced MSE is an accidental, huge $\beta$. The decoder variance sets the reconstruction/KL balance and can be learned.
- Diagnose posterior collapse with active units and per-dimension KL; use KL annealing, free bits or a sharper likelihood.
- $\beta$ trades rate against distortion; disentanglement is not guaranteed and must be measured. CVAEs condition encoder and decoder on known variables.
- Analyze latents with traversals, slerp interpolation, aggregated-posterior checks and importance-weighted likelihood bounds ($\mathcal L_K$ increases with $K$).
- VQ-VAEs use discrete codes, a straight-through estimator, codebook and commitment losses; monitor codebook perplexity.
- In science, AEs serve as anomaly detectors (threshold on normal data only) and VAEs as priors for inverse problems (beware hallucination outside the training distribution).

**Quiz:** [100 questions on this chapter](../quizzes/18-autoencoders-vaes-quiz.md)

**Further reading:**

- PyTorch documentation: `torch.distributions` (Normal, Independent, kl_divergence, rsample, RelaxedOneHotCategorical, MixtureSameFamily), `torch.nn.ConvTranspose2d`, `torch.func` ([https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)).
- P. Baldi, K. Hornik, "Neural networks and principal component analysis: learning from examples without local minima" (1989).
- P. Vincent, H. Larochelle, Y. Bengio, P.-A. Manzagol, "Extracting and composing robust features with denoising autoencoders" (2008); G. Alain, Y. Bengio, "What regularized auto-encoders learn from the data-generating distribution" (2014).
- S. Rifai et al., "Contractive auto-encoders" (2011).
- D. P. Kingma, M. Welling, "Auto-encoding variational Bayes" (2014); D. J. Rezende, S. Mohamed, D. Wierstra, "Stochastic backpropagation and approximate inference in deep generative models" (2014).
- Y. Burda, R. Grosse, R. Salakhutdinov, "Importance weighted autoencoders" (2016).
- S. Bowman et al., "Generating sentences from a continuous space" (2016); D. P. Kingma et al., "Improved variational inference with inverse autoregressive flow" (2016, free bits).
- I. Higgins et al., "β-VAE: learning basic visual concepts with a constrained variational framework" (2017); A. Alemi et al., "Fixing a broken ELBO" (2018); F. Locatello et al., "Challenging common assumptions in the unsupervised learning of disentangled representations" (2019).
- K. Sohn, H. Lee, X. Yan, "Learning structured output representation using deep conditional generative models" (2015).
- A. van den Oord, O. Vinyals, K. Kavukcuoglu, "Neural discrete representation learning" (2017).
- E. Jang, S. Gu, B. Poole, "Categorical reparameterization with Gumbel-softmax" (2017); C. Maddison, A. Mnih, Y. W. Teh, "The Concrete distribution" (2017).
- M. Tipping, C. Bishop, "Probabilistic principal component analysis" (1999).
- E. Nalisnick et al., "Do deep generative models know what they don't know?" (2019).
- S. J. Wetzel, "Unsupervised learning of phase transitions: from principal component analysis to variational autoencoders" (2017).
