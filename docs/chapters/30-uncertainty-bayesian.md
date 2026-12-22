# Chapter 30 — Uncertainty and Bayesian deep learning

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Distinguish aleatoric from epistemic uncertainty, write the predictive distribution, and train heteroscedastic models with proper scoring rules (Gaussian NLL, cross-entropy, Brier).
    2. Measure calibration (reliability diagrams, ECE) and fix it post hoc with temperature scaling fitted by L-BFGS.
    3. Implement MC dropout, deep ensembles (including vectorized ensembles with `torch.func.vmap`), SWA and SWAG, and decompose predictive entropy into aleatoric and epistemic parts.
    4. Build a Bayesian neural network trained by variational inference (Bayes by Backprop, local reparameterization) and a Laplace approximation (last-layer and full, with GGN/Hessian from `torch.func`).
    5. Sample posteriors with HMC and SGLD written from scratch on top of autograd, and fit an exact Gaussian process in pure PyTorch.
    6. Wrap any model in split conformal prediction (regression intervals, conformalized quantile regression, classification sets) with finite-sample coverage guarantees, and verify coverage empirically.
    7. Evaluate uncertainty honestly: NLL, ECE, OOD AUROC, risk–coverage curves, and use it for active learning in a scientific setting.

**Prerequisites:** [Chapter 5](05-autograd-advanced.md) (torch.func), [Chapter 6](06-numerics-linalg.md) (linalg, RNG), [Chapter 8](08-losses-optimizers.md) (losses, optimizers), [Chapter 10](10-training-loop.md) (training loops), [Chapter 11](11-init-norm-regularization.md) (dropout, weight decay, EMA).

!!! note "Running the code"
    Every code block is self-contained and runs on a CPU in seconds to about a minute. Each block calls `torch.set_num_threads(1)` so that it behaves well (and times reproducibly) on shared machines; delete that line to use all cores of your own computer.

---

## 30.1 Why uncertainty, and what kind

A trained network returns a number. A scientist needs a number *and* how much to trust it: a materials screen that ranks 10,000 candidate compounds by predicted formation energy is only useful if we know which predictions are extrapolations; a medical classifier that says "malignant, 0.99" must mean it 99% of the time. Uncertainty quantification (UQ) is the set of tools that turns point predictions into *predictive distributions*.

**Two sources of uncertainty.**

- **Aleatoric** (data) uncertainty is noise in the data-generating process: measurement noise, label ambiguity, thermal fluctuations, an under-specified input. It does not shrink with more data from the same distribution. We model it by making the network output a *distribution* $p(y\mid x,\theta)$ instead of a point: a mean and variance for regression, a categorical for classification.
- **Epistemic** (model) uncertainty is our ignorance about $\theta$ given finite data. It is large far from training data and shrinks as data grows. We model it by keeping a *distribution over parameters* (or over functions): $p(\theta\mid\mathcal D)$, or a cheap surrogate such as an ensemble.

The Bayesian predictive distribution combines both:
$$
p(y\mid x,\mathcal D)=\int p(y\mid x,\theta)\,p(\theta\mid\mathcal D)\,d\theta\approx\frac1S\sum_{s=1}^{S}p(y\mid x,\theta_s),\qquad \theta_s\sim q(\theta).
$$
Every method in this chapter is a different way of choosing the samples $\theta_s$ (or the approximation $q$): dropout masks (MC dropout), independently trained networks (ensembles), points on the SGD trajectory (SWAG), a Gaussian around the MAP (Laplace), a learned factorized Gaussian (variational inference), or a Markov chain (HMC, SGLD). Conformal prediction, in contrast, makes no Bayesian assumption at all and gives a frequentist coverage guarantee.

**Law of total variance.** For regression with Gaussian members $p(y\mid x,\theta_s)=\mathcal N(\mu_s(x),\sigma_s^2(x))$, the mixture has
$$
\operatorname{Var}[y\mid x]=\underbrace{\frac1S\sum_s\sigma_s^2(x)}_{\text{aleatoric}}+\underbrace{\frac1S\sum_s\big(\mu_s(x)-\bar\mu(x)\big)^2}_{\text{epistemic}} .
$$
For classification the analogous split uses entropy: total $\mathbb H[\bar p]$ = expected entropy $\frac1S\sum_s\mathbb H[p_s]$ (aleatoric) + mutual information $\mathbb I[y;\theta]$ (epistemic). We implement both below.

### Heteroscedastic regression with a proper scoring rule

To capture aleatoric noise that varies with $x$ (heteroscedastic noise), the network outputs $\mu(x)$ and $\sigma^2(x)$ and we minimize the Gaussian negative log-likelihood
$$
\mathcal L=\frac1N\sum_i\frac12\Big[\log\sigma^2(x_i)+\frac{(y_i-\mu(x_i))^2}{\sigma^2(x_i)}\Big]\;(+\tfrac12\log2\pi).
$$
`nn.GaussianNLLLoss` implements exactly this; `full=True` adds the constant. The variance head must be positive: we use `softplus` plus a small floor. (An `exp` head also works but can blow up early in training.)

```python
import math, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
N = 2000
x = torch.rand(N, 1) * 4 - 2                     # x in [-2, 2]
true_sigma = 0.05 + 0.25 * x.abs()               # noise grows with |x|
y = torch.sin(2 * x) + true_sigma * torch.randn_like(x)

class MeanVarNet(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.mu = nn.Linear(h, 1)
        self.raw_var = nn.Linear(h, 1)
    def forward(self, x):
        z = self.body(x)
        var = nn.functional.softplus(self.raw_var(z)) + 1e-6
        return self.mu(z), var

net = MeanVarNet()
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
loss_fn = nn.GaussianNLLLoss()
for step in range(1500):
    mu, var = net(x)
    loss = loss_fn(mu, y, var)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"final NLL (without the 0.5*log(2*pi) constant): {loss.item():.4f}")
with torch.no_grad():
    xt = torch.tensor([[-1.5], [0.0], [1.5]])
    mu, var = net(xt)
for xi, m, s in zip(xt.flatten().tolist(), mu.flatten().tolist(), var.sqrt().flatten().tolist()):
    print(f"x={xi:+.1f}  mu={m:+.3f} (true {math.sin(2*xi):+.3f})  "
          f"sigma={s:.3f} (true {0.05 + 0.25*abs(xi):.3f})")
```

**What you should see:** the final loss is about $-0.89$ (negative is fine: it is a log-density, not a probability). The mean tracks $\sin 2x$ to within about 0.01 and the learned standard deviation follows the noise model: about 0.41 at $x=\pm1.5$ (true 0.425) and 0.064 at $x=0$ (true 0.05). The network has learned *where the data are noisy* without ever being told; this is aleatoric uncertainty. It says nothing about regions with no data — try `x = 5.0` and you will get a confident-looking but meaningless $\sigma$.

!!! warning "The variance head can cheat"
    Early in training the mean is poor, and the network can lower the NLL by inflating $\sigma^2$ everywhere instead of fitting $\mu$ ("the variance absorbs the residual"). Remedies: warm up with MSE for a few hundred steps before switching to NLL; use the $\beta$-NLL loss (Seitzer et al., 2022), which multiplies each term by a stop-gradient $\sigma^{2\beta}$; or detach $\mu$ in the variance term. Also never feed `var` that can be exactly 0: `GaussianNLLLoss` clamps with `eps=1e-6`, but the gradient through the clamp is zero, so the head stops learning there.

### Proper scoring rules

A scoring rule $S(p,y)$ is *proper* if its expected value under the true distribution $q$ is minimized by predicting $p=q$. Log-likelihood (NLL, cross-entropy) and the Brier score $\sum_k(p_k-y_k)^2$ are strictly proper; accuracy is not (it only sees the argmax). This is why we train and *evaluate* probabilistic models with NLL and Brier, and why reporting only accuracy hides miscalibration.

```python
import math, torch
torch.set_num_threads(1)
torch.manual_seed(0)
mu = torch.tensor([0.0, 1.0]); y = torch.tensor([0.5, 0.0]); var = torch.tensor([0.25, 4.0])
manual = 0.5 * (var.log() + (y - mu) ** 2 / var)
print("GaussianNLLLoss:", torch.nn.GaussianNLLLoss(reduction="none")(mu, y, var))
print("manual formula: ", manual)
full = torch.nn.GaussianNLLLoss(full=True, reduction="none")(mu, y, var)
print("full - manual:", full - manual, " 0.5*log(2pi) =", round(0.5 * math.log(2 * math.pi), 4))

# Proper scoring: an event that happens with probability 0.7
outcomes = (torch.rand(100_000) < 0.7).float()
for q in [0.5, 0.7, 0.9, 0.99]:
    p = torch.full_like(outcomes, q)
    nll = torch.nn.functional.binary_cross_entropy(p, outcomes).item()
    brier = ((p - outcomes) ** 2).mean().item()
    print(f"forecast {q:.2f}: NLL {nll:.4f}  Brier {brier:.4f}")
```

**What you should see:** the first two lines agree (`[-0.1931, 0.8181]`), and `full=True` adds exactly $0.5\log 2\pi=0.9189$ to every element. In the forecast table, the forecaster that states the true probability 0.70 has the lowest NLL (0.610) **and** the lowest Brier score (0.210); hedging at 0.5 or overclaiming at 0.9 and 0.99 is penalized, and the log score punishes the 0.99 forecaster much more harshly (1.385) than the Brier score does (0.293), because $-\log(0.01)$ is large when the rare outcome happens.

!!! tip "Which number to report"
    For regression report test NLL (with the constant, so numbers are comparable across papers), RMSE, and a calibration measure for intervals (e.g. coverage of the 90% interval). For classification report accuracy, NLL, Brier and ECE together. One number never tells the whole story: a model can have excellent ECE and useless accuracy (predict the class frequencies everywhere).

---

## 30.2 Calibration and temperature scaling

A classifier is **calibrated** if, among all inputs on which it reports confidence $c$, the fraction it gets right is $c$: $\Pr(\hat y=y\mid \hat p=c)=c$. Modern deep networks trained to zero training loss are usually *overconfident* (Guo et al., 2017): the cross-entropy keeps pushing logits apart after the training set is classified correctly, so softmax outputs drift towards 0 and 1.

**Expected calibration error (ECE).** Bin test points by confidence $\hat p_i=\max_k p_{ik}$ into $B$ bins $\mathcal B_b$, then
$$
\mathrm{ECE}=\sum_{b=1}^B\frac{|\mathcal B_b|}{N}\,\big|\operatorname{acc}(\mathcal B_b)-\operatorname{conf}(\mathcal B_b)\big| .
$$
A **reliability diagram** plots $\operatorname{acc}(\mathcal B_b)$ against $\operatorname{conf}(\mathcal B_b)$; perfect calibration is the diagonal. ECE depends on the number of bins and is biased for small $N$; adaptive (equal-mass) bins and the classwise ECE are common variants. Always pair it with NLL.

**Temperature scaling** divides all logits by a single scalar $T>0$ fitted on a held-out *validation* set by minimizing NLL. It does not change the argmax (so accuracy is unchanged), only the sharpness. With one parameter it cannot overfit a few thousand validation points. We optimize $\log T$ so $T$ stays positive, and L-BFGS converges in a handful of iterations because the problem is one-dimensional and smooth (it is convex in $1/T$).

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
centers = torch.tensor([[0.0, 0.0], [1.5, 0.0], [0.75, 1.3]])
def make_data(n):
    y = torch.randint(0, 3, (n,))
    return centers[y] + 0.8 * torch.randn(n, 2), y
xtr, ytr = make_data(300); xval, yval = make_data(2000); xte, yte = make_data(5000)

def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(1)
    acc = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    total = torch.zeros(())
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean() * (acc[m].mean() - conf[m].mean()).abs()
    return total.item()

def report(name, logits, y):
    p = logits.softmax(1)
    acc = (p.argmax(1) == y).float().mean().item()
    nll = F.cross_entropy(logits, y).item()
    print(f"{name:>7}: acc {acc:.3f}  NLL {nll:.3f}  ECE {ece(p, y):.3f}  "
          f"mean confidence {p.max(1).values.mean().item():.3f}")

net = nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for epoch in range(2000):                      # deliberately over-train on 300 points
    loss = F.cross_entropy(net(xtr), ytr)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"final train loss {loss.item():.4f}")
with torch.no_grad():
    lval, lte = net(xval), net(xte)

log_T = torch.zeros(1, requires_grad=True)
opt_T = torch.optim.LBFGS([log_T], lr=0.1, max_iter=200)
def closure():
    opt_T.zero_grad()
    l = F.cross_entropy(lval / log_T.exp(), yval)
    l.backward()
    return l
opt_T.step(closure)
T = log_T.exp().item()
print(f"fitted temperature T = {T:.3f}")
report("before", lte, yte)
report("after", lte / T, yte)
```

**What you should see:** the over-trained network reaches a training loss of about 0.15 on overlapping classes, so its test confidence (0.886 on average) far exceeds its test accuracy (0.649): ECE 0.238 and NLL 3.17. The fitted temperature is large ($T\approx15.8$), and after scaling the mean confidence (0.560) is close to the accuracy, ECE drops to about 0.10 and NLL to 0.82, while **accuracy is unchanged** (0.649). A temperature this large is a symptom of severe over-training; with early stopping and weight decay you would typically see $T$ between 1 and 3.

Reliability diagrams are easy to draw from the same bins; here is a reusable function that returns the per-bin numbers and saves the figure (we write to a temporary directory so the block leaves nothing behind).

```python
import os, tempfile, torch, matplotlib.pyplot as plt
torch.set_num_threads(1)
torch.manual_seed(1)
# A synthetic overconfident model: true accuracy is lower than stated confidence
N = 20000
conf = torch.rand(N) * 0.5 + 0.5                  # stated confidence in [0.5, 1]
true_acc = 0.5 + 0.6 * (conf - 0.5)               # actually right less often
correct = torch.rand(N) < true_acc

def reliability(conf, correct, n_bins=10):
    edges = torch.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            rows.append((conf[m].mean().item(), correct[m].float().mean().item(), int(m.sum())))
    return rows

rows = reliability(conf, correct)
for c, a, n in rows:
    print(f"conf {c:.3f}  acc {a:.3f}  n={n}")
fig, ax = plt.subplots(figsize=(4, 4))
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label="model")
ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend()
path = os.path.join(tempfile.mkdtemp(), "reliability.png")
fig.savefig(path, dpi=100)
print("saved:", os.path.basename(path))
```

**What you should see:** five bins (confidence was drawn in $[0.5,1]$), each with about 4,000 points, and accuracy below confidence in every bin, increasingly so at high confidence (bin 0.95 has accuracy 0.774). The points lie below the diagonal: the signature of overconfidence. The figure is saved as `reliability.png` in a temporary directory.

!!! warning "Calibration pitfalls"
    - Fit $T$ on a **validation** split, never on the test set and never on the training set (training logits are overconfident by construction, so the fitted $T$ would be wrong).
    - Temperature scaling fixes *in-distribution* calibration. Under distribution shift (Ovadia et al., 2019) calibration degrades again; that is what epistemic methods are for.
    - Do not compute ECE with `torch.histc` on confidences equal to exactly 1.0 without checking the last bin edge: half-open bins drop or double-count the edges. Our loop uses `(lo, hi]`, which needs `conf > 0` (always true for softmax).
    - Label smoothing (Chapter 11) and mixup change calibration during training; apply temperature scaling *after* them, and re-check: label smoothing often makes models *under*-confident.

**Beyond one temperature.** *Vector scaling* learns a per-class temperature and bias; *matrix scaling* a full affine map on logits (more parameters, can overfit). *Dirichlet calibration* and *histogram binning* / *isotonic regression* are non-parametric alternatives. For regression, the analogue of temperature scaling is a single scale factor $s$ on the predicted standard deviation, fitted to minimize validation NLL (closed form: $s^2=\frac1N\sum_i (y_i-\mu_i)^2/\sigma_i^2$).

---

## 30.3 MC dropout

Gal and Ghahramani (2016) showed that a network trained with dropout and weight decay can be read as approximate variational inference with a particular (Bernoulli) variational family. The practical consequence is simple: **keep dropout on at test time** and average $S$ stochastic forward passes,
$$
p(y\mid x)\approx\frac1S\sum_{s=1}^S p(y\mid x,\hat\theta\odot m_s),\qquad m_s\sim\text{Bernoulli}(1-p).
$$

**The PyTorch mechanics.** `model.eval()` switches *every* module to eval mode, including dropout. We need dropout in train mode but everything else, especially `BatchNorm`, in eval mode (BatchNorm in train mode would use batch statistics of the test batch and update its running statistics — a silent bug). So we call `model.eval()` and then switch only dropout modules back:

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
def enable_mc_dropout(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            m.train()
    return model

# Training data with a gap in the middle and nothing beyond |x| > 2
x = torch.cat([torch.rand(150, 1) * 1.5 - 2.0, torch.rand(150, 1) * 1.5 + 0.5])
y = torch.sin(2 * x) + 0.05 * torch.randn_like(x)
net = nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Dropout(0.1),
                    nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1),
                    nn.Linear(128, 1), )
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
for step in range(2000):
    loss = ((net(x) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

xt = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
with torch.no_grad():
    net.eval()
    det = net(xt)
    enable_mc_dropout(net)
    samples = torch.stack([net(xt) for _ in range(200)])   # (S, 5, 1)
mean, std = samples.mean(0), samples.std(0)
for xi, d, m, s in zip(xt.flatten().tolist(), det.flatten().tolist(),
                       mean.flatten().tolist(), std.flatten().tolist()):
    print(f"x={xi:+.1f}  eval-mode {d:+.3f}  MC mean {m:+.3f}  MC std {s:.3f}")
```

**What you should see:** in the data regions ($x=\pm1$) the MC standard deviation is about 0.05, roughly the noise level; in the gap at $x=0$ it rises to about 0.09; and in the extrapolation regions $x=\pm3$ it is largest (0.13 and 0.21). The MC mean is close to the deterministic eval-mode output, because inverted dropout (Chapter 11) scales activations by $1/(1-p)$ during training so that the expected activation matches eval mode — but the two are not identical for a non-linear network.

**Vectorizing the $S$ passes.** A Python loop over $S$ is fine for small models. For speed, replicate the batch: `net(xt.repeat(S, 1)).view(S, -1, 1)` — each row gets its own dropout mask because dropout draws an independent mask per element. That turns $S$ small matmuls into one large one.

### Entropy decomposition for classification

With $S$ probability vectors $p_s$ for one input,
$$
\underbrace{\mathbb H\Big[\tfrac1S\textstyle\sum_s p_s\Big]}_{\text{total}}=\underbrace{\tfrac1S\textstyle\sum_s\mathbb H[p_s]}_{\text{aleatoric (expected entropy)}}+\underbrace{\mathbb I[y;\theta]}_{\text{epistemic (mutual information, BALD)}} .
$$
Mutual information is large when the samples *disagree* confidently — each $p_s$ is sharp but they point to different classes. It is the acquisition function of BALD (Houlsby et al., 2011) for active learning.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
def entropy(p, dim=-1):
    return -(p * p.clamp_min(1e-12).log()).sum(dim)

def decompose(probs):                     # probs: (S, N, K)
    mean_p = probs.mean(0)
    total = entropy(mean_p)
    aleatoric = entropy(probs).mean(0)
    return total, aleatoric, total - aleatoric

# Three made-up cases for one input, S = 4 samples, K = 2 classes
agree_sure = torch.tensor([[0.99, 0.01]] * 4).unsqueeze(1)
agree_unsure = torch.tensor([[0.5, 0.5]] * 4).unsqueeze(1)
disagree = torch.tensor([[0.99, 0.01], [0.01, 0.99]] * 2).unsqueeze(1)
for name, p in [("agree & sure", agree_sure), ("agree & unsure", agree_unsure),
                ("disagree", disagree)]:
    t, a, e = decompose(p)
    print(f"{name:>15}: total {t.item():.3f}  aleatoric {a.item():.3f}  epistemic {e.item():.3f}")

# Real MC-dropout classifier on overlapping blobs
centers = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
yb = torch.randint(0, 2, (400,)); xb = centers[yb] + 0.7 * torch.randn(400, 2)
net = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 128),
                    nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
for _ in range(500):
    loss = F.cross_entropy(net(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
net.train()                                # only dropout is stochastic in this model
queries = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 6.0]])   # class-0 centre, boundary, far away
with torch.no_grad():
    probs = torch.stack([net(queries).softmax(-1) for _ in range(300)])
t, a, e = decompose(probs)
for q, ti, ai, ei in zip(queries.tolist(), t.tolist(), a.tolist(), e.tolist()):
    print(f"x={q}: total {ti:.3f}  aleatoric {ai:.3f}  epistemic {ei:.3f}")
```

**What you should see:** the three toy cases separate cleanly: agreeing confident samples have no uncertainty of either kind; agreeing 50/50 samples have total = aleatoric = $\log 2\approx0.693$ and zero epistemic; confidently disagreeing samples have the same total 0.693 but it is almost entirely epistemic (0.637). For the trained MC-dropout classifier, the class-0 centre has low total entropy, the boundary point $(1,0)$ has total entropy close to $\log2$ that is almost all aleatoric (the classes genuinely overlap there), and the far-away point $(1,6)$ is predicted **confidently** (total 0.018) with tiny epistemic uncertainty (0.013). That last line is the warning below in action: MC dropout on a ReLU network did not flag an input far outside the training data.

!!! warning "MC dropout pitfalls"
    - The dropout rate is now a *prior* hyperparameter: $p\to0$ makes the predictive collapse to a point. Tune $p$ (and weight decay) on validation NLL, not just accuracy.
    - MC dropout variance does **not** necessarily grow far from data (ReLU networks extrapolate linearly and confidently); compare with ensembles, which usually behave better out of distribution.
    - Never call `model.train()` blindly to "turn on dropout" in a model with BatchNorm; use `enable_mc_dropout`.
    - `F.dropout(x, p, training=self.training)` inside a custom `forward` follows the module flag; `F.dropout(x, p)` with the default `training=True` is *always* on, even in `eval()` — a common bug that accidentally gives MC dropout in production.

---

## 30.4 Deep ensembles

Lakshminarayanan et al. (2017) train $M$ (typically 5) networks from different random initializations (and data order), each with a proper scoring rule, and average their predictive distributions. Ensembles are embarrassingly parallel, need no change to the model, and are the strongest simple baseline for both calibration and out-of-distribution (OOD) uncertainty: different initializations land in different *modes* of the loss landscape, which is exactly the functional diversity a single-mode approximation (Laplace, VI, MC dropout) misses (Fort et al., 2019).

For Gaussian members the ensemble predictive is a uniform mixture; its mean is $\bar\mu=\frac1M\sum_m\mu_m$ and its variance is the law of total variance from Section 30.1. For classifiers we average **probabilities**, not logits (averaging logits gives a different, sharper "geometric" ensemble).

### A vectorized ensemble with `torch.func`

Training $M$ models in a Python loop launches $M$ times as many small kernels. `torch.func.stack_module_state` stacks the parameters of $M$ identical modules along a new leading dimension, and `vmap` over `functional_call` evaluates all members in one batched call (Chapter 5 introduces these tools). The stacked tensors are ordinary leaf tensors, so any optimizer works on them.

```python
import copy, torch, torch.nn as nn
torch.set_num_threads(1)
from torch.func import stack_module_state, functional_call, vmap
torch.manual_seed(0)
M = 5
x = torch.cat([torch.rand(100, 1) * 1.5 - 2.0, torch.rand(100, 1) * 1.5 + 0.5])
y = torch.sin(2 * x) + 0.05 * torch.randn_like(x)

def make():
    return nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
models = [make() for _ in range(M)]           # different random inits
params, buffers = stack_module_state(models)  # dict name -> tensor of shape (M, ...)
base = copy.deepcopy(models[0]).to("meta")    # a shape-only template, holds no data

def f(p, b, xx):
    return functional_call(base, (p, b), (xx,))
ensemble = vmap(f, in_dims=(0, 0, None))      # same input, different params

print({k: tuple(v.shape) for k, v in list(params.items())[:2]})
opt = torch.optim.Adam(params.values(), lr=3e-3)
for step in range(2000):
    pred = ensemble(params, buffers, x)                  # (M, N, 1)
    loss = ((pred - y) ** 2).mean(dim=(1, 2)).sum()      # sum of member losses
    opt.zero_grad(); loss.backward(); opt.step()

xt = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
with torch.no_grad():
    preds = ensemble(params, buffers, xt).squeeze(-1)    # (M, 5)
for i, xi in enumerate(xt.flatten().tolist()):
    print(f"x={xi:+.1f}  members {[round(v, 2) for v in preds[:, i].tolist()]}  "
          f"std {preds[:, i].std().item():.3f}")
```

**What you should see:** the stacked first-layer weight has shape `(5, 64, 1)`: five members' $64\times1$ matrices. Inside the data ($x=\pm1$) all five members agree to two decimals (std about 0.001–0.002); in the gap ($x=0$) they spread to std about 0.03; in the extrapolation regions $x=\pm3$ the std is about 0.04–0.05. The tanh networks saturate outside the data, so members extrapolate similarly, and the spread there is smaller than one might hope: ensemble uncertainty is only as diverse as the function class allows.

Summing the member losses is the right objective: the members share no parameters, so the gradient of the sum with respect to member $m$'s parameters is the gradient of member $m$'s loss alone. Using `.mean()` over members instead would just scale every member's learning rate by $1/M$ (harmless with Adam, which is scale-invariant, but not with SGD).

!!! warning "Ensemble pitfalls"
    - **Same seed, same model.** If you construct members after a single `torch.manual_seed(0)` *inside* a loop, every member is identical and the ensemble variance is exactly zero. Seed once, then build all members.
    - Bagging (bootstrap resampling of the data) usually *hurts* deep ensembles: each member sees ~63% of the unique data. Random init plus shuffling is enough diversity.
    - Averaging logits instead of probabilities, or averaging BatchNorm statistics across members, both break the mixture interpretation.
    - Cost is $M\times$ at train and test time. Cheaper relatives: snapshot ensembles (cyclic LR), BatchEnsemble (rank-1 per-member weights), multi-head ensembles sharing a trunk (less diverse), and SWAG (Section 30.7).

**Ensembles of heteroscedastic members.** Combine Sections 30.1 and 30.4: each member outputs $(\mu_m,\sigma_m^2)$ trained with Gaussian NLL; report $\bar\mu$ and $\frac1M\sum_m\sigma_m^2+\operatorname{Var}_m[\mu_m]$, which separates the two kinds of uncertainty. Exercise 30.6 builds exactly this.

---
## 30.5 Bayesian neural networks with variational inference

The principled version of epistemic uncertainty keeps a posterior over weights,
$$
p(\theta\mid\mathcal D)=\frac{p(\mathcal D\mid\theta)\,p(\theta)}{p(\mathcal D)},
$$
which is intractable for any network. **Variational inference** (VI) picks a tractable family $q_\phi(\theta)$ and minimizes $\mathrm{KL}(q_\phi\,\|\,p(\theta\mid\mathcal D))$, equivalently maximizes the **evidence lower bound**
$$
\mathrm{ELBO}(\phi)=\mathbb E_{q_\phi}\big[\log p(\mathcal D\mid\theta)\big]-\mathrm{KL}\big(q_\phi(\theta)\,\|\,p(\theta)\big)\le\log p(\mathcal D).
$$
**Bayes by Backprop** (Blundell et al., 2015) uses a fully factorized Gaussian $q_\phi(\theta)=\prod_j\mathcal N(\mu_j,\sigma_j^2)$, $\sigma_j=\operatorname{softplus}(\rho_j)$, and estimates the expected log-likelihood with the **reparameterization trick**: $\theta=\mu+\sigma\odot\varepsilon$, $\varepsilon\sim\mathcal N(0,I)$, so gradients flow to $\mu$ and $\rho$ through an ordinary backward pass. For a Gaussian prior $\mathcal N(0,s_p^2)$ the KL is closed form per weight:
$$
\mathrm{KL}\big(\mathcal N(\mu,\sigma^2)\,\|\,\mathcal N(0,s_p^2)\big)=\log\frac{s_p}{\sigma}+\frac{\sigma^2+\mu^2}{2s_p^2}-\frac12 .
$$

**Minibatch scaling.** With $N$ training points and a minibatch $\mathcal B$, an unbiased estimate of $-\mathrm{ELBO}/N$ is
$$
\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}-\log p(y_i\mid x_i,\theta)+\frac{1}{N}\mathrm{KL}(q\,\|\,p).
$$
Forgetting the $1/N$ (or dividing the KL by the batch size instead) is the most common BNN bug: the prior then dominates and the network underfits to a constant.

**Local reparameterization** (Kingma et al., 2015). For a linear layer $\mathbf b=\mathbf W\mathbf a$ with independent Gaussian weights, each pre-activation is itself Gaussian: $b_j\sim\mathcal N\big(\sum_i\mu_{ji}a_i,\ \sum_i\sigma_{ji}^2a_i^2\big)$. Sampling $b$ directly instead of $W$ gives an independent weight sample *per example* for the cost of two matmuls, which reduces gradient variance considerably.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)

class BayesLinear(nn.Module):
    """Factorized-Gaussian linear layer with the local reparameterization trick."""
    def __init__(self, n_in, n_out, prior_sigma=1.0):
        super().__init__()
        self.w_mu = nn.Parameter(torch.randn(n_out, n_in) / n_in ** 0.5)
        self.w_rho = nn.Parameter(torch.full((n_out, n_in), -5.0))   # softplus(-5) ~ 0.0067
        self.b_mu = nn.Parameter(torch.zeros(n_out))
        self.b_rho = nn.Parameter(torch.full((n_out,), -5.0))
        self.prior_sigma = prior_sigma

    def forward(self, a):
        w_var = F.softplus(self.w_rho) ** 2
        b_var = F.softplus(self.b_rho) ** 2
        mean = F.linear(a, self.w_mu, self.b_mu)
        var = F.linear(a ** 2, w_var, b_var)
        return mean + var.sqrt() * torch.randn_like(mean)

    def kl(self):
        total = 0.0
        for mu, rho in [(self.w_mu, self.w_rho), (self.b_mu, self.b_rho)]:
            sigma = F.softplus(rho)
            total = total + (torch.log(self.prior_sigma / sigma)
                             + (sigma ** 2 + mu ** 2) / (2 * self.prior_sigma ** 2) - 0.5).sum()
        return total

class BNN(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.l1, self.l2, self.l3 = BayesLinear(1, h), BayesLinear(h, h), BayesLinear(h, 1)
    def forward(self, x):
        return self.l3(torch.tanh(self.l2(torch.tanh(self.l1(x)))))
    def kl(self):
        return self.l1.kl() + self.l2.kl() + self.l3.kl()

x = torch.cat([torch.rand(150, 1) * 1.5 - 2.0, torch.rand(150, 1) * 1.5 + 0.5])
y = torch.sin(2 * x) + 0.1 * torch.randn_like(x)
N, noise = len(x), 0.1
bnn = BNN()
opt = torch.optim.Adam(bnn.parameters(), lr=1e-2)
for step in range(2000):
    nll = 0.5 * ((bnn(x) - y) ** 2).mean() / noise ** 2      # Gaussian likelihood, fixed noise
    loss = nll + bnn.kl() / N                                 # -ELBO / N
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == 1999:
        print(f"step {step:4d}  nll {nll.item():8.3f}  kl/N {bnn.kl().item() / N:7.3f}")

xt = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
with torch.no_grad():
    s = torch.stack([bnn(xt) for _ in range(500)]).squeeze(-1)
for i, xi in enumerate(xt.flatten().tolist()):
    print(f"x={xi:+.1f}  mean {s[:, i].mean().item():+.3f}  epistemic std {s[:, i].std().item():.3f}")
```

**What you should see:** the negative ELBO per data point falls from a very large value (the random initial network fits nothing) to about 0.8–0.9 in the likelihood term, with the KL term settling near 1.4 nats per data point. In the data regions ($x=\pm1$) the epistemic standard deviation is about 0.05, in the gap ($x=0$) it rises to about 0.30, but at $x=\pm3$ it is back to about 0.04: the mean prediction there saturates (tanh units) at roughly $\pm0.97$ and the factorized posterior is confident about it. Mean-field VI captured the uncertainty *between* the data clusters but not the extrapolation uncertainty — a known weakness that the warning below discusses. The block takes longer than the others in this chapter because every step samples all layers.

!!! warning "Why mean-field VI is hard in practice"
    - **Underfitting / variance collapse.** With many weights the KL term is large; the optimizer can reduce it by pushing all $\sigma_j$ to the prior and the means to zero, producing a near-constant predictor. Common fixes: initialize $\rho$ very negative (small $\sigma$), KL annealing (multiply the KL by $\beta$ rising from 0 to 1), a "cold posterior" temperature (Wenzel et al., 2020), or variational inference only in the last layer.
    - **Mean-field ignores correlations** between weights, which a real posterior has in abundance; it typically *underestimates* uncertainty in between clusters of data (Foong et al., 2019).
    - `softplus` for $\sigma$ is safer than `exp`; never parameterize $\sigma$ directly (it can go negative).
    - The ELBO is noisy: monitor it with a moving average, and evaluate predictive NLL with many samples ($S\ge 100$).

**Other variational families** worth knowing: MC dropout (Bernoulli), low-rank plus diagonal Gaussians, matrix-normal posteriors (Louizos & Welling, 2016), normalizing-flow posteriors ([Chapter 19](19-gans-flows.md)), and *function-space* VI that places the prior on functions rather than weights.

---

## 30.6 The Laplace approximation

The Laplace approximation (MacKay, 1992; revived by Daxberger et al., 2021) is the cheapest Bayesian method that can be applied **after** ordinary training. Expand the log posterior to second order around the MAP estimate $\theta^\ast$:
$$
\log p(\theta\mid\mathcal D)\approx\log p(\theta^\ast\mid\mathcal D)-\tfrac12(\theta-\theta^\ast)^\top\mathbf H(\theta-\theta^\ast),\quad
\mathbf H=-\nabla^2_\theta\log p(\theta\mid\mathcal D)\big|_{\theta^\ast},
$$
so $p(\theta\mid\mathcal D)\approx\mathcal N(\theta^\ast,\mathbf H^{-1})$. Here $\mathbf H=\nabla^2\big[\sum_i\ell_i\big]+\lambda\mathbf I$ for a Gaussian prior with precision $\lambda$ (the weight decay).

**Making $\mathbf H$ usable.**

1. *GGN instead of Hessian.* The Hessian of a non-convex loss can have negative eigenvalues, giving no valid covariance. The generalized Gauss–Newton matrix $\mathbf G=\sum_i\mathbf J_i^\top\boldsymbol\Lambda_i\mathbf J_i$, with $\mathbf J_i=\partial f(x_i)/\partial\theta$ and $\boldsymbol\Lambda_i=\nabla^2_f\ell_i$ the Hessian of the loss with respect to the *outputs*, is always positive semi-definite. For a Gaussian likelihood $\boldsymbol\Lambda=1/\sigma^2$; for softmax cross-entropy $\boldsymbol\Lambda=\operatorname{diag}(p)-pp^\top$. For these exponential-family losses the GGN equals the Fisher information.
2. *Subnetwork.* $\mathbf H$ is $P\times P$. With millions of parameters we restrict to the **last layer** (often enough: Kristiadi et al., 2020 prove it fixes ReLU overconfidence far from data), use a diagonal or Kronecker-factored (KFAC) approximation, or a low-rank one.
3. *Predictive.* Linearize the network around $\theta^\ast$: $f(x,\theta)\approx f(x,\theta^\ast)+\mathbf J_x(\theta-\theta^\ast)$, so the output is Gaussian with variance $\mathbf J_x\mathbf H^{-1}\mathbf J_x^\top$. For binary classification the **probit approximation** integrates the sigmoid analytically: $\mathbb E[\sigma(f)]\approx\sigma\big(\mu_f/\sqrt{1+\pi s_f^2/8}\big)$.

### Last-layer Laplace for a classifier

For a binary logistic last layer with features $\phi_i$ the GGN is exact and simple: $\mathbf H=\sum_ip_i(1-p_i)\phi_i\phi_i^\top+\lambda\mathbf I$.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
def two_moons(n, noise=0.15):
    t = torch.rand(n) * math.pi
    upper = torch.stack([torch.cos(t), torch.sin(t)], 1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], 1)
    lab = torch.randint(0, 2, (n,))
    x = torch.where(lab[:, None] == 0, upper, lower) + noise * torch.randn(n, 2)
    return x, lab.float()
x, y = two_moons(500)
feat = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
head = nn.Linear(64, 1)
opt = torch.optim.Adam(list(feat.parameters()) + list(head.parameters()), lr=1e-2, weight_decay=5e-4)
for _ in range(500):
    loss = F.binary_cross_entropy_with_logits(head(feat(x)).squeeze(-1), y)
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    phi = torch.cat([feat(x), torch.ones(len(x), 1)], 1)          # append 1 for the bias
    w = torch.cat([head.weight.flatten(), head.bias])               # MAP last-layer weights
    p = torch.sigmoid(phi @ w)
    queries = torch.tensor([[0.0, 1.0], [0.5, 0.25], [8.0, 8.0], [-20.0, 5.0]])
    phq = torch.cat([feat(queries), torch.ones(len(queries), 1)], 1)
    mu_f = phq @ w
    p_map = torch.sigmoid(mu_f)
    print(f"train acc {((p > 0.5).float() == y).float().mean().item():.3f}")
    for prior_prec in [1.0, 0.01]:
        H = (phi * (p * (1 - p))[:, None]).T @ phi + prior_prec * torch.eye(len(w))
        Sigma = torch.linalg.inv(H)
        var_f = ((phq @ Sigma) * phq).sum(1)                       # diag(phi Sigma phi^T)
        p_la = torch.sigmoid(mu_f / torch.sqrt(1 + math.pi * var_f / 8))
        print(f"prior precision {prior_prec}:")
        for q, a, b, v in zip(queries.tolist(), p_map.tolist(), p_la.tolist(), var_f.tolist()):
            print(f"  x={q}: MAP p={a:.4f}  Laplace p={b:.4f}  logit var={v:.2f}")
```

**What you should see:** the training accuracy is about 0.99. Near the data the MAP and Laplace probabilities are close (e.g. 0.717 vs about 0.70 at the boundary point $(0.5, 0.25)$). Far away the MAP network is certain ($p=1.0000$ at $(8,8)$ and $0.0000$ at $(-20,5)$) and the logit variance is huge (hundreds to tens of thousands), because the features there are far outside anything in $\Phi$. How much the probit approximation pulls the probability back towards 0.5 depends on the prior precision: with $\lambda=1$ the far points stay almost certain (0.9999 and 0.0004), while with $\lambda=0.01$ they become 0.93 and 0.12. The prior precision is therefore not a detail; tune it by the marginal likelihood (see the tip below and Exercise 30.9) rather than by hand.

### Full Laplace on a tiny network with `torch.func`

For a few hundred parameters we can form the exact Hessian and the GGN with `torch.func.hessian` and `torch.func.jacrev`, compare them, and use the GGN for a linearized predictive. The trick is to write the network as a function of one flat parameter vector, using `functional_call` and `torch.split`.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.func import functional_call, hessian, jacrev
torch.manual_seed(0)
x = torch.linspace(-2, 2, 40).unsqueeze(1)
y = torch.sin(2 * x) + 0.1 * torch.randn_like(x)
net = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 1))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(3000):
    loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()

names = [n for n, _ in net.named_parameters()]
shapes = [p.shape for p in net.parameters()]
sizes = [p.numel() for p in net.parameters()]
theta = torch.cat([p.detach().flatten() for p in net.parameters()])
def unflatten(t):
    return {n: c.view(s) for n, c, s in zip(names, torch.split(t, sizes), shapes)}
def f(t, xx):
    return functional_call(net, unflatten(t), (xx,)).squeeze(-1)

sigma2, prior_prec = 0.1 ** 2, 1.0
def neg_log_post(t):
    return 0.5 * ((f(t, x) - y.squeeze(-1)) ** 2).sum() / sigma2 + 0.5 * prior_prec * (t ** 2).sum()

H = hessian(neg_log_post)(theta)                     # (P, P) exact Hessian
J = jacrev(f)(theta, x)                              # (N, P) Jacobian of outputs
G = J.T @ J / sigma2 + prior_prec * torch.eye(len(theta))
print("P =", len(theta))
print(f"Hessian eigenvalues: min {torch.linalg.eigvalsh(H).min().item():.3f}  "
      f"max {torch.linalg.eigvalsh(H).max().item():.1f}")
print(f"GGN eigenvalues:     min {torch.linalg.eigvalsh(G).min().item():.3f}  "
      f"max {torch.linalg.eigvalsh(G).max().item():.1f}")

Sigma = torch.linalg.inv(G)
xt = torch.tensor([[-4.0], [0.0], [1.0], [4.0]])
Jt = jacrev(f)(theta, xt)                            # (4, P)
var_f = ((Jt @ Sigma) * Jt).sum(1)
for xi, m, v in zip(xt.flatten().tolist(), f(theta, xt).tolist(), var_f.tolist()):
    print(f"x={xi:+.1f}  mean {m:+.3f}  epistemic std {v ** 0.5:.3f}  total std {(v + sigma2) ** 0.5:.3f}")
```

**What you should see:** $P=31$ parameters. The exact Hessian has a negative eigenvalue (about $-12$): the trained network is not at a strict minimum in every direction (or the loss is locally non-convex), so $\mathbf H^{-1}$ would not be a covariance. The GGN's smallest eigenvalue is about $1.0$ — exactly the prior precision, i.e. directions the data do not constrain at all — and its largest matches the Hessian's (about $1.95\times10^4$). The linearized predictive has epistemic standard deviation about 0.05 inside the data ($x=0,1$) and about 0.9–1.3 at $x=\pm4$, outside the training range $[-2,2]$: the Laplace approximation, unlike the mean-field BNN above, grows its error bars when extrapolating.

!!! tip "Tuning the prior precision"
    The Laplace approximation also gives the log marginal likelihood
    $\log p(\mathcal D)\approx\log p(\mathcal D\mid\theta^\ast)+\log p(\theta^\ast)+\tfrac P2\log 2\pi-\tfrac12\log\det\mathbf H$,
    which can be maximized over $\lambda$ (and the noise $\sigma^2$) *after* training — no validation set needed. `torch.linalg.slogdet` gives a stable $\log\det$. Exercise 30.9 does this. The `laplace-torch` library (Daxberger et al., 2021) packages all of this for large models (KFAC, last-layer, subnetwork).

---

## 30.7 SWA and SWAG

**Stochastic weight averaging** (Izmailov et al., 2018) runs SGD with a constant or cyclical learning rate after a normal training phase and averages the iterates. The average sits nearer the centre of a wide, flat basin and generalizes better than any single iterate. PyTorch ships the pieces in `torch.optim.swa_utils`:

- `AveragedModel(model)` keeps a running average of parameters (`multi_avg_fn=get_ema_multi_avg_fn(decay)` turns it into an EMA instead).
- `SWALR(optimizer, swa_lr=...)` anneals to and holds the SWA learning rate.
- `update_bn(loader, swa_model)` recomputes BatchNorm running statistics for the averaged weights — **mandatory** if the model has BatchNorm, because the averaged weights never saw the old statistics.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import TensorDataset, DataLoader
torch.manual_seed(0)
X = torch.randn(512, 10); w_true = torch.randn(10, 1)
Y = torch.tanh(X @ w_true) + 0.1 * torch.randn(512, 1)
Xte = torch.randn(2000, 10); Yte = torch.tanh(Xte @ w_true)
loader = DataLoader(TensorDataset(X, Y), batch_size=32, shuffle=True)

model = nn.Sequential(nn.Linear(10, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
swa_model = AveragedModel(model)
swa_sched = SWALR(opt, swa_lr=0.02, anneal_epochs=2)
swa_start = 20
for epoch in range(40):
    for xb, yb in loader:
        loss = ((model(xb) - yb) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch >= swa_start:
        swa_model.update_parameters(model)
        swa_sched.step()
update_bn(loader, swa_model)          # recompute BN statistics for the averaged weights

model.eval(); swa_model.eval()
with torch.no_grad():
    mse_last = ((model(Xte) - Yte) ** 2).mean().item()
    mse_swa = ((swa_model(Xte) - Yte) ** 2).mean().item()
print(f"averaged {swa_model.n_averaged.item()} snapshots")
print(f"test MSE last iterate {mse_last:.4f}   SWA {mse_swa:.4f}")
```

**What you should see:** 20 averaged snapshots (epochs 20–39) and a test MSE for the SWA weights about half that of the last SGD iterate (about 0.013 vs 0.026). The constant-learning-rate SGD iterates bounce around the basin; their average sits closer to its centre.

**SWAG** (Maddox et al., 2019) turns the same trajectory into a Gaussian posterior. Track the first and second moments of the flattened weights over $K$ snapshots and keep the last $C$ deviations $\mathbf D=[\theta_k-\bar\theta]$:
$$
\Sigma_{\text{diag}}=\operatorname{diag}\big(\overline{\theta^2}-\bar\theta^2\big),\qquad
\theta\sim\bar\theta+\tfrac{1}{\sqrt2}\Sigma_{\text{diag}}^{1/2}z_1+\tfrac{1}{\sqrt{2(C-1)}}\mathbf D z_2,\quad z_1\sim\mathcal N(0,I_P),\ z_2\sim\mathcal N(0,I_C).
$$
`torch.nn.utils.parameters_to_vector` and `vector_to_parameters` move between the module and a flat vector.

```python
import copy, torch, torch.nn as nn
torch.set_num_threads(1)
from torch.nn.utils import parameters_to_vector, vector_to_parameters
torch.manual_seed(0)
x = torch.cat([torch.rand(150, 1) * 1.5 - 2.0, torch.rand(150, 1) * 1.5 + 0.5])
y = torch.sin(2 * x) + 0.05 * torch.randn_like(x)
net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
mean = sq_mean = None; devs = []; n = 0; C = 20
for step in range(4000):
    idx = torch.randint(0, len(x), (32,))
    loss = ((net(x[idx]) - y[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step >= 2000 and step % 50 == 0:          # collect a snapshot every 50 steps
        v = parameters_to_vector(net.parameters()).detach()
        n += 1
        mean = v.clone() if mean is None else mean + (v - mean) / n
        sq_mean = v ** 2 if sq_mean is None else sq_mean + (v ** 2 - sq_mean) / n
        devs.append(v - mean); devs = devs[-C:]
D = torch.stack(devs, 1)                         # (P, C)
var_diag = (sq_mean - mean ** 2).clamp_min(1e-30)
print(f"snapshots {n}, parameters {len(mean)}, deviation matrix {tuple(D.shape)}")

sample_net = copy.deepcopy(net)
xt = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
preds = []
with torch.no_grad():
    for _ in range(100):
        z1 = torch.randn_like(mean); z2 = torch.randn(D.shape[1])
        theta = mean + var_diag.sqrt() * z1 / 2 ** 0.5 + D @ z2 / (2 * (D.shape[1] - 1)) ** 0.5
        vector_to_parameters(theta, sample_net.parameters())
        preds.append(sample_net(xt))
preds = torch.stack(preds).squeeze(-1)
for i, xi in enumerate(xt.flatten().tolist()):
    print(f"x={xi:+.1f}  SWAG mean {preds[:, i].mean().item():+.3f}  std {preds[:, i].std().item():.3f}")
```

**What you should see:** 40 snapshots of 4,353 parameters, the last 20 deviations kept as a $4353\times20$ matrix. The SWAG standard deviation is about 0.02–0.03 inside the data and about 0.05 at $x=\pm3$; it grows outside the data but much less than an ensemble's, because all samples come from one basin. Larger collection learning rates widen it.

!!! warning "SWA/SWAG pitfalls"
    - Forgetting `update_bn` leaves stale BatchNorm statistics: SWA accuracy can then be *worse* than SGD.
    - The learning rate during collection controls the posterior width. Too small and SWAG collapses to a point; too large and samples leave the basin. Tune it on validation NLL.
    - `AveragedModel` makes a deep copy; with very large models, average into a CPU copy or use EMA on the fly to save memory.
    - SWAG captures one basin; *MultiSWAG* (several SWAG runs from different inits) combines it with ensembling (Wilson & Izmailov, 2020).

---

## 30.8 Conformal prediction

All methods so far give uncertainty that is only as good as their modelling assumptions. **Conformal prediction** (Vovk et al., 2005; tutorial: Angelopoulos & Bates, 2023) wraps *any* trained model and produces prediction sets $C(x)$ with a finite-sample, distribution-free guarantee:
$$
\Pr\big(y_{\text{test}}\in C(x_{\text{test}})\big)\ge1-\alpha,
$$
assuming only that calibration and test points are **exchangeable** (e.g. i.i.d.).

**Split conformal recipe.**

1. Train the model on a training split.
2. On a held-out calibration split of size $n$, compute non-conformity scores $s_i=s(x_i,y_i)$ (large = bad fit). Regression: $s=|y-\hat\mu(x)|$. Classification (LAC): $s=1-\hat p_y(x)$.
3. Let $k=\lceil(n+1)(1-\alpha)\rceil$ and let $\hat q$ be the $k$-th smallest calibration score (equivalently, the $k/n$ empirical quantile, rounding *up*). If $k>n$, $\hat q=\infty$.
4. Predict $C(x)=\{y: s(x,y)\le\hat q\}$: the interval $\hat\mu(x)\pm\hat q$, or the label set $\{k:\hat p_k(x)\ge1-\hat q\}$.

**Why it works (one paragraph).** By exchangeability the test score is equally likely to fall in any of the $n+1$ rank positions among the calibration scores plus itself. The test point is covered iff its score is at most the $\lceil(n+1)(1-\alpha)\rceil$-th smallest of the calibration scores, which happens with probability $\lceil(n+1)(1-\alpha)\rceil/(n+1)\ge1-\alpha$. Coverage is also at most $1-\alpha+1/(n+1)$ when scores have no ties. The guarantee is **marginal** (averaged over $x$), not conditional on each $x$.

In PyTorch, `torch.kthvalue(scores, k).values` implements step 3 exactly. Be careful with `torch.quantile(scores, k / n, interpolation="higher")`, which many tutorials use: `torch.quantile` (like NumPy's default) places quantile level $q$ at position $(n-1)q$ of the sorted scores, so at level $k/n$ it usually returns the $(k+1)$-th smallest score instead of the $k$-th. That is still a valid (slightly conservative) threshold, but not the exact one; Exercise 30.4 checks this.

```python
import math, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
def data(n):
    x = torch.rand(n, 1) * 4 - 2
    return x, torch.sin(2 * x) + (0.05 + 0.25 * x.abs()) * torch.randn(n, 1)
xtr, ytr = data(1000)
net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(1500):
    loss = ((net(xtr) - ytr) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()

alpha, n_cal = 0.1, 500
xpool, ypool = data(20000)
with torch.no_grad():
    resid = (net(xpool) - ypool).abs().squeeze(-1)
coverages, widths = [], []
for trial in range(200):                      # many random calibration/test splits
    perm = torch.randperm(len(resid))
    cal, test = resid[perm[:n_cal]], resid[perm[n_cal:n_cal + 2000]]
    k = math.ceil((n_cal + 1) * (1 - alpha))
    q = torch.kthvalue(cal, k).values
    coverages.append((test <= q).float().mean().item()); widths.append(2 * q.item())
cov = torch.tensor(coverages)
print(f"target coverage {1 - alpha:.2f}; mean {cov.mean():.4f}, min {cov.min():.4f}, max {cov.max():.4f}")
print(f"mean interval width {sum(widths) / len(widths):.3f}")
# coverage is marginal: check it by region
q = torch.kthvalue(resid[:n_cal], math.ceil((n_cal + 1) * (1 - alpha))).values
inner = xpool.abs().squeeze(-1) < 0.5
print(f"coverage |x|<0.5: {(resid[inner] <= q).float().mean():.3f}   "
      f"|x|>1.5: {(resid[xpool.abs().squeeze(-1) > 1.5] <= q).float().mean():.3f}")
```

**What you should see:** over 200 random calibration/test splits the average coverage is 0.900, with individual splits between about 0.854 and 0.944 — the guarantee is on the *average* over calibration sets, and any single calibration set of 500 points gives a coverage that fluctuates by a couple of percent around it. The constant interval width is about 1.11. The last line shows the price of constant width with heteroscedastic noise: near $x=0$ (noise std about 0.05–0.17) every point is covered, while for $|x|>1.5$ (noise std about 0.43–0.55) coverage is only about 0.79. Marginal coverage holds, conditional coverage does not.

### Adaptive intervals: conformalized quantile regression

Constant-width intervals are wasteful where noise is small and under-cover where it is large. **CQR** (Romano et al., 2019) trains a network to output two quantiles $\hat q_{lo},\hat q_{hi}$ with the **pinball loss** $\rho_\tau(r)=\max(\tau r,(\tau-1)r)$, $r=y-\hat q$, then conformalizes with the score $s=\max(\hat q_{lo}(x)-y,\;y-\hat q_{hi}(x))$ and reports $[\hat q_{lo}-\hat q,\ \hat q_{hi}+\hat q]$. Coverage is still guaranteed; widths adapt.

```python
import math, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
def data(n):
    x = torch.rand(n, 1) * 4 - 2
    return x, torch.sin(2 * x) + (0.05 + 0.25 * x.abs()) * torch.randn(n, 1)
alpha = 0.1
taus = torch.tensor([alpha / 2, 1 - alpha / 2])
def pinball(pred, y):                       # pred (N, 2), y (N, 1)
    r = y - pred
    return torch.maximum(taus * r, (taus - 1) * r).mean()

xtr, ytr = data(2000)
net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(2000):
    loss = pinball(net(xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()

xcal, ycal = data(1000); xte, yte = data(20000)
with torch.no_grad():
    qc, qt = net(xcal), net(xte)
s = torch.maximum(qc[:, :1] - ycal, ycal - qc[:, 1:]).squeeze(-1)
qhat = torch.kthvalue(s, math.ceil((len(s) + 1) * (1 - alpha))).values
lo, hi = qt[:, 0] - qhat, qt[:, 1] + qhat
covered = (yte.squeeze(-1) >= lo) & (yte.squeeze(-1) <= hi)
print(f"qhat = {qhat.item():+.4f}   overall coverage {covered.float().mean():.3f}")
for name, m in [("|x|<0.5", xte.abs().squeeze(-1) < 0.5), ("|x|>1.5", xte.abs().squeeze(-1) > 1.5)]:
    print(f"{name}: coverage {covered[m].float().mean():.3f}  mean width {(hi - lo)[m].mean():.3f}")
```

**What you should see:** a small positive correction $\hat q\approx0.03$ (the raw quantile network was slightly under-covering), overall coverage 0.913, and — the point of CQR — interval widths that adapt to the noise: about 0.44 near $x=0$ and about 1.57 for $|x|>1.5$, with coverage close to 0.9 in both regions (0.95 and 0.90) instead of the 1.00 vs 0.79 split of constant-width intervals.

### Conformal classification sets

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
K = 4
centers = torch.tensor([[0.0, 0.0], [1.5, 0.0], [0.0, 1.5], [1.5, 1.5]])
def data(n):
    y = torch.randint(0, K, (n,)); return centers[y] + 0.7 * torch.randn(n, 2), y
xtr, ytr = data(2000)
net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, K))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(300):
    loss = F.cross_entropy(net(xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
xcal, ycal = data(1000); xte, yte = data(10000)
with torch.no_grad():
    pc, pt = net(xcal).softmax(1), net(xte).softmax(1)
alpha = 0.1
k = math.ceil((len(ycal) + 1) * (1 - alpha))
print(f"top-1 accuracy {(pt.argmax(1) == yte).float().mean():.3f}")

# LAC: score = 1 - p_true
q = torch.kthvalue(1 - pc[torch.arange(len(ycal)), ycal], k).values
sets = pt >= 1 - q
print(f"LAC: coverage {sets[torch.arange(len(yte)), yte].float().mean():.3f}  "
      f"mean set size {sets.sum(1).float().mean():.2f}")

# APS (randomized): score = mass of classes ranked above the true class + U * p_true
def aps_scores(p, y, u):
    order = p.argsort(1, descending=True)
    ps = p.gather(1, order)
    cum_before = ps.cumsum(1) - ps
    rank = (order == y[:, None]).float().argmax(1)
    i = torch.arange(len(y))
    return cum_before[i, rank] + u * ps[i, rank]
q = torch.kthvalue(aps_scores(pc, ycal, torch.rand(len(ycal))), k).values
order = pt.argsort(1, descending=True)
ps = pt.gather(1, order)
u = torch.rand(len(pt), 1)
keep_sorted = (ps.cumsum(1) - ps) + u * ps <= q        # each class's own randomized score <= q
sets = torch.zeros_like(pt, dtype=torch.bool).scatter(1, order, keep_sorted)
print(f"APS: coverage {sets[torch.arange(len(yte)), yte].float().mean():.3f}  "
      f"mean set size {sets.sum(1).float().mean():.2f}")
print("set-size histogram (APS):", torch.bincount(sets.sum(1), minlength=K + 1).tolist())
```

**What you should see:** a top-1 accuracy of 0.734 on four overlapping classes. LAC reaches coverage 0.903 with mean set size 1.58; randomized APS reaches 0.905 with mean size 1.74. The APS set-size histogram (sizes 0 to 4) shows sets adapting to difficulty: most inputs get one or two labels, a minority three or four, and about 1% get an *empty* set — the randomization occasionally excludes even the top class when its own score exceeds $\hat q$; that is allowed by the guarantee, and implementations often return the top-1 label instead (slightly over-covering).

!!! warning "Conformal pitfalls"
    - The guarantee needs **exchangeability**. Time series, covariate shift and adaptive data collection break it; use weighted conformal (Tibshirani et al., 2019) or adaptive conformal inference (Gibbs & Candès, 2021).
    - **Do not reuse** calibration points for training or for choosing the model: the scores then are no longer exchangeable with the test score.
    - Rounding the quantile level *down* (or interpolating linearly between scores) loses the guarantee by up to $1/n$; using the $(k+1)$-th score instead of the $k$-th keeps it but over-covers slightly.
    - Coverage is marginal. Look at coverage per region or class (Mondrian / class-conditional conformal calibrates per group).
    - LAC gives the smallest average sets but can under-cover hard classes; APS adapts set size to difficulty but gives larger sets. Without the uniform randomization $U$, APS is conservative (it over-covers); with it, coverage is close to exact but a few sets can be empty. RAPS adds a penalty for large sets.

---
## 30.9 Sampling the posterior: HMC and SGLD

When the parameter space is small (a few hundred to a few thousand parameters) or when a gold-standard reference is needed, we can *sample* the posterior with Markov chain Monte Carlo. Autograd makes gradient-based samplers a few lines of code.

**Hamiltonian Monte Carlo** (Duane et al., 1987; Neal, 2011) introduces momenta $r\sim\mathcal N(0,I)$ and the Hamiltonian $H(\theta,r)=U(\theta)+\tfrac12\|r\|^2$, $U=-\log p(\theta\mid\mathcal D)$ up to a constant. A leapfrog integration with step $\varepsilon$ for $L$ steps,
$$
r\leftarrow r-\tfrac\varepsilon2\nabla U(\theta),\quad\theta\leftarrow\theta+\varepsilon r,\quad r\leftarrow r-\tfrac\varepsilon2\nabla U(\theta),
$$
proposes a distant point that is accepted with probability $\min(1,e^{H_{\text{old}}-H_{\text{new}}})$. Leapfrog is volume-preserving and time-reversible, which is what makes this Metropolis correction valid. It is the same symplectic integrator as velocity Verlet in molecular dynamics ([Chapter 28](28-ml-interatomic-potentials.md)).

**SGLD** (Welling & Teh, 2011) is SGD with noise:
$$
\theta\leftarrow\theta-\frac{\eta}{2}\nabla\tilde U(\theta)+\mathcal N(0,\eta I),\qquad\tilde U(\theta)=-\frac{N}{|\mathcal B|}\sum_{i\in\mathcal B}\log p(y_i\mid x_i,\theta)-\log p(\theta),
$$
which, as $\eta\to0$, samples the posterior without a Metropolis step and with minibatches. It scales to large data but mixes slowly; a preconditioned variant (pSGLD) and cyclical step sizes (Zhang et al., 2020) help.

We compare both on two-parameter Bayesian logistic regression, where the exact posterior can be computed on a grid as a gold standard, and against the Laplace approximation of Section 30.6.

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
N, D = 200, 2
w_true = torch.tensor([2.0, -1.0])
X = torch.randn(N, D)
Y = (torch.rand(N) < torch.sigmoid(X @ w_true)).float()
prior_prec = 1.0
def U(w):                                  # negative log posterior (up to a constant)
    logits = X @ w
    nll = torch.nn.functional.binary_cross_entropy_with_logits(logits, Y, reduction="sum")
    return nll + 0.5 * prior_prec * (w ** 2).sum()
def grad_U(w):
    w = w.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(U(w), w)
    return g

def hmc(w0, n_samples=2000, eps=0.1, L=10):
    w, samples, accepted = w0.clone(), [], 0
    for _ in range(n_samples):
        n_leap = int(torch.randint(L // 2, 3 * L // 2 + 1, ()))   # jittered path length: avoids periodic orbits
        r0 = torch.randn_like(w)
        wn, r = w.clone(), r0 - 0.5 * eps * grad_U(w)
        for l in range(n_leap):
            wn = wn + eps * r
            if l < n_leap - 1:
                r = r - eps * grad_U(wn)
        r = r - 0.5 * eps * grad_U(wn)
        with torch.no_grad():
            dH = (U(w) + 0.5 * (r0 ** 2).sum()) - (U(wn) + 0.5 * (r ** 2).sum())
        if torch.rand(()) < dH.exp():
            w, accepted = wn, accepted + 1
        samples.append(w.clone())
    return torch.stack(samples), accepted / n_samples

def fmt(t):
    return "[" + ", ".join(f"{v:+.3f}" for v in t.tolist()) + "]"

# Gold standard in 2D: the posterior evaluated on a fine grid
g1, g2 = torch.meshgrid(torch.linspace(0.5, 4.0, 351), torch.linspace(-2.5, 0.5, 301), indexing="ij")
Wg = torch.stack([g1.flatten(), g2.flatten()], 1)
logits_g = X @ Wg.T                                                   # (N, grid)
logpost = -(torch.nn.functional.softplus(-logits_g) * Y[:, None]
            + torch.nn.functional.softplus(logits_g) * (1 - Y[:, None])).sum(0) - 0.5 * prior_prec * (Wg ** 2).sum(1)
pg = (logpost - logpost.max()).exp(); pg = pg / pg.sum()
m_grid = (pg[:, None] * Wg).sum(0)
s_grid = (pg[:, None] * (Wg - m_grid) ** 2).sum(0).sqrt()
print(f"grid (exact)  mean {fmt(m_grid)}  std {fmt(s_grid)}")

samples, acc = hmc(torch.zeros(D))
post = samples[300:]
print(f"HMC           mean {fmt(post.mean(0))}  std {fmt(post.std(0))}   acceptance {acc:.2f}")

def sgld(w0, steps=10000, lr=1e-3, batch=20):
    w, out = w0.clone(), []
    for t in range(steps):
        idx = torch.randint(0, N, (batch,))
        w_ = w.detach().requires_grad_(True)
        nll = torch.nn.functional.binary_cross_entropy_with_logits(X[idx] @ w_, Y[idx], reduction="sum")
        Ut = (N / batch) * nll + 0.5 * prior_prec * (w_ ** 2).sum()
        (g,) = torch.autograd.grad(Ut, w_)
        w = w - 0.5 * lr * g + torch.randn_like(w) * lr ** 0.5
        if t >= 2000 and t % 5 == 0:
            out.append(w.clone())
    return torch.stack(out)
s2 = sgld(torch.zeros(D))
print(f"SGLD          mean {fmt(s2.mean(0))}  std {fmt(s2.std(0))}")

# Laplace check around the MAP
w = torch.zeros(D, requires_grad=True)
opt = torch.optim.LBFGS([w], max_iter=100)
def closure():
    opt.zero_grad(); l = U(w); l.backward(); return l
opt.step(closure)
Hm = torch.autograd.functional.hessian(U, w.detach())
print(f"Laplace       mean {fmt(w.detach())}  std {fmt(torch.linalg.inv(Hm).diagonal().sqrt())}")
```

**What you should see:** the three samplers agree with the exact grid posterior, mean $(+2.086,-0.726)$ and standard deviations $(0.294, 0.183)$. HMC (acceptance about 0.98) matches it to within Monte Carlo error. SGLD's mean and spread are slightly off (mean $+1.99$, std $0.265$ for the first weight): with a finite step size and minibatch noise it samples a slightly biased distribution, the price for never computing a full-batch gradient or an acceptance step. The Laplace approximation is close here because 200 data points make this posterior nearly Gaussian. With a *fixed* path length (say always 20 leapfrog steps of 0.05) the same sampler reached acceptance 1.00 yet its standard-deviation estimates fluctuated by about 20% between seeds: trajectories of fixed length can nearly close on themselves (periodic orbits), so successive samples are strongly correlated. Jittering the number of leapfrog steps, as in the block, is the standard cure.

!!! warning "MCMC pitfalls"
    - Never forget the $N/|\mathcal B|$ rescaling in SGLD; without it the "posterior" is that of a dataset $|\mathcal B|$ points large and far too wide.
    - Diagnose mixing with several chains from different starts ($\hat R$), effective sample size, and trace plots; a single chain proves nothing.
    - HMC needs tuning of $\varepsilon$ and $L$ (NUTS automates it); an acceptance rate of 0.6–0.9 is the usual target. In neural networks, posterior multimodality and permutation symmetries make full-batch HMC very expensive (Izmailov et al., 2021 used hundreds of TPUs for CIFAR).
    - Run samplers in `float64` when checking against analytic results; the Metropolis ratio is a difference of large numbers.

---

## 30.10 Gaussian processes in pure PyTorch

A Gaussian process is the infinite-width limit of a Bayesian network with i.i.d. priors (Neal, 1996) and the reference model for small-data regression in science (surrogates, Bayesian optimization, kriging). With a kernel $k$, noise $\sigma_n^2$, training inputs $X$ and targets $\mathbf y$:
$$
\mu_\ast=\mathbf k_\ast^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}\mathbf y,\qquad
\sigma_\ast^2=k(x_\ast,x_\ast)-\mathbf k_\ast^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}\mathbf k_\ast,
$$
$$
\log p(\mathbf y\mid X)=-\tfrac12\mathbf y^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}\mathbf y-\tfrac12\log\det(\mathbf K+\sigma_n^2\mathbf I)-\tfrac N2\log2\pi .
$$
Everything is done through one Cholesky factor $\mathbf L\mathbf L^\top=\mathbf K+\sigma_n^2\mathbf I$: solves with `torch.cholesky_solve`, $\log\det=2\sum\log L_{ii}$. Hyperparameters (length scale, signal variance, noise) are fitted by maximizing the marginal likelihood with Adam through the Cholesky (autograd differentiates `torch.linalg.cholesky`; see [Chapter 6](06-numerics-linalg.md)).

```python
import math, torch
torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)                 # GPs want double precision
X = torch.cat([torch.rand(15, 1) * 1.5 - 2.0, torch.rand(15, 1) * 1.5 + 0.5])
y = torch.sin(2 * X).squeeze(-1) + 0.1 * torch.randn(len(X))

raw = {k: torch.zeros(1, requires_grad=True) for k in ["ell", "sf", "sn"]}
def hyp():
    return [torch.nn.functional.softplus(raw[k]) + 1e-4 for k in ["ell", "sf", "sn"]]
def rbf(A, B, ell, sf):
    return sf ** 2 * torch.exp(-0.5 * torch.cdist(A, B) ** 2 / ell ** 2)
def neg_mll():
    ell, sf, sn = hyp()
    K = rbf(X, X, ell, sf) + sn ** 2 * torch.eye(len(X))
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y[:, None], L)
    return (0.5 * y @ alpha.squeeze(-1) + torch.log(L.diagonal()).sum()
            + 0.5 * len(X) * math.log(2 * math.pi))

opt = torch.optim.Adam(raw.values(), lr=0.05)
for step in range(300):
    loss = neg_mll(); opt.zero_grad(); loss.backward(); opt.step()
ell, sf, sn = [h.item() for h in hyp()]
print(f"-log marginal likelihood {loss.item():.3f}; length {ell:.3f}, signal std {sf:.3f}, noise std {sn:.3f}")

with torch.no_grad():
    ell, sf, sn = hyp()
    K = rbf(X, X, ell, sf) + sn ** 2 * torch.eye(len(X))
    L = torch.linalg.cholesky(K)
    Xs = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
    Ks = rbf(X, Xs, ell, sf)
    mu = Ks.T @ torch.cholesky_solve(y[:, None], L)
    v = torch.cholesky_solve(Ks, L)
    var = sf ** 2 - (Ks * v).sum(0)
for xi, m, s in zip(Xs.flatten().tolist(), mu.flatten().tolist(), var.sqrt().tolist()):
    print(f"x={xi:+.1f}  mean {m:+.3f}  std {s:.3f}")
```

**What you should see:** the marginal-likelihood fit picks a length scale of about 0.8, a signal standard deviation of about 0.9 and a noise standard deviation of about 0.11 (the true noise is 0.1) — the GP has *learned* the noise level from 30 points. The predictive standard deviation is about 0.045 at $x=\pm1$ (inside the data, close to the noise-free posterior uncertainty), 0.18 in the gap at $x=0$, and about 0.8 at $x=\pm3$, where it reverts to the prior (mean towards 0, std towards the signal standard deviation). This is the textbook behaviour that neural methods try to imitate.

!!! tip "When to reach for a GP, and its limits"
    Exact GPs cost $O(N^3)$ time and $O(N^2)$ memory: fine to $N\approx10^4$ on a GPU. Beyond that, use inducing points (sparse variational GPs), structured kernels, or a *deep kernel* (a neural feature extractor followed by a GP, trained end to end through the marginal likelihood). Always add jitter ($10^{-6}$ to $10^{-4}$) to the diagonal if Cholesky fails, and work in `float64`. GPyTorch is the production library; the code above is what it does at its core.

---

## 30.11 Evaluating uncertainty

Uncertainty methods are judged by *downstream* behaviour, not by how plausible the error bars look. The standard battery:

1. **In-distribution quality:** NLL, Brier, ECE; for regression, NLL and interval coverage/width.
2. **Distribution shift:** the same metrics on corrupted or shifted inputs at increasing severity (Ovadia et al., 2019). Good methods degrade gracefully: accuracy falls, but so does confidence.
3. **OOD detection:** use an uncertainty score (max softmax probability, predictive entropy, mutual information, ensemble variance) to separate in-distribution from OOD inputs; report AUROC (threshold-free). AUROC equals the probability that a random OOD input scores higher than a random in-distribution one — the Mann–Whitney $U$ statistic, which we can compute with ranks.
4. **Selective prediction:** sort test points by confidence, abstain on the least confident fraction, and plot risk (error) against coverage. The area under the risk–coverage curve (AURC) summarizes it; a perfect ranking puts all errors at the end.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
def auroc(scores_pos, scores_neg):
    """P(score_pos > score_neg) via ranks (ties count 1/2)."""
    s = torch.cat([scores_pos, scores_neg])
    ranks = torch.empty_like(s)
    ranks[s.argsort()] = torch.arange(1, len(s) + 1, dtype=s.dtype)
    for v in s.unique():                                # average ranks over ties
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    n1, n0 = len(scores_pos), len(scores_neg)
    return ((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()

centers = torch.tensor([[0.0, 0.0], [2.0, 0.0], [1.0, 1.7]])
def data(n, shift=0.0):
    y = torch.randint(0, 3, (n,)); return centers[y] + 0.6 * torch.randn(n, 2) + shift, y
xtr, ytr = data(1500)
def train(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        loss = F.cross_entropy(net(xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
    return net
nets = [train(s) for s in range(5)]
def predict(x, members):
    with torch.no_grad():
        return torch.stack([m(x).softmax(1) for m in members]).mean(0)
def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1)

xin, yin = data(2000)
xood = torch.randn(2000, 2) * 0.5 + torch.tensor([6.0, 6.0])      # far-away cluster
for name, members in [("single net", nets[:1]), ("5-ensemble", nets)]:
    pin, pood = predict(xin, members), predict(xood, members)
    print(f"{name:>10}: OOD AUROC (entropy) {auroc(entropy(pood), entropy(pin)):.3f}   "
          f"(max-prob) {auroc(-pood.max(1).values, -pin.max(1).values):.3f}")

# Selective prediction with the ensemble
p = predict(xin, nets)
conf, pred = p.max(1)
err = (pred != yin).float()
order = conf.argsort(descending=True)
cum_risk = err[order].cumsum(0) / torch.arange(1, len(err) + 1)
for cov in [1.0, 0.8, 0.5]:
    k = int(cov * len(err))
    print(f"coverage {cov:.1f}: error {cum_risk[k - 1].item():.4f}")
print(f"AURC {cum_risk.mean().item():.4f}")

# Distribution shift: shift the inputs and watch accuracy and confidence
for shift in [0.0, 0.5, 1.0, 2.0]:
    xs, ys = data(4000, shift)
    p = predict(xs, nets)
    print(f"shift {shift:.1f}: acc {(p.argmax(1) == ys).float().mean():.3f}  "
          f"mean confidence {p.max(1).values.mean():.3f}")
```

**What you should see:** a lesson rather than a success. The OOD AUROC is far *below* 0.5 (about 0.08 for the single network and 0.25 for the ensemble): inputs from the far-away cluster get **more** confident predictions than in-distribution inputs. ReLU networks are piecewise linear, so far from the data the logits grow linearly with distance and the softmax saturates (Hein et al., 2019). The ensemble is better but still fails. Methods that fix this measure distance to the training data: last-layer Laplace (Section 30.6, Kristiadi et al., 2020), GPs (Section 30.10), or distance-aware feature models (spectral-normalized networks with a GP head). Selective prediction works well in distribution: the error drops from 7.8% at full coverage to 2.3% at 80% and 1.0% at 50% coverage (AURC 0.017). Under input shift the accuracy falls from 0.91 to 0.59 while the mean confidence stays at about 0.90–0.94 — exactly the failure that Ovadia et al. (2019) documented at scale.

!!! warning "Evaluation pitfalls"
    - "Far-away" OOD data is the easy case; near-OOD (a new class that looks like the old ones) is where methods differ. Report both.
    - Never tune the OOD threshold on the OOD test set.
    - An uncertainty score that separates OOD well can still be miscalibrated in-distribution; report both families of metrics.
    - With imbalanced in/OOD sets, AUROC hides poor precision; add AUPR or FPR at 95% TPR.

---

## 30.12 Worked examples

### Worked example 1 — Active learning of a potential-energy curve with an ensemble

Scientific data is expensive (a DFT calculation, an experiment). **Active learning** chooses the next point to label where the model is most uncertain. Here the "expensive oracle" is a Morse potential $V(r)=D_e\big(1-e^{-a(r-r_e)}\big)^2-D_e$; we start with 4 labelled points, fit a 3-member ensemble (kept small so the example runs in seconds), query the candidate with the largest ensemble standard deviation, and compare with random queries.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
def morse(r, De=1.0, a=1.5, re=1.2):
    return De * (1 - torch.exp(-a * (r - re))) ** 2 - De
pool = torch.linspace(0.8, 4.0, 200).unsqueeze(1)
ytrue = morse(pool)

def fit_ensemble(x, y, M=3, steps=300):
    nets = []
    for m in range(M):
        net = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=2e-2)
        for _ in range(steps):
            loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        nets.append(net)
    with torch.no_grad():
        P = torch.stack([n(pool) for n in nets])          # (M, 200, 1)
    return P.mean(0), P.std(0)

def run(strategy, n_queries=6):
    g = torch.Generator().manual_seed(1)
    idx = [0, 60, 120, 199]
    for q in range(n_queries):
        mu, sd = fit_ensemble(pool[idx], ytrue[idx])
        if strategy == "uncertainty":
            sd_masked = sd.squeeze(-1).clone(); sd_masked[idx] = -1
            nxt = int(sd_masked.argmax())
        else:
            rest = [i for i in range(200) if i not in idx]
            nxt = rest[int(torch.randint(len(rest), (1,), generator=g))]
        idx.append(nxt)
    mu, sd = fit_ensemble(pool[idx], ytrue[idx])
    rmse = ((mu - ytrue) ** 2).mean().sqrt().item()
    return rmse, sorted(round(pool[i].item(), 2) for i in idx)

torch.manual_seed(0)
for strategy in ["uncertainty", "random"]:
    rmse, pts = run(strategy)
    print(f"{strategy:>11}: RMSE {rmse:.4f} with {len(pts)} labels; r = {pts}")
```

**What you should see:** with the same number of labels, the uncertainty-driven strategy reaches an RMSE several times smaller than random selection (about 0.003 vs 0.009 in our run). Its queried distances spread over the curved part of the potential (roughly 0.8–2.2), whereas random queries happened to cluster in some regions and leave others empty. With so few labels the exact numbers depend on the seed; Project 30.2 asks for the statistically careful version.

**What happened, line by line.** `fit_ensemble` trains three independently initialized SiLU networks (smooth activations, as for force fields) on the labelled set and returns the mean and the spread over the 200 candidate distances. The uncertainty strategy masks already-labelled points (setting their spread to $-1$) and picks the argmax of the spread; the random strategy draws from the unlabelled points with a fixed generator so the comparison is reproducible. The uncertainty strategy concentrates labels where the curve bends most (around the well and the repulsive wall), because that is where independently trained members disagree. In a real materials workflow, the same loop wraps a DFT code; the ensemble standard deviation of *forces* (computed through autograd, [Chapter 28](28-ml-interatomic-potentials.md)) is the standard trigger for new calculations during on-the-fly MD.

### Worked example 2 — A complete calibrated classifier with conformal sets

The production recipe: train, temperature-scale on one split, conformalize on another, then report accuracy, NLL, ECE and set coverage on test. Splitting the held-out data in two keeps the conformal guarantee exact (the calibration scores are computed with an already fixed temperature).

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
K = 5
centers = torch.randn(K, 8) * 1.2
def data(n):
    y = torch.randint(0, K, (n,)); return centers[y] + torch.randn(n, 8), y
xtr, ytr = data(500); xa, ya = data(1500); xb, yb = data(1500); xte, yte = data(10000)
net = nn.Sequential(nn.Linear(8, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, K))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for _ in range(1500):
    loss = F.cross_entropy(net(xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    la, lb, lt = net(xa), net(xb), net(xte)

def ece(p, y, bins=15):
    conf, pred = p.max(1); acc = (pred == y).float(); e = 0.0
    for lo, hi in zip(torch.linspace(0, 1, bins + 1)[:-1], torch.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return e

# Step 1: temperature on split A
t = torch.zeros(1, requires_grad=True)
o = torch.optim.LBFGS([t], max_iter=100)
def closure():
    o.zero_grad(); l = F.cross_entropy(la / t.exp(), ya); l.backward(); return l
o.step(closure); T = t.exp().item()

# Step 2: conformal threshold on split B with the calibrated probabilities
alpha = 0.05
pb = (lb / T).softmax(1)
scores = 1 - pb[torch.arange(len(yb)), yb]
q = torch.kthvalue(scores, math.ceil((len(yb) + 1) * (1 - alpha))).values

# Step 3: report on test
for name, logits in [("raw", lt), ("calibrated", lt / T)]:
    p = logits.softmax(1)
    print(f"{name:>10}: acc {(p.argmax(1) == yte).float().mean():.3f}  "
          f"NLL {F.cross_entropy(logits, yte):.3f}  ECE {ece(p, yte):.3f}")
pt = (lt / T).softmax(1)
sets = pt >= 1 - q
print(f"T = {T:.2f};  95% sets: coverage {sets[torch.arange(len(yte)), yte].float().mean():.3f}, "
      f"mean size {sets.sum(1).float().mean():.2f}, singletons {(sets.sum(1) == 1).float().mean():.2f}")
```

**What you should see:** accuracy 0.884 both before and after scaling, NLL falling from 1.035 to 0.324 and ECE from 0.100 to 0.006 with a fitted temperature $T\approx5.5$ (the over-parameterized network trained to near-zero loss on 500 points was strongly overconfident). The 95% conformal sets have realized coverage 0.942 on the 10,000 test points with mean size 1.17, and 84% of them are singletons.

**Reading the numbers.** Accuracy is identical before and after temperature scaling (dividing by $T>0$ never changes the argmax); NLL and ECE fall. The conformal sets reach coverage close to the 95% target although the classifier alone is less accurate than that, by returning two or more labels on the hard inputs and a single label on the easy majority. (A single calibration set of 1,500 points gives a realized test coverage that fluctuates by about $\pm0.006$ around the guaranteed average, so a value a little below 0.95 for one split is expected.) That is the right shape of answer for a screening pipeline: "certainly class 3" for most inputs, "class 1 or 4, check by hand" for the rest.

### Worked example 3 — Uncertainty on forces from an ensemble of energy models

For an interatomic potential the model predicts an energy $E_\theta(\mathbf R)$ and forces $\mathbf F=-\nabla_{\mathbf R}E_\theta$. Each ensemble member gives its own forces through autograd; their spread is the force uncertainty. We use a toy 1D chain of 4 atoms with pairwise Morse interactions and a small pair-energy network.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
def morse(r):
    return (1 - torch.exp(-1.5 * (r - 1.2))) ** 2 - 1
IU = torch.triu_indices(4, 4, 1)
def pair_distances(R):                       # R: (B, 4) positions on a line -> (B, 6)
    return (R[:, IU[0]] - R[:, IU[1]]).abs()
def energy_true(R):
    return morse(pair_distances(R)).sum(1)

class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
    def forward(self, R):
        return self.f(pair_distances(R).unsqueeze(-1)).squeeze(-1).sum(1)

base = torch.arange(4.0) * 1.2
Rtr = base + 0.15 * torch.randn(600, 4)             # near-equilibrium training configurations
Etr = energy_true(Rtr)
members = []
for m in range(4):
    net = PairNet(); opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(1500):
        loss = ((net(Rtr) - Etr) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    members.append(net)
print(f"final training MSE of last member {loss.item():.2e}")

def forces(energy_fn, R):
    R = R.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(energy_fn(R).sum(), R)
    return -g
torch.manual_seed(1)
for name, R in [("near equilibrium", base + 0.05 * torch.randn(1, 4)),
                ("compressed (OOD)", (base * 0.7).unsqueeze(0))]:
    F_true = forces(energy_true, R)
    F_ens = torch.stack([forces(n, R) for n in members])     # (M, 1, 4)
    err = (F_ens.mean(0) - F_true).abs().max().item()
    print(f"{name:>17}: max |force error| {err:.3f}   max ensemble force std {F_ens.std(0).max().item():.3f}")
```

**What you should see:** a final training MSE around $10^{-3}$; near equilibrium the maximum force error is about 0.04 with an ensemble force spread of about 0.07; for the compressed chain the error jumps to about 0.26 while the spread rises to about 0.14.

The force spread roughly doubles for the compressed chain, whose nearest-neighbour distance (0.84 in our length units, against 1.2 at equilibrium) lies at the edge of the training distribution, and the actual force error grows by almost an order of magnitude — larger than the ensemble spread, a reminder that ensemble uncertainty is a useful *indicator* of error but is often not calibrated in absolute terms (recalibrate it as in Exercise 30.10). Production MLIP codes use this signal to stop an MD run or to trigger a new reference calculation.

### Worked example 4 — The neural linear model (Bayesian last layer, closed form)

For regression, a Gaussian prior on the last layer and a Gaussian likelihood give an *exact* posterior: Bayesian linear regression on the learned features $\Phi$. With noise variance $\sigma^2$ and prior precision $\lambda$,
$$
\mathbf S=\big(\Phi^\top\Phi/\sigma^2+\lambda\mathbf I\big)^{-1},\quad \mathbf m=\mathbf S\Phi^\top\mathbf y/\sigma^2,\quad
\operatorname{Var}[y_\ast]=\sigma^2+\phi_\ast^\top\mathbf S\phi_\ast .
$$

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
x = torch.cat([torch.rand(150, 1) * 1.5 - 2.0, torch.rand(150, 1) * 1.5 + 0.5])
y = torch.sin(2 * x) + 0.1 * torch.randn_like(x)
body = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
head = nn.Linear(32, 1)
opt = torch.optim.Adam([*body.parameters(), *head.parameters()], lr=3e-3)
for _ in range(2000):
    loss = ((head(body(x)) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    Phi = torch.cat([body(x), torch.ones(len(x), 1)], 1)
    sigma2 = ((head(body(x)) - y) ** 2).mean()          # plug-in noise estimate
    lam = 1.0
    S = torch.linalg.inv(Phi.T @ Phi / sigma2 + lam * torch.eye(Phi.shape[1]))
    m = S @ Phi.T @ y / sigma2
    xt = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
    pt = torch.cat([body(xt), torch.ones(len(xt), 1)], 1)
    mean = pt @ m
    epi = ((pt @ S) * pt).sum(1)
print(f"noise std estimate {sigma2.sqrt().item():.3f}")
for xi, mu, e in zip(xt.flatten().tolist(), mean.flatten().tolist(), epi.tolist()):
    print(f"x={xi:+.1f}  mean {mu:+.3f}  epistemic std {e ** 0.5:.3f}  total std {(e + sigma2.item()) ** 0.5:.3f}")
```

**What you should see:** the plug-in noise estimate is about 0.106 (true 0.1). Inside the data ($x=\pm1$) the epistemic standard deviation is about 0.02, so the total is dominated by noise; in the gap at $x=0$ and outside the data at $x=\pm3$ it rises to about 0.24–0.33. Here the tanh features keep enough variation outside the data for the Bayesian last layer to notice that it has never seen these feature values.

This model is cheap (one $33\times33$ inverse), exact given the features, and the default "Bayesian" baseline for Bayesian optimization with neural surrogates (Snoek et al., 2015). Its weakness is that the features were trained by point estimation: if they saturate or collapse far from the data, $\phi_\ast$ resembles training features and the epistemic term stays small there. Here it did not happen, but it does with many architectures, so always check the extrapolation behaviour on held-out regions.

---
## 30.13 Exercises with full solutions

**Exercise 30.1 ★ — ECE of known forecasters.** Simulate 100,000 predictions whose confidence $c$ is uniform on $[0.5,1]$. (a) A calibrated forecaster is right with probability $c$; (b) an overconfident one is right with probability $0.5+0.5(c-0.5)$. Compute the 10-bin ECE of each and compare with the analytic value for (b).

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
N = 100_000
c = torch.rand(N) * 0.5 + 0.5
def ece(conf, correct, bins=10):
    e = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.float().mean().item() * abs(correct[m].float().mean().item() - conf[m].mean().item())
    return e
calibrated = torch.rand(N) < c
over = torch.rand(N) < 0.5 + 0.5 * (c - 0.5)
print(f"calibrated ECE {ece(c, calibrated):.4f}")
print(f"overconfident ECE {ece(c, over):.4f}  (analytic E[c - acc] = E[0.5(c-0.5)] = {0.5 * 0.25:.4f})")
```

**What you should see:** `calibrated ECE 0.0023` and `overconfident ECE 0.1236`, close to the analytic 0.1250.

Line by line: confidences fill only the upper five bins; for the calibrated forecaster the per-bin gap is pure sampling noise (about $\sqrt{c(1-c)/n_b}$ with $n_b\approx 20{,}000$), so ECE is a few thousandths — a reminder that ECE is biased upward and never exactly 0. For (b) the gap is $c-\mathrm{acc}=0.5(c-0.5)$, whose mean over $c\sim U[0.5,1]$ is $0.5\times0.25=0.125$, matching the estimate.

</details>

**Exercise 30.2 ★ — MC dropout must not touch BatchNorm.** Build `Linear → BatchNorm1d → ReLU → Dropout → Linear`, train it briefly, then (a) call `model.train()` and do 10 forward passes; (b) use `enable_mc_dropout` and do 10 passes. In each case report whether the BatchNorm running mean changed and whether outputs vary.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))
x = torch.randn(64, 4); y = x.sum(1, keepdim=True)
opt = torch.optim.SGD(model.parameters(), lr=0.05)
for _ in range(50):
    loss = ((model(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()

def enable_mc_dropout(m):
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()

xq = torch.randn(5, 4) + 3.0                  # a shifted test batch
for name, setup in [("model.train()", lambda: model.train()), ("enable_mc_dropout", lambda: enable_mc_dropout(model))]:
    before = model[1].running_mean.clone()
    setup()
    with torch.no_grad():
        outs = torch.stack([model(xq) for _ in range(10)])
    changed = not torch.equal(before, model[1].running_mean)
    print(f"{name:>18}: BN running_mean changed={changed}, output std over passes={outs.std(0).mean():.3f}")
```

**What you should see:** with `model.train()` the BatchNorm running mean **changed** (`True`), with `enable_mc_dropout` it did **not** (`False`); in both cases the outputs vary between passes (standard deviations about 0.54 and 1.36 here — different because in the first case BatchNorm normalized the shifted test batch with its own statistics, which also changes the predictions themselves).

With `model.train()` the BatchNorm layer normalizes with the test batch's own statistics and updates its running averages under `no_grad` too (buffers are updated in the forward pass, not by the optimizer), so the deployed model silently drifts towards the test distribution. `enable_mc_dropout` keeps BatchNorm frozen and only dropout stochastic.

</details>

**Exercise 30.3 ★ — Temperature does not change accuracy.** For random logits and labels, show (a) accuracy is identical for $T\in\{0.5,1,2,10\}$; (b) as $T\to\infty$ the probabilities approach $1/K$; (c) the NLL as a function of $T$ on a grid has its minimum where L-BFGS on $\log T$ ends up.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
K, N = 5, 4000
y = torch.randint(0, K, (N,))
logits = torch.randn(N, K) * 3
logits[torch.arange(N), y] += 2.0              # informative but overconfident logits
for T in [0.5, 1, 2, 10]:
    acc = ((logits / T).argmax(1) == y).float().mean().item()
    print(f"T={T:>4}: acc {acc:.4f}  NLL {F.cross_entropy(logits / T, y):.4f}")
print("T=1e6 max prob:", (logits / 1e6).softmax(1).max().item(), " 1/K =", 1 / K)
grid = torch.linspace(0.5, 5, 451)
nll = torch.stack([F.cross_entropy(logits / T, y) for T in grid])
logT = torch.zeros(1, requires_grad=True)
opt = torch.optim.LBFGS([logT], max_iter=100)
def closure():
    opt.zero_grad(); l = F.cross_entropy(logits / logT.exp(), y); l.backward(); return l
opt.step(closure)
print(f"grid argmin T = {grid[nll.argmin()].item():.2f};  L-BFGS T = {logT.exp().item():.3f}")
```

**What you should see:** accuracy 0.3720 for every temperature, NLL falling from 4.42 ($T=0.5$) to about 1.49 ($T=10$), a maximum probability of 0.2000 at $T=10^6$ (uniform over $K=5$), and the grid minimum $T=4.73$ agreeing with L-BFGS ($T=4.726$).

Dividing every logit of a row by the same positive number preserves their order, so the argmax and accuracy are untouched. Large $T$ flattens the softmax towards uniform. The NLL curve is smooth and unimodal in $T$, so the grid and L-BFGS agree to the grid resolution.

</details>

**Exercise 30.4 ★ — The conformal quantile, exactly.** (a) For $n=9$ calibration scores and $\alpha=0.2$, which order statistic is $\hat q$? (b) Write `conformal_threshold(scores, alpha)` and check by simulation with continuous i.i.d. scores that coverage lies in $[1-\alpha,\;1-\alpha+1/(n+1)]$ for $n=9$ and $n=99$.

<details markdown="1"><summary>Solution</summary>

(a) $\lceil (n+1)(1-\alpha)\rceil=\lceil 10\times0.8\rceil=8$: $\hat q$ is the 8th smallest of 9 scores, and coverage is exactly $8/10=0.8$.

```python
import math, torch
torch.set_num_threads(1)
torch.manual_seed(0)
def conformal_threshold(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return torch.tensor(float("inf"))      # too few points: the set must be everything
    return scores.sort().values[k - 1]
alpha = 0.2
for n in [9, 99]:
    cal = torch.rand(20000, n)                 # 20,000 independent experiments
    test = torch.rand(20000)
    q = torch.stack([conformal_threshold(c, alpha) for c in cal])
    cov = (test <= q).float().mean().item()
    print(f"n={n:3d}: coverage {cov:.4f}  bounds [{1 - alpha:.3f}, {1 - alpha + 1 / (n + 1):.3f}]  "
          f"exact {math.ceil((n + 1) * (1 - alpha)) / (n + 1):.4f}")
s = torch.rand(9)
k = math.ceil(10 * (1 - alpha))
print("kthvalue agrees:", torch.equal(conformal_threshold(s, alpha), torch.kthvalue(s, k).values))
q_hi = torch.quantile(s, k / 9, interpolation="higher")
rank = int((s.sort().values == q_hi).nonzero()) + 1
print(f"torch.quantile(level=k/n, 'higher') returns order statistic {rank} of 9 (k = {k})")
```

**What you should see:** coverages 0.8001 ($n=9$) and 0.7986 ($n=99$) against the exact value 0.8000, then `kthvalue agrees: True` and `torch.quantile(level=k/n, 'higher') returns order statistic 9 of 9 (k = 8)`.

For uniform scores the test point is covered with probability exactly $k/(n+1)$: $8/10$ and $80/100$; the simulated values agree to within Monte Carlo error (the standard error with 20,000 experiments is about 0.003, so 0.7986 is consistent with 0.8). The `k > n` branch matters for tiny calibration sets: if $\alpha<1/(n+1)$ no finite threshold works. The last two lines show that `torch.kthvalue` gives exactly our order statistic, while `torch.quantile` at level $k/n$ with `interpolation="higher"` returns the 9th smallest score instead of the 8th, because it places level $q$ at sorted position $(n-1)q=7.1$ (0-based) and rounds up. That threshold is valid but conservative; prefer `kthvalue`.

</details>

**Exercise 30.5 ★★ — $\beta$-NLL.** Implement the $\beta$-NLL loss $\frac12\,\mathrm{sg}[\sigma^{2\beta}]\big(\log\sigma^2+(y-\mu)^2/\sigma^2\big)$ (sg = stop-gradient, `detach`). Train the heteroscedastic network of Section 30.1 with $\beta=0$ (plain NLL) and $\beta=0.5$ for the same short budget and compare the RMSE of the mean.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
def beta_nll(mu, var, y, beta):
    loss = 0.5 * (var.log() + (y - mu) ** 2 / var)
    if beta > 0:
        loss = loss * var.detach() ** beta
    return loss.mean()
def run(beta, steps=400):
    torch.manual_seed(0)
    x = torch.rand(2000, 1) * 4 - 2
    y = torch.sin(3 * x) + (0.05 + 0.25 * x.abs()) * torch.randn_like(x)
    body = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
    opt = torch.optim.Adam(body.parameters(), lr=3e-3)
    for _ in range(steps):
        out = body(x); mu, var = out[:, :1], F.softplus(out[:, 1:]) + 1e-6
        loss = beta_nll(mu, var, y, beta); opt.zero_grad(); loss.backward(); opt.step()
    xt = torch.linspace(-2, 2, 400).unsqueeze(1)
    with torch.no_grad():
        return ((body(xt)[:, :1] - torch.sin(3 * xt)) ** 2).mean().sqrt().item()
for beta in [0.0, 0.5, 1.0]:
    print(f"beta={beta}: RMSE of mean vs truth {run(beta):.4f}")
```

**What you should see:** plain NLL ($\beta=0$) gives a mean RMSE of about 0.090 after 400 steps, $\beta=0.5$ about 0.036 and $\beta=1$ about 0.026.

With plain NLL, the gradient on $\mu$ is $(\mu-y)/\sigma^2$: points the network has declared noisy get a *tiny* weight, so regions with large predicted variance are fitted slowly. Multiplying by $\mathrm{sg}[\sigma^{2\beta}]$ restores part of that weight ($\beta=1$ gives exactly the MSE gradient on $\mu$), while the variance head still learns. Compare the printed RMSEs: $\beta>0$ fits the mean better on this budget.

</details>

**Exercise 30.6 ★★ — A heteroscedastic ensemble and its variance split.** Train 4 mean–variance networks on data with a gap and growing noise; at $x\in\{-1.5,0,1.5,3\}$ report the aleatoric part $\frac1M\sum\sigma_m^2$ and the epistemic part $\operatorname{Var}_m\mu_m$.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
x = torch.cat([torch.rand(300, 1) * 1.5 - 2.0, torch.rand(300, 1) * 1.5 + 0.5])
y = torch.sin(2 * x) + (0.05 + 0.2 * x.abs()) * torch.randn_like(x)
mus, vars_ = [], []
xt = torch.tensor([[-1.5], [0.0], [1.5], [3.0]])
for m in range(4):
    net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for step in range(1200):
        out = net(x); mu, var = out[:, :1], F.softplus(out[:, 1:]) + 1e-6
        loss = ((mu - y) ** 2).mean() if step < 200 else F.gaussian_nll_loss(mu, y, var)  # MSE warm-up
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        out = net(xt); mus.append(out[:, 0]); vars_.append(F.softplus(out[:, 1]) + 1e-6)
mus, vars_ = torch.stack(mus), torch.stack(vars_)
alea, epi = vars_.mean(0), mus.var(0, unbiased=False)
for xi, a, e in zip(xt.flatten().tolist(), alea.tolist(), epi.tolist()):
    print(f"x={xi:+.1f}  aleatoric std {a ** 0.5:.3f}  epistemic std {e ** 0.5:.3f}")
```

**What you should see:** at $x=\pm1.5$ an aleatoric standard deviation of about 0.33–0.35 (true noise 0.35) and a tiny epistemic part (about 0.01); at $x=0$, in the gap, aleatoric 0.13 and epistemic 0.06; at $x=3$, outside the data, aleatoric about 0.47 and epistemic 0.09 — the largest disagreement.

At $x=\pm1.5$ (inside data, noisy) the aleatoric term dominates; at $x=0$ (inside the gap) and especially $x=3$ (extrapolation) the members disagree, so the epistemic term grows, while the aleatoric heads there are pure extrapolation and should not be trusted. The MSE warm-up avoids the "variance absorbs the residual" failure. We use `unbiased=False` because the mixture variance divides by $M$, not $M-1$.

</details>

**Exercise 30.7 ★★ — Check the Gaussian KL.** Verify the closed-form $\mathrm{KL}(\mathcal N(\mu,\sigma^2)\|\mathcal N(0,s^2))$ against a Monte Carlo estimate $\mathbb E_q[\log q-\log p]$ and against `torch.distributions.kl_divergence`.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_num_threads(1)
from torch.distributions import Normal, kl_divergence
torch.manual_seed(0)
mu, sigma, s = 0.7, 0.3, 1.5
closed = math.log(s / sigma) + (sigma ** 2 + mu ** 2) / (2 * s ** 2) - 0.5
q, p = Normal(mu, sigma), Normal(0.0, s)
z = q.sample((1_000_000,))
mc = (q.log_prob(z) - p.log_prob(z)).mean().item()
print(f"closed form {closed:.5f}   torch.distributions {kl_divergence(q, p).item():.5f}   MC {mc:.5f}")
```

**What you should see:** `closed form 1.23833   torch.distributions 1.23833   MC 1.23829`.

All three agree to Monte Carlo precision. In a BNN, `torch.distributions.kl_divergence(Normal(w_mu, w_sigma), Normal(0, s)).sum()` is a correct one-line replacement for our hand-written `kl()`.

</details>

**Exercise 30.8 ★★ — Vectorized MC dropout.** Implement MC dropout by repeating the input batch $S$ times in one forward pass. Show that the mean and standard deviation agree statistically with the loop version, and time both.

<details markdown="1"><summary>Solution</summary>

```python
import time, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.ReLU(),
                    nn.Dropout(0.2), nn.Linear(256, 1)).train()
x = torch.randn(32, 16); S = 200
with torch.no_grad():
    t0 = time.perf_counter()
    loop = torch.stack([net(x) for _ in range(S)])
    t1 = time.perf_counter()
    vec = net(x.repeat(S, 1)).view(S, *x.shape[:-1], 1)
    t2 = time.perf_counter()
print("shapes", tuple(loop.shape), tuple(vec.shape))
print(f"max |mean diff| {(loop.mean(0) - vec.mean(0)).abs().max():.4f}   "
      f"typical std {loop.std(0).mean():.4f}")
print(f"loop {1e3 * (t1 - t0):.1f} ms   vectorized {1e3 * (t2 - t1):.1f} ms")
```

**What you should see:** both tensors have shape `(200, 32, 1)`, the largest difference between the two mean estimates is about 0.012 against a typical per-input standard deviation of about 0.066, and the two timings were similar on our (heavily loaded) machine: about 280 ms for the loop and 295 ms for the batched pass.

`x.repeat(S, 1)` stacks $S$ copies of the batch ($S\cdot B$ rows), and because dropout draws a fresh mask for every element, each copy sees an independent mask. `view(S, B, 1)` restores the sample axis (the copies are laid out sample-major, matching `repeat`). The mean difference between the two estimates is of order $\text{std}/\sqrt S$, i.e. Monte Carlo noise. Which version is faster depends on the machine: the batched pass removes per-call Python and dispatch overhead, which dominates for tiny models and small batches (especially on GPUs), while for moderately sized layers on a busy CPU the two can take similar time, as in our run. Measure before optimizing (Capstone 10 in [Chapter 32](32-capstones.md)). Memory grows linearly in $S$, so chunk if needed.

</details>

**Exercise 30.9 ★★★ — Tune the prior precision by the evidence.** For the neural linear model (Worked example 4), the log marginal likelihood of Bayesian linear regression is
$\log p(\mathbf y)=\tfrac P2\log\lambda-\tfrac N2\log(2\pi\sigma^2)-\tfrac{1}{2\sigma^2}\|\mathbf y-\Phi\mathbf m\|^2-\tfrac\lambda2\|\mathbf m\|^2-\tfrac12\log\det\mathbf A$, with $\mathbf A=\Phi^\top\Phi/\sigma^2+\lambda\mathbf I$. Evaluate it on a grid of $\lambda$ with fixed features and pick the best; check the formula against a direct Gaussian log-density of $\mathbf y\sim\mathcal N(0,\Phi\Phi^\top/\lambda+\sigma^2\mathbf I)$.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
N, P = 80, 12
x = torch.rand(N, 1) * 4 - 2
Phi = torch.cat([torch.tanh(x * torch.linspace(-2, 2, P - 1)), torch.ones(N, 1)], 1)  # fixed features
y = torch.sin(2 * x).squeeze(-1) + 0.1 * torch.randn(N)
sigma2 = 0.1 ** 2
def log_evidence(lam):
    A = Phi.T @ Phi / sigma2 + lam * torch.eye(P)
    m = torch.linalg.solve(A, Phi.T @ y / sigma2)
    return (0.5 * P * math.log(lam) - 0.5 * N * math.log(2 * math.pi * sigma2)
            - 0.5 * ((y - Phi @ m) ** 2).sum() / sigma2 - 0.5 * lam * (m ** 2).sum()
            - 0.5 * torch.linalg.slogdet(A).logabsdet)
def direct(lam):
    C = Phi @ Phi.T / lam + sigma2 * torch.eye(N)
    return torch.distributions.MultivariateNormal(torch.zeros(N), C).log_prob(y)
print(f"formula {log_evidence(1.0).item():.6f}   direct {direct(1.0).item():.6f}")
grid = torch.logspace(-4, 3, 71)
ev = torch.stack([log_evidence(l.item()) for l in grid])
best = grid[ev.argmax()].item()
print(f"best prior precision ~ {best:.4g}, log evidence {ev.max().item():.3f}")
for lam in [1e-4, best, 1e3]:
    print(f"  lambda={lam:.4g}: log evidence {log_evidence(lam).item():.3f}")
```

**What you should see:** `formula 48.845425   direct 48.845425`, a best prior precision of about 0.079 with log evidence 64.89, and much lower evidence at the extremes: 50.7 at $\lambda=10^{-4}$ and $-826$ at $\lambda=10^3$.

The two numbers in the first line agree to all printed digits, which validates the algebra (the marginal of a linear-Gaussian model is Gaussian with covariance $\Phi\Phi^\top/\lambda+\sigma^2I$). The evidence penalizes both extremes: tiny $\lambda$ (a very broad prior) pays through $\tfrac P2\log\lambda$ (Occam factor); huge $\lambda$ forces $\mathbf m\to0$ and pays in data fit. The same computation with `slogdet` on the last-layer GGN tunes the prior precision of a Laplace approximation.

</details>

**Exercise 30.10 ★★ — Recalibrating regression uncertainty.** A model predicts $\mu_i$ and $\sigma_i$ but its $\sigma$ are all too small by a factor 3. Derive the NLL-optimal scale $s$ for $\sigma\to s\sigma$ and verify on synthetic data that it recovers $s\approx3$, and that the 90% interval coverage moves from too low to about 0.90.

<details markdown="1"><summary>Solution</summary>

Setting $\partial/\partial s$ of $\sum_i\big[\log(s\sigma_i)+\frac{(y_i-\mu_i)^2}{2s^2\sigma_i^2}\big]$ to zero gives $s^2=\frac1N\sum_i\frac{(y_i-\mu_i)^2}{\sigma_i^2}$.

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
N = 20000
mu = torch.randn(N); true_sigma = torch.rand(N) + 0.2
y = mu + true_sigma * torch.randn(N)
sigma_pred = true_sigma / 3
def nll(s):
    return (torch.log(s * sigma_pred) + (y - mu) ** 2 / (2 * (s * sigma_pred) ** 2)).mean()
s = ((y - mu) ** 2 / sigma_pred ** 2).mean().sqrt()
z90 = 1.6449
for name, scale in [("raw", torch.tensor(1.0)), ("rescaled", s)]:
    cov = ((y - mu).abs() <= z90 * scale * sigma_pred).float().mean()
    print(f"{name:>8}: s={scale.item():.3f}  NLL {nll(scale).item():.4f}  90% coverage {cov.item():.3f}")
```

**What you should see:** raw: $s=1$, NLL 2.86 and only 42% coverage of the nominal 90% interval; rescaled: $s=2.972$, NLL 0.035 and coverage 0.901.

The closed-form $s$ recovers the factor 3 to within sampling error, the NLL drops sharply and the nominal 90% Gaussian interval covers about 90% after rescaling. Fit $s$ on a validation set in practice, exactly like temperature scaling.

</details>

**Exercise 30.11 ★★ — Class-conditional conformal.** Build a 3-class problem where class 2 overlaps heavily with class 1. Show that marginal LAC sets reach 90% overall but under-cover class 2, and that computing a separate threshold per class (Mondrian conformal) restores 90% per class.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
centers = torch.tensor([[0.0, 0.0], [3.0, 0.0], [3.4, 0.3]])
probs = torch.tensor([0.6, 0.3, 0.1])                 # class 2 is rare and hard
def data(n):
    y = torch.multinomial(probs, n, replacement=True); return centers[y] + 0.6 * torch.randn(n, 2), y
xtr, ytr = data(3000)
net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(300):
    loss = F.cross_entropy(net(xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
xc, yc = data(5000); xt, yt = data(20000)
with torch.no_grad():
    pc, pt = net(xc).softmax(1), net(xt).softmax(1)
alpha = 0.1
def thr(scores):
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return torch.kthvalue(scores, k).values if k <= len(scores) else torch.tensor(float("inf"))
sc = 1 - pc[torch.arange(len(yc)), yc]
q = thr(sc)
marg = pt >= 1 - q
qk = torch.stack([thr(sc[yc == k]) for k in range(3)])
mond = pt >= 1 - qk                                     # per-class threshold, broadcast over columns
for name, sets in [("marginal", marg), ("class-conditional", mond)]:
    covered = sets[torch.arange(len(yt)), yt]
    per = [covered[yt == k].float().mean().item() for k in range(3)]
    print(f"{name:>17}: overall {covered.float().mean():.3f}  per class {[round(v, 3) for v in per]}  "
          f"size {sets.sum(1).float().mean():.2f}")
```

**What you should see:** marginal LAC: overall coverage 0.898 but per-class coverage [0.996, 0.948, 0.148] with mean set size 1.00; class-conditional: overall 0.891 and per class about [0.89, 0.90, 0.88], mean set size 1.16.

The marginal threshold is dominated by the frequent, easy class 0, so class 2 is covered far less than 90%. With one threshold per class, column $k$ of the set uses $q_k$ (the label $k$ is included iff $\hat p_k\ge1-q_k$), and each class is covered at about 90% at the cost of larger sets. The guarantee now holds conditionally on the class.

</details>

**Exercise 30.12 ★★★ — How good is the probit approximation?** Compare $\mathbb E_{f\sim\mathcal N(\mu,s^2)}[\sigma(f)]$ (Monte Carlo, $10^6$ samples) with $\sigma\big(\mu/\sqrt{1+\pi s^2/8}\big)$ over a grid $\mu\in[-6,6]$, $s^2\in\{0.1,1,10,100\}$. Report the maximum absolute error.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
torch.set_num_threads(1)
torch.manual_seed(0)
z = torch.randn(1_000_000, dtype=torch.float64)
mus = torch.linspace(-6, 6, 25, dtype=torch.float64)
for s2 in [0.1, 1.0, 10.0, 100.0]:
    mc = torch.stack([torch.sigmoid(m + math.sqrt(s2) * z).mean() for m in mus])
    probit = torch.sigmoid(mus / math.sqrt(1 + math.pi * s2 / 8))
    print(f"s^2={s2:>5}: max |MC - probit| = {(mc - probit).abs().max().item():.4f}")
```

**What you should see:** maximum absolute errors of 0.0006, 0.0046, 0.0133 and 0.0029 for $s^2=0.1,1,10,100$: the approximation is worst at intermediate variances and excellent in both limits.

The approximation replaces the sigmoid by the probit $\Phi(\sqrt{\pi/8}\,f)$, which has the same slope at 0, and then uses the exact Gaussian integral of a probit. The error stays at the level of about 0.02 or below for all variances in the grid, which is negligible compared with the effect it captures (pulling far-from-data predictions towards 0.5).

</details>

**Exercise 30.13 ★★★ — Adaptive conformal inference under drift.** On a stream $y_t=\sin(t/50)+\epsilon_t$ whose noise level doubles halfway, compare (a) a fixed split-conformal width from the first 200 points and (b) ACI (Gibbs & Candès, 2021), which updates $\alpha_t\leftarrow\alpha_t+\gamma(\alpha-\mathrm{err}_t)$ and uses the $(1-\alpha_t)$ quantile of the last 200 scores. Report coverage over the second half.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
T = 4000
t = torch.arange(T, dtype=torch.float32)
noise = torch.where(t < T // 2, 0.1, 0.3)
y = torch.sin(t / 50) + noise * torch.randn(T)
pred = torch.sin(t / 50)                        # a perfect mean model; only the noise drifts
scores = (y - pred).abs()
alpha, gamma = 0.1, 0.01
q_fixed = torch.quantile(scores[:200], 0.9, interpolation="higher")
alpha_t, cov_aci, cov_fix = alpha, [], []
for i in range(200, T):
    window = scores[i - 200:i]
    level = min(max(1 - alpha_t, 0.0), 1.0)
    q = torch.quantile(window, level, interpolation="higher")
    err = float(scores[i] > q)
    alpha_t = alpha_t + gamma * (alpha - err)
    if i >= T // 2:
        cov_aci.append(1 - err); cov_fix.append(float(scores[i] <= q_fixed))
print(f"second half coverage: fixed {sum(cov_fix) / len(cov_fix):.3f}   ACI {sum(cov_aci) / len(cov_aci):.3f}")
```

**What you should see:** `second half coverage: fixed 0.407   ACI 0.900`.

The fixed threshold was calibrated on low-noise data and badly under-covers after the change point. ACI raises $\alpha_t$'s complement whenever it misses (each error pushes $\alpha_t$ down by $\gamma(1-\alpha)$, each success up by $\gamma\alpha$), so its long-run miscoverage is $\alpha$ regardless of the distribution shift — a deterministic guarantee that does not need exchangeability.

</details>

**Exercise 30.14 ★★★ — Reparameterization vs score-function gradients.** For $q=\mathcal N(\mu,1)$ and $f(\theta)=\theta^2$, estimate $\partial_\mu\mathbb E_q[f]$ (true value $2\mu$) with (a) the reparameterization estimator and (b) the score-function (REINFORCE) estimator $f(\theta)\,\partial_\mu\log q(\theta)$, each with 100 samples. Compare means and variances over 2,000 repetitions. Why does Bayes by Backprop use (a)?

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
mu0, S, R = 1.5, 100, 2000
rep, sf = [], []
for _ in range(R):
    mu = torch.tensor(mu0, requires_grad=True)
    eps = torch.randn(S)
    (g,) = torch.autograd.grad((mu + eps).pow(2).mean(), mu)          # reparameterization
    rep.append(g.item())
    theta = (mu0 + torch.randn(S))                                   # samples, no graph needed
    mu = torch.tensor(mu0, requires_grad=True)
    logq = torch.distributions.Normal(mu, 1.0).log_prob(theta)
    (g,) = torch.autograd.grad((theta.pow(2) * logq).mean(), mu)    # score function
    sf.append(g.item())
rep, sf = torch.tensor(rep), torch.tensor(sf)
print(f"true {2 * mu0:.3f}")
print(f"reparameterization: mean {rep.mean():.3f}  variance {rep.var():.4f}")
print(f"score function:     mean {sf.mean():.3f}  variance {sf.var():.4f}")
```

**What you should see:** true value 3.000; the reparameterization estimator has mean 3.002 and variance about 0.038; the score-function estimator has mean 2.995 and variance about 0.51 — more than ten times larger.

Both estimators are unbiased, but the score-function estimator has a variance an order of magnitude or more larger: it only uses the *value* $f(\theta)$ and must infer the direction from the correlation between $f$ and the score, while the reparameterization estimator differentiates $f$ directly ($\partial_\mu f(\mu+\varepsilon)=2(\mu+\varepsilon)$). Bayes by Backprop, VAEs ([Chapter 18](18-autoencoders-vaes.md)) and most of VI use reparameterization whenever the distribution allows it; the score-function estimator remains necessary for discrete variables and in RL ([Chapter 22](22-reinforcement-learning.md)).

</details>

---

## 30.14 Projects

!!! example "Project 30.1 — An uncertainty benchmark for a materials property"
    Generate a synthetic "formation energy" dataset: random compositions $x\in\Delta^{4}$ (Dirichlet samples), a smooth ground-truth function with a few sharp features, heteroscedastic noise, and a held-out *chemical system* (one element absent from training) as an OOD split. Compare a single heteroscedastic net, MC dropout, a 5-member deep ensemble, last-layer Laplace, SWAG and a GP on: test NLL, RMSE, 90% interval coverage, ECE-style calibration for regression (coverage at many levels), and OOD detection AUROC on the held-out system. Add split conformal on top of every method and report the width needed for 90% coverage. Deliverables: a results table with means and 95% intervals over 5 seeds ([Chapter 31](31-research-engineering.md)), reliability plots, and a one-page discussion of which method you would deploy in a high-throughput screen and why.

!!! example "Project 30.2 — On-the-fly active learning for a learned potential"
    Combine Worked examples 1 and 3 with the MD loop of [Chapter 28](28-ml-interatomic-potentials.md): run Langevin MD of a small Lennard-Jones cluster with an ensemble potential; whenever the maximum per-atom force standard deviation exceeds a threshold, stop, "call DFT" (the true LJ energy and forces), add the configuration, retrain, and continue. Measure how many reference calls are needed to reach a given force RMSE, compared with labelling random MD snapshots. Study the threshold choice; calibrate the force uncertainty (regression temperature scaling of Exercise 30.10) so that the threshold has a physical meaning in eV/Å.

!!! example "Project 30.3 — Bayesian optimization with neural surrogates"
    Implement Bayesian optimization of a 6-dimensional test function (e.g. Hartmann-6) with three surrogates: an exact GP (Section 30.10), the neural linear model (Worked example 4) and a deep ensemble. Use expected improvement computed in closed form from the Gaussian predictive. Report simple regret versus number of evaluations over 10 seeds with confidence bands. Then repeat on a "materials-like" problem: maximize a property over a discrete set of 5,000 candidate compositions, where the acquisition function is evaluated on the whole set.

!!! example "Project 30.4 — Conformal prediction for time series"
    Train an LSTM forecaster ([Chapter 14](14-rnns.md)) on a synthetic signal with regime changes. Compare split conformal (which assumes exchangeability), adaptive conformal inference (Exercise 30.13) and conformal PID control. Plot rolling coverage and interval width, and quantify how long each method takes to recover after a change point.

---

## 30.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Why are BNN posteriors "cold" (tempered posteriors predict better than the Bayes posterior)? | Data augmentation and curated-data likelihoods, better priors in function space, exact HMC references | ICML, NeurIPS, JMLR |
| Scalable, reliable epistemic uncertainty for foundation models and LLMs | Last-layer and LoRA-Laplace, ensembles of adapters, semantic entropy over generations, conformal language modelling | NeurIPS, ICLR, ACL |
| Conditional (not just marginal) coverage guarantees | Localized and Mondrian conformal, conformal with learned score functions, conformal risk control | Annals of Statistics, JASA, NeurIPS |
| Calibrated uncertainty for ML interatomic potentials under extrapolation | Ensembles vs last-layer Laplace vs evidential regression for forces, calibration in eV/Å, uncertainty-driven MD | npj Computational Materials, J. Chem. Phys., Digital Discovery |
| Uncertainty under distribution shift without labels | Test-time adaptation with calibration, weighted conformal with estimated density ratios, disagreement-based accuracy estimation | ICML, ICLR, UAI |

---

## 30.16 Summary

- Aleatoric uncertainty lives in the likelihood (predict a distribution, train with a proper scoring rule such as Gaussian NLL or cross-entropy); epistemic uncertainty lives in the distribution over parameters or functions.
- Modern networks are overconfident; measure with NLL, Brier and ECE together, fix in-distribution calibration with temperature scaling fitted on a validation split by L-BFGS on $\log T$.
- MC dropout needs dropout on and BatchNorm off at test time; deep ensembles (vectorizable with `stack_module_state` + `vmap`) are the strongest simple baseline; SWA/SWAG reuse the SGD trajectory (`AveragedModel`, `SWALR`, `update_bn`).
- Bayes by Backprop optimizes the ELBO with the reparameterization (and local reparameterization) trick and needs the KL scaled by $1/N$; Laplace approximations use the GGN (PSD) instead of the Hessian, often on the last layer only, with the probit approximation for classification.
- HMC and SGLD are a few lines on top of autograd and give gold-standard references for small models; exact GPs are a Cholesky factorization plus a marginal likelihood optimized by Adam.
- Split conformal prediction gives distribution-free finite-sample coverage on top of any model: round the quantile level up, keep calibration data separate, and remember the guarantee is marginal.
- Judge uncertainty by what it enables: OOD detection, selective prediction, robustness under shift, and active learning.

**Quiz:** [100 questions on this chapter](../quizzes/30-uncertainty-bayesian-quiz.md)

**Further reading:**

- PyTorch docs: `torch.distributions`, `torch.optim.swa_utils` (SWA and EMA), `torch.func` (vmap, functional_call, stack_module_state, hessian, jacrev), `nn.GaussianNLLLoss` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
- Gal & Ghahramani (2016), *Dropout as a Bayesian approximation*; Lakshminarayanan, Pritzel & Blundell (2017), *Simple and scalable predictive uncertainty estimation using deep ensembles*.
- Blundell et al. (2015), *Weight uncertainty in neural networks*; Kingma, Salimans & Welling (2015), *Variational dropout and the local reparameterization trick*.
- Guo, Pleiss, Sun & Weinberger (2017), *On calibration of modern neural networks*; Ovadia et al. (2019), *Can you trust your model's uncertainty?*
- Daxberger et al. (2021), *Laplace redux*; Maddox et al. (2019), *A simple baseline for Bayesian uncertainty in deep learning* (SWAG); Izmailov et al. (2018), *Averaging weights leads to wider optima*.
- Welling & Teh (2011), *Bayesian learning via stochastic gradient Langevin dynamics*; Neal (2011), *MCMC using Hamiltonian dynamics*; Izmailov et al. (2021), *What are Bayesian neural network posteriors really like?*
- Angelopoulos & Bates (2023), *Conformal prediction: a gentle introduction*; Romano, Patterson & Candès (2019), *Conformalized quantile regression*; Gibbs & Candès (2021), *Adaptive conformal inference under distribution shift*.
- Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*; Wilson & Izmailov (2020), *Bayesian deep learning and a probabilistic perspective of generalization*.
