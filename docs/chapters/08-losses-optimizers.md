# Chapter 8 — Losses and optimizers

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Derive the common losses (MSE, L1, Huber, Gaussian NLL, Poisson NLL, BCE, cross-entropy, KL divergence, margin and triplet losses) from likelihoods or geometric arguments, and compute their gradients.
    2. Use `nn.CrossEntropyLoss` and `nn.BCEWithLogitsLoss` correctly: logits versus probabilities, class indices versus soft targets, `weight`, `pos_weight`, `ignore_index`, `label_smoothing`, reductions, and why the fused versions are numerically stable.
    3. Write SGD, momentum, Nesterov, Adagrad, RMSprop, Adam and AdamW from scratch and match `torch.optim` to floating-point precision.
    4. Explain how `torch.optim.Optimizer` works internally (`param_groups`, `state`, `step`, `zero_grad`, `state_dict`), and write a custom optimizer class.
    5. Configure parameter groups (no weight decay on biases and norms, per-layer learning rates) and change hyperparameters during training.
    6. Use and compose learning-rate schedulers (warm-up, cosine, step, one-cycle, plateau), call them in the right order, and checkpoint them.
    7. Clip gradients by global norm or by value, and know when clipping is a fix and when it hides a bug.
    8. Use L-BFGS with closures for small, smooth, full-batch scientific fitting problems.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) (backward, `.grad`), [Chapter 6](06-numerics-linalg.md) (logsumexp and numerical stability) and [Chapter 7](07-nn-module.md) (modules and parameters).

---

## 8.1 Losses as negative log-likelihoods; regression losses

Training a network means choosing parameters $\boldsymbol\theta$ that minimize an **empirical risk**
$$
\mathcal{L}(\boldsymbol\theta)=\frac{1}{N}\sum_{n=1}^{N}\ell\big(f_{\boldsymbol\theta}(\mathbf{x}_n),\,\mathbf{y}_n\big).
$$
Most losses $\ell$ are not arbitrary: they are negative log-likelihoods of a noise model. If we assume $y=f_{\boldsymbol\theta}(\mathbf{x})+\varepsilon$ with Gaussian noise $\varepsilon\sim\mathcal{N}(0,\sigma^2)$, then
$$
-\log p(y\mid\mathbf{x})=\frac{(y-f_{\boldsymbol\theta}(\mathbf{x}))^2}{2\sigma^2}+\tfrac12\log(2\pi\sigma^2),
$$
and minimizing it over $\boldsymbol\theta$ at fixed $\sigma$ is minimizing the squared error. Laplace noise gives the absolute error; Bernoulli outputs give binary cross-entropy; categorical outputs give cross-entropy; Poisson counts give the Poisson NLL. Thinking in likelihoods tells you which loss to use, what the network's output means (a mean, a median, a probability, a rate), and how to add uncertainty ([Chapter 30](30-uncertainty-bayesian.md)).

### Reductions

Every loss module takes `reduction="mean"` (default), `"sum"` or `"none"`. With `"none"` you get one value per element, which you can weight, mask or inspect yourself. The choice between mean and sum is not cosmetic: with `"sum"` the gradient scales with the batch size, so the effective learning rate of SGD changes when you change the batch size. Adam is nearly invariant to a constant rescaling of the loss (Section 8.6), SGD is not.

```python
import torch
from torch import nn

pred = torch.tensor([1.0, 2.0, 4.0])
target = torch.tensor([1.5, 2.0, 2.0])
for red in ("none", "mean", "sum"):
    print(red, nn.MSELoss(reduction=red)(pred, target))
print(nn.functional.mse_loss(pred, target))         # functional form, same default
```

What you should see:

```text
none tensor([0.2500, 0.0000, 4.0000])
mean tensor(1.4167)
sum tensor(4.2500)
tensor(1.4167)
```

The squared errors are $0.25$, $0$, $4$; their mean is $1.4167$ and their sum $4.25$.

### MSE, L1, Huber and Smooth L1

| Loss | $\ell(r)$, $r=\hat y-y$ | $\partial\ell/\partial\hat y$ | Noise model | Estimates |
|---|---|---|---|---|
| `MSELoss` | $r^2$ | $2r$ | Gaussian | conditional mean |
| `L1Loss` | $\lvert r\rvert$ | $\mathrm{sign}(r)$ | Laplace | conditional median |
| `HuberLoss(delta)` | $\tfrac12r^2$ if $\lvert r\rvert\le\delta$, else $\delta(\lvert r\rvert-\tfrac12\delta)$ | $r$ clipped to $[-\delta,\delta]$ | Gaussian core, Laplace tails | robust mean |
| `SmoothL1Loss(beta)` | $\tfrac{1}{2\beta}r^2$ if $\lvert r\rvert<\beta$, else $\lvert r\rvert-\tfrac12\beta$ | $r/\beta$ clipped to $[-1,1]$ | same family | robust mean |

Huber and Smooth L1 are the same function up to scale: $\mathrm{Huber}_\delta=\delta\cdot\mathrm{SmoothL1}_{\beta=\delta}$. Their gradient never exceeds $\delta$ in magnitude, so a single outlier cannot dominate an update, which is why they are standard for box regression in detection and for value targets in reinforcement learning ([Chapter 22](22-reinforcement-learning.md)).

```python
import torch
from torch import nn

r = torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0], requires_grad=True)
y = torch.zeros(5)
for name, fn in [("MSE", nn.MSELoss(reduction="sum")),
                 ("L1", nn.L1Loss(reduction="sum")),
                 ("Huber(1)", nn.HuberLoss(delta=1.0, reduction="sum")),
                 ("SmoothL1(2)", nn.SmoothL1Loss(beta=2.0, reduction="sum"))]:
    r.grad = None
    loss = fn(r, y)
    loss.backward()
    print(f"{name:12s} loss {loss.item():6.3f}  grad {r.grad.tolist()}")
h = nn.HuberLoss(delta=2.0)(r, y); s = nn.SmoothL1Loss(beta=2.0)(r, y)
print("Huber(2) == 2 * SmoothL1(2):", torch.allclose(h, 2 * s))
```

What you should see:

```text
MSE          loss 18.500  grad [-6.0, -1.0, 0.0, 1.0, 6.0]
L1           loss  7.000  grad [-1.0, -1.0, 0.0, 1.0, 1.0]
Huber(1)     loss  5.250  grad [-1.0, -0.5, 0.0, 0.5, 1.0]
SmoothL1(2)  loss  4.125  grad [-1.0, -0.25, 0.0, 0.25, 1.0]
Huber(2) == 2 * SmoothL1(2): True
```

The MSE gradient grows with the residual ($\pm6$ at $r=\pm3$); L1 gives $\pm1$ everywhere (and PyTorch picks 0 at $r=0$, a valid subgradient); Huber with $\delta=1$ is quadratic inside ($\pm0.5$) and clipped to $\pm1$ outside.

### A worked comparison: outliers

```python
import torch
from torch import nn

torch.manual_seed(0)
x = torch.linspace(-1, 1, 100).unsqueeze(1)
y = 2 * x + 0.1 * torch.randn_like(x)
y[::10] += 8.0                                  # 10 % gross outliers
for name, loss_fn in [("MSE", nn.MSELoss()), ("L1", nn.L1Loss()), ("Huber", nn.HuberLoss(delta=0.5))]:
    model = nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(1000):
        loss = loss_fn(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"{name:6s} slope {model.weight.item():.3f}  intercept {model.bias.item():.3f}")
```

What you should see:

```text
MSE    slope 1.786  intercept 0.804
L1     slope 1.991  intercept 0.023
Huber  slope 1.984  intercept 0.060
```

The true line is $y=2x$. MSE is pulled by the outliers: its intercept moves to roughly the mean outlier contribution, $0.1\times8=0.8$, and its slope is biased too (the outliers sit at regularly spaced $x$ values, which tilts the fit). L1 and Huber stay close to the clean fit.

### Heteroscedastic regression: `GaussianNLLLoss`

If the network predicts both a mean $\mu(\mathbf{x})$ and a variance $\sigma^2(\mathbf{x})$, the full Gaussian NLL
$$
\ell=\tfrac12\Big(\log\sigma^2+\frac{(y-\mu)^2}{\sigma^2}\Big)\quad(+\text{const})
$$
lets the model learn input-dependent noise. `nn.GaussianNLLLoss` implements it (with `full=False` dropping the constant and `eps` clamping the variance). The variance output must be positive: use `softplus` or `exp` on the raw output.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.rand(1000, 1) * 4 - 2
y = torch.sin(2 * x) + (0.05 + 0.3 * x.abs()) * torch.randn_like(x)   # noise grows with |x|
net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
nll = nn.GaussianNLLLoss()
for step in range(400):
    out = net(x)
    mu, var = out[:, :1], F.softplus(out[:, 1:]) + 1e-6
    loss = nll(mu, y, var)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    xt = torch.tensor([[-1.5], [0.0], [1.5]])
    o = net(xt); sd = (F.softplus(o[:, 1:]) + 1e-6).sqrt()
print("predicted std at x=-1.5, 0, 1.5:", sd.squeeze().numpy().round(3))
print("true std                     :", (0.05 + 0.3 * xt.abs()).squeeze().numpy().round(3))
```

What you should see:

```text
predicted std at x=-1.5, 0, 1.5: [0.502 0.07  0.479]
true std                     : [0.5  0.05 0.5 ]
```

The network recovers that the noise is small near $x=0$ and large at the edges. Note the order of arguments: `GaussianNLLLoss()(input, target, var)`.

!!! warning "Regression-loss pitfalls"
    * **Broadcasting shapes.** `nn.MSELoss()(pred, target)` with `pred` of shape `(N, 1)` and `target` of shape `(N,)` broadcasts to `(N, N)` and computes a meaningless loss. PyTorch warns ("Using a target size that is different to the input size"), but only once. Always make shapes identical.
    * `reduction="sum"` couples the learning rate to the batch size; prefer `"mean"` unless you have a reason.
    * L1's gradient does not shrink near the optimum, so plain SGD oscillates; decay the learning rate or use Huber.

---

## 8.2 Classification losses

### From logits to probabilities

A classifier outputs **logits** $z_k\in\mathbb{R}$, unnormalized log-probabilities. Probabilities come from the softmax $p_k=e^{z_k}/\sum_j e^{z_j}$ (multi-class) or the sigmoid $\sigma(z)=1/(1+e^{-z})$ (binary or multi-label). The losses are the negative log-likelihoods:
$$
\text{CE}(\mathbf{z},c)=-\log p_c=-z_c+\log\sum_je^{z_j},\qquad
\text{BCE}(z,y)=-y\log\sigma(z)-(1-y)\log(1-\sigma(z)).
$$
Both have beautifully simple gradients with respect to the logits (a short exercise in the chain rule, and Exercise 8.2 below): $\partial\,\text{CE}/\partial z_k=p_k-\mathbb{1}[k=c]$ and $\partial\,\text{BCE}/\partial z=\sigma(z)-y$. "Prediction minus target" is the hallmark of a canonical link function.

### Why PyTorch wants logits

Computing $\log(\mathrm{softmax}(\mathbf z))$ naively overflows for large logits and loses all precision for confident predictions. `nn.CrossEntropyLoss` fuses `log_softmax` and `nll_loss`, and `log_softmax` uses the log-sum-exp trick $\log\sum_j e^{z_j}=m+\log\sum_j e^{z_j-m}$ with $m=\max_j z_j$ ([Chapter 6](06-numerics-linalg.md)). Likewise `nn.BCEWithLogitsLoss` computes $\max(z,0)-zy+\log(1+e^{-|z|})$, which is exact for any $z$.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([[1000.0, 0.0, -1000.0]])
target = torch.tensor([1])
naive = -torch.log(torch.softmax(z, dim=1))[0, 1]
print("naive -log softmax :", naive.item())
print("cross_entropy      :", F.cross_entropy(z, target).item())

logit = torch.tensor([40.0]); y = torch.tensor([0.0])
p = torch.sigmoid(logit)
print("sigmoid(40) in fp32:", p.item())
print("BCE on probabilities:", F.binary_cross_entropy(p, y).item())
print("BCE with logits     :", F.binary_cross_entropy_with_logits(logit, y).item())
```

What you should see:

```text
naive -log softmax : inf
cross_entropy      : 1000.0
sigmoid(40) in fp32: 1.0
BCE on probabilities: 100.0
BCE with logits     : 40.0
```

The naive version returns `inf` (the softmax underflows to exactly 0). `sigmoid(40)` rounds to exactly 1 in float32, so `binary_cross_entropy` on the probability computes $-\log(1-1)=\infty$ and PyTorch clamps the log at $-100$, returning the arbitrary value 100; the fused version returns the exact answer $40+\log(1+e^{-40})\approx40$.

### `nn.CrossEntropyLoss` in full

Signature: `nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction="mean", label_smoothing=0.0)`, called as `loss(input, target)`.

* **Input**: logits of shape `(N, C)` or, for dense prediction, `(N, C, d1, d2, ...)`: the class dimension is always dimension 1. A sequence model producing `(N, T, C)` must be permuted to `(N, C, T)` or flattened to `(N*T, C)`.
* **Target as class indices**: `int64` of shape `(N)` or `(N, d1, ...)`, values in `[0, C)`.
* **Target as probabilities**: float of the same shape as the input (soft labels, mixup, distillation).
* **`weight`**: a length-`C` tensor rescaling each class. With `reduction="mean"` the result is the *weighted* mean $\sum_n w_{y_n}\ell_n/\sum_n w_{y_n}$, not the plain mean.
* **`ignore_index`**: targets equal to it contribute nothing and are excluded from the mean's denominator (padding tokens in language modelling, unlabeled pixels).
* **`label_smoothing=ε`**: the target distribution becomes $(1-\varepsilon)\,\text{onehot}+\varepsilon/C$.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
logits = torch.randn(4, 3)
y = torch.tensor([0, 2, 1, 2])

# 1) definition check: -z_c + logsumexp(z)
manual = (-logits[torch.arange(4), y] + torch.logsumexp(logits, dim=1)).mean()
print("CE  :", F.cross_entropy(logits, y).item(), " manual:", manual.item())
print("same as nll(log_softmax):", torch.allclose(F.nll_loss(F.log_softmax(logits, 1), y), manual))

# 2) gradient is (softmax - onehot) / N
z = logits.clone().requires_grad_(True)
F.cross_entropy(z, y).backward()
expected = (torch.softmax(logits, 1) - F.one_hot(y, 3).float()) / 4
print("grad == (p - onehot)/N:", torch.allclose(z.grad, expected))

# 3) class weights give a weighted mean
w = torch.tensor([1.0, 2.0, 5.0])
per = F.cross_entropy(logits, y, reduction="none")
print("weighted:", F.cross_entropy(logits, y, weight=w).item(),
      " manual:", ((w[y] * per).sum() / w[y].sum()).item())

# 4) ignore_index removes elements from numerator and denominator
y_pad = torch.tensor([0, -100, 1, -100])
print("ignore:", F.cross_entropy(logits, y_pad).item(), " manual:", per[[0, 2]].mean().item())

# 5) soft targets: same input shape, float probabilities
soft = F.one_hot(y, 3).float()
print("soft one-hot == hard:", torch.allclose(F.cross_entropy(logits, soft), F.cross_entropy(logits, y)))

# 6) label smoothing == CE against the smoothed distribution
eps = 0.1
smooth = (1 - eps) * soft + eps / 3
print("smoothing:", torch.allclose(F.cross_entropy(logits, y, label_smoothing=eps),
                                   F.cross_entropy(logits, smooth)))
```

What you should see:

```text
CE  : 0.935685932636261  manual: 0.9356859922409058
same as nll(log_softmax): True
grad == (p - onehot)/N: True
weighted: 1.2445785999298096  manual: 1.24457848072052
ignore: 0.39422452449798584  manual: 0.39422452449798584
soft one-hot == hard: True
smoothing: True
```

Every identity holds: these six checks are the full specification of the loss.

### Dense and sequence targets

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
N, T, C = 2, 5, 7
logits_ntc = torch.randn(N, T, C)                  # what a sequence model returns
targets = torch.randint(0, C, (N, T))
a = F.cross_entropy(logits_ntc.permute(0, 2, 1), targets)          # (N, C, T)
b = F.cross_entropy(logits_ntc.reshape(N * T, C), targets.reshape(N * T))
print(round(a.item(), 6), round(b.item(), 6))
try:
    F.cross_entropy(logits_ntc, targets)                           # wrong layout
except Exception as e:
    print(type(e).__name__, str(e)[:70])

img_logits = torch.randn(2, 4, 8, 8)               # segmentation: (N, C, H, W)
masks = torch.randint(0, 4, (2, 8, 8))
print(F.cross_entropy(img_logits, masks).shape)
```

What you should see:

```text
2.778569 2.778569
RuntimeError Expected target size [2, 7], got [2, 5]
torch.Size([])
```

The two correct layouts give the same value. Passing `(N, T, C)` directly makes PyTorch treat `T` as the class dimension; here the shapes are inconsistent and it raises, but when $T=C$ the mistake is silent, so always be explicit.

### Binary and multi-label: `BCEWithLogitsLoss`

For a binary task, or a multi-label task where each of $K$ labels is an independent yes/no (a molecule can be toxic *and* soluble), use one logit per label and `nn.BCEWithLogitsLoss`. Targets are floats in $[0,1]$ of the same shape as the logits. `pos_weight` (length $K$) multiplies the positive term: $\ell=-[p\,y\log\sigma(z)+(1-y)\log(1-\sigma(z))]$, the standard remedy when positives are rare: setting $p=N_\text{neg}/N_\text{pos}$ balances the two terms.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
z = torch.randn(6, 3)                                  # 6 molecules, 3 independent labels
y = torch.tensor([[1, 0, 0], [0, 0, 1], [1, 1, 0], [0, 0, 0], [1, 0, 1], [0, 0, 0]]).float()
loss = F.binary_cross_entropy_with_logits(z, y)
manual = (torch.clamp(z, min=0) - z * y + torch.log1p(torch.exp(-z.abs()))).mean()
print(f"BCEWithLogits {loss.item():.6f}  stable manual {manual.item():.6f}")

pos_frac = y.mean(0)
pw = (1 - pos_frac) / pos_frac                         # N_neg / N_pos per label
print("pos_weight:", pw.numpy().round(3))
lw = F.binary_cross_entropy_with_logits(z, y, pos_weight=pw)
manual_w = -(pw * y * F.logsigmoid(z) + (1 - y) * F.logsigmoid(-z)).mean()
print(f"with pos_weight {lw.item():.6f}  manual {manual_w.item():.6f}")
```

What you should see:

```text
BCEWithLogits 0.894225  stable manual 0.894225
pos_weight: [1. 5. 2.]
with pos_weight 1.041846  manual 1.041846
```

`F.logsigmoid` is the stable $\log\sigma(z)$, and $\log(1-\sigma(z))=\log\sigma(-z)$.

!!! tip "Which classification loss?"
    * Exactly one correct class out of $C$: `CrossEntropyLoss` on `(N, C)` logits.
    * Several labels can be true at once: `BCEWithLogitsLoss` on `(N, K)` logits.
    * Binary task: either one logit with `BCEWithLogitsLoss` or two logits with `CrossEntropyLoss`; they are equivalent ($\sigma(z_1-z_0)$ is the softmax of two logits).
    * You already have log-probabilities (from `log_softmax`, or a mixture model): `NLLLoss`.
    * Never put a softmax or sigmoid layer at the end of the model *and* use these losses: the loss applies its own.

### Focal loss from scratch

Focal loss (Lin et al., 2017) down-weights easy examples to focus on hard ones: $\mathrm{FL}(p_t)=-\alpha_t(1-p_t)^\gamma\log p_t$, where $p_t$ is the probability assigned to the true class. With $\gamma=0$ it is cross-entropy. It is a good example of writing a custom loss from stable primitives: compute $\log p_t$ with `log_softmax`, then $p_t=\exp(\log p_t)$.

```python
import torch
import torch.nn.functional as F

def focal_loss(logits, target, gamma=2.0, alpha=None, reduction="mean"):
    logp = F.log_softmax(logits, dim=1)
    logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
    p_t = logp_t.exp()
    loss = -((1 - p_t) ** gamma) * logp_t
    if alpha is not None:                      # per-class weights
        loss = alpha[target] * loss
    return loss.mean() if reduction == "mean" else loss

torch.manual_seed(0)
logits = torch.randn(5, 4) * 3
y = torch.randint(0, 4, (5,))
print("gamma=0 equals CE:", torch.allclose(focal_loss(logits, y, gamma=0.0), F.cross_entropy(logits, y)))
ce = F.cross_entropy(logits, y, reduction="none")
fl = focal_loss(logits, y, gamma=2.0, reduction="none")
pt = torch.softmax(logits, 1)[torch.arange(5), y]
for a, b, c in zip(pt.tolist(), ce.tolist(), fl.tolist()):
    print(f"p_t {a:.3f}  CE {b:.4f}  focal {c:.4f}  ratio {c / b:.3f}")
```

What you should see:

```text
gamma=0 equals CE: True
p_t 0.583  CE 0.5401  focal 0.0941  ratio 0.174
p_t 0.976  CE 0.0243  focal 0.0000  ratio 0.001
p_t 0.027  CE 3.6199  focal 3.4286  ratio 0.947
p_t 0.326  CE 1.1222  focal 0.5104  ratio 0.455
p_t 0.870  CE 0.1394  focal 0.0024  ratio 0.017
```

The ratio focal/CE is exactly $(1-p_t)^2$: confident correct predictions ($p_t$ near 1) are almost ignored, while misclassified ones keep nearly their full weight.

!!! warning "Classification-loss pitfalls"
    * Targets for `CrossEntropyLoss` with class indices must be `int64` (`torch.long`); `float` targets are interpreted as probabilities and must then have the input's shape.
    * Labels must lie in `[0, C)`. On a GPU an out-of-range label triggers an opaque device-side assert; on the CPU you get an `IndexError`. Check `y.min()` and `y.max()` once.
    * `BCELoss` (on probabilities) is numerically fragile; use `BCEWithLogitsLoss`.
    * A softmax at the end of the model followed by `CrossEntropyLoss` trains (badly): the loss is applied to probabilities treated as logits, gradients become tiny, and accuracy plateaus.

---

## 8.3 Other losses: divergences, ranking, metric learning, counts

### `KLDivLoss`

$\mathrm{KL}(q\Vert p)=\sum_k q_k(\log q_k-\log p_k)$. PyTorch's `nn.KLDivLoss` has an unusual convention, and it is a frequent source of bugs:

* `input` must be **log-probabilities** of the model distribution $p$;
* `target` is $q$ as probabilities (or as log-probabilities if `log_target=True`);
* `reduction="mean"` divides by the number of *elements* (batch times classes), which is not the KL divergence; use `reduction="batchmean"` to get the per-example KL.

This is the loss of knowledge distillation (with temperature $T$: $\mathrm{KL}(\mathrm{softmax}(z_t/T)\Vert\mathrm{softmax}(z_s/T))\cdot T^2$, Hinton et al., 2015) and of the VAE prior term in its discrete form ([Chapter 18](18-autoencoders-vaes.md)).

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
student, teacher = torch.randn(4, 5), torch.randn(4, 5)
p_log = F.log_softmax(student, 1)
q = F.softmax(teacher, 1)
true_kl = (q * (q.log() - p_log)).sum(1).mean()
print("batchmean :", F.kl_div(p_log, q, reduction="batchmean").item())
print("manual KL :", true_kl.item())
print("'mean'    :", F.kl_div(p_log, q, reduction="mean").item(), "= KL / C =", (true_kl / 5).item())
print("log_target:", F.kl_div(p_log, q.log(), reduction="batchmean", log_target=True).item())
# KL = cross-entropy(q, p) - entropy(q)
ce = -(q * p_log).sum(1).mean(); H = -(q * q.log()).sum(1).mean()
print("CE - H    :", (ce - H).item())
```

What you should see:

```text
batchmean : 0.5777395963668823
manual KL : 0.5777395963668823
'mean'    : 0.11554791778326035 = KL / C = 0.11554791778326035
log_target: 0.5777396559715271
CE - H    : 0.5777397155761719
```

Because $\mathrm{KL}(q\Vert p)=H(q,p)-H(q)$ and $H(q)$ does not depend on the student, minimizing the KL and minimizing the soft-target cross-entropy `F.cross_entropy(student, q)` give the same gradients.

### Ranking and metric-learning losses

| Loss | Formula | Use |
|---|---|---|
| `MarginRankingLoss(margin)` | $\max(0,-y(x_1-x_2)+m)$, $y=\pm1$ | learn to rank pairs |
| `HingeEmbeddingLoss` | $x$ if $y=1$, $\max(0,m-x)$ if $y=-1$ | similarity with distances |
| `CosineEmbeddingLoss(margin)` | $1-\cos$ if $y=1$, $\max(0,\cos-m)$ if $y=-1$ | embedding similarity |
| `TripletMarginLoss(margin, p)` | $\max(0,d(a,p)-d(a,n)+m)$ | metric learning, face/material embeddings |
| `MultiMarginLoss` | multi-class hinge (SVM) | margin classifiers |
| `MultiLabelSoftMarginLoss` | BCE-with-logits averaged over labels | multi-label |

Contrastive losses for self-supervised learning (InfoNCE) are cross-entropies over similarity matrices; they are built in [Chapter 21](21-self-supervised-finetuning.md).

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
anchor = torch.randn(8, 16, requires_grad=True)
positive = anchor.detach() + 0.1 * torch.randn(8, 16)          # very close to the anchor
negative = anchor.detach() + 0.3 * torch.randn(8, 16)          # close, but farther
loss_fn = nn.TripletMarginLoss(margin=1.0, p=2)
loss = loss_fn(anchor, positive, negative)
d_ap = (anchor - positive).norm(dim=1); d_an = (anchor - negative).norm(dim=1)
manual = torch.clamp(d_ap - d_an + 1.0, min=0).mean()
print(f"triplet {loss.item():.4f}  manual {manual.item():.4f}")
print("active triplets (loss > 0):", int((d_ap - d_an + 1.0 > 0).sum()))

x1, x2 = torch.tensor([0.9, 0.2, 0.5]), torch.tensor([0.1, 0.8, 0.5])
y = torch.tensor([1.0, -1.0, 1.0])           # x1 should rank higher when y = 1
print("ranking:", nn.MarginRankingLoss(margin=0.1, reduction="none")(x1, x2, y).tolist())
```

What you should see:

```text
triplet 0.2504  manual 0.2504
active triplets (loss > 0): 6
ranking: [0.0, 0.0, 0.10000000149011612]
```

PyTorch's triplet loss adds a tiny `eps=1e-6` inside the pairwise distance, so the two values agree to about $10^{-6}$. Only triplets whose negative is not yet a margin farther away than the positive contribute gradient; mining such "hard" triplets is most of the craft of metric learning. In the ranking example, the first pair is ordered correctly by more than the margin (loss 0), the second pair is also correct for $y=-1$, and the third pair is tied, so it pays exactly the margin $0.1$.

### Count data: `PoissonNLLLoss`

For counts (photon counts, number of events, reads per gene) the Poisson likelihood $p(k\mid\lambda)=\lambda^ke^{-\lambda}/k!$ gives $\ell=\lambda-k\log\lambda$ (+const). With `log_input=True` (default) the network outputs $\log\lambda$ and the loss is $e^{\text{input}}-k\cdot\text{input}$, which is stable and keeps $\lambda>0$ automatically.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.rand(3000, 1) * 3
rate = torch.exp(0.8 * x - 0.5)                 # true log-rate is linear in x
k = torch.poisson(rate)
model = nn.Linear(1, 1)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.PoissonNLLLoss(log_input=True)
for _ in range(800):
    loss = loss_fn(model(x), k)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"learned log-rate: {model.weight.item():.3f} x + {model.bias.item():.3f}   (true 0.8 x - 0.5)")
```

What you should see:

```text
learned log-rate: 0.815 x + -0.510   (true 0.8 x - 0.5)
```

This is Poisson regression (a generalized linear model) trained by gradient descent; the estimates are close to the true coefficients.

### Writing a custom loss

A custom loss is any differentiable function of tensors returning a scalar; autograd provides the gradient. Wrapping it in an `nn.Module` is optional; do it when it has hyperparameters or buffers (class weights). Check it with `torch.autograd.gradcheck` in double precision ([Chapter 5](05-autograd-advanced.md)) when you write anything non-trivial. As an example from physics, here is an energy-plus-force loss of the kind used for interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)), with a relative weight $w_F$ and per-atom normalization:

```python
import torch
from torch import nn

class EnergyForceLoss(nn.Module):
    def __init__(self, w_energy=1.0, w_force=10.0):
        super().__init__()
        self.w_e, self.w_f = w_energy, w_force
    def forward(self, E_pred, E_ref, F_pred, F_ref, n_atoms):
        e_term = ((E_pred - E_ref) / n_atoms).pow(2).mean()        # per-atom energy error
        f_term = (F_pred - F_ref).pow(2).sum(-1).mean()            # mean |dF|^2 per atom
        return self.w_e * e_term + self.w_f * f_term, e_term.detach(), f_term.detach()

loss_fn = EnergyForceLoss()
E_pred, E_ref = torch.tensor([-10.0, -20.5], dtype=torch.float64, requires_grad=True), torch.tensor([-10.2, -20.0], dtype=torch.float64)
F_pred = torch.randn(7, 3, dtype=torch.float64, requires_grad=True); F_ref = torch.zeros(7, 3, dtype=torch.float64)
n_atoms = torch.tensor([3.0, 4.0], dtype=torch.float64)
total, e, f = loss_fn(E_pred, E_ref, F_pred, F_ref, n_atoms)
print(f"total {total.item():.4f}  energy term {e.item():.5f}  force term {f.item():.4f}")
ok = torch.autograd.gradcheck(lambda a, b: loss_fn(a, E_ref, b, F_ref, n_atoms)[0], (E_pred, F_pred))
print("gradcheck:", ok)
```

What you should see:

```text
total 36.2414  energy term 0.01003  force term 3.6231
gradcheck: True
```

Returning detached components alongside the total is a cheap way to log them separately without keeping extra graphs alive.

!!! warning "Other-loss pitfalls"
    * `KLDivLoss` wants log-probabilities as input and uses `"batchmean"` for the true KL; the default `"mean"` is off by a factor of the number of classes.
    * Losses that call `.item()`, NumPy or Python `math` functions on tensors cut the graph: the gradient silently does not flow through those parts.
    * A loss that is not bounded below (for example a pure log-likelihood of a variance that can go to zero) lets training run away; clamp variances and check for `-inf`.

---

## 8.4 Gradient descent and SGD from scratch

### The update and why it works

Gradient descent updates $\boldsymbol\theta_{t+1}=\boldsymbol\theta_t-\eta\,\nabla\mathcal{L}(\boldsymbol\theta_t)$. A first-order Taylor expansion shows why: $\mathcal{L}(\boldsymbol\theta-\eta\mathbf{g})\approx\mathcal{L}(\boldsymbol\theta)-\eta\|\mathbf{g}\|^2<\mathcal{L}(\boldsymbol\theta)$ for small enough $\eta$. How small? For a quadratic $\mathcal{L}=\tfrac12\boldsymbol\theta^\top A\boldsymbol\theta$ with eigenvalues $0<\lambda_\text{min}\le\dots\le\lambda_\text{max}$, the error along each eigenvector evolves as $(1-\eta\lambda_i)^t$. The iteration converges if and only if $|1-\eta\lambda_i|<1$ for all $i$, i.e. $\eta<2/\lambda_\text{max}$; the best fixed step $\eta=2/(\lambda_\text{min}+\lambda_\text{max})$ gives the rate $(\kappa-1)/(\kappa+1)$ per step, where $\kappa=\lambda_\text{max}/\lambda_\text{min}$ is the **condition number**. Ill-conditioning (long narrow valleys) is the central difficulty of optimization, and everything in Sections 8.5 and 8.6 is a response to it.

**Stochastic** gradient descent replaces $\nabla\mathcal{L}$ by the gradient on a random minibatch $B$, an unbiased estimate $\mathbf{g}_B$ with variance $\propto1/|B|$. The noise costs accuracy near the minimum (hence learning-rate decay) but each step is far cheaper, and the noise is widely believed to help generalization.

### Writing it by hand

In PyTorch an optimizer step is nothing more than an in-place update of each parameter, done without recording autograd history:

```python
import torch

torch.manual_seed(0)
A = torch.diag(torch.tensor([1.0, 10.0]))          # condition number 10
theta = torch.tensor([1.0, 1.0], requires_grad=True)
lr = 2 / (1.0 + 10.0)                              # optimal fixed step for this quadratic
for t in range(30):
    loss = 0.5 * theta @ A @ theta
    loss.backward()
    with torch.no_grad():                          # the whole "optimizer"
        theta -= lr * theta.grad
    theta.grad = None                              # zero_grad
    if t in (0, 9, 29):
        print(f"step {t + 1:2d}  theta {theta.detach().numpy().round(5)}  loss {loss.item():.2e}")
rate = (10 - 1) / (10 + 1)
print(f"predicted contraction per step (kappa-1)/(kappa+1) = {rate:.4f}; 30 steps -> {rate ** 30:.2e}")
```

What you should see:

```text
step  1  theta [ 0.81818 -0.81818]  loss 5.50e+00
step 10  theta [0.13443 0.13443]  loss 1.48e-01
step 30  theta [0.00243 0.00243]  loss 4.85e-05
predicted contraction per step (kappa-1)/(kappa+1) = 0.8182; 30 steps -> 2.43e-03
```

Both coordinates shrink by exactly $9/11$ per step in magnitude (with alternating sign for the stiff direction), as the analysis predicts: $0.8182^{30}\approx2.4\times10^{-3}$.

### `torch.optim.SGD` does the same

```python
import torch
from torch import nn

def make():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))

torch.manual_seed(1)
X, y = torch.randn(64, 5), torch.randn(64, 1)
m1, m2 = make(), make()
opt = torch.optim.SGD(m1.parameters(), lr=0.1)
for _ in range(20):
    for model in (m1, m2):
        loss = nn.functional.mse_loss(model(X), y)
        model.zero_grad(); loss.backward()
    opt.step()                                      # library
    with torch.no_grad():                           # by hand
        for p in m2.parameters():
            p.add_(p.grad, alpha=-0.1)
print("identical:", all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters())))
```

What you should see:

```text
identical: True
```

`p.add_(p.grad, alpha=-lr)` is the exact kernel that plain SGD runs, so the results agree bit for bit.

!!! warning "SGD pitfalls"
    * Updating parameters without `torch.no_grad()` raises "a leaf Variable that requires grad is being used in an in-place operation" or, if you write `p = p - lr * p.grad`, rebinds a local name and changes nothing.
    * Forgetting to zero gradients accumulates them across steps (gradient accumulation is sometimes intended, [Chapter 10](10-training-loop.md), but usually it is a bug).
    * A learning rate above $2/\lambda_\text{max}$ diverges. If the loss explodes in the first few steps, divide the learning rate by 10 before suspecting anything else.

---

## 8.5 Momentum and Nesterov acceleration

### Heavy-ball momentum

Momentum accumulates a velocity: in the form PyTorch uses,
$$
\mathbf{b}_t=\mu\,\mathbf{b}_{t-1}+(1-\tau)\,\mathbf{g}_t,\qquad\boldsymbol\theta_{t+1}=\boldsymbol\theta_t-\eta\,\mathbf{b}_t,
$$
with momentum $\mu$ (typically 0.9), dampening $\tau$ (default 0) and $\mathbf{b}_1=\mathbf{g}_1$. In a narrow valley, gradient components across the valley alternate in sign and cancel in $\mathbf{b}$, while the small consistent component along the valley adds up: the effective learning rate along consistent directions is $\eta/(1-\mu)$, ten times larger for $\mu=0.9$. On a quadratic, optimally tuned heavy-ball momentum improves the rate from $(\kappa-1)/(\kappa+1)$ to $(\sqrt\kappa-1)/(\sqrt\kappa+1)$, a dramatic gain when $\kappa$ is large (Polyak, 1964).

PyTorch's form differs from the "physics" form $\mathbf{v}_t=\mu\mathbf{v}_{t-1}-\eta\mathbf{g}_t$, $\boldsymbol\theta_{t+1}=\boldsymbol\theta_t+\mathbf{v}_t$ (Sutskever et al., 2013) by where $\eta$ sits. The two are identical for a constant learning rate ($\mathbf v=-\eta\mathbf b$) but behave differently when the learning rate changes: in PyTorch's form a learning-rate drop takes effect immediately on the whole velocity.

### Nesterov

Nesterov's accelerated gradient evaluates the gradient at the look-ahead point. PyTorch implements it in a rearranged form that only needs the gradient at the current point: with `nesterov=True` the step uses $\mathbf{g}_t+\mu\,\mathbf{b}_t$ instead of $\mathbf{b}_t$.

### Weight decay in SGD

`weight_decay=λ` adds $\lambda\boldsymbol\theta$ to the gradient before the momentum update. For SGD this is exactly L2 regularization ($\tfrac\lambda2\|\boldsymbol\theta\|^2$ added to the loss). For adaptive methods it is not (Section 8.6).

### From scratch, matched to `torch.optim.SGD`

```python
import torch
from torch import nn

class MySGD:
    """SGD with momentum, dampening, Nesterov and weight decay, PyTorch semantics."""
    def __init__(self, params, lr, momentum=0.0, dampening=0.0, nesterov=False, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.mu, self.tau, self.nesterov, self.wd = lr, momentum, dampening, nesterov, weight_decay
        self.buf = [None] * len(self.params)

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.wd:
                g = g + self.wd * p
            if self.mu:
                if self.buf[i] is None:
                    self.buf[i] = g.clone()               # first step: b_1 = g_1 (no dampening)
                else:
                    self.buf[i].mul_(self.mu).add_(g, alpha=1 - self.tau)
                g = g + self.mu * self.buf[i] if self.nesterov else self.buf[i]
            p.add_(g, alpha=-self.lr)

def make():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))

torch.manual_seed(1)
X, y = torch.randn(64, 5), torch.randn(64, 1)
for cfg in [dict(momentum=0.9), dict(momentum=0.9, nesterov=True),
            dict(momentum=0.9, dampening=0.1, weight_decay=1e-2)]:
    a, b = make(), make()
    ref = torch.optim.SGD(a.parameters(), lr=0.05, **cfg)
    mine = MySGD(b.parameters(), lr=0.05, **cfg)
    for _ in range(25):
        for model in (a, b):
            model.zero_grad()
            nn.functional.mse_loss(model(X), y).backward()
        ref.step(); mine.step()
    diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
    print(f"{cfg}: max |difference| = {diff:.1e}")
```

What you should see:

```text
{'momentum': 0.9}: max |difference| = 0.0e+00
{'momentum': 0.9, 'nesterov': True}: max |difference| = 8.9e-08
{'momentum': 0.9, 'dampening': 0.1, 'weight_decay': 0.01}: max |difference| = 6.0e-08
```

Differences at the level of $10^{-7}$ or zero are floating-point round-off (PyTorch may fuse operations differently, e.g. with its multi-tensor `foreach` kernels); the algorithms are the same.

### Momentum on an ill-conditioned problem

```python
import torch

def run(kappa, momentum, nesterov=False, steps=100):
    A = torch.diag(torch.tensor([1.0, kappa]))
    theta = torch.tensor([1.0, 1.0], requires_grad=True)
    if momentum:   # Polyak's tuning for a quadratic
        lr = 4 / (1 + kappa ** 0.5) ** 2
        mu = ((kappa ** 0.5 - 1) / (kappa ** 0.5 + 1)) ** 2
    else:
        lr, mu = 2 / (1 + kappa), 0.0
    opt = torch.optim.SGD([theta], lr=lr, momentum=mu, nesterov=nesterov)
    for _ in range(steps):
        opt.zero_grad()
        (0.5 * theta @ A @ theta).backward()
        opt.step()
    return theta.detach().norm().item()

for kappa in (10.0, 100.0, 1000.0):
    print(f"kappa {kappa:6.0f}:  GD {run(kappa, False):.2e}   heavy ball {run(kappa, True):.2e}")
```

What you should see:

```text
kappa     10:  GD 2.73e-09   heavy ball 0.00e+00
kappa    100:  GD 1.91e-01   heavy ball 3.54e-07
kappa   1000:  GD 1.16e+00   heavy ball 3.49e-01
```

Momentum uses Polyak's tuning (learning rate $4/(1+\sqrt\kappa)^2$, momentum $\big((\sqrt\kappa-1)/(\sqrt\kappa+1)\big)^2$). For $\kappa=100$, after 100 steps gradient descent is still at distance $0.19$ from the minimum while momentum is six orders of magnitude closer. For $\kappa=1000$ gradient descent has barely moved along the flat direction (from the initial distance $\sqrt2\approx1.41$ to $1.16$), whereas momentum has already reduced the error fourfold and keeps contracting at roughly $(\sqrt\kappa-1)/(\sqrt\kappa+1)\approx0.94$ per step, against $0.998$ for gradient descent: the $\sqrt\kappa$ improvement in action.

!!! warning "Momentum pitfalls"
    * With momentum, the *effective* step is about $\eta/(1-\mu)$: switching from plain SGD at $\eta$ to momentum 0.9 at the same $\eta$ multiplies the step by ten. Retune.
    * `nesterov=True` requires `momentum > 0` and `dampening = 0`; PyTorch raises otherwise.
    * Momentum buffers live in `optimizer.state`; they are lost if you rebuild the optimizer, which causes a jump in the loss curve when resuming without the optimizer's `state_dict`.

---

## 8.6 Adaptive methods: Adagrad, RMSprop, Adam and AdamW

Momentum fights ill-conditioning by averaging over time. Adaptive methods fight it by **per-coordinate scaling**: divide each gradient component by an estimate of its typical magnitude, which acts as a diagonal preconditioner.

### Adagrad and RMSprop

Adagrad (Duchi et al., 2011) accumulates squared gradients, $s_t=s_{t-1}+g_t^2$, and steps $\theta\leftarrow\theta-\eta\,g_t/(\sqrt{s_t}+\epsilon)$. Rarely updated coordinates keep a large effective rate, which is excellent for sparse features, but the step size decays forever. RMSprop (Tieleman and Hinton, 2012) replaces the sum by an exponential average $v_t=\alpha v_{t-1}+(1-\alpha)g_t^2$, so the scale adapts but does not vanish.

### Adam

Adam (Kingma and Ba, 2015) combines momentum on the gradient with RMSprop's scaling, and corrects the bias of zero-initialized averages:
$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t, & v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\hat m_t&=\frac{m_t}{1-\beta_1^t}, & \hat v_t&=\frac{v_t}{1-\beta_2^t},\\
\theta_{t}&=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\end{aligned}
$$
Why the bias correction? With $m_0=0$, $\mathbb{E}[m_t]=(1-\beta_1^t)\,\mathbb{E}[g]$ for stationary gradients, so dividing by $1-\beta_1^t$ removes the bias towards zero in the first steps. Without it, $v_t$ (with $\beta_2=0.999$) would be about 1000 times too small at $t=1$ and the first steps would be huge.

Two properties to remember. (1) The step $\hat m/\sqrt{\hat v}$ is roughly bounded by 1 in each coordinate, so $\eta$ is directly the maximum change per step of each parameter: a learning rate of $10^{-3}$ means "move each weight by at most about $10^{-3}$". (2) Adam is invariant to rescaling the loss by a constant $c>0$ (both $m$ and $\sqrt v$ scale by $c$), up to $\epsilon$. That is why `reduction="sum"` versus `"mean"` matters much less for Adam than for SGD.

### Adam with L2 versus AdamW

`torch.optim.Adam(weight_decay=λ)` adds $\lambda\theta$ to the gradient, which then gets *divided by* $\sqrt{\hat v}$: coordinates with large gradients are barely regularized. Loshchilov and Hutter (2019) showed that this is not equivalent to weight decay and proposed **AdamW**, which decouples the decay from the adaptive step:
$$
\theta_t=\theta_{t-1}-\eta\lambda\,\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$
AdamW is the default optimizer for transformers and most modern architectures. Note that PyTorch's AdamW multiplies the decay by the learning rate ($\theta\leftarrow\theta(1-\eta\lambda)$), so typical values are $\lambda\sim10^{-2}$ to $10^{-1}$, not $10^{-4}$.

### From scratch, matched to `torch.optim`

```python
import math
import torch
from torch import nn

class MyAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, decoupled=False):
        self.params = list(params)
        self.lr, (self.b1, self.b2), self.eps = lr, betas, eps
        self.wd, self.decoupled = weight_decay, decoupled
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if self.wd and self.decoupled:
                p.mul_(1 - self.lr * self.wd)                  # AdamW
            elif self.wd:
                g = g + self.wd * p                            # Adam + L2
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            denom = (v / bc2).sqrt().add_(self.eps)
            p.addcdiv_(m / bc1, denom, value=-self.lr)

class MyRMSprop:
    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8):
        self.params, self.lr, self.alpha, self.eps = list(params), lr, alpha, eps
        self.v = [torch.zeros_like(p) for p in self.params]
    @torch.no_grad()
    def step(self):
        for p, v in zip(self.params, self.v):
            v.mul_(self.alpha).addcmul_(p.grad, p.grad, value=1 - self.alpha)
            p.addcdiv_(p.grad, v.sqrt().add_(self.eps), value=-self.lr)

class MyAdagrad:
    def __init__(self, params, lr=1e-2, eps=1e-10):
        self.params, self.lr, self.eps = list(params), lr, eps
        self.s = [torch.zeros_like(p) for p in self.params]
    @torch.no_grad()
    def step(self):
        for p, s in zip(self.params, self.s):
            s.addcmul_(p.grad, p.grad)
            p.addcdiv_(p.grad, s.sqrt().add_(self.eps), value=-self.lr)

def make():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))

torch.manual_seed(1)
X, y = torch.randn(64, 5), torch.randn(64, 1)
cases = [
    ("Adam",       lambda ps: torch.optim.Adam(ps, lr=1e-2),                    lambda ps: MyAdam(ps, lr=1e-2)),
    ("Adam+L2",    lambda ps: torch.optim.Adam(ps, lr=1e-2, weight_decay=0.1),  lambda ps: MyAdam(ps, lr=1e-2, weight_decay=0.1)),
    ("AdamW",      lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.1), lambda ps: MyAdam(ps, lr=1e-2, weight_decay=0.1, decoupled=True)),
    ("RMSprop",    lambda ps: torch.optim.RMSprop(ps, lr=1e-2),                 lambda ps: MyRMSprop(ps, lr=1e-2)),
    ("Adagrad",    lambda ps: torch.optim.Adagrad(ps, lr=1e-1),                 lambda ps: MyAdagrad(ps, lr=1e-1)),
]
for name, make_ref, make_mine in cases:
    a, b = make(), make()
    ref, mine = make_ref(a.parameters()), make_mine(b.parameters())
    for _ in range(30):
        for model in (a, b):
            model.zero_grad()
            nn.functional.mse_loss(model(X), y).backward()
        ref.step(); mine.step()
    diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
    print(f"{name:8s} max |difference| after 30 steps: {diff:.1e}")
```

What you should see:

```text
Adam     max |difference| after 30 steps: 1.2e-07
Adam+L2  max |difference| after 30 steps: 1.3e-07
AdamW    max |difference| after 30 steps: 1.2e-07
RMSprop  max |difference| after 30 steps: 0.0e+00
Adagrad  max |difference| after 30 steps: 0.0e+00
```

All five agree with the library to round-off. Writing them out makes the memory cost visible: SGD with momentum stores one extra tensor per parameter, Adam and AdamW store two ($m$ and $v$), so the optimizer state of Adam is twice the model size. That is the motivation for memory-saving optimizers (Adafactor's factored second moments, 8-bit states, and sharding the state across GPUs, [Chapter 24](24-distributed-training.md)).

### Seeing the difference between L2 and decoupled decay

```python
import torch

torch.manual_seed(0)
# two coordinates: one with large gradients, one with tiny gradients
def final_weights(opt_cls, steps=300, **kw):
    w = torch.tensor([1.0, 1.0], requires_grad=True)
    opt = opt_cls([w], lr=1e-2, **kw)
    scale = torch.tensor([100.0, 0.01])
    for _ in range(steps):
        opt.zero_grad()
        g_noise = torch.randn(2) * scale              # zero-mean noisy gradients
        (w * g_noise).sum().backward()
        opt.step()
    return w.detach().numpy().round(3)

print("Adam  (L2, wd=0.5)       :", final_weights(torch.optim.Adam, weight_decay=0.5))
print("AdamW (decoupled, wd=0.5):", final_weights(torch.optim.AdamW, weight_decay=0.5))
print("expected decay factor (1 - lr*wd)^steps =", round((1 - 1e-2 * 0.5) ** 300, 3))
```

What you should see:

```text
Adam  (L2, wd=0.5)       : [1.142 0.002]
AdamW (decoupled, wd=0.5): [0.218 0.202]
expected decay factor (1 - lr*wd)^steps = 0.222
```

Here the loss carries no signal at all (zero-mean gradients), so only the regularizer should move the weights. With AdamW both coordinates decay by the same factor $(1-\eta\lambda)^{300}\approx0.22$ (plus noise). With Adam+L2 the decay term $\lambda w$ is drowned by the large gradient of the first coordinate after division by $\sqrt{\hat v}$, so that weight is barely regularized, while the second coordinate, whose gradients are tiny, is shrunk aggressively. The strength of "weight decay" thus depends on gradient scale under L2, which is the bug AdamW fixes.

### The rest of `torch.optim`

| Optimizer | Idea | When |
|---|---|---|
| `SGD(momentum, nesterov)` | heavy ball | CNNs on vision with long schedules; often best generalization when tuned |
| `Adam`, `AdamW` | momentum + RMS scaling | default for transformers, GNNs, most research code |
| `NAdam`, `RAdam` | Nesterov-Adam; rectified variance in early steps | occasionally more stable without warm-up |
| `Adamax` | infinity-norm variant of Adam | embeddings, rarely |
| `Adagrad` | accumulated scaling | sparse features, convex problems |
| `RMSprop` | RMS scaling | RL (historically), RNNs |
| `Adadelta`, `ASGD`, `Rprop` | historical / niche | full-batch (`Rprop`) |
| `SparseAdam` | lazy Adam for sparse gradients | `nn.Embedding(sparse=True)` |
| `Adafactor` | factored second moments, low memory | very large models |
| `LBFGS` | quasi-Newton with line search | small, smooth, full-batch problems (Section 8.11) |

!!! warning "Adaptive-method pitfalls"
    * `Adam(weight_decay=...)` is L2, not decoupled decay. If you want weight decay with an adaptive method, use `AdamW`.
    * `eps` matters when gradients are tiny (e.g. in mixed precision or for embeddings of rare tokens); `1e-8` is fine in float32, larger values are common in practice for stability.
    * Adam's state doubles memory; for a large model the optimizer state, not the weights, dominates.
    * Resuming without the optimizer state restarts $m$, $v$ and the bias-correction step counter, causing a spike in the loss.

---

## 8.7 Inside `torch.optim.Optimizer`

Every PyTorch optimizer subclasses `torch.optim.Optimizer`, which provides a small amount of machinery:

* `self.param_groups`: a list of dicts, each with a `"params"` list and the hyperparameters for those parameters (`lr`, `betas`, `weight_decay`, ...). Constructor keyword arguments become **defaults** for every group.
* `self.state`: a `defaultdict(dict)` keyed by the parameter *tensor*, holding per-parameter state (`momentum_buffer`, `exp_avg`, `exp_avg_sq`, `step`).
* `step(closure=None)`: the update, run under `torch.no_grad()`.
* `zero_grad(set_to_none=True)`: clears gradients of all parameters in all groups.
* `state_dict()` / `load_state_dict()`: serialization, in which parameters are replaced by integer indices (their position across groups), so a state dict is independent of tensor identities and can be loaded into a new optimizer built over a freshly constructed model with the same parameter order.
* `add_param_group(dict)`: add parameters later (e.g. when unfreezing).

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
print("defaults keys:", sorted(opt.defaults)[:6], "...")
print("groups:", len(opt.param_groups), "| params in group 0:", len(opt.param_groups[0]["params"]))
print("state before step:", len(opt.state))
model(torch.randn(8, 3)).pow(2).mean().backward()
opt.step()
p0 = opt.param_groups[0]["params"][0]
print("state keys for first weight:", sorted(opt.state[p0].keys()), "step =", opt.state[p0]["step"].item())
sd = opt.state_dict()
print("state_dict keys:", list(sd.keys()))
print("indices in state:", list(sd["state"].keys()), "| group params:", sd["param_groups"][0]["params"])
```

What you should see:

```text
defaults keys: ['amsgrad', 'betas', 'capturable', 'decoupled_weight_decay', 'differentiable', 'eps'] ...
groups: 1 | params in group 0: 4
state before step: 0
state keys for first weight: ['exp_avg', 'exp_avg_sq', 'step'] step = 1.0
state_dict keys: ['state', 'param_groups']
indices in state: [0, 1, 2, 3] | group params: [0, 1, 2, 3]
```

The serialized form refers to parameters by index $0..3$ in the order they were given; this is why you must build the optimizer over parameters in the same order when you resume, and why changing the model architecture invalidates optimizer checkpoints.

### Implementation strategies: for-loop, foreach, fused

For each parameter, a naive implementation launches several small kernels. PyTorch's optimizers have three implementations selected by flags: the single-tensor for-loop, the **foreach** implementation (default on GPU when possible) that applies each operation to a whole list of tensors with multi-tensor kernels, and **fused** kernels (`fused=True`, available for Adam, AdamW, SGD and a few others on supported devices) that do the entire update in one kernel. They compute the same mathematics; the faster ones can differ in the last bits. On CPU the default is usually the for-loop path.

### Writing a custom optimizer: Lion

Lion (Chen et al., 2023) was discovered by program search. It uses only the **sign** of an interpolation between the momentum and the current gradient, so every coordinate moves by exactly $\pm\eta$ (plus decoupled weight decay):
$$
\mathbf{u}=\mathrm{sign}(\beta_1\mathbf{m}+(1-\beta_1)\mathbf{g}),\quad\boldsymbol\theta\leftarrow\boldsymbol\theta(1-\eta\lambda)-\eta\mathbf{u},\quad\mathbf{m}\leftarrow\beta_2\mathbf{m}+(1-\beta_2)\mathbf{g}.
$$
It stores one buffer per parameter (half of Adam). Here it is as a proper `torch.optim.Optimizer`, supporting parameter groups, state dicts and closures:

```python
import torch
from torch import nn

class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if lr <= 0:
            raise ValueError(f"invalid lr {lr}")
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:                                    # lazy state initialization
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                update = (m * b1 + p.grad * (1 - b1)).sign_()
                p.mul_(1 - lr * wd).add_(update, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss

torch.manual_seed(0)
X = torch.randn(256, 10); w_true = torch.randn(10, 1); y = X @ w_true
model = nn.Linear(10, 1)
opt = Lion(model.parameters(), lr=1e-2, weight_decay=0.0)
for step in range(300):
    loss = nn.functional.mse_loss(model(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"Lion final loss {loss.item():.2e}")
print("state entries:", [list(s.keys()) for s in opt.state.values()])
print("checkpointable:", list(opt.state_dict()["state"].keys()))
```

What you should see:

```text
Lion final loss 7.94e-03
state entries: [['exp_avg'], ['exp_avg']]
checkpointable: [0, 1]
```

Because it subclasses `Optimizer`, `zero_grad`, `state_dict`, `load_state_dict`, `add_param_group` and LR schedulers all work for free. The loss stalls at a small but nonzero floor: a sign-based method moves every coordinate by $\pm\eta$ even at the optimum, so it hovers within about $\eta$ of it unless the learning rate is decayed.

!!! warning "Optimizer-internals pitfalls"
    * `step` must run under `torch.no_grad()` (use the decorator) and must create state lazily, on the parameter's device and dtype (`zeros_like`).
    * A closure is needed by optimizers that re-evaluate the loss (L-BFGS); a closure must zero gradients, compute the loss, call `backward` and return the loss.
    * Do not keep Python floats derived from tensors in `state` if you need `state_dict` to round-trip exactly; store tensors.

---

## 8.8 Parameter groups

Parameter groups let different parameters use different hyperparameters within one optimizer. Two patterns are universal.

### No weight decay on biases and normalization parameters

Weight decay pulls weights towards zero to control the norm of linear maps. Biases and the gain/shift of LayerNorm and BatchNorm do not control the capacity in that way, and decaying a normalization gain towards zero can actively hurt. The standard recipe (used in BERT, GPT and ViT training code) is: decay tensors with `ndim >= 2` (weight matrices, conv kernels, embeddings), do not decay tensors with `ndim < 2`.

```python
import torch
from torch import nn

def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

model = nn.Sequential(nn.Embedding(100, 32), nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 10))
opt = torch.optim.AdamW(param_groups(model, 0.1), lr=3e-4)
for i, g in enumerate(opt.param_groups):
    n = sum(p.numel() for p in g["params"])
    print(f"group {i}: {len(g['params'])} tensors, {n} parameters, weight_decay={g['weight_decay']}, lr={g['lr']}")
```

What you should see:

```text
group 0: 3 tensors, 5888 parameters, weight_decay=0.1, lr=0.0003
group 1: 4 tensors, 138 parameters, weight_decay=0.0, lr=0.0003
```

Hyperparameters not specified in a group (here `lr`) come from the optimizer defaults.

### Different learning rates per part of the model

Fine-tuning often uses a small learning rate for the pretrained backbone and a larger one for the new head; layer-wise learning-rate decay assigns $\eta\cdot\gamma^{L-\ell}$ to layer $\ell$. Groups also make it possible to change hyperparameters during training by writing to `param_groups` (this is all a scheduler does).

```python
import torch
from torch import nn

torch.manual_seed(0)
backbone = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
head = nn.Linear(32, 3)
opt = torch.optim.SGD([
    {"params": backbone.parameters(), "lr": 1e-3},
    {"params": head.parameters()},                 # uses the default lr below
], lr=1e-1, momentum=0.9)
print([g["lr"] for g in opt.param_groups])

for g in opt.param_groups:                         # manual decay: what schedulers do
    g["lr"] *= 0.5
print([g["lr"] for g in opt.param_groups])

extra = nn.Linear(3, 3)                            # e.g. a module unfrozen later
opt.add_param_group({"params": extra.parameters(), "lr": 1e-2})
print(len(opt.param_groups), [g["lr"] for g in opt.param_groups])
try:
    opt.add_param_group({"params": head.parameters()})
except ValueError as e:
    print("ValueError:", e)
```

What you should see:

```text
[0.001, 0.1]
[0.0005, 0.05]
3 [0.0005, 0.05, 0.01]
ValueError: some parameters appear in more than one parameter group
```

A parameter may belong to only one group; adding it twice raises.

!!! warning "Param-group pitfalls"
    * `model.parameters()` is a generator: passing the same generator to two groups gives the second group nothing.
    * When you create groups by filtering names, check that every trainable parameter landed in exactly one group: `sum(len(g["params"]) for g in opt.param_groups) == sum(p.requires_grad for p in model.parameters())`.
    * Changing `g["lr"]` directly while also using a scheduler fights the scheduler, which recomputes the learning rate from its own state at the next `step()`.

---

## 8.9 Learning-rate schedulers

The learning rate is the most important hyperparameter, and the best value changes during training: large early (fast progress, exploration), small late (settle into a minimum despite gradient noise). Schedulers in `torch.optim.lr_scheduler` set `group["lr"]` for every group each time you call `scheduler.step()`.

| Scheduler | Learning rate at step $t$ |
|---|---|
| `StepLR(step_size, gamma)` | $\eta_0\gamma^{\lfloor t/s\rfloor}$ |
| `MultiStepLR(milestones, gamma)` | multiply by $\gamma$ at each milestone |
| `ExponentialLR(gamma)` | $\eta_0\gamma^t$ |
| `CosineAnnealingLR(T_max, eta_min)` | $\eta_\text{min}+\tfrac12(\eta_0-\eta_\text{min})(1+\cos(\pi t/T_\text{max}))$ |
| `CosineAnnealingWarmRestarts(T_0, T_mult)` | cosine cycles restarting at $\eta_0$ |
| `LinearLR(start_factor, end_factor, total_iters)` | linear ramp of a multiplicative factor (warm-up) |
| `OneCycleLR(max_lr, total_steps)` | warm-up to `max_lr`, then anneal far below the start; also cycles momentum |
| `PolynomialLR`, `ConstantLR` | polynomial decay; constant factor for some steps |
| `LambdaLR(lr_lambda)` | $\eta_0\cdot f(t)$ for any Python function $f$ |
| `SequentialLR(schedulers, milestones)` | run schedulers one after another |
| `ChainedScheduler` | apply several at once (product of factors) |
| `ReduceLROnPlateau(mode, factor, patience)` | divide when a monitored metric stops improving |

### The canonical order

```python
# no-check
for epoch in range(epochs):
    for xb, yb in loader:
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()          # per-iteration schedulers (warm-up, cosine over steps, OneCycle)
    # epoch_scheduler.step()      # OR per-epoch schedulers (StepLR over epochs)
    # plateau.step(val_loss)      # ReduceLROnPlateau takes the metric
```

`optimizer.step()` comes **before** `scheduler.step()`. Calling them in the other order skips the first value of the schedule, and PyTorch warns about it. Decide once whether your schedule counts iterations or epochs, and size `T_max`, `total_iters` or `total_steps` accordingly.

### Warm-up followed by cosine decay

Transformers and large-batch training almost always use a linear warm-up: Adam's second-moment estimate is unreliable in the first steps and large early updates can destabilize training (Section 8.6; Liu et al., 2020). Compose it with `SequentialLR`, or write the whole schedule as one `LambdaLR`:

```python
import math
import torch

def lrs(make_sched, steps):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3)
    sched = make_sched(opt)
    out = []
    for _ in range(steps):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return out

total, warm = 100, 10
seq = lrs(lambda o: torch.optim.lr_scheduler.SequentialLR(o, [
        torch.optim.lr_scheduler.LinearLR(o, start_factor=0.01, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=total - warm, eta_min=1e-5)],
        milestones=[warm]), total)

def warmup_cosine(step):
    if step < warm:
        return 0.01 + 0.99 * step / warm
    prog = (step - warm) / (total - warm)
    return 1e-2 + (1 - 1e-2) * 0.5 * (1 + math.cos(math.pi * prog))   # eta_min = 1e-5 = 1e-2 * 1e-3
lam = lrs(lambda o: torch.optim.lr_scheduler.LambdaLR(o, warmup_cosine), total)

for t in (0, 5, 10, 55, 99):
    print(f"step {t:3d}: SequentialLR {seq[t]:.2e}   LambdaLR {lam[t]:.2e}")
print("max difference:", max(abs(a - b) for a, b in zip(seq, lam)))
```

What you should see:

```text
step   0: SequentialLR 1.00e-05   LambdaLR 1.00e-05
step   5: SequentialLR 5.05e-04   LambdaLR 5.05e-04
step  10: SequentialLR 1.00e-03   LambdaLR 1.00e-03
step  55: SequentialLR 5.05e-04   LambdaLR 5.05e-04
step  99: SequentialLR 1.03e-05   LambdaLR 1.03e-05
max difference: 5.421010862427522e-19
```

The two constructions coincide (up to round-off accumulated by the recursive form of the built-in schedulers). `LambdaLR` is often clearer, easier to test and trivially checkpointable; the built-in composition reads better in configuration files.

### `OneCycleLR` and `ReduceLROnPlateau`

```python
import torch

p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.0, total_steps=20)
trace = []
for _ in range(20):
    trace.append((opt.param_groups[0]["lr"], opt.param_groups[0]["momentum"]))
    opt.step(); sched.step()
print("OneCycle lr      :", [round(a, 3) for a, _ in trace[::4]])
print("OneCycle momentum:", [round(b, 3) for _, b in trace[::4]])

opt2 = torch.optim.SGD([p], lr=0.1)
plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, mode="min", factor=0.5, patience=2)
val_losses = [1.0, 0.8, 0.79, 0.79, 0.80, 0.81, 0.70, 0.71, 0.72, 0.73]
for epoch, vl in enumerate(val_losses):
    plateau.step(vl)
    print(f"epoch {epoch}: val {vl:.2f} -> lr {opt2.param_groups[0]['lr']:.3f}")
```

What you should see:

```text
OneCycle lr      : [0.04, 0.908, 0.891, 0.5, 0.109]
OneCycle momentum: [0.95, 0.86, 0.861, 0.9, 0.939]
epoch 0: val 1.00 -> lr 0.100
epoch 1: val 0.80 -> lr 0.100
epoch 2: val 0.79 -> lr 0.100
epoch 3: val 0.79 -> lr 0.100
epoch 4: val 0.80 -> lr 0.100
epoch 5: val 0.81 -> lr 0.050
epoch 6: val 0.70 -> lr 0.050
epoch 7: val 0.71 -> lr 0.050
epoch 8: val 0.72 -> lr 0.050
epoch 9: val 0.73 -> lr 0.025
```

`OneCycleLR` starts at `max_lr/25`, rises to `max_lr` over the first 30 % of the steps while momentum falls from 0.95 to 0.85, then anneals to `max_lr/(25*1e4)` while momentum returns to 0.95 (Smith and Topin, 2019). `ReduceLROnPlateau` halves the learning rate after the metric has failed to improve for more than `patience` epochs (by its default relative threshold of $10^{-4}$), then waits again.

### Checkpointing schedulers

Schedulers have `state_dict()`/`load_state_dict()`. Save and restore them together with the model and the optimizer, or a resumed run restarts its warm-up. `scheduler.get_last_lr()` returns the list of current learning rates (one per group), convenient for logging.

!!! warning "Scheduler pitfalls"
    * Calling `scheduler.step()` before `optimizer.step()` (or forgetting `optimizer.step()` in the first iteration because of a skipped batch) shifts the schedule.
    * Mixing per-epoch and per-iteration semantics: `CosineAnnealingLR(T_max=epochs)` stepped every iteration reaches the minimum after `epochs` iterations and then *rises again*, because cosine annealing is periodic beyond `T_max`.
    * Creating a scheduler sets `initial_lr` in each group from the current `lr`. Building two schedulers on the same optimizer without `SequentialLR`/`ChainedScheduler` leads to surprising products of factors.

---

## 8.10 Gradient clipping

### Clipping by global norm

`torch.nn.utils.clip_grad_norm_(parameters, max_norm)` computes the total norm of all gradients concatenated, $\|\mathbf g\|=\big(\sum_i\|\mathbf g_i\|_2^2\big)^{1/2}$, and if it exceeds `max_norm` rescales *every* gradient by `max_norm / (total_norm + 1e-6)`. The direction of the full gradient is preserved; only its length is capped. The function returns the total norm **before** clipping, which is one of the most useful quantities to log during training: spikes in the gradient norm announce instabilities before the loss does.

`clip_grad_value_(parameters, clip_value)` clamps each component to $[-c,c]$, which changes the direction; it is rarely preferable.

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
loss = model(torch.randn(16, 4) * 50).pow(2).mean() * 100      # deliberately huge gradients
loss.backward()
grads_before = [p.grad.clone() for p in model.parameters()]
manual_norm = torch.sqrt(sum(g.pow(2).sum() for g in grads_before))
total = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
after = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()))
print(f"returned norm {total.item():.3f}  manual {manual_norm.item():.3f}  norm after {after.item():.6f}")
cos = torch.nn.functional.cosine_similarity(torch.cat([g.flatten() for g in grads_before]),
                                            torch.cat([p.grad.flatten() for p in model.parameters()]), dim=0)
print(f"direction preserved: cosine = {cos.item():.6f}")

for p, g in zip(model.parameters(), grads_before):
    p.grad = g.clone()
nn.utils.clip_grad_value_(model.parameters(), clip_value=0.1)
print("max |component| after value clipping:", max(p.grad.abs().max().item() for p in model.parameters()))
```

What you should see:

```text
returned norm 136.954  manual 136.954  norm after 1.000000
direction preserved: cosine = 1.000000
max |component| after value clipping: 0.10000000149011612
```

### When clipping helps, and when it hides a bug

Clipping is standard for recurrent networks (exploding gradients through time, [Chapter 14](14-rnns.md)), transformers (a `max_norm` of 1.0 is the common default), reinforcement learning and GANs. It turns rare catastrophic steps into ordinary ones. It does not fix a learning rate that is simply too large (every step gets clipped, which silently turns your optimizer into normalized gradient descent), a loss with a bug (NaNs), or bad data. Log the returned norm: if it is above `max_norm` most of the time, clipping is doing the optimizer's job and you should lower the learning rate. Use `error_if_nonfinite=True` to fail loudly on NaN or infinite gradients ([Chapter 12](12-debugging-profiling.md)).

```python
import torch
from torch import nn

w = nn.Parameter(torch.ones(3))
w.grad = torch.tensor([1.0, float("nan"), 2.0])
try:
    nn.utils.clip_grad_norm_([w], max_norm=1.0, error_if_nonfinite=True)
except RuntimeError as e:
    print("RuntimeError:", str(e)[:80])
```

What you should see:

```text
RuntimeError: The total norm of order 2.0 for gradients from `parameters` is non-finite, so it
```

!!! warning "Clipping pitfalls"
    * Clip **after** `backward()` and **before** `optimizer.step()`.
    * With mixed precision and a `GradScaler`, call `scaler.unscale_(optimizer)` before clipping, otherwise you clip scaled gradients ([Chapter 23](23-performance.md)).
    * With gradient accumulation, clip once, after the last micro-batch.
    * In distributed training, the global norm must include all shards; FSDP provides its own `clip_grad_norm_` ([Chapter 24](24-distributed-training.md)).

---

## 8.11 L-BFGS and closures for scientific fitting

Many scientific problems are small, smooth and deterministic: fitting a handful of physical parameters to a measured curve, solving a small inverse problem, training a tiny PINN on a fixed set of collocation points ([Chapter 27](27-physics-informed-operators.md)). There, second-order information pays off. L-BFGS builds an approximation of the inverse Hessian from the last `history_size` gradient differences and, with `line_search_fn="strong_wolfe"`, chooses step sizes that guarantee sufficient decrease. It needs to evaluate the loss several times per step, so `step` takes a **closure**.

As an example we fit a damped oscillator $x(t)=A\,e^{-\gamma t}\cos(\omega t+\phi)$ to noisy data:

```python
import torch

torch.manual_seed(0)
t = torch.linspace(0, 10, 200, dtype=torch.float64)
true = dict(A=1.5, gamma=0.3, omega=2.0, phi=0.4)
x_obs = true["A"] * torch.exp(-true["gamma"] * t) * torch.cos(true["omega"] * t + true["phi"])
x_obs = x_obs + 0.02 * torch.randn_like(t)

def fit(optimizer_name):
    params = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
              for k, v in dict(A=1.0, gamma=0.1, omega=1.8, phi=0.0).items()}
    def model():
        return params["A"] * torch.exp(-params["gamma"] * t) * torch.cos(params["omega"] * t + params["phi"])
    if optimizer_name == "lbfgs":
        opt = torch.optim.LBFGS(params.values(), lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
        n_eval = [0]
        def closure():
            opt.zero_grad()
            loss = (model() - x_obs).pow(2).mean()
            loss.backward()
            n_eval[0] += 1
            return loss
        opt.step(closure)
        evals = n_eval[0]
    else:
        opt = torch.optim.Adam(params.values(), lr=0.02)
        for evals in range(1, 1001):
            loss = (model() - x_obs).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    loss = (model() - x_obs).pow(2).mean().item()
    return {k: round(v.item(), 3) for k, v in params.items()}, loss, evals

for name in ("lbfgs", "adam"):
    p, loss, evals = fit(name)
    print(f"{name:5s} loss {loss:.2e} after {evals:4d} loss evaluations: {p}")
print("true:", true)
```

What you should see:

```text
lbfgs loss 3.84e-04 after   21 loss evaluations: {'A': 1.49, 'gamma': 0.296, 'omega': 1.998, 'phi': 0.402}
adam  loss 3.84e-04 after 1000 loss evaluations: {'A': 1.49, 'gamma': 0.296, 'omega': 1.998, 'phi': 0.403}
true: {'A': 1.5, 'gamma': 0.3, 'omega': 2.0, 'phi': 0.4}
```

Both runs end at the noise floor (the noise variance is $0.02^2=4\times10^{-4}$, and the residual $3.84\times10^{-4}$ is slightly below it because four parameters absorb a little of the noise) with essentially the same parameters, but L-BFGS needs 21 loss evaluations where Adam used 1000, and Adam's learning rate had to be chosen by hand. The flip side: L-BFGS is a full-batch method; with minibatch noise its curvature pairs are inconsistent and it performs poorly, which is why deep networks on large data use first-order methods.

!!! warning "L-BFGS pitfalls"
    * The closure must call `zero_grad()` itself, compute the loss, call `backward()` and return the loss.
    * Use `float64` for small scientific fits: the line search and curvature updates are sensitive to round-off.
    * L-BFGS supports a single parameter group, and it stores `history_size` pairs of full-size vectors (memory $\propto2\times\text{history}\times\text{params}$).
    * Oscillatory fits like this one have many local minima (for example $\omega$ off by a multiple); start from a reasonable initial guess.

---

## 8.12 Worked examples

### Worked example 1 — An optimizer race on the Rosenbrock valley

The Rosenbrock function $f(x,y)=(1-x)^2+100(y-x^2)^2$ has its minimum at $(1,1)$ at the bottom of a curved, narrow valley: a standard test for ill-conditioning. We start at $(-1.5,2)$ and give each optimizer 2000 steps (L-BFGS a budget of function evaluations).

```python
import torch

def rosen(p):
    x, y = p[0], p[1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def race(make_opt, steps=2000):
    p = torch.tensor([-1.5, 2.0], dtype=torch.float64, requires_grad=True)
    opt = make_opt([p])
    if isinstance(opt, torch.optim.LBFGS):
        def closure():
            opt.zero_grad(); loss = rosen(p); loss.backward(); return loss
        opt.step(closure)
    else:
        for _ in range(steps):
            opt.zero_grad(); rosen(p).backward(); opt.step()
    return p.detach(), rosen(p).item()

contenders = {
    "SGD lr=1e-4":            lambda ps: torch.optim.SGD(ps, lr=1e-4),
    "SGD+momentum 0.9":       lambda ps: torch.optim.SGD(ps, lr=1e-4, momentum=0.9),
    "Nesterov 0.9":           lambda ps: torch.optim.SGD(ps, lr=1e-4, momentum=0.9, nesterov=True),
    "RMSprop lr=1e-3":        lambda ps: torch.optim.RMSprop(ps, lr=1e-3),
    "Adam lr=1e-2":           lambda ps: torch.optim.Adam(ps, lr=1e-2),
    "LBFGS (max_iter=200)":   lambda ps: torch.optim.LBFGS(ps, lr=1, max_iter=200, line_search_fn="strong_wolfe"),
}
for name, mk in contenders.items():
    p, f = race(mk)
    print(f"{name:22s} -> ({p[0]:.4f}, {p[1]:.4f})  f = {f:.2e}")
```

What you should see:

```text
SGD lr=1e-4            -> (-1.3091, 1.7215)  f = 5.34e+00
SGD+momentum 0.9       -> (0.5603, 0.3117)  f = 1.94e-01
Nesterov 0.9           -> (0.5582, 0.3094)  f = 1.96e-01
RMSprop lr=1e-3        -> (-0.5573, 0.3238)  f = 2.44e+00
Adam lr=1e-2           -> (0.9124, 0.8323)  f = 7.67e-03
LBFGS (max_iter=200)   -> (1.0000, 1.0000)  f = 1.88e-10
```

Plain SGD with a learning rate small enough not to diverge in the steep direction ($\lambda_\text{max}$ of the Hessian is about 1000 near the start) crawls along the valley. Momentum and Nesterov cover far more ground with the same learning rate. RMSprop at this learning rate makes its way around the bend of the valley only slowly (its per-coordinate steps of size about $\eta$ zig-zag across the valley floor). Adam reaches the vicinity of the minimum, and L-BFGS solves the problem essentially to machine precision with a fraction of the work. Different problems rank optimizers differently, but this pattern (curvature information helps; per-coordinate scaling helps; plain SGD needs a schedule) is typical. The lesson is not "always use X": benchmark on *your* problem, with tuned learning rates for each method.

### Worked example 2 — A complete modern training recipe

Two-spiral classification with an MLP, using every tool of this chapter: cross-entropy with label smoothing, AdamW with no-decay groups, linear warm-up plus cosine decay, gradient clipping with norm logging, and the correct call order.

```python
import math
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
n = 400
t = torch.rand(n) * 3 * math.pi
spiral = torch.stack([t * torch.cos(t), t * torch.sin(t)], 1) / 10
X = torch.cat([spiral, -spiral]) + 0.03 * torch.randn(2 * n, 2)
y = torch.cat([torch.zeros(n), torch.ones(n)]).long()
perm = torch.randperm(2 * n); X, y = X[perm], y[perm]
Xtr, ytr, Xva, yva = X[:600], y[:600], X[600:], y[600:]

model = nn.Sequential(nn.Linear(2, 64), nn.LayerNorm(64), nn.GELU(),
                      nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))
decay = [p for p in model.parameters() if p.ndim >= 2]
no_decay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                         {"params": no_decay, "weight_decay": 0.0}], lr=1e-2)
steps, warm, bs = 600, 30, 64
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))

norms = []
for step in range(steps):
    model.train()
    idx = torch.randint(0, len(Xtr), (bs,))
    loss = F.cross_entropy(model(Xtr[idx]), ytr[idx], label_smoothing=0.05)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norms.append(nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())
    opt.step()
    sched.step()
    if step % 150 == 0 or step == steps - 1:
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
        print(f"step {step:3d}  lr {sched.get_last_lr()[0]:.2e}  loss {loss.item():.3f}  "
              f"grad-norm {norms[-1]:.2f}  val acc {acc:.3f}")
print(f"fraction of steps clipped: {sum(g > 1.0 for g in norms) / len(norms):.2f}")
```

What you should see:

```text
step   0  lr 6.67e-04  loss 0.693  grad-norm 0.11  val acc 0.505
step 150  lr 8.93e-03  loss 0.173  grad-norm 0.39  val acc 0.970
step 300  lr 5.39e-03  loss 0.149  grad-norm 0.28  val acc 0.985
step 450  lr 1.59e-03  loss 0.169  grad-norm 0.50  val acc 0.990
step 599  lr 0.00e+00  loss 0.126  grad-norm 0.11  val acc 0.990
fraction of steps clipped: 0.00
```

The validation accuracy climbs to nearly 1 on this nonlinear problem. Note the floor of the training loss: with label smoothing $0.05$ the optimal loss is not zero but the entropy of the smoothed target (about $0.12$ nats for two classes), which is a useful sanity check. The fraction of clipped steps tells you whether `max_norm` is a safety net (rarely active, as here, where it never fired) or a hidden learning-rate cap (often active).

### Worked example 3 — A learning-rate range test from scratch

The learning-rate range test (Smith, 2017) runs a short training with an exponentially increasing learning rate and records the loss. The loss first stays flat (too small), then falls fastest, then explodes. A good maximum learning rate is roughly an order of magnitude below the point of explosion. Implementing it needs only `LambdaLR` (or direct writes to `param_groups`) and a copy of the initial weights to restore afterwards.

```python
import copy
import math
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.randn(2000, 20)
w = torch.randn(20, 5)
y = (X @ w + 0.5 * torch.randn(2000, 5)).argmax(1)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 5))
init_state = copy.deepcopy(model.state_dict())

lr_min, lr_max, n_steps = 1e-5, 10.0, 120
opt = torch.optim.SGD(model.parameters(), lr=lr_min, momentum=0.9)
gamma = (lr_max / lr_min) ** (1 / (n_steps - 1))
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
lrs, losses, smooth = [], [], None
for step in range(n_steps):
    idx = torch.randint(0, 2000, (64,))
    loss = F.cross_entropy(model(X[idx]), y[idx])
    smooth = loss.item() if smooth is None else 0.9 * smooth + 0.1 * loss.item()
    lrs.append(opt.param_groups[0]["lr"]); losses.append(smooth)
    if not math.isfinite(smooth) or smooth > 4 * min(losses):
        break                                          # diverged: stop the sweep
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()

best = min(range(len(losses)), key=losses.__getitem__)
print(f"sweep stopped at lr {lrs[-1]:.2e} after {len(lrs)} steps")
print(f"lowest smoothed loss {losses[best]:.3f} at lr {lrs[best]:.2e}")
print(f"suggested max lr ~ {lrs[best] / 10:.1e}")
for i in range(0, len(lrs), 20):
    print(f"  lr {lrs[i]:.1e}  loss {losses[i]:.3f}")
model.load_state_dict(init_state)                      # restore before real training
```

What you should see:

```text
sweep stopped at lr 2.48e+00 after 108 steps
lowest smoothed loss 0.611 at lr 4.89e-01
suggested max lr ~ 4.9e-02
  lr 1.0e-05  loss 1.605
  lr 1.0e-04  loss 1.609
  lr 1.0e-03  loss 1.585
  lr 1.1e-02  loss 1.523
  lr 1.1e-01  loss 1.097
  lr 1.1e+00  loss 0.887
```

The table shows the three regimes. Use the suggestion as the peak of a one-cycle or warm-up-cosine schedule. Restoring `init_state` matters: the sweep itself has wrecked the weights.

---

## 8.13 Exercises with full solutions

**Exercise 8.1 ★ — Cross-entropy by hand.** For logits $\mathbf z=(2,1,0)$ and target class 0, compute the softmax probabilities and the cross-entropy by hand to four decimals, then check with `F.cross_entropy`.

<details markdown="1"><summary>Solution</summary>

$e^2=7.3891$, $e^1=2.7183$, $e^0=1$, sum $11.1073$. Probabilities $0.6652, 0.2447, 0.0900$. Loss $-\log0.6652=0.4076$. Equivalently $-z_0+\log\sum e^{z_j}=-2+\log 11.1073=-2+2.4076=0.4076$.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([[2.0, 1.0, 0.0]])
print(torch.softmax(z, 1).numpy().round(4))
print(round(F.cross_entropy(z, torch.tensor([0])).item(), 4))
```

```text
[[0.6652 0.2447 0.09  ]]
0.4076
```

</details>

**Exercise 8.2 ★ — The softmax-cross-entropy gradient.** Derive $\partial\,\mathrm{CE}/\partial z_k=p_k-\mathbb{1}[k=c]$ and verify it with autograd for a random batch with `reduction="sum"`.

<details markdown="1"><summary>Solution</summary>

$\mathrm{CE}=-z_c+\log\sum_je^{z_j}$. The derivative of the first term with respect to $z_k$ is $-\mathbb{1}[k=c]$. The derivative of the log-sum-exp is $e^{z_k}/\sum_je^{z_j}=p_k$. Adding: $p_k-\mathbb{1}[k=c]$. With `reduction="sum"`, each row's gradient is exactly this (with `"mean"` it is divided by $N$).

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
z = torch.randn(6, 4, requires_grad=True)
c = torch.randint(0, 4, (6,))
F.cross_entropy(z, c, reduction="sum").backward()
analytic = torch.softmax(z.detach(), 1) - F.one_hot(c, 4).float()
print("match:", torch.allclose(z.grad, analytic, atol=1e-6))
print("rows sum to zero:", torch.allclose(z.grad.sum(1), torch.zeros(6), atol=1e-6))
```

```text
match: True
rows sum to zero: True
```

Each row of the gradient sums to zero because probabilities sum to one and the one-hot vector sums to one: adding a constant to all logits does not change the softmax, so the gradient has no component along $(1,\dots,1)$.

</details>

**Exercise 8.3 ★ — The broadcasting bug.** A regression model outputs shape `(N, 1)` and the target has shape `(N,)`. Show that `F.mse_loss` gives a wrong value, explain the shape of the hidden intermediate, and fix it.

<details markdown="1"><summary>Solution</summary>

```python
import warnings
import torch
import torch.nn.functional as F

pred = torch.tensor([[1.0], [2.0], [3.0]])            # (3, 1)
target = torch.tensor([1.0, 2.0, 3.0])                # (3,)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    wrong = F.mse_loss(pred, target)
    print("warned:", len(w) > 0)
print("wrong :", wrong.item())
print("hidden intermediate shape:", (pred - target).shape)
print("right :", F.mse_loss(pred.squeeze(1), target).item())
```

```text
warned: True
wrong : 1.3333333730697632
hidden intermediate shape: torch.Size([3, 3])
right : 0.0
```

`pred - target` broadcasts `(3, 1)` against `(3,)` into `(3, 3)`: every prediction is compared with every target. The mean of $(i-j)^2$ over $i,j\in\{1,2,3\}$ is $12/9=1.3333$, even though the predictions are perfect. `squeeze(1)` (or `target.unsqueeze(1)`) fixes it.

</details>

**Exercise 8.4 ★ — Stable BCE with logits.** Implement `bce_logits(z, y)` using the identity $\max(z,0)-zy+\log(1+e^{-|z|})$ and compare with the naive formula and with PyTorch for $z\in\{-100,-10,0,10,100\}$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

def bce_logits(z, y):
    return torch.clamp(z, min=0) - z * y + torch.log1p(torch.exp(-z.abs()))

def bce_naive(z, y):
    p = torch.sigmoid(z)
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p))

z = torch.tensor([-100.0, -10.0, 0.0, 10.0, 100.0])
y = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
print("stable :", bce_logits(z, y).tolist())
print("naive  :", bce_naive(z, y).tolist())
print("pytorch:", F.binary_cross_entropy_with_logits(z, y, reduction="none").tolist())
```

```text
stable : [100.0, 10.000045776367188, 0.6931471824645996, 10.000045776367188, 100.0]
naive  : [inf, 10.000045776367188, 0.6931471824645996, 9.99958610534668, inf]
pytorch: [100.0, 10.000045776367188, 0.6931471824645996, 10.000045776367188, 100.0]
```

Derivation: $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))=\log(1+e^{z})-zy$, and $\log(1+e^z)=\max(z,0)+\log(1+e^{-|z|})$, which never exponentiates a large positive number. The naive formula returns `inf` for confidently wrong predictions in float32, while the stable one returns the correct value 100.

</details>

**Exercise 8.5 ★★ — Label smoothing with padding, from scratch.** Implement `smoothed_ce(logits, target, eps, ignore_index)` for logits `(N, C)` that matches `F.cross_entropy(..., label_smoothing=eps, ignore_index=...)`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

def smoothed_ce(logits, target, eps=0.1, ignore_index=-100):
    keep = target != ignore_index
    logits, target = logits[keep], target[keep]
    logp = F.log_softmax(logits, dim=1)
    C = logits.shape[1]
    nll = -logp.gather(1, target[:, None]).squeeze(1)       # -log p_target
    uniform = -logp.mean(dim=1)                              # -(1/C) sum_k log p_k
    return ((1 - eps) * nll + eps * uniform).mean()

torch.manual_seed(0)
logits = torch.randn(10, 6)
target = torch.randint(0, 6, (10,)); target[[2, 7]] = -100
ours = smoothed_ce(logits, target, eps=0.2)
ref = F.cross_entropy(logits, target, label_smoothing=0.2, ignore_index=-100)
print(round(ours.item(), 6), round(ref.item(), 6))
```

```text
1.934544 1.934544
```

The smoothed target puts mass $1-\varepsilon+\varepsilon/C$ on the true class and $\varepsilon/C$ elsewhere; its cross-entropy decomposes into $(1-\varepsilon)\cdot\mathrm{NLL}+\varepsilon\cdot(-\tfrac1C\sum_k\log p_k)$. Ignored positions are dropped before averaging, matching PyTorch's denominator.

</details>

**Exercise 8.6 ★★ — Where the learning rate sits in momentum.** Implement the "physics" momentum $v\leftarrow\mu v-\eta g$, $\theta\leftarrow\theta+v$ and PyTorch's form. Show they coincide for a constant learning rate, and differ right after the learning rate is divided by 10 mid-run.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def run(form, lrs, mu=0.9):
    theta, state = torch.tensor(5.0), torch.tensor(0.0)
    path = []
    for t, lr in enumerate(lrs):
        g = 2 * theta                                   # gradient of theta^2
        if form == "pytorch":
            state = g if t == 0 else mu * state + g     # buffer b
            theta = theta - lr * state
        else:
            state = mu * state - lr * g                 # velocity v
            theta = theta + state
        path.append(round(theta.item(), 4))
    return path

const = [0.05] * 6
print("constant lr  pytorch:", run("pytorch", const))
print("constant lr  physics:", run("physics", const))
drop = [0.05] * 3 + [0.005] * 3
print("lr drop      pytorch:", run("pytorch", drop))
print("lr drop      physics:", run("physics", drop))
```

```text
constant lr  pytorch: [4.5, 3.6, 2.43, 1.134, -0.1458, -1.283]
constant lr  physics: [4.5, 3.6, 2.43, 1.134, -0.1458, -1.283]
lr drop      pytorch: [4.5, 3.6, 2.43, 2.3004, 2.1608, 2.0135]
lr drop      physics: [4.5, 3.6, 2.43, 1.3527, 0.3696, -0.5189]
```

With constant $\eta$, $v=-\eta b$ and the trajectories are identical. After the drop, PyTorch's form scales the *whole* accumulated buffer by the new $\eta$ immediately, so the step shrinks tenfold at once; the physics form keeps the old velocity, which decays only at rate $\mu$, so it keeps moving fast for several steps.

</details>

**Exercise 8.7 ★★ — AMSGrad.** AMSGrad (Reddi et al., 2018) replaces $\hat v_t$ by the running maximum of $v_t$ so that the effective learning rate never increases. Extend the `MyAdam` update with `amsgrad=True` and match `torch.optim.Adam(amsgrad=True)`. (Read the semantics carefully: PyTorch keeps the maximum of the *uncorrected* $v_t$ and divides by $1-\beta_2^t$ afterwards.)

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

class MyAMSGrad:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params); self.lr, (self.b1, self.b2), self.eps = lr, betas, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.vmax = [torch.zeros_like(p) for p in self.params]
        self.t = 0
    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v, vmax in zip(self.params, self.m, self.v, self.vmax):
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            torch.maximum(vmax, v, out=vmax)
            denom = (vmax / bc2).sqrt().add_(self.eps)
            p.addcdiv_(m / bc1, denom, value=-self.lr)

def make():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))

torch.manual_seed(1)
X, y = torch.randn(32, 4), torch.randn(32, 1)
a, b = make(), make()
ref, mine = torch.optim.Adam(a.parameters(), lr=0.05, amsgrad=True), MyAMSGrad(b.parameters(), lr=0.05)
for _ in range(40):
    for model in (a, b):
        model.zero_grad(); nn.functional.mse_loss(model(X), y).backward()
    ref.step(); mine.step()
print("max |diff|:", max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters())))
```

```text
max |diff|: 4.76837158203125e-07
```

The only change relative to Adam is the `torch.maximum(..., out=vmax)` line and using `vmax` in the denominator.

</details>

**Exercise 8.8 ★★ — The Noam schedule.** The original transformer used $\eta(t)=d^{-1/2}\min(t^{-1/2},\,t\cdot w^{-3/2})$ with $t$ counted from 1. Implement it with `LambdaLR` (base lr 1) for $d=512$, $w=4000$, and verify that the peak is at $t=w$ with value $d^{-1/2}w^{-1/2}$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

d, w = 512, 4000
def noam(step):                      # LambdaLR passes step = 0, 1, 2, ...
    t = step + 1
    return d ** -0.5 * min(t ** -0.5, t * w ** -1.5)

p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([p], lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, noam)
lrs = []
for _ in range(12000):
    lrs.append(opt.param_groups[0]["lr"])
    opt.step(); sched.step()
peak = max(range(len(lrs)), key=lrs.__getitem__)
print("peak at t =", peak + 1, " value", f"{lrs[peak]:.3e}", " theory", f"{(d * w) ** -0.5:.3e}")
print("lr at t=1, 1000, 12000:", [f"{lrs[i]:.2e}" for i in (0, 999, 11999)])
```

```text
peak at t = 4000  value 6.988e-04  theory 6.988e-04
lr at t=1, 1000, 12000: ['1.75e-07', '1.75e-04', '4.03e-04']
```

Before $w$ the second term is smaller (linear warm-up); after $w$ the first (inverse square root decay). They are equal at $t=w$. The `+1` converts LambdaLR's 0-based count to the paper's 1-based one, avoiding $0^{-1/2}$.

</details>

**Exercise 8.9 ★★ — Layer-wise learning-rate decay.** For a model made of an embedding, four blocks (`Linear(32, 32)`) and a head, give the head lr $\eta=10^{-3}$, block $\ell$ (1 to 4) lr $\eta\cdot0.8^{5-\ell}$ and the embedding $\eta\cdot0.8^5$. Build the param groups and print the learning rates.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

model = nn.ModuleDict({
    "emb": nn.Embedding(100, 32),
    "blocks": nn.ModuleList(nn.Linear(32, 32) for _ in range(4)),
    "head": nn.Linear(32, 5),
})
base, decay = 1e-3, 0.8
groups = [{"params": model["emb"].parameters(), "lr": base * decay ** 5, "name": "emb"}]
for l, blk in enumerate(model["blocks"], start=1):
    groups.append({"params": blk.parameters(), "lr": base * decay ** (5 - l), "name": f"block{l}"})
groups.append({"params": model["head"].parameters(), "lr": base, "name": "head"})
opt = torch.optim.AdamW(groups, weight_decay=0.01)
for g in opt.param_groups:
    print(f"{g['name']:7s} lr {g['lr']:.3e}  tensors {len(g['params'])}")
total = sum(len(g["params"]) for g in opt.param_groups)
print("all parameters covered:", total == len(list(model.parameters())))
```

```text
emb     lr 3.277e-04  tensors 1
block1  lr 4.096e-04  tensors 2
block2  lr 5.120e-04  tensors 2
block3  lr 6.400e-04  tensors 2
block4  lr 8.000e-04  tensors 2
head    lr 1.000e-03  tensors 2
all parameters covered: True
```

Extra keys such as `"name"` are allowed in a param group and are preserved, which makes logging and debugging easier. The final check guards against forgetting a module.

</details>

**Exercise 8.10 ★★ — Exact resumption.** Train a small model with AdamW and a cosine schedule for 40 steps in one go. Then train a fresh copy for 20 steps, save model, optimizer and scheduler `state_dict`s to an in-memory buffer, rebuild everything from scratch, load the states, train 20 more steps, and check that the final weights are identical.

<details markdown="1"><summary>Solution</summary>

```python
import io
import torch
from torch import nn

def build():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    return model, opt, sched

g = torch.Generator().manual_seed(123)
data = [(torch.randn(8, 3, generator=g), torch.randn(8, 1, generator=g)) for _ in range(40)]

def train(model, opt, sched, batches):
    for xb, yb in batches:
        loss = nn.functional.mse_loss(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

m1, o1, s1 = build(); train(m1, o1, s1, data)                     # uninterrupted

m2, o2, s2 = build(); train(m2, o2, s2, data[:20])
buf = io.BytesIO()
torch.save({"model": m2.state_dict(), "opt": o2.state_dict(), "sched": s2.state_dict()}, buf)
buf.seek(0)
m3, o3, s3 = build()                                               # "new process"
ck = torch.load(buf, weights_only=True)
m3.load_state_dict(ck["model"]); o3.load_state_dict(ck["opt"]); s3.load_state_dict(ck["sched"])
train(m3, o3, s3, data[20:])
print("identical:", all(torch.equal(a, b) for a, b in zip(m1.parameters(), m3.parameters())))
print("lr after resume matches:", s1.get_last_lr() == s3.get_last_lr())
```

```text
identical: True
lr after resume matches: True
```

All three states are needed: without the optimizer's state Adam's moments restart; without the scheduler's state the cosine restarts at the maximum. The data order is also part of the state (here fixed by a generator); [Chapter 10](10-training-loop.md) adds RNG states and data-loader position.

</details>

**Exercise 8.11 ★★★ — `clip_grad_norm_` from scratch.** Implement `my_clip_grad_norm_(params, max_norm, norm_type=2.0)` supporting `norm_type=inf`, returning the total norm before clipping, and match PyTorch on gradients of mixed scale.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

def my_clip_grad_norm_(params, max_norm, norm_type=2.0, eps=1e-6):
    grads = [p.grad for p in params if p.grad is not None]
    if norm_type == math.inf:
        total = max(g.abs().max() for g in grads)
    else:
        total = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g, norm_type) for g in grads]), norm_type)
    coef = max_norm / (total + eps)
    if coef < 1:
        for g in grads:
            g.mul_(coef)
    return total

torch.manual_seed(0)
for norm_type in (2.0, 1.0, math.inf):
    ps1 = [torch.nn.Parameter(torch.zeros(s)) for s in [(5, 3), (7,), (2, 2, 2)]]
    ps2 = [torch.nn.Parameter(torch.zeros(s)) for s in [(5, 3), (7,), (2, 2, 2)]]
    for a, b, scale in zip(ps1, ps2, (10.0, 0.1, 3.0)):
        g = torch.randn_like(a) * scale
        a.grad, b.grad = g.clone(), g.clone()
    t1 = torch.nn.utils.clip_grad_norm_(ps1, 2.0, norm_type=norm_type)
    t2 = my_clip_grad_norm_(ps2, 2.0, norm_type=norm_type)
    same = all(torch.allclose(a.grad, b.grad) for a, b in zip(ps1, ps2))
    print(f"norm_type {norm_type}: total {t1.item():.4f} vs {t2.item():.4f}, clipped grads equal: {same}")
```

```text
norm_type 2.0: total 40.2789 vs 40.2789, clipped grads equal: True
norm_type 1.0: total 126.8756 vs 126.8756, clipped grads equal: True
norm_type inf: total 31.1104 vs 31.1104, clipped grads equal: True
```

The norm of the per-tensor norms equals the norm of the concatenation (for $p$-norms, $\|(\|g_1\|_p,\dots)\|_p=\|g\|_p$), which is how PyTorch avoids concatenating huge tensors. Clipping only scales down: when the total is below `max_norm`, gradients are untouched.

</details>

**Exercise 8.12 ★★★ — Sharpness-Aware Minimization as a closure-based optimizer.** SAM (Foret et al., 2021) first moves to $\boldsymbol\theta+\rho\,\mathbf g/\|\mathbf g\|$ (the approximate worst point in a ball of radius $\rho$), computes the gradient there, returns to $\boldsymbol\theta$ and applies a base optimizer step with that gradient. Implement `SAM(params, base_optimizer_cls, rho, **kw)` as a `torch.optim.Optimizer` that takes a closure, and train a small regression with it.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer_cls, rho=0.05, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base = base_optimizer_cls(self.param_groups, **kwargs)   # shares the groups

    @torch.no_grad()
    def step(self, closure):
        with torch.enable_grad():
            loss = closure()                                            # grads at theta
        grads = [p.grad for g in self.param_groups for p in g["params"] if p.grad is not None]
        gnorm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
        for group in self.param_groups:
            scale = group["rho"] / (gnorm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e = p.grad * scale
                self.state[p]["e"] = e
                p.add_(e)                                               # climb to theta + e
        with torch.enable_grad():
            closure()                                                   # grads at theta + e
        for group in self.param_groups:
            for p in group["params"]:
                if "e" in self.state[p]:
                    p.sub_(self.state[p]["e"])                          # back to theta
        self.base.step()                                                # update with SAM grads
        return loss

torch.manual_seed(0)
X = torch.randn(256, 4); y = torch.sin(X.sum(1, keepdim=True))
model = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
opt = SAM(model.parameters(), torch.optim.SGD, rho=0.05, lr=0.1, momentum=0.9)
for step in range(200):
    def closure():
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X), y)
        loss.backward()
        return loss
    loss = opt.step(closure)
print(f"SAM final loss {loss.item():.4f}")
```

```text
SAM final loss 0.0111
```

Key design points: the base optimizer is constructed on `self.param_groups`, so both see the same groups and learning-rate schedulers attached to SAM work; the closure is evaluated twice per step (twice the cost of SGD); the perturbation is stored in `self.state` so it can be undone exactly.

</details>

**Exercise 8.13 ★★★ — Scale invariance of Adam.** Show numerically that multiplying the loss by 1000 leaves Adam's trajectory (almost) unchanged but changes SGD's completely. Explain the role of $\epsilon$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn

def trajectory(opt_cls, scale, lr, eps=None, steps=50):
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    kw = {"lr": lr} if eps is None else {"lr": lr, "eps": eps}
    opt = opt_cls(model.parameters(), **kw)
    torch.manual_seed(1)
    X, y = torch.randn(32, 3), torch.randn(32, 1)
    for _ in range(steps):
        opt.zero_grad()
        (scale * nn.functional.mse_loss(model(X), y)).backward()
        opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])

a1, a1000 = trajectory(torch.optim.Adam, 1.0, 1e-2), trajectory(torch.optim.Adam, 1000.0, 1e-2)
s1, s1000 = trajectory(torch.optim.SGD, 1.0, 1e-2), trajectory(torch.optim.SGD, 1000.0, 1e-2)
print("Adam  max |difference|:", f"{(a1 - a1000).abs().max().item():.2e}")
print("SGD   max |difference|:", f"{(s1 - s1000).abs().max().item():.2e}")
b1, b1000 = trajectory(torch.optim.Adam, 1e-6, 1e-2, eps=1e-8), trajectory(torch.optim.Adam, 1.0, 1e-2, eps=1e-8)
print("Adam with loss x 1e-6, max |difference|:", f"{(b1 - b1000).abs().max().item():.2e}")
```

```text
Adam  max |difference|: 2.24e-08
SGD   max |difference|: nan
Adam with loss x 1e-6, max |difference|: 5.45e-03
```

Scaling the loss by $c$ scales $m$ by $c$ and $\sqrt v$ by $c$, so $\hat m/(\sqrt{\hat v}+\epsilon)$ is unchanged as long as $\epsilon\ll\sqrt{\hat v}$. SGD's step scales with $c$ directly, so with $c=1000$ it diverges. When gradients become tiny (loss scaled by $10^{-6}$), $\epsilon=10^{-8}$ is no longer negligible against $\sqrt{\hat v}$ and Adam's steps shrink: the invariance breaks, which is one reason $\epsilon$ is sometimes raised in mixed precision.

</details>

**Exercise 8.14 ★★★ — Knowledge distillation with temperature.** Train a large "teacher" MLP on a synthetic 5-class task, then train a smaller student with the loss $\alpha\,\mathrm{CE}(z_s,y)+(1-\alpha)T^2\,\mathrm{KL}(\mathrm{softmax}(z_t/T)\Vert\mathrm{softmax}(z_s/T))$ and compare its test accuracy with a student trained on labels only.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
W = torch.randn(10, 5)
def data(n):
    X = torch.randn(n, 10)
    return X, (torch.tanh(X) @ W + 0.8 * torch.randn(n, 5)).argmax(1)
Xtr, ytr = data(300); Xte, yte = data(2000)

def mlp(h):
    return nn.Sequential(nn.Linear(10, h), nn.ReLU(), nn.Linear(h, 5))

def train(model, loss_fn, steps=400):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = loss_fn(model, Xtr, ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (model(Xte).argmax(1) == yte).float().mean().item()

teacher = mlp(256)
acc_t = train(teacher, lambda m, X, y: F.cross_entropy(m(X), y))
teacher.eval()

def kd_loss(m, X, y, T=4.0, alpha=0.3):
    zs = m(X)
    with torch.no_grad():
        zt = teacher(X)
    kd = F.kl_div(F.log_softmax(zs / T, 1), F.softmax(zt / T, 1), reduction="batchmean") * T * T
    return alpha * F.cross_entropy(zs, y) + (1 - alpha) * kd

torch.manual_seed(1); acc_s = train(mlp(8), lambda m, X, y: F.cross_entropy(m(X), y))
torch.manual_seed(1); acc_kd = train(mlp(8), kd_loss)
print(f"teacher {acc_t:.3f} | student (labels) {acc_s:.3f} | student (distilled) {acc_kd:.3f}")
```

```text
teacher 0.697 | student (labels) 0.703 | student (distilled) 0.718
```

The $T^2$ factor compensates for the $1/T^2$ scaling of the soft-target gradients, so $\alpha$ keeps its meaning across temperatures (Hinton et al., 2015). Notice that the wide teacher, trained on only 300 examples, overfits and is not better than the small student; distillation still helps the student, because the soft targets carry information that one-hot labels lack. Distillation transfers the teacher's "dark knowledge" (the relative probabilities of wrong classes) and acts as a regularizer for the small student trained on few labels; on this small problem the gain is modest and depends on the seed, which is itself a lesson: compare over several seeds ([Chapter 31](31-research-engineering.md)) before claiming an improvement.

</details>

**Exercise 8.15 ★★★ — `ReduceLROnPlateau` from scratch.** Implement the logic of `ReduceLROnPlateau(mode="min", factor, patience, threshold=1e-4, threshold_mode="rel", cooldown, min_lr)` as a small class operating on an optimizer, and check that it produces the same learning rates as PyTorch on a sequence of 25 noisy validation losses.

<details markdown="1"><summary>Solution</summary>

```python
import torch

class MyPlateau:
    def __init__(self, opt, factor=0.1, patience=10, threshold=1e-4, cooldown=0, min_lr=0.0):
        self.opt, self.factor, self.patience = opt, factor, patience
        self.threshold, self.cooldown, self.min_lr = threshold, cooldown, min_lr
        self.best, self.bad, self.cool = float("inf"), 0, 0
    def step(self, metric):
        if metric < self.best * (1 - self.threshold):        # relative improvement
            self.best, self.bad = metric, 0
        else:
            self.bad += 1
        if self.cool > 0:
            self.cool -= 1
            self.bad = 0                                      # ignore bad epochs in cooldown
        if self.bad > self.patience:
            for g in self.opt.param_groups:
                g["lr"] = max(g["lr"] * self.factor, self.min_lr)
            self.cool, self.bad = self.cooldown, 0

torch.manual_seed(0)
vals = (torch.linspace(1.0, 0.5, 25) + 0.05 * torch.randn(25)).tolist()
p1, p2 = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
o1, o2 = torch.optim.SGD([p1], lr=1.0), torch.optim.SGD([p2], lr=1.0)
ref = torch.optim.lr_scheduler.ReduceLROnPlateau(o1, factor=0.5, patience=2, cooldown=1, min_lr=0.05)
mine = MyPlateau(o2, factor=0.5, patience=2, cooldown=1, min_lr=0.05)
lr1, lr2 = [], []
for v in vals:
    ref.step(v); mine.step(v)
    lr1.append(o1.param_groups[0]["lr"]); lr2.append(o2.param_groups[0]["lr"])
print("ours == pytorch:", lr1 == lr2)
print("lr trace:", lr1)
```

```text
ours == pytorch: True
lr trace: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
```

Details that matter: improvement is relative (`best * (1 - threshold)`), the bad-epoch counter must strictly exceed `patience`, bad epochs during cooldown are not counted, and the learning rate never goes below `min_lr`. (PyTorch additionally skips updates smaller than a tiny `eps`, irrelevant here.)

</details>

---

## 8.14 Projects

!!! example "Project 8.1 — An optimizer benchmark you can trust"
    Compare SGD+momentum, Adam, AdamW, Lion (your implementation) and SAM on three small tasks (a CNN on synthetic images from [Chapter 13](13-cnns.md), a small transformer language model from [Chapter 16](16-language-models.md), an MLP regression). For each optimizer, tune the learning rate with a range test and a coarse grid, use the same schedule family, and run five seeds. Report final metrics with confidence intervals, wall-clock time and memory. Write a one-page conclusion that resists over-claiming ([Chapter 31](31-research-engineering.md)).

!!! example "Project 8.2 — Losses that encode physics (science)"
    For a dataset of molecular energies and forces generated from an analytic potential (for example a sum of Morse pair terms on random small clusters), train the same network with (a) energy-only MSE, (b) energy+force loss with several force weights, (c) a Huber variant, and (d) a Gaussian NLL with learned per-component noise. Study the trade-off between energy and force errors, the effect of the force weight on sample efficiency, and whether learned noise levels match the noise you injected. Connect your findings to [Chapter 28](28-ml-interatomic-potentials.md).

!!! example "Project 8.3 — Schedule-free and warm-up-free training"
    Read about the rationale for warm-up (variance of Adam's early steps, large-batch training) and about recent schedule-free methods. Implement one schedule-free variant (for example primal averaging of SGD iterates) as a `torch.optim.Optimizer`, and compare it with warm-up+cosine on two tasks under different training lengths (when the schedule's length is mis-specified). Report when schedules matter and when they do not.

!!! example "Project 8.4 — Imbalanced multi-label classification"
    Generate a synthetic multi-label dataset with label frequencies from 50 % down to 0.5 %. Compare plain BCE, BCE with `pos_weight`, focal loss, and threshold tuning on a validation set, using per-label average precision and macro-F1. Deliver a recommendation table: which method for which degree of imbalance. Data-side remedies (samplers) are in [Chapter 9](09-data-pipelines.md).

---

## 8.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Why adaptive methods sometimes generalize worse than SGD, and when they do not | Implicit-bias analyses, edge-of-stability dynamics, sharpness measures, large controlled benchmarks | NeurIPS, ICML, ICLR, JMLR |
| Memory-efficient optimizers for very large models | Factored and low-rank second moments (Adafactor, GaLore-type projections), quantized optimizer states, state sharding | ICML, NeurIPS, MLSys |
| Learning-rate schedules and hyperparameter transfer across scale | Schedule-free optimization, maximal-update parametrization (muP), scaling laws for optimal learning rate and batch size | ICML, NeurIPS, TMLR |
| Second-order and preconditioned methods at scale | K-FAC, Shampoo and orthogonalized updates, efficient Hessian-vector products with `torch.func` | ICML, ICLR, NeurIPS |
| Losses for scientific machine learning | Physics-consistent losses (forces, stresses, conservation laws), uncertainty-aware likelihoods, multi-fidelity weighting | NeurIPS (ML4PS workshop), npj Computational Materials, Physical Review B |

---

## 8.16 Summary

* Losses are negative log-likelihoods: MSE (Gaussian, mean), L1 (Laplace, median), Huber/SmoothL1 (robust), Gaussian NLL (learned noise), Poisson NLL (counts), BCE (Bernoulli), cross-entropy (categorical).
* Give classification losses **logits**: `CrossEntropyLoss` and `BCEWithLogitsLoss` are fused and stable. Know `weight`, `pos_weight`, `ignore_index`, `label_smoothing`, soft targets and the class dimension being dimension 1.
* `KLDivLoss` takes log-probabilities as input and needs `reduction="batchmean"` for the true KL.
* SGD's convergence on quadratics is governed by the condition number; momentum improves $\kappa$ to $\sqrt\kappa$; adaptive methods rescale each coordinate.
* Adam = momentum + RMS scaling + bias correction; AdamW decouples weight decay and is the default for modern architectures; `Adam(weight_decay)` is L2, not weight decay.
* Every optimizer is `param_groups` + per-parameter `state` + a `step` under `no_grad`; custom optimizers subclass `torch.optim.Optimizer` and inherit `state_dict`, groups and scheduler compatibility.
* Use parameter groups for no-decay sets and per-layer learning rates; schedulers write `group["lr"]`, are stepped after `optimizer.step()`, and must be checkpointed.
* Clip by global norm after backward and before the step; log the returned norm.
* L-BFGS with a closure (in float64) is the tool for small, smooth, full-batch scientific fits.

**Quiz:** [100 questions on this chapter](../quizzes/08-losses-optimizers-quiz.md)

**Further reading:**

* PyTorch documentation: "Loss functions" section of `torch.nn`, `torch.optim` (algorithms, param groups, "How to adjust learning rate"), `torch.nn.utils.clip_grad_norm_` (pytorch.org/docs/stable/optim.html and pytorch.org/docs/stable/nn.html).
* B. T. Polyak, "Some methods of speeding up the convergence of iteration methods", USSR Computational Mathematics and Mathematical Physics (1964).
* I. Sutskever, J. Martens, G. Dahl and G. Hinton, "On the importance of initialization and momentum in deep learning", ICML (2013).
* J. Duchi, E. Hazan and Y. Singer, "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization", JMLR (2011).
* D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", ICLR (2015).
* I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization", ICLR (2019); "SGDR: Stochastic Gradient Descent with Warm Restarts", ICLR (2017).
* S. J. Reddi, S. Kale and S. Kumar, "On the Convergence of Adam and Beyond", ICLR (2018).
* L. N. Smith, "Cyclical Learning Rates for Training Neural Networks", WACV (2017); L. N. Smith and N. Topin, "Super-Convergence", (2019).
* T.-Y. Lin, P. Goyal, R. Girshick, K. He and P. Dollár, "Focal Loss for Dense Object Detection", ICCV (2017).
* G. Hinton, O. Vinyals and J. Dean, "Distilling the Knowledge in a Neural Network", NeurIPS Deep Learning Workshop (2015).
* P. Foret, A. Kleiner, H. Mobahi and B. Neyshabur, "Sharpness-Aware Minimization for Efficiently Improving Generalization", ICLR (2021).
* X. Chen et al., "Symbolic Discovery of Optimization Algorithms" (Lion), NeurIPS (2023).
* D. C. Liu and J. Nocedal, "On the limited memory BFGS method for large scale optimization", Mathematical Programming (1989).
