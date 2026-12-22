# Chapter 11 — Initialization, normalization and regularization

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain why the scale of the initial weights decides whether a deep network trains at all, using a variance-propagation argument for activations and gradients.
    2. Derive Xavier/Glorot and Kaiming/He initialization, compute fan-in and fan-out for linear and convolutional layers, and use every `torch.nn.init` function correctly (including PyTorch's own defaults and gains).
    3. Use orthogonal, zero-residual, small-output, bias-prior and data-dependent (LSUV) initializations where they help.
    4. Implement BatchNorm, LayerNorm, GroupNorm, InstanceNorm and RMSNorm from scratch, match PyTorch to numerical precision, and know their train/eval behavior, running-statistics conventions, failure modes and folding for inference.
    5. Apply dropout (and its variants), weight decay (coupled $L_2$ versus decoupled, parameter groups), label smoothing, mixup and data augmentation, and explain what each does to the loss and the gradients.
    6. Maintain exponential-moving-average (EMA) and stochastic-weight-averaged (SWA) copies of a model with `torch.optim.swa_utils`, including BatchNorm statistics.
    7. Design ablations that measure which of these techniques actually helps on a given problem, including symmetry-based augmentation for physical data.

**Prerequisites:** [Chapter 7](07-nn-module.md) (`nn.Module`, `apply`, buffers), [Chapter 8](08-losses-optimizers.md) (losses, optimizers), [Chapter 10](10-training-loop.md) (training loop, evaluation, early stopping).

---

Three families of techniques make deep networks trainable and keep them from overfitting. **Initialization** chooses where optimization starts; a bad scale makes signals vanish or explode before the first gradient step. **Normalization** layers re-standardize activations during training so that the scale problem cannot reappear as the weights move. **Regularization** trades a little training fit for better generalization. They interact — BatchNorm makes weight decay act on the effective learning rate, dropout shifts the variance seen by BatchNorm, label smoothing changes calibration — so we treat them together and test every claim numerically. As in [Chapter 10](10-training-loop.md), every code block is self-contained and calls `torch.set_num_threads(1)`, the fastest setting for models this small.

## 11.1 Why initialization matters: signal propagation

Consider a deep fully connected network with layers $z^{(\ell)}=W^{(\ell)}h^{(\ell-1)}$, $h^{(\ell)}=\phi(z^{(\ell)})$, widths $n_\ell$, weights drawn i.i.d. with mean 0 and variance $\sigma_w^2$, and no biases. For one unit,
$$
z^{(\ell)}_i=\sum_{j=1}^{n_{\ell-1}}W^{(\ell)}_{ij}h^{(\ell-1)}_j,\qquad
\operatorname{Var}\big(z^{(\ell)}_i\big)=n_{\ell-1}\,\sigma_w^2\,\mathbb E\big[(h^{(\ell-1)}_j)^2\big],
$$
because the weights are independent of the inputs and have zero mean. The second moment of the activations is therefore multiplied by a factor $n\sigma_w^2\,c_\phi$ at every layer, where $c_\phi=\mathbb E[\phi(z)^2]/\operatorname{Var}(z)$ depends on the non-linearity. After $L$ layers the scale is $(n\sigma_w^2c_\phi)^{L/2}$: unless the factor is close to 1, the signal vanishes or explodes **exponentially in depth**. The same argument applied to the backward pass, $\partial\mathcal L/\partial h^{(\ell-1)}=W^{(\ell)\top}\big(\phi'(z^{(\ell)})\odot\partial\mathcal L/\partial h^{(\ell)}\big)$, gives a factor $n_\ell\sigma_w^2\,\mathbb E[\phi'(z)^2]$ per layer for the gradients.

Let us watch it happen in a 30-layer network:

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
width, depth = 256, 30
x = torch.randn(512, width)

def activation_stds(std, act):
    h, stds = x, []
    for _ in range(depth):
        W = torch.randn(width, width) * std
        h = act(h @ W.T)
        stds.append(h.std().item())
    return stds

for name, act in [("tanh", torch.tanh), ("relu", torch.relu)]:
    for label, std in [("0.01", 0.01), ("1/sqrt(n)", width ** -0.5), ("sqrt(2/n)", (2 / width) ** 0.5), ("0.1", 0.1)]:
        s = activation_stds(std, act)
        print(f"{name:4s} std={label:9s}  layer1 {s[0]:9.3e}  layer10 {s[9]:9.3e}  layer30 {s[29]:9.3e}")
```

What you should see:

```text
tanh std=0.01       layer1 1.559e-01  layer10 1.050e-08  layer30 1.240e-24
tanh std=1/sqrt(n)  layer1 6.267e-01  layer10 2.301e-01  layer30 1.361e-01
tanh std=sqrt(2/n)  layer1 7.213e-01  layer10 5.555e-01  layer30 5.519e-01
tanh std=0.1        layer1 7.496e-01  layer10 6.318e-01  layer30 6.262e-01
relu std=0.01       layer1 9.412e-02  layer10 2.974e-10  layer30 2.645e-29
relu std=1/sqrt(n)  layer1 5.859e-01  layer10 2.481e-02  layer30 2.604e-05
relu std=sqrt(2/n)  layer1 8.269e-01  layer10 7.293e-01  layer30 7.765e-01
relu std=0.1        layer1 9.326e-01  layer10 2.839e+00  layer30 3.291e+01
```

With $\sigma_w=0.01$ the activations collapse towards zero within a few layers for both non-linearities. For ReLU, $\sigma_w=1/\sqrt n$ loses a factor $\sqrt2$ in RMS per layer (ReLU halves the second moment), reaching $2.6\times10^{-5}$ at layer 30; $\sqrt{2/n}$ is exactly right and stays of order 1; $\sigma_w=0.1=1.6/\sqrt n$ multiplies the RMS by about $1.13$ per layer and explodes. Tanh is more forgiving because it is contracting for large inputs: with $1/\sqrt n$ the signal decays slowly (the effective gain is slightly below 1 because $|\tanh z|<|z|$), while $\sigma_w\sqrt n=\sqrt2$ and $1.6$ (close to PyTorch's recommended tanh gain $5/3$) settle at a stable fixed point with standard deviation 0.55–0.63, neither vanishing nor saturating. These observations are the Xavier and Kaiming prescriptions, derived next.

!!! note "Why this matters even with Adam and normalization"
    Adaptive optimizers rescale gradients per parameter, but they cannot fix a forward pass whose activations are all saturated (zero gradient through tanh) or all zero (dead ReLUs). Normalization layers do fix the forward scale, but many modern architectures (residual MLPs, transformers with pre-norm, ML interatomic potentials) still depend on sensible initial scales for the residual branches and the output layer.

## 11.2 Xavier/Glorot initialization

**Forward condition.** For a linear or tanh network near the origin ($\phi(z)\approx z$, $c_\phi\approx1$), keeping $\operatorname{Var}(z^{(\ell)})=\operatorname{Var}(z^{(\ell-1)})$ requires $n_{\text{in}}\sigma_w^2=1$.

**Backward condition.** Keeping gradient variance constant requires $n_{\text{out}}\sigma_w^2=1$.

Glorot and Bengio (2010) compromised with the harmonic-type mean
$$
\sigma_w^2=\frac{2}{n_\text{in}+n_\text{out}}.
$$
For a uniform distribution $U(-a,a)$ the variance is $a^2/3$, so $a=\sqrt{6/(n_\text{in}+n_\text{out})}$. PyTorch multiplies both by a **gain** $g$ that compensates for the non-linearity:

| Function | Distribution |
|---|---|
| `nn.init.xavier_uniform_(w, gain=g)` | $U(-a,a)$, $a=g\sqrt{6/(n_\text{in}+n_\text{out})}$ |
| `nn.init.xavier_normal_(w, gain=g)` | $\mathcal N(0,\sigma^2)$, $\sigma=g\sqrt{2/(n_\text{in}+n_\text{out})}$ |

`nn.init.calculate_gain(nonlinearity, param)` returns the recommended gains: 1 for linear/sigmoid/conv, $5/3$ for tanh, $\sqrt2$ for ReLU, $\sqrt{2/(1+a^2)}$ for leaky ReLU with slope $a$, and $3/4$ for SELU.

### Fan-in and fan-out, including convolutions

For a weight of shape `(out_features, in_features)`, $n_\text{in}$ = `in_features` and $n_\text{out}$ = `out_features`. For a convolution weight of shape `(C_out, C_in/groups, k_1, k_2, ...)`, each output unit sums over `C_in/groups × k_1 × k_2 × ...` inputs, so
$$
n_\text{in}=\frac{C_\text{in}}{\text{groups}}\prod_i k_i,\qquad n_\text{out}=C_\text{out}\prod_i k_i .
$$

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

def fans(w):
    receptive = math.prod(w.shape[2:]) if w.dim() > 2 else 1
    return w.shape[1] * receptive, w.shape[0] * receptive

for layer in [nn.Linear(300, 100), nn.Conv2d(16, 32, 3), nn.Conv2d(16, 32, 3, groups=4), nn.Conv1d(8, 4, 5)]:
    ours = fans(layer.weight)
    torch_ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
    print(f"{str(tuple(layer.weight.shape)):18s} fan_in, fan_out = {ours}  torch: {torch_}")

torch.manual_seed(0)
w = torch.empty(400, 600)
nn.init.xavier_uniform_(w)
print(f"xavier_uniform: max |w| = {w.abs().max():.4f}  bound = {math.sqrt(6 / 1000):.4f}  "
      f"std = {w.std():.4f}  theory = {math.sqrt(2 / 1000):.4f}")
nn.init.xavier_normal_(w, gain=nn.init.calculate_gain("tanh"))
print(f"xavier_normal(gain=5/3): std = {w.std():.4f}  theory = {5 / 3 * math.sqrt(2 / 1000):.4f}")
print("gains:", {k: round(nn.init.calculate_gain(k), 4) for k in ["linear", "sigmoid", "tanh", "relu", "selu"]},
      "leaky_relu(0.2):", round(nn.init.calculate_gain("leaky_relu", 0.2), 4))
```

What you should see:

```text
(100, 300)         fan_in, fan_out = (300, 100)  torch: (300, 100)
(32, 16, 3, 3)     fan_in, fan_out = (144, 288)  torch: (144, 288)
(32, 4, 3, 3)      fan_in, fan_out = (36, 288)  torch: (36, 288)
(4, 8, 5)          fan_in, fan_out = (40, 20)  torch: (40, 20)
xavier_uniform: max |w| = 0.0775  bound = 0.0775  std = 0.0447  theory = 0.0447
xavier_normal(gain=5/3): std = 0.0746  theory = 0.0745
gains: {'linear': 1, 'sigmoid': 1, 'tanh': 1.6667, 'relu': 1.4142, 'selu': 0.75} leaky_relu(0.2): 1.3868
```

Two things to notice: grouped convolutions divide the input channels by `groups` (the weight's second dimension is already `C_in/groups`, so the formula needs no special case); and the empirical standard deviations match the theory to three decimals.

!!! warning "Initialization functions are in-place and gradient-free"
    All `nn.init.*_` functions end in an underscore, modify the tensor in place, and run under `torch.no_grad()` internally, so they can be applied to parameters that require gradients. Calling them *after* creating the optimizer is fine (the optimizer holds references to the same tensors); calling them after training has started wipes the learned weights, a mistake that sometimes hides inside a `reset_parameters()` called from `__init__` of a reused submodule.

## 11.3 Kaiming/He initialization and PyTorch's defaults

For ReLU, a symmetric zero-mean pre-activation $z$ gives $\mathbb E[\mathrm{ReLU}(z)^2]=\tfrac12\operatorname{Var}(z)$: half the units are zero. The forward condition becomes $n_\text{in}\sigma_w^2\cdot\tfrac12=1$, i.e.
$$
\sigma_w^2=\frac{2}{n_\text{in}}\quad(\text{mode}=\texttt{fan\_in}),\qquad\text{or}\qquad\sigma_w^2=\frac{2}{n_\text{out}}\quad(\text{mode}=\texttt{fan\_out, preserves gradients}).
$$
He et al. (2015) showed that either choice suffices in practice (the ratio of forward and backward scales over the whole network is $\prod_\ell n_\ell/n_{\ell-1}=n_L/n_0$, independent of depth). For leaky ReLU with negative slope $a$, $\mathbb E[\phi(z)^2]=\tfrac{1+a^2}{2}\operatorname{Var}(z)$ and $\sigma_w^2=2/((1+a^2)n)$.

| Function | Distribution |
|---|---|
| `nn.init.kaiming_normal_(w, a=0, mode="fan_in", nonlinearity="leaky_relu")` | $\mathcal N(0,\sigma^2)$, $\sigma=g/\sqrt{n_\text{mode}}$ |
| `nn.init.kaiming_uniform_(w, a=0, mode="fan_in", nonlinearity="leaky_relu")` | $U(-b,b)$, $b=g\sqrt{3/n_\text{mode}}$ |

with $g$ = `calculate_gain(nonlinearity, a)`. Note the default `nonlinearity="leaky_relu"` with `a=0`, which gives $g=\sqrt2$, the ReLU gain.

### What PyTorch does by default

`nn.Linear` and `nn.ConvNd` call `kaiming_uniform_(weight, a=math.sqrt(5))`. With $a=\sqrt5$ the gain is $\sqrt{2/(1+5)}=1/\sqrt3$, so the bound is $b=\frac{1}{\sqrt3}\sqrt{3/n_\text{in}}=1/\sqrt{n_\text{in}}$: the default is $U(-1/\sqrt{n_\text{in}},1/\sqrt{n_\text{in}})$, whose variance is $1/(3n_\text{in})$. The bias is drawn from the same interval. This is a historical choice (it reproduces the old Lua Torch default) and is **one third** of the LeCun variance $1/n_\text{in}$ and **one sixth** of the He variance. For shallow networks it does not matter; for deep plain ReLU stacks it does.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
lin = nn.Linear(1000, 1000)
b = 1 / math.sqrt(1000)
print(f"default weight: max|w| {lin.weight.abs().max():.5f}  bound {b:.5f}")
print(f"default weight var * fan_in: {lin.weight.var().item() * 1000:.4f}  (1/3 = {1 / 3:.4f})")
print(f"default bias:   max|b| {lin.bias.abs().max():.5f}")

w = torch.empty(1000, 1000)
nn.init.kaiming_normal_(w, nonlinearity="relu")
print(f"kaiming_normal (relu): var * fan_in = {w.var().item() * 1000:.4f}  (2)")
nn.init.kaiming_uniform_(w, a=0.2, nonlinearity="leaky_relu")
print(f"kaiming_uniform (leaky 0.2): var * fan_in = {w.var().item() * 1000:.4f}  (2/1.04 = {2 / 1.04:.4f})")
nn.init.kaiming_normal_(w[:500], mode="fan_out", nonlinearity="relu")   # w[:500] has shape (500, 1000)
print(f"fan_out mode on a (500, 1000) slice: var * fan_out = {w[:500].var().item() * 500:.4f}")
```

What you should see:

```text
default weight: max|w| 0.03162  bound 0.03162
default weight var * fan_in: 0.3332  (1/3 = 0.3333)
default bias:   max|b| 0.03157
kaiming_normal (relu): var * fan_in = 1.9985  (2)
kaiming_uniform (leaky 0.2): var * fan_in = 1.9244  (2/1.04 = 1.9231)
fan_out mode on a (500, 1000) slice: var * fan_out = 2.0040
```

The default variance is $1/3$ of $1/n_\text{in}$ as derived. Initializing a slice in place works because `w[:500]` is a view of `w`.

### Putting the theory to the test: deep ReLU networks

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
depth, width = 20, 128
X = torch.randn(256, 32)
y = (X[:, :4].sum(1, keepdim=True)).sin()

def make(init):
    layers = [nn.Linear(32, width), nn.ReLU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(width, width), nn.ReLU()]
    layers += [nn.Linear(width, 1)]
    net = nn.Sequential(*layers)
    for m in net:
        if isinstance(m, nn.Linear) and init == "kaiming":
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net

for init in ["default", "kaiming"]:
    torch.manual_seed(1)
    net = make(init)
    with torch.no_grad():
        h, scales = X, []
        for m in net:
            h = m(h)
            if isinstance(m, nn.ReLU):
                scales.append(h.pow(2).mean().sqrt().item())
    opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    for step in range(300):
        loss = nn.functional.mse_loss(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"{init:8s} rms act layer1 {scales[0]:.3f} layer19 {scales[-1]:.2e}   loss after 300 steps {loss.item():.4f}")
```

What you should see:

```text
default  rms act layer1 0.417 layer19 3.48e-02   loss after 300 steps 0.4932
kaiming  rms act layer1 0.990 layer19 5.64e-01   loss after 300 steps 0.0002
```

With the default initialization the RMS activation shrinks by a factor of about 12 between the first and the 19th hidden layer. Without biases it would shrink by $(1/\sqrt6)^{18}\approx10^{-7}$ (variance $1/(3n)$ followed by ReLU's halving gives a factor $1/6$ in second moment per layer); the default biases, drawn from $U(\pm1/\sqrt n)$, keep re-injecting a small signal at every layer, so the activations end up small but dominated by bias terms rather than by the input. After 300 SGD steps the loss (0.49) has barely moved from what a constant prediction achieves (the target variance is about 0.5). Kaiming keeps the RMS activation of order 1 at every depth and the network fits the data (loss 0.0002).

## 11.4 Beyond Xavier and Kaiming

### Orthogonal initialization

An orthogonal matrix preserves the norm of *every* vector, not just its expected squared norm, so a deep *linear* network with orthogonal weights has all singular values of its input–output Jacobian equal to 1 ("dynamical isometry", Saxe et al. 2014; Pennington et al. 2017). `nn.init.orthogonal_(w, gain)` draws a matrix uniformly from the orthogonal group (via QR of a Gaussian matrix with sign correction) and scales it by `gain`; for non-square matrices it gives orthonormal rows or columns. It is the standard choice for recurrent weight matrices ([Chapter 14](14-rnns.md)) and for very deep tanh networks.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
n, depth = 128, 50
x = torch.randn(n)
J_gauss, J_orth = torch.eye(n), torch.eye(n)
for _ in range(depth):
    Wg = torch.randn(n, n) / n ** 0.5                 # variance-preserving Gaussian
    Wo = nn.init.orthogonal_(torch.empty(n, n))
    J_gauss, J_orth = Wg @ J_gauss, Wo @ J_orth
for name, J in [("gaussian", J_gauss), ("orthogonal", J_orth)]:
    s = torch.linalg.svdvals(J)
    print(f"{name:10s} |Jx|/|x| = {(J @ x).norm() / x.norm():.3f}   singular values: max {s.max():.2e}  min {s.min():.2e}")
```

What you should see:

```text
gaussian   |Jx|/|x| = 1.035   singular values: max 5.15e+00  min 2.23e-09
orthogonal |Jx|/|x| = 1.000   singular values: max 1.00e+00  min 1.00e+00
```

Both products preserve the norm of a random vector *on average*, but the Gaussian product's singular values spread over many orders of magnitude (some directions explode, others vanish) while the orthogonal product keeps all of them at exactly 1. Gradients in a deep linear network inherit the same spectrum.

### Zero-initialized residual branches, small output layers, bias priors

* **Residual networks.** In $h\leftarrow h+F(h)$ the variance grows with each block unless $F$ starts small. Initializing the *last* layer of each residual branch to zero (or the last BatchNorm's $\gamma$ to zero, as in Goyal et al. 2017; "Fixup", Zhang et al. 2019; "ReZero", Bachlechner et al. 2020) makes every block start as the identity. GPT-2 scales the residual projections by $1/\sqrt{2L}$.
* **Output layers.** Initializing the final layer with small weights makes the initial predictions nearly constant, which avoids huge initial losses (and huge initial gradients) for regression of large targets or for policy networks in RL.
* **Bias of the last classification layer.** With a rare positive class (prior $\pi$), setting the output bias to $\log\big(\pi/(1-\pi)\big)$ makes the initial predicted probability equal to the prior, so the initial loss is the entropy of the labels instead of $\log2$, and early training is not dominated by learning the base rate (Lin et al. 2017, focal loss).
* **Embeddings and transformers.** `nn.Embedding` defaults to $\mathcal N(0,1)$; transformer codebases typically use `nn.init.trunc_normal_(w, std=0.02)` ([Chapter 15](15-attention-transformers.md)).

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
prior = 0.01
y = (torch.rand(10000) < prior).float()
feats = torch.randn(10000, 16)
for label, bias in [("default bias", None), ("log-prior bias", math.log(prior / (1 - prior)))]:
    torch.manual_seed(1)
    head = nn.Linear(16, 1)
    nn.init.zeros_(head.weight)                    # isolate the effect of the bias
    if bias is not None:
        nn.init.constant_(head.bias, bias)
    with torch.no_grad():
        loss = nn.functional.binary_cross_entropy_with_logits(head(feats).squeeze(1), y)
    print(f"{label:15s} initial BCE {loss.item():.4f}   initial p {torch.sigmoid(head.bias).item():.4f}")
p = y.mean().item()
print(f"label entropy  {-(p * math.log(p) + (1 - p) * math.log(1 - p)):.4f}")
```

What you should see:

```text
default bias    initial BCE 0.7110   initial p 0.5091
log-prior bias  initial BCE 0.0661   initial p 0.0100
label entropy  0.0659
```

With the prior bias the initial loss (0.066) equals the label entropy up to sampling noise in the 1 % positive rate, rather than about $\log 2\approx0.69$ (0.711 here, with the default random bias).

### Applying an initialization scheme to a whole model

`model.apply(fn)` calls `fn` on every submodule (children first, then the module itself; [Chapter 7](07-nn-module.md)). Dispatch on the module type:

```python
import torch
from torch import nn
torch.set_num_threads(1)

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
    def forward(self, x):
        return torch.relu(x + self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))

torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), Block(16), Block(16))
net.apply(init_weights)
for blk in net[1:]:
    nn.init.zeros_(blk.bn2.weight)                 # zero-init residual: each block starts as identity
x = torch.randn(4, 3, 8, 8)
with torch.no_grad():
    h0 = torch.relu(net[0](x))
    out = net[1:](h0)
print("blocks act as identity at init:", torch.allclose(out, h0))
print("conv1 weight std*sqrt(fan_in/2):", round(net[1].conv1.weight.std().item() * (16 * 9 / 2) ** 0.5, 3))
```

What you should see:

```text
blocks act as identity at init: True
conv1 weight std*sqrt(fan_in/2): 1.022
```

With the last BatchNorm scale of each block at zero, the residual branch outputs zero and the block reduces to `relu(x + 0) = x` for the non-negative input coming from the stem.

### Data-dependent initialization (LSUV)

*Layer-sequential unit-variance* initialization (Mishkin and Matas 2016) starts from orthogonal weights and then, layer by layer, runs a batch of real data through the network and rescales each layer's weights so that its output variance is exactly 1. It handles any activation function and architecture without derivations:

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
net = nn.Sequential(*[m for _ in range(15) for m in (nn.Linear(64, 64), nn.SiLU())])
x = torch.randn(512, 64) * 3 + 1                 # un-normalized data
for m in net:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight); nn.init.zeros_(m.bias)

@torch.no_grad()
def lsuv(net, x, tol=0.01, max_iter=10):
    h = x
    for m in net:
        if isinstance(m, nn.Linear):
            for _ in range(max_iter):
                std = m(h).std()
                if abs(std - 1) < tol:
                    break
                m.weight /= std
        h = m(h)

with torch.no_grad():
    before = [m(x).std().item() for m in [net[:2 * k + 1] for k in (0, 7, 14)]]
lsuv(net, x)
with torch.no_grad():
    after = [m(x).std().item() for m in [net[:2 * k + 1] for k in (0, 7, 14)]]
print("pre-activation std at linear layers 1, 8, 15 before:", [round(v, 3) for v in before])
print("after LSUV:                                     ", [round(v, 3) for v in after])
```

What you should see:

```text
pre-activation std at linear layers 1, 8, 15 before: [3.176, 0.07, 0.001]
after LSUV:                                      [1.0, 1.0, 1.0]
```

Before LSUV, the first layer inherits the input's scale and SiLU then shrinks the signal layer by layer; after LSUV every linear layer's output has unit standard deviation on this batch.

## 11.5 Batch normalization

Batch normalization (Ioffe and Szegedy, 2015) standardizes each feature (channel) using statistics of the current mini-batch, then applies a learned affine map. For an input of shape $(N,C)$ or $(N,C,L)$ or $(N,C,H,W)$, the statistics are computed **per channel** $c$ over all other axes:
$$
\mu_c=\frac1m\sum x_{\cdot c\cdot},\qquad \sigma^2_c=\frac1m\sum (x_{\cdot c\cdot}-\mu_c)^2,\qquad
y=\gamma_c\,\frac{x-\mu_c}{\sqrt{\sigma_c^2+\epsilon}}+\beta_c,
$$
with $m=N$ (1d), $N\cdot L$ or $N\cdot H\cdot W$ elements per channel. Key facts:

* **Train mode** uses the batch statistics $(\mu_c,\sigma^2_c)$ (biased variance) and updates running estimates:
  $\hat\mu\leftarrow(1-m)\hat\mu+m\,\mu_c$, $\hat\sigma^2\leftarrow(1-m)\hat\sigma^2+m\,\frac{n}{n-1}\sigma^2_c$, with `momentum` $m=0.1$ by default. Note PyTorch's convention: `momentum` is the weight of the *new* value (the opposite of the optimizer convention), and the running variance stores the **unbiased** estimate.
* **Eval mode** uses the running estimates, making the layer a fixed affine map per channel.
* `momentum=None` switches to a cumulative (equal-weight) average over all batches seen, useful to recompute statistics after training (`update_bn`, 11.11).
* `affine=False` drops $\gamma,\beta$; `track_running_stats=False` always uses batch statistics, even in eval mode.
* Gradients flow through $\mu_c$ and $\sigma_c$: each example's gradient depends on the whole batch.

### BatchNorm from scratch, checked against PyTorch

```python
import torch
from torch import nn
torch.set_num_threads(1)

class MyBatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        dims = [0] + list(range(2, x.dim()))          # all axes except the channel axis 1
        shape = [1, -1] + [1] * (x.dim() - 2)
        if self.training:
            mean = x.mean(dims)
            var = x.var(dims, unbiased=False)         # biased variance to normalize
            n = x.numel() / x.shape[1]
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * n / (n - 1), self.momentum)   # unbiased for the running estimate
        else:
            mean, var = self.running_mean, self.running_var
        xhat = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        return self.weight.view(shape) * xhat + self.bias.view(shape)

torch.manual_seed(0)
x = torch.randn(8, 3, 5, 5) * 2 + 1
ref, mine = nn.BatchNorm2d(3), MyBatchNorm(3)
with torch.no_grad():
    ref.weight.uniform_(0.5, 1.5); ref.bias.uniform_(-0.5, 0.5)
mine.load_state_dict(ref.state_dict(), strict=False)  # ours has no num_batches_tracked

x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
y_ref, y_mine = ref(x1), mine(x2)
(y_ref * torch.arange(y_ref.numel()).view_as(y_ref).sin()).sum().backward()
(y_mine * torch.arange(y_mine.numel()).view_as(y_mine).sin()).sum().backward()
print("train output match:  ", torch.allclose(y_ref, y_mine, atol=1e-5))
print("input grad match:    ", torch.allclose(x1.grad, x2.grad, atol=1e-5))
print("running_var match:   ", torch.allclose(ref.running_var, mine.running_var, atol=1e-6))
print("running_mean:", [round(v, 4) for v in ref.running_mean.tolist()])
ref.eval(); mine.eval()
print("eval output match:   ", torch.allclose(ref(x), mine(x), atol=1e-5))
print("per-channel mean of train output ~ beta:", torch.allclose(y_ref.mean((0, 2, 3)), ref.bias, atol=1e-5))
```

What you should see:

```text
train output match:   True
input grad match:     True
running_var match:    True
running_mean: [0.1095, 0.1098, 0.1195]
eval output match:    True
per-channel mean of train output ~ beta: True
```

Everything matches, including the input gradient — so autograd through `mean` and `var` reproduces the analytic BatchNorm backward. After one step the running mean is $0.1\times$ the batch mean (about 1, the data offset) since it started at 0.

### What the BatchNorm gradient does

Writing $\hat x_i=(x_i-\mu)/\sigma$ and $g_i=\partial\mathcal L/\partial\hat x_i$ for one channel with $m$ elements, the backward is
$$
\frac{\partial\mathcal L}{\partial x_i}=\frac{1}{\sigma}\Big(g_i-\frac1m\sum_j g_j-\hat x_i\,\frac1m\sum_j g_j\hat x_j\Big).
$$
The gradient is projected to be orthogonal to both the constant vector and $\hat x$: BatchNorm's output is invariant to shifting or scaling its input, so the gradient carries no component in those directions. A consequence is **scale invariance of the preceding weights**: for $y=\mathrm{BN}(Wx)$, $\mathrm{BN}(\alpha Wx)=\mathrm{BN}(Wx)$ for $\alpha>0$, so $\nabla_W$ is orthogonal to $W$ and shrinks as $1/\|W\|$. Weight decay on such weights does not change the function; it changes the *effective learning rate* $\eta/\|W\|^2$ (van Laarhoven, 2017).

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
lin, bn = nn.Linear(10, 4, bias=False), nn.BatchNorm1d(4)
x = torch.randn(32, 10)
out1 = bn(lin(x))
with torch.no_grad():
    lin.weight.mul_(7.0)
out2 = bn(lin(x))
print("output unchanged after scaling W by 7:", torch.allclose(out1, out2, atol=1e-4))

lin.weight.grad = None
(bn(lin(x)) ** 3).sum().backward()
radial = (lin.weight.grad * lin.weight).sum().item()
cos = radial / (lin.weight.grad.norm() * lin.weight.norm()).item()
print(f"cosine between grad W and W: {cos:.1e}   (zero up to rounding: no radial component)")
```

What you should see:

```text
output unchanged after scaling W by 7: True
cosine between grad W and W: -1.3e-07   (zero up to rounding: no radial component)
```

### Failure modes and practical rules

```python
import torch
from torch import nn
torch.set_num_threads(1)

bn = nn.BatchNorm1d(4)
try:
    bn(torch.randn(1, 4))                         # train mode, batch of one
except ValueError as e:
    print("batch of one in train mode:", e)
bn.eval()
print("eval mode handles a batch of one:", bn(torch.randn(1, 4)).shape)

# small batches give noisy statistics: spread of the batch mean across batches
torch.manual_seed(0)
data = torch.randn(10000, 1) + 3.0
for B in (2, 8, 64):
    means = torch.stack([data[torch.randint(0, 10000, (B,))].mean() for _ in range(500)])
    print(f"batch size {B:3d}: std of batch mean {means.std():.3f}   (theory {1 / B ** 0.5:.3f})")
```

What you should see:

```text
batch of one in train mode: Expected more than 1 value per channel when training, got input size torch.Size([1, 4])
eval mode handles a batch of one: torch.Size([1, 4])
batch size   2: std of batch mean 0.726   (theory 0.707)
batch size   8: std of batch mean 0.356   (theory 0.354)
batch size  64: std of batch mean 0.124   (theory 0.125)
```

!!! warning "BatchNorm pitfalls"
    * **Train/eval discrepancy.** If running statistics do not match the data seen in eval (small batches, non-i.i.d. batches, distribution shift, too few training steps), the eval model behaves differently from the training model. Symptom: training loss is fine, validation loss in eval mode is much worse than in train mode.
    * **Batch-size dependence.** Statistics from 2–8 examples are noisy; use GroupNorm/LayerNorm, or synchronized BatchNorm across GPUs (`nn.SyncBatchNorm`, [Chapter 24](24-distributed-training.md)).
    * **Non-i.i.d. batches.** Batches sorted by class, by molecule size or by simulation temperature leak label information through the batch statistics and produce wrong running statistics. Shuffle.
    * **Fine-tuning.** With tiny fine-tuning batches, freeze BatchNorm (`m.eval()` on BN modules after `model.train()`, and/or `requires_grad_(False)` on its affine parameters).
    * **Gradient accumulation** is not equivalent to a big batch with BatchNorm ([Chapter 10](10-training-loop.md)).
    * **Bias before BatchNorm is redundant**: the mean subtraction removes it. Use `bias=False` in the preceding linear/conv layer.

### Folding BatchNorm into the preceding layer for inference

In eval mode BatchNorm is a per-channel affine map, so it can be absorbed into the preceding linear or convolution layer: with $s_c=\gamma_c/\sqrt{\hat\sigma^2_c+\epsilon}$,
$$
W'_{c\cdot}=s_c\,W_{c\cdot},\qquad b'_c=s_c\,(b_c-\hat\mu_c)+\beta_c .
$$

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
conv, bn = nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8)
x = torch.randn(16, 3, 10, 10)
bn.train()
for _ in range(20):
    bn(conv(x + 0.5 * torch.randn_like(x)))      # populate running statistics
bn.eval(); conv.eval()

@torch.no_grad()
def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=True)
    fused.weight.copy_(conv.weight * s.view(-1, 1, 1, 1))
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused.bias.copy_(s * (b - bn.running_mean) + bn.bias)
    return fused

fused = fold(conv, bn)
with torch.no_grad():
    print("fused conv matches conv + BN:", (bn(conv(x)) - fused(x)).abs().max().item() < 1e-5)
```

What you should see:

```text
fused conv matches conv + BN: True
```

Folding removes a memory-bound elementwise pass at inference time; deployment toolchains do it automatically ([Chapter 26](26-deployment.md)).

## 11.6 LayerNorm, GroupNorm, InstanceNorm and RMSNorm

All normalization layers compute $y=\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$; they differ in **which axes the statistics are taken over**:

| Layer | Statistics over | Batch-dependent? | Typical use |
|---|---|---|---|
| `BatchNorm` | batch and spatial axes, per channel | yes | CNNs with large batches |
| `LayerNorm(normalized_shape)` | the trailing `normalized_shape` axes, per example | no | transformers, RNNs, MLPs |
| `GroupNorm(G, C)` | channels within each of $G$ groups and spatial axes, per example | no | CNNs with small batches, detection, diffusion U-Nets |
| `InstanceNorm` | spatial axes, per example and channel | no | style transfer |
| `RMSNorm(normalized_shape)` | like LayerNorm but no mean subtraction: $y=\gamma\odot x/\sqrt{\overline{x^2}+\epsilon}$ | no | modern LLMs (cheaper, works as well) |

Because LayerNorm, GroupNorm, InstanceNorm and RMSNorm use per-example statistics, they behave identically in train and eval mode and have no running statistics (InstanceNorm optionally has them).

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
x = torch.randn(4, 6, 5, 5) * 3 + 2
N, C, H, W = x.shape

# LayerNorm over (C, H, W)
ln = nn.LayerNorm([C, H, W], elementwise_affine=False)
mu, var = x.mean((1, 2, 3), keepdim=True), x.var((1, 2, 3), unbiased=False, keepdim=True)
print("LayerNorm     :", torch.allclose(ln(x), (x - mu) / torch.sqrt(var + 1e-5), atol=1e-5))

# GroupNorm with 3 groups of 2 channels
G = 3
gn = nn.GroupNorm(G, C, affine=False)
xg = x.view(N, G, -1)
mu, var = xg.mean(-1, keepdim=True), xg.var(-1, unbiased=False, keepdim=True)
print("GroupNorm     :", torch.allclose(gn(x), ((xg - mu) / torch.sqrt(var + 1e-5)).view_as(x), atol=1e-5))

# special cases of GroupNorm
print("GN(1 group)  == LN over (C,H,W):", torch.allclose(nn.GroupNorm(1, C, affine=False)(x), ln(x), atol=1e-5))
inorm = nn.InstanceNorm2d(C)
print("GN(C groups) == InstanceNorm  :", torch.allclose(nn.GroupNorm(C, C, affine=False)(x), inorm(x), atol=1e-5))

# RMSNorm over the last dimension
v = torch.randn(4, 16) + 1
rms = nn.RMSNorm(16, eps=1e-6)
manual = v / torch.sqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)
print("RMSNorm       :", torch.allclose(rms(v), manual, atol=1e-6))
print("RMSNorm keeps the mean:", round(rms(v).mean().item(), 3), " LayerNorm removes it:",
      round(nn.LayerNorm(16)(v).mean().item(), 3))
```

What you should see:

```text
LayerNorm     : True
GroupNorm     : True
GN(1 group)  == LN over (C,H,W): True
GN(C groups) == InstanceNorm  : True
RMSNorm       : True
RMSNorm keeps the mean: 0.673  LayerNorm removes it: 0.0
```

### Pre-norm versus post-norm

In a residual block $h\leftarrow h+F(h)$ the normalization can sit after the addition (**post-norm**, $h\leftarrow\mathrm{LN}(h+F(h))$, the original transformer) or inside the branch (**pre-norm**, $h\leftarrow h+F(\mathrm{LN}(h))$, GPT-2 and most modern models). Pre-norm keeps an identity path from input to output, so gradients reach early layers undiminished and training is stable without careful warmup; post-norm normalizes the residual stream itself and can reach slightly better results when it trains, but deep post-norm stacks need warmup and small learning rates (Xiong et al. 2020). The structural difference is easy to see at initialization:

```python
import torch
from torch import nn
torch.set_num_threads(1)

class Block(nn.Module):
    def __init__(self, d, pre):
        super().__init__()
        self.pre, self.ln = pre, nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, h):
        return h + self.ff(self.ln(h)) if self.pre else self.ln(h + self.ff(h))

for pre in (True, False):
    torch.manual_seed(0)
    net = nn.Sequential(*[Block(64, pre) for _ in range(24)])
    x = torch.randn(16, 10, 64, requires_grad=True)
    h, rms = x, []
    for blk in net:
        h = blk(h)
        rms.append(h.pow(2).mean().sqrt().item())
    target = torch.randn_like(h)
    (h * target).mean().backward()
    first, last = net[0].ff[0].weight.grad.norm().item(), net[-1].ff[0].weight.grad.norm().item()
    print(f"{'pre-norm ' if pre else 'post-norm'}: residual-stream RMS after blocks 1/12/24: "
          f"{rms[0]:.2f} / {rms[11]:.2f} / {rms[23]:.2f};  |dL/dx| {x.grad.norm().item():.2e};  "
          f"grad norm block 1 / block 24: {first:.2e} / {last:.2e}")
```

What you should see:

```text
pre-norm : residual-stream RMS after blocks 1/12/24: 1.02 / 1.22 / 1.41;  |dL/dx| 1.47e-02;  grad norm block 1 / block 24: 3.97e-02 / 2.85e-02
post-norm: residual-stream RMS after blocks 1/12/24: 1.00 / 1.00 / 1.00;  |dL/dx| 1.08e-02;  grad norm block 1 / block 24: 2.82e-02 / 2.76e-02
```

Post-norm pins the residual stream to unit RMS after every block; pre-norm lets it grow (here from 1.0 to 1.4 over 24 blocks, and much faster once the branches learn non-trivial functions), which is why pre-norm models put a final LayerNorm before the output head. At initialization with PyTorch's default (small) weights both variants deliver gradients of similar size to the first and the last block — the branches are small, so each post-norm block is close to the identity. The difference appears as training enlarges the branches: in post-norm every gradient path to the early blocks passes through all later LayerNorms, and Xiong et al. showed that the gradients of the parameters near the output are then large, which makes large learning rates unstable without warmup; pre-norm always keeps an un-normalized identity path from the loss to every block. Exercise: repeat the measurement after training both stacks for a few hundred steps on a toy task.

!!! warning "Normalization pitfalls"
    * `nn.LayerNorm(d)` normalizes over the **last** dimension(s) only. For channels-first images `(N, C, H, W)`, `LayerNorm(C)` is wrong (it fails with a shape error unless `W == C`, in which case it silently normalizes over `W`); permute to channels-last or use `GroupNorm(1, C)`.
    * `GroupNorm` requires `C % G == 0`.
    * `InstanceNorm2d` has `affine=False` and `track_running_stats=False` by default — unlike BatchNorm.
    * Weight decay on normalization gains $\gamma$ pulls them toward 0 rather than 1; most recipes exclude norm parameters from decay (11.8).

## 11.7 Dropout

Dropout (Srivastava et al., 2014) multiplies each activation by an independent Bernoulli mask during training. PyTorch implements **inverted dropout**:
$$
y=\frac{m\odot x}{1-p},\qquad m_i\sim\mathrm{Bernoulli}(1-p),
$$
so $\mathbb E[y]=x$ and nothing needs rescaling at evaluation time, where dropout is the identity. The backward pass multiplies the incoming gradient by the same mask and scale. Interpretations: an implicit ensemble of $2^n$ thinned sub-networks sharing weights; a noise injection that discourages co-adaptation; approximately a variational Bayesian posterior (Gal and Ghahramani, 2016; MC dropout in [Chapter 30](30-uncertainty-bayesian.md)); for linear models, an adaptive $L_2$ penalty weighted by feature variance (Wager et al., 2013).

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
drop = nn.Dropout(p=0.25)
x = torch.ones(100000)
y = drop(x)
print("kept fraction:", round((y != 0).float().mean().item(), 4), " kept value:", round(y[y != 0][0].item(), 4))
print("mean preserved:", round(y.mean().item(), 4))

xg = torch.ones(8, requires_grad=True)
torch.manual_seed(3)
out = drop(xg)
out.sum().backward()
print("forward :", [round(v, 3) for v in out.tolist()])
print("backward:", [round(v, 3) for v in xg.grad.tolist()])
drop.eval()
print("eval is identity:", torch.equal(drop(x), x))

# functional dropout ignores module mode unless you pass training=
model_training = False
print("F.dropout default training=True:", (nn.functional.dropout(x, 0.5) == 0).any().item(),
      "| with training=False:", (nn.functional.dropout(x, 0.5, training=model_training) == 0).any().item())
```

What you should see:

```text
kept fraction: 0.7493  kept value: 1.3333
mean preserved: 0.999
forward : [1.333, 1.333, 0.0, 1.333, 0.0, 1.333, 1.333, 1.333]
backward: [1.333, 1.333, 0.0, 1.333, 0.0, 1.333, 1.333, 1.333]
eval is identity: True
F.dropout default training=True: True | with training=False: False
```

Kept values are $1/(1-0.25)=1.333$; the gradient is the same masked and scaled pattern as the forward: dropped positions get zero gradient, kept ones get $1/(1-p)$. The functional form keeps dropping even though our "model" is in eval mode, because it never looks at a module's `training` flag.

!!! warning "`F.dropout` and `self.training`"
    `torch.nn.functional.dropout(x, p)` has `training=True` by default and knows nothing about module mode. Inside a custom module's `forward` always write `F.dropout(x, p, training=self.training)`, or use an `nn.Dropout` submodule. Forgetting this leaves dropout active at test time.

### Variants

* **`nn.Dropout1d/2d/3d`** (channel/spatial dropout) zero whole channels, because neighboring pixels are strongly correlated and element-wise dropout barely regularizes convolutional features.
* **`nn.AlphaDropout`** keeps the self-normalizing property of SELU networks by setting dropped units to the negative saturation value and re-scaling.
* **DropPath / stochastic depth** (Huang et al. 2016) drops whole residual branches per example: $h\leftarrow h+\frac{b}{1-p}F(h)$ with $b\sim\mathrm{Bernoulli}(1-p)$ per sample. Standard in vision transformers and ConvNeXt.
* **Attention dropout** drops attention probabilities ([Chapter 15](15-attention-transformers.md)); **embedding/token dropout** drops whole tokens.

```python
import torch
from torch import nn
torch.set_num_threads(1)

class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)   # one draw per example
        return x * mask / keep

torch.manual_seed(0)
dp, d2 = DropPath(0.5), nn.Dropout2d(0.5)
x = torch.ones(6, 3, 2, 2)
print("DropPath zeroes whole examples:", (dp(x).flatten(1) == 0).all(1).tolist())
z = d2(x)
print("Dropout2d zeroes whole channels of example 0:", (z[0].flatten(1) == 0).all(1).tolist())
```

What you should see:

```text
DropPath zeroes whole examples: [True, True, False, True, True, True]
Dropout2d zeroes whole channels of example 0: [False, False, True]
```

Each example is either kept entirely (and scaled by 2) or dropped entirely by `DropPath`; `Dropout2d` decides per (example, channel) pair. In a residual network, DropPath is applied to the branch output $F(h)$ before the addition, so a dropped example simply skips that block.

!!! warning "Dropout before BatchNorm"
    Dropout changes the variance of activations between train mode (with masks) and eval mode (without), but BatchNorm's running variance is estimated with dropout active, so in eval mode the variance BatchNorm expects no longer matches ("variance shift", Li et al. 2019). Place dropout after the last BatchNorm, or use small $p$.

## 11.8 Weight decay

### $L_2$ penalty versus decoupled decay

An $L_2$ penalty adds $\frac\lambda2\|\theta\|^2$ to the loss, so the gradient gains $\lambda\theta$. For plain SGD the update becomes
$$
\theta\leftarrow\theta-\eta(\nabla\mathcal L+\lambda\theta)=(1-\eta\lambda)\theta-\eta\nabla\mathcal L,
$$
i.e. multiplicative "decay" of the weights. For adaptive methods the two are **not** the same: Adam divides the whole gradient, including $\lambda\theta$, by $\sqrt{\hat v}+\epsilon$, so parameters with large gradient variance are barely regularized. Loshchilov and Hutter (2019) proposed **decoupled** weight decay (AdamW): apply $\theta\leftarrow(1-\eta\lambda)\theta$ separately from the adaptive step. In PyTorch:

* `torch.optim.SGD(..., weight_decay=λ)` adds $\lambda\theta$ to the gradient (identical to decoupled decay for SGD without momentum; with momentum the decay term also enters the momentum buffer).
* `torch.optim.Adam(..., weight_decay=λ)` is coupled $L_2$ (default $\lambda=0$).
* `torch.optim.AdamW(..., weight_decay=λ)` is decoupled; default $\lambda=10^{-2}$.

```python
import torch
torch.set_num_threads(1)

def run(opt_cls, wd, penalty=0.0, steps=200):
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
    opt = opt_cls([w], lr=0.01, weight_decay=wd)
    for _ in range(steps):
        noise = torch.tensor([0.0, 10.0]) * torch.randn(2)      # coordinate 2 has noisy gradients
        loss = (w * noise).sum() + 0.5 * penalty * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return [round(v, 3) for v in w.tolist()]

print("SGD   weight_decay=0.1      :", run(torch.optim.SGD, 0.1))
print("SGD   explicit L2 penalty   :", run(torch.optim.SGD, 0.0, penalty=0.1))
print("Adam  weight_decay=0.1 (L2) :", run(torch.optim.Adam, 0.1))
print("AdamW weight_decay=0.1      :", run(torch.optim.AdamW, 0.1))
print("decoupled theory (1-lr*wd)^200 =", round((1 - 0.01 * 0.1) ** 200, 3))
```

What you should see:

```text
SGD   weight_decay=0.1      : [0.819, -0.627]
SGD   explicit L2 penalty   : [0.819, -0.627]
Adam  weight_decay=0.1 (L2) : [0.016, 0.835]
AdamW weight_decay=0.1      : [0.819, 0.686]
decoupled theory (1-lr*wd)^200 = 0.819
```

Line by line. SGD with `weight_decay` and SGD with an explicit penalty give identical results (the noisy second coordinate wanders far because its gradient noise has standard deviation 10). With Adam's coupled $L_2$, the noise-free first coordinate (whose only gradient is $\lambda w$) is normalized by $\sqrt{\hat v}\approx\lambda|w|$, so it moves at the full learning rate of 0.01 per step and collapses from 1 to 0.016 in 200 steps, while the decay of the noisy coordinate is drowned in its noise. AdamW shrinks the first coordinate by exactly $(1-\eta\lambda)^{200}=0.819$, the decoupled prediction, and applies the same multiplicative shrinkage to the noisy coordinate on top of its (here zero-mean) adaptive updates.

### Which parameters to decay

Decay is meant to limit the complexity of weight matrices. Biases and normalization parameters ($\gamma$, $\beta$) contribute little capacity, and decaying $\gamma$ toward 0 fights the normalization. The common recipe uses two parameter groups:

```python
import torch
from torch import nn
torch.set_num_threads(1)

model = nn.Sequential(nn.Linear(16, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64),
                      nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 3))
model.add_module("emb", nn.Embedding(100, 16))

decay, no_decay = [], []
for name, p in model.named_parameters():
    if not p.requires_grad:
        continue
    # rule of thumb: decay matrices (dim >= 2), not biases or norm gains (dim 1)
    (decay if p.dim() >= 2 else no_decay).append(name)
print("decay   :", decay)
print("no decay:", no_decay)

opt = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": 0.05},
    {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0.0},
], lr=1e-3)
print([g["weight_decay"] for g in opt.param_groups], [len(g["params"]) for g in opt.param_groups])
```

What you should see:

```text
decay   : ['0.weight', '3.weight', '6.weight', 'emb.weight']
no decay: ['0.bias', '1.weight', '1.bias', '3.bias', '4.weight', '4.bias', '6.bias']
[0.05, 0.0] [4, 7]
```

The `dim() >= 2` rule is a good default; embeddings are matrices and get decayed here, although some recipes exclude them as well.

!!! tip "Weight decay and normalization"
    For weights followed by BatchNorm/LayerNorm (scale-invariant, 11.5), decay does not regularize the function at all: it shrinks $\|W\|$, which *raises* the effective learning rate $\eta/\|W\|^2$. Equilibrium between gradient growth and decay sets an effective learning rate $\propto\sqrt{\eta\lambda}$ (Wan et al. 2021). This is why "weight decay" still matters in normalized networks, and why tuning $\eta$ and $\lambda$ jointly is more efficient than tuning them separately (Exercise 11.13.14 simulates this).

## 11.9 Label smoothing and mixup

### Label smoothing

Cross-entropy with one-hot targets is minimized only as the correct logit's margin goes to infinity, which pushes weights to grow and makes predictions over-confident. **Label smoothing** (Szegedy et al., 2016) replaces the one-hot target $e_y$ by
$$
q=(1-\varepsilon)\,e_y+\frac{\varepsilon}{K}\mathbf 1,
\qquad
\mathcal L_\varepsilon=-\sum_k q_k\log p_k=(1-\varepsilon)\,\mathrm{CE}(p,y)+\varepsilon\cdot\frac1K\sum_k(-\log p_k).
$$
The second term is the cross-entropy to the uniform distribution. The minimizer now has finite logits: the optimal probabilities equal $q$, so the optimal logit gap between the true class and any other class is
$$
\Delta^\star=\log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K}.
$$
PyTorch exposes this as `nn.CrossEntropyLoss(label_smoothing=ε)`.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
K, eps = 5, 0.1
logits, y = torch.randn(8, K), torch.randint(0, K, (8,))
builtin = nn.CrossEntropyLoss(label_smoothing=eps)(logits, y)
logp = logits.log_softmax(1)
manual = ((1 - eps) * nn.functional.nll_loss(logp, y) + eps * (-logp.mean(1)).mean())
q = torch.full((8, K), eps / K); q[torch.arange(8), y] += 1 - eps
soft = nn.CrossEntropyLoss()(logits, q)              # probabilities as targets
print(f"builtin {builtin:.6f}  manual {manual:.6f}  soft-target {soft:.6f}")

# optimize free logits for one example: the gap converges to the predicted value
z = torch.zeros(K, requires_grad=True)
opt = torch.optim.SGD([z], lr=1.0)
for _ in range(3000):
    loss = nn.functional.cross_entropy(z[None], torch.tensor([0]), label_smoothing=eps)
    opt.zero_grad(); loss.backward(); opt.step()
gap = (z[0] - z[1]).item()
print(f"learned gap {gap:.4f}   theory {math.log((1 - eps + eps / K) / (eps / K)):.4f}")
print(f"min loss {loss.item():.4f}  = entropy of q {-(q[0] * q[0].log()).sum().item():.4f}")
```

What you should see:

```text
builtin 1.899312  manual 1.899312  soft-target 1.899312
learned gap 3.8286   theory 3.8286
min loss 0.3897  = entropy of q 0.3897
```

The three formulations agree; the logit gap converges to $\log(0.92/0.02)=3.83$; and the minimum loss is the entropy of the smoothed target (not zero), which is why smoothed training losses plateau at a positive value.

Label smoothing usually improves accuracy and calibration of the *predictions*, but it erases information about relative similarity between wrong classes in the logits, which hurts knowledge distillation (Müller et al., 2019). For regression there is no direct analog; for physics surrogate models, do not smooth labels that are measured quantities.

### Mixup and CutMix

**Mixup** (Zhang et al., 2018) trains on convex combinations of pairs of examples and their labels: $\tilde x=\lambda x_i+(1-\lambda)x_j$, $\tilde y=\lambda y_i+(1-\lambda)y_j$, $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$. It encourages linear behavior between training points. **CutMix** pastes a rectangle from one image into another and mixes labels by area. Because cross-entropy is linear in the target, mixing labels is the same as mixing losses:

```python
import torch
from torch import nn
torch.set_num_threads(1)

def mixup(x, y, num_classes, alpha, generator):
    lam = torch.distributions.Beta(alpha, alpha).sample().item() if alpha > 0 else 1.0
    perm = torch.randperm(x.shape[0], generator=generator)
    y1 = nn.functional.one_hot(y, num_classes).float()
    return lam * x + (1 - lam) * x[perm], lam * y1 + (1 - lam) * y1[perm], lam, perm

torch.manual_seed(0)
g = torch.Generator().manual_seed(0)
x, y = torch.randn(16, 10), torch.randint(0, 4, (16,))
model = nn.Linear(10, 4)
xm, ym, lam, perm = mixup(x, y, 4, alpha=0.4, generator=g)
logits = model(xm)
loss_soft = nn.functional.cross_entropy(logits, ym)
loss_mix = lam * nn.functional.cross_entropy(logits, y) + (1 - lam) * nn.functional.cross_entropy(logits, y[perm])
print(f"lambda {lam:.4f}   soft-label loss {loss_soft:.6f}   mixed losses {loss_mix:.6f}")
```

What you should see:

```text
lambda 0.0973   soft-label loss 1.339504   mixed losses 1.339504
```

!!! warning "Regularization changes what the training loss means"
    With label smoothing, mixup, dropout or augmentation, the training loss is computed on a perturbed problem and is not comparable with the validation loss. Compare models with clean validation metrics, and when diagnosing under- or over-fitting, evaluate the *training set* in eval mode without perturbations.

## 11.10 Data augmentation

Augmentation encodes prior knowledge as invariances: if the label does not change when the input is transformed by $g\in G$, train on $(gx,y)$ with random $g$. The effective training set grows, and the model is pushed towards $f(gx)\approx f(x)$. Three rules:

1. **Only label-preserving transformations.** Flipping a "6" makes a "9"; rotating a crystal changes the direction of a vector property (forces rotate with the structure: augment inputs *and* targets equivariantly).
2. **Train-time only** (except test-time augmentation, below). Validation and test data must not be randomly perturbed.
3. **Inside the data pipeline**, on the fly, with seeded randomness ([Chapter 9](09-data-pipelines.md)) — not as a pre-computed enlarged dataset, which wastes memory and fixes the augmentations.

Image augmentations are usually written with `torchvision.transforms.v2`; the core ones are simple tensor operations, shown here batched and without dependencies:

```python
import torch
torch.set_num_threads(1)

def random_hflip(x, p, g):                          # x: (N, C, H, W)
    flip = torch.rand(x.shape[0], generator=g) < p
    out = x.clone()
    out[flip] = out[flip].flip(-1)
    return out

def random_crop(x, size, pad, g):
    N, C, H, W = x.shape
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    i = torch.randint(0, H + 2 * pad - size + 1, (N,), generator=g)
    j = torch.randint(0, W + 2 * pad - size + 1, (N,), generator=g)
    return torch.stack([xp[n, :, i[n]:i[n] + size, j[n]:j[n] + size] for n in range(N)])

def gaussian_noise(x, std, g):
    return x + std * torch.randn(x.shape, generator=g)

g = torch.Generator().manual_seed(0)
x = torch.arange(2 * 1 * 4 * 4, dtype=torch.float32).view(2, 1, 4, 4)
print(random_hflip(x, 1.0, g)[0, 0, 0].tolist(), "<- first row flipped")
print(random_crop(x, 4, 1, g).shape)
print(round((gaussian_noise(x, 0.1, g) - x).std().item(), 3))
```

What you should see:

```text
[3.0, 2.0, 1.0, 0.0] <- first row flipped
torch.Size([2, 1, 4, 4])
0.09
```

For scientific data the natural augmentations are physical symmetries: random rotations and reflections of atomic coordinates (with forces and dipoles rotated accordingly), permutations of identical atoms, translations, periodic-image shifts of the unit cell, time reversal for reversible dynamics, gauge transformations. Building the symmetry into the architecture (equivariant networks, [Chapter 17](17-graph-neural-networks.md) and [Chapter 28](28-ml-interatomic-potentials.md)) makes it exact; augmentation makes it approximate but works with any model. Worked example 11.12.4 compares both.

**Test-time augmentation (TTA)** averages predictions over several augmented copies of each test input. It is a cheap ensemble over the symmetry group and often gains a little accuracy; it is not a substitute for training-time augmentation.

## 11.11 Weight averaging: EMA and SWA

Stochastic optimization ends in a noisy neighbourhood of a minimum. Averaging the *weights* along the trajectory reduces that noise and tends to find flatter, better-generalizing solutions (Polyak averaging; Izmailov et al. 2018).

* **EMA:** keep a shadow copy $\bar\theta\leftarrow\beta\bar\theta+(1-\beta)\theta$ after every optimizer step ($\beta=0.999$–$0.9999$). Evaluate and deploy the shadow copy. Ubiquitous in diffusion models ([Chapter 20](20-diffusion-flow-matching.md)), self-supervised learning (the BYOL "target network", [Chapter 21](21-self-supervised-finetuning.md)) and large-scale training.
* **SWA:** equal-weight average of the weights at the end of each epoch (or every $c$ steps) during a final phase run with a constant or cyclic learning rate (`SWALR`).

Both are provided by `torch.optim.swa_utils.AveragedModel`. Buffers (BatchNorm running statistics) are *not* averaged by default (`use_buffers=False`; they are then copied from the live model at every update, so they belong to the live weights, not to the averaged ones); either average them too (`use_buffers=True`) or recompute them with `update_bn(loader, averaged_model)`, which runs a pass over the training data in train mode with `momentum=None` (cumulative average).

```python
import copy
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.05)
ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9), use_buffers=True)
manual = copy.deepcopy(model)

X, y = torch.randn(256, 4), torch.randn(256, 1)
for step in range(30):
    idx = torch.randint(0, 256, (32,))
    loss = nn.functional.mse_loss(model(X[idx]), y[idx])
    opt.zero_grad(); loss.backward(); opt.step()
    ema.update_parameters(model)
    with torch.no_grad():                           # the same update by hand
        for (name, pm), pe in zip(model.state_dict().items(), manual.state_dict().values()):
            if step == 0 or not pe.is_floating_point():
                pe.copy_(pm)                        # first update copies; integer buffers are copied
            else:
                pe.lerp_(pm, 1 - 0.9)

sd_ema = {k.removeprefix("module."): v for k, v in ema.state_dict().items() if k != "n_averaged"}
same = all(torch.allclose(sd_ema[k], v, atol=1e-6) for k, v in manual.state_dict().items() if v.is_floating_point())
print("AveragedModel EMA == manual EMA (float tensors):", same)
print("n_averaged:", ema.n_averaged.item())
print("num_batches_tracked live / EMA:", model[1].num_batches_tracked.item(), ema.module[1].num_batches_tracked.item())
dist = sum((a - b).norm() ** 2 for a, b in zip(model.parameters(), ema.module.parameters())) ** 0.5
print(f"distance between live and EMA weights: {dist.item():.4f}")
```

What you should see:

```text
AveragedModel EMA == manual EMA (float tensors): True
n_averaged: 30
num_batches_tracked live / EMA: 30 20
distance between live and EMA weights: 0.0830
```

`AveragedModel` stores the wrapped copy as `.module` (so state-dict keys get a `module.` prefix) and counts updates in `n_averaged`. Its **first** `update_parameters` call copies the model instead of averaging (our manual version mimics this with `step == 0`). With `use_buffers=True` the floating-point BatchNorm running statistics are averaged like parameters; the integer buffer `num_batches_tracked` goes through the same EMA formula with integer truncation (20 instead of 30 here), which is harmless because BatchNorm only reads it when `momentum=None`.

!!! warning "EMA pitfalls"
    * With $\beta=0.9999$ the EMA "remembers" the last $\sim1/(1-\beta)=10^4$ steps; in short runs it is dominated by the random initial weights. Use a warmup of the decay (e.g. $\beta_t=\min(\beta,(1+t)/(10+t))$) or start averaging later.
    * Evaluate the EMA model in `eval()` mode and save it in checkpoints ([Chapter 10](10-training-loop.md)); resuming without it restarts the average.
    * If the model has BatchNorm and you average only parameters, the averaged weights come with mismatched statistics: call `update_bn`.

## 11.12 Worked examples

### 11.12.1 Making a 30-layer plain MLP trainable

We compare four set-ups on the same regression task: PyTorch default init, Kaiming init, default init with LayerNorm, and Kaiming init with zero-initialized residual branches. We report the training loss after a fixed budget.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(512, 16)
y = torch.sin(X[:, :3].sum(1, keepdim=True)) + 0.5 * X[:, 3:4] ** 2

class ResBlock(nn.Module):
    def __init__(self, d, zero):
        super().__init__()
        self.f1, self.f2 = nn.Linear(d, d), nn.Linear(d, d)
        nn.init.kaiming_normal_(self.f1.weight, nonlinearity="relu"); nn.init.zeros_(self.f1.bias)
        if zero:
            nn.init.zeros_(self.f2.weight); nn.init.zeros_(self.f2.bias)
    def forward(self, h):
        return h + self.f2(torch.relu(self.f1(h)))

def plain(depth, width, init, norm):
    layers = [nn.Linear(16, width)]
    for _ in range(depth):
        lin = nn.Linear(width, width)
        if init == "kaiming":
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu"); nn.init.zeros_(lin.bias)
        layers += ([nn.LayerNorm(width)] if norm else []) + [nn.ReLU(), lin]
    return nn.Sequential(*layers, nn.ReLU(), nn.Linear(width, 1))

configs = {
    "default init":         lambda: plain(30, 64, "default", False),
    "kaiming init":         lambda: plain(30, 64, "kaiming", False),
    "default + LayerNorm":  lambda: plain(30, 64, "default", True),
    "residual, zero-init":  lambda: nn.Sequential(nn.Linear(16, 64), *[ResBlock(64, True) for _ in range(15)], nn.Linear(64, 1)),
}
for name, make in configs.items():
    torch.manual_seed(1)
    net = make()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(150):
        loss = nn.functional.mse_loss(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"{name:22s} final train MSE {loss.item():.4f}")
print(f"variance of target      {y.var().item():.4f}")
```

What you should see:

```text
default init           final train MSE 1.0443
kaiming init           final train MSE 0.0012
default + LayerNorm    final train MSE 0.0982
residual, zero-init    final train MSE 0.0005
variance of target      1.0463
```

Interpretation. A loss equal to the target variance (1.04) means the network predicts a constant: with the default init the activations have collapsed at depth 30 and even Adam, which rescales the tiny gradients, does not get going within 150 steps. Kaiming initialization and zero-initialized residual blocks (which start as the identity, so depth costs nothing at initialization) train to a small loss; LayerNorm, which re-standardizes every layer regardless of the weight scale, rescues the default init but converges more slowly in this budget. In practice modern architectures combine residual connections with normalization *and* careful initialization.

### 11.12.2 BatchNorm versus GroupNorm at small batch size

A 1D CNN classifies noisy sinusoids by frequency. We train with batch size 4 (1500 steps) and batch size 64 (400 steps) using BatchNorm or GroupNorm, then evaluate on 500 test signals both in eval mode and with the batch statistics of the test batch.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
def make_data(n):
    k = torch.randint(0, 4, (n,))
    t = torch.linspace(0, 1, 64)
    phase = 2 * math.pi * torch.rand(n, 1)
    x = torch.sin(2 * math.pi * (2 + 2 * k[:, None]) * t + phase) + 0.8 * torch.randn(n, 64)
    return x[:, None, :], k
Xtr, ytr = make_data(512)
Xte, yte = make_data(500)

def net(norm):
    N = (lambda c: nn.BatchNorm1d(c)) if norm == "bn" else (lambda c: nn.GroupNorm(4, c))
    return nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), N(16), nn.ReLU(),
                         nn.Conv1d(16, 16, 5, padding=2), N(16), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(16, 4))

for norm in ("bn", "gn"):
    for bs, steps in ((4, 1500), (64, 400)):
        torch.manual_seed(1)
        m = net(norm)
        opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        g = torch.Generator().manual_seed(1)
        for step in range(steps):
            idx = torch.randint(0, 512, (bs,), generator=g)
            m.train()
            opt.zero_grad(); nn.functional.cross_entropy(m(Xtr[idx]), ytr[idx]).backward(); opt.step()
        with torch.no_grad():
            m.eval()
            acc_eval = (m(Xte).argmax(1) == yte).float().mean().item()
            m.train()                                    # batch statistics of the 500 test inputs
            acc_batch = (m(Xte).argmax(1) == yte).float().mean().item()
        print(f"{norm} batch {bs:2d}: test acc, eval mode {acc_eval:.3f}   with batch statistics {acc_batch:.3f}")
```

What you should see:

```text
bn batch  4: test acc, eval mode 0.934   with batch statistics 0.932
bn batch 64: test acc, eval mode 0.970   with batch statistics 0.960
gn batch  4: test acc, eval mode 0.968   with batch statistics 0.968
gn batch 64: test acc, eval mode 0.964   with batch statistics 0.964
```

GroupNorm uses per-example statistics, so its two numbers are identical and its accuracy is the same at both batch sizes. BatchNorm matches GroupNorm at batch size 64 but loses about three to four points at batch size 4: every training step normalized with the statistics of only four signals, a noisy and biased version of the population statistics that the running averages (used in eval mode) converge to. Here the eval-mode and batch-statistics numbers of BatchNorm happen to be close; with smaller or non-i.i.d. batches the gap between them grows (the train/eval discrepancy of 11.5). Each configuration gets a single run; in a real comparison, repeat over seeds as in [Chapter 10](10-training-loop.md).

### 11.12.3 A regularization ablation on a small, noisy dataset

On a two-spirals problem with 20 % label noise and only 300 training points, we add one regularizer at a time to an over-parameterized MLP and report clean test accuracy, using the same seed and budget for each.

```python
import math, copy
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
torch.set_num_threads(1)

def spirals(n, noise, g):
    t = torch.sqrt(torch.rand(n, generator=g)) * 3 * math.pi
    lab = torch.randint(0, 2, (n,), generator=g)
    sign = 2 * lab.float() - 1
    x = torch.stack([sign * t * torch.cos(t), sign * t * torch.sin(t)], 1) / 10
    return x + noise * torch.randn(n, 2, generator=g), lab

g = torch.Generator().manual_seed(0)
Xtr, ytr = spirals(300, 0.03, g)
flip = torch.rand(300, generator=g) < 0.2
ytr_noisy = torch.where(flip, 1 - ytr, ytr)
Xte, yte = spirals(2000, 0.03, g)

def run(dropout=0.0, wd=0.0, smooth=0.0, ema=False, epochs=300):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Dropout(dropout),
                      nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 2))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd)
    avg = AveragedModel(m, multi_avg_fn=get_ema_multi_avg_fn(0.98)) if ema else None
    gen = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(300, generator=gen).split(50):
            loss = nn.functional.cross_entropy(m(Xtr[idx]), ytr_noisy[idx], label_smoothing=smooth)
            opt.zero_grad(); loss.backward(); opt.step()
            if avg is not None:
                avg.update_parameters(m)
    final = avg.module if avg is not None else m
    final.eval()
    with torch.no_grad():
        return (final(Xte).argmax(1) == yte).float().mean().item(), (final(Xtr).argmax(1) == ytr_noisy).float().mean().item()

for name, kw in [("baseline", {}), ("dropout 0.3", {"dropout": 0.3}), ("AdamW wd 0.5", {"wd": 0.5}),
                 ("label smoothing 0.2", {"smooth": 0.2}), ("EMA 0.98", {"ema": True}),
                 ("dropout + wd + EMA", {"dropout": 0.3, "wd": 0.5, "ema": True})]:
    te, tr = run(**kw)
    print(f"{name:20s} clean test acc {te:.3f}   fit to noisy train labels {tr:.3f}")
```

What you should see:

```text
baseline             clean test acc 0.929   fit to noisy train labels 0.853
dropout 0.3          clean test acc 0.936   fit to noisy train labels 0.820
AdamW wd 0.5         clean test acc 0.904   fit to noisy train labels 0.777
label smoothing 0.2  clean test acc 0.931   fit to noisy train labels 0.853
EMA 0.98             clean test acc 0.929   fit to noisy train labels 0.860
dropout + wd + EMA   clean test acc 0.900   fit to noisy train labels 0.763
```

Reading the table: a perfect classifier would agree with only 80 % of the noisy training labels, so a fit above 0.8 means memorized noise. With this budget the baseline fits 85 % and has started to memorize. Dropout reduces the memorization and gives the best test accuracy; strong decoupled weight decay (0.5) over-regularizes this small network (it fits less than 80 % and loses accuracy); label smoothing and EMA change little here; and the combination inherits the over-regularization of the weight decay. Regularizers are not free and their effects are not additive: tune their strengths, one at a time, on validation data. With one seed per configuration, differences of about one percentage point are within noise — the discipline of [Chapter 10](10-training-loop.md) (several seeds, paired comparison) applies to ablations too.

### 11.12.4 Symmetry augmentation for a physical model

We learn the potential energy of 2D clusters of four identical particles interacting by a Morse pair potential, $E=\sum_{i<j}\big[(1-e^{-2(r_{ij}-1.12)})^2-1\big]$, from raw Cartesian coordinates. The training configurations come from a limited range of orientations (the cluster was generated and then rotated by at most ±20°); the test configurations are rotated uniformly. Without augmentation, a coordinate-based MLP has never seen most orientations. With random rotation and permutation augmentation, it learns the invariance approximately. An invariant feature model (sorted pair distances) is exact by construction.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

def energy(pos):                                     # pos: (N, 4, 2)
    d = torch.cdist(pos, pos)
    iu = torch.triu_indices(4, 4, 1)
    r = d[:, iu[0], iu[1]]
    return ((1 - torch.exp(-2.0 * (r - 1.12))) ** 2 - 1).sum(1)    # Morse pair potential

def rotate(pos, angle):
    c, s = torch.cos(angle), torch.sin(angle)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)   # (N, 2, 2)
    return pos @ R.transpose(1, 2)

def sample(n, max_angle, g):
    base = torch.tensor([[0., 0.], [1.12, 0.], [0.56, 0.97], [1.68, 0.97]])
    pos = base + 0.12 * torch.randn(n, 4, 2, generator=g)
    pos = pos - pos.mean(1, keepdim=True)
    ang = (2 * torch.rand(n, generator=g) - 1) * max_angle
    return rotate(pos, ang)

g = torch.Generator().manual_seed(0)
Ptr = sample(2000, math.radians(20), g); Etr = energy(Ptr)
Pte = sample(2000, math.pi, g);          Ete = energy(Pte)
mu, sd = Etr.mean(), Etr.std()

def pair_features(pos):
    d = torch.cdist(pos, pos)
    iu = torch.triu_indices(4, 4, 1)
    return d[:, iu[0], iu[1]].sort(1).values        # invariant to rotation and permutation

def train(features, augment, epochs=60):
    torch.manual_seed(0)
    din = features(Ptr[:2]).shape[1]
    m = nn.Sequential(nn.Linear(din, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    gen = torch.Generator().manual_seed(1)
    for _ in range(epochs):
        for idx in torch.randperm(2000, generator=gen).split(64):
            p = Ptr[idx]
            if augment:
                p = rotate(p, 2 * math.pi * torch.rand(len(idx), generator=gen))
                p = p[:, torch.randperm(4, generator=gen)]            # permute identical atoms
            loss = nn.functional.mse_loss(m(features(p)).squeeze(1), (Etr[idx] - mu) / sd)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = m(features(Pte)).squeeze(1) * sd + mu
    return (pred - Ete).abs().mean().item()

coords = lambda p: p.flatten(1)
print(f"energy spread (std) on test set: {Ete.std().item():.3f}")
print(f"coordinates, no augmentation : test MAE {train(coords, False):.3f}")
print(f"coordinates, rot+perm augment: test MAE {train(coords, True):.3f}")
print(f"sorted pair distances        : test MAE {train(pair_features, False):.3f}")
```

What you should see:

```text
energy spread (std) on test set: 0.608
coordinates, no augmentation : test MAE 26.840
coordinates, rot+perm augment: test MAE 0.379
sorted pair distances        : test MAE 0.083
```

The un-augmented coordinate model fails catastrophically on unseen orientations: its error is about 40 times the spread of the energies, because an MLP on raw coordinates extrapolates wildly outside the narrow band of training orientations. Random rotations and permutations bring the error below the spread of the energies, but the invariant-feature model is still about five times more accurate, because the symmetry is exact rather than learned from finitely many augmented samples. This is the motivation for the invariant and equivariant architectures of [Chapter 17](17-graph-neural-networks.md) and [Chapter 28](28-ml-interatomic-potentials.md).

## 11.13 Exercises with full solutions

### Exercise 11.13.1 ★ — Fans and standard deviations

For the weights of `nn.Linear(512, 128)`, `nn.Conv2d(64, 128, 3)` and `nn.Conv2d(64, 64, 3, groups=64)` (depthwise), compute by hand $n_\text{in}$, $n_\text{out}$, the Xavier-normal standard deviation and the Kaiming-normal (ReLU, fan-in) standard deviation. Verify with `nn.init`.

<details markdown="1"><summary>Solution</summary>

By hand: Linear: $n_\text{in}=512$, $n_\text{out}=128$; Xavier $\sqrt{2/640}=0.0559$; Kaiming $\sqrt{2/512}=0.0625$. Conv: weight `(128, 64, 3, 3)`, $n_\text{in}=64\cdot9=576$, $n_\text{out}=128\cdot9=1152$; Xavier $\sqrt{2/1728}=0.0340$; Kaiming $\sqrt{2/576}=0.0589$. Depthwise: weight `(64, 1, 3, 3)`, $n_\text{in}=9$, $n_\text{out}=576$; Xavier $\sqrt{2/585}=0.0585$; Kaiming $\sqrt{2/9}=0.471$.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
for layer in [nn.Linear(512, 128), nn.Conv2d(64, 128, 3), nn.Conv2d(64, 64, 3, groups=64)]:
    w = layer.weight
    fi, fo = nn.init._calculate_fan_in_and_fan_out(w)
    big = torch.empty(200, *w.shape[1:])          # more samples for a precise empirical std
    nn.init.xavier_normal_(w)
    xs = math.sqrt(2 / (fi + fo))
    nn.init.kaiming_normal_(w, nonlinearity="relu")
    ks = math.sqrt(2 / fi)
    print(f"{str(tuple(w.shape)):16s} fan_in {fi:4d} fan_out {fo:5d}  xavier {xs:.4f}  kaiming {ks:.4f}  "
          f"empirical kaiming {w.std().item():.4f}")
```

What you should see:

```text
(128, 512)       fan_in  512 fan_out   128  xavier 0.0559  kaiming 0.0625  empirical kaiming 0.0624
(128, 64, 3, 3)  fan_in  576 fan_out  1152  xavier 0.0340  kaiming 0.0589  empirical kaiming 0.0591
(64, 1, 3, 3)    fan_in    9 fan_out   576  xavier 0.0585  kaiming 0.4714  empirical kaiming 0.4770
```

The empirical standard deviation of the depthwise kernel (only 576 numbers) is noisier than the others; the formulas match. Note how small the fan-in of a depthwise convolution is: Kaiming gives large weights there, as it should, because each output sums only 9 inputs.

</details>

### Exercise 11.13.2 ★ — Why the default `Linear` variance is $1/(3n_\text{in})$

Show analytically that `kaiming_uniform_(w, a=math.sqrt(5))` samples from $U(-1/\sqrt{n},1/\sqrt n)$, compute its variance, and confirm numerically for $n=50$ and $n=5000$.

<details markdown="1"><summary>Solution</summary>

Gain: $g=\sqrt{2/(1+a^2)}=\sqrt{2/6}=1/\sqrt3$. Kaiming-uniform bound: $b=g\sqrt{3/n}=\frac{1}{\sqrt3}\sqrt{\frac3n}=\frac1{\sqrt n}$. Variance of $U(-b,b)$: $b^2/3=1/(3n)$.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
for n in (50, 5000):
    w = torch.empty(2000, n)
    nn.init.kaiming_uniform_(w, a=math.sqrt(5))
    print(f"n={n:5d}  max|w|*sqrt(n) = {w.abs().max().item() * math.sqrt(n):.4f}   var*3n = {w.var().item() * 3 * n:.4f}")
```

What you should see:

```text
n=   50  max|w|*sqrt(n) = 1.0000   var*3n = 0.9970
n= 5000  max|w|*sqrt(n) = 1.0000   var*3n = 1.0004
```

Both normalized quantities are 1, as derived.

</details>

### Exercise 11.13.3 ★ — Running statistics by hand

A `BatchNorm1d(1)` with default momentum sees the same batch (mean 5, biased variance 4, batch size 5) $k$ times in train mode. Derive `running_mean` and `running_var` after $k$ steps and verify for $k=1,10,50$.

<details markdown="1"><summary>Solution</summary>

With $m=0.1$, $\hat\mu_k=(1-0.9^k)\cdot5$ (starting from 0) and $\hat\sigma^2_k=0.9^k\cdot1+(1-0.9^k)\cdot\frac{5}{4}\cdot4=0.9^k+5(1-0.9^k)$, because the running variance starts at 1 and tracks the unbiased variance $\frac{n}{n-1}\sigma^2=5$.

```python
import torch
from torch import nn
torch.set_num_threads(1)

x = torch.tensor([[1.], [3.], [5.], [7.], [9.]])          # mean 5, biased variance 8
print("batch mean", x.mean().item(), " biased var", x.var(unbiased=False).item())
x = 5 + (x - 5) / x.std(unbiased=False) * 2                # rescale to biased variance 4
print("rescaled: mean", round(x.mean().item(), 4), " biased var", round(x.var(unbiased=False).item(), 4))
for k in (1, 10, 50):
    bn = nn.BatchNorm1d(1)
    for _ in range(k):
        bn(x)
    th_mean = (1 - 0.9 ** k) * 5
    th_var = 0.9 ** k + (1 - 0.9 ** k) * 5
    print(f"k={k:2d} running_mean {bn.running_mean.item():.4f} (theory {th_mean:.4f})  "
          f"running_var {bn.running_var.item():.4f} (theory {th_var:.4f})")
```

What you should see:

```text
batch mean 5.0  biased var 8.0
rescaled: mean 5.0  biased var 4.0
k= 1 running_mean 0.5000 (theory 0.5000)  running_var 1.4000 (theory 1.4000)
k=10 running_mean 3.2566 (theory 3.2566)  running_var 3.6053 (theory 3.6053)
k=50 running_mean 4.9742 (theory 4.9742)  running_var 4.9794 (theory 4.9794)
```

The running variance converges to 5, not 4: PyTorch stores the unbiased estimate. After 50 identical steps the running statistics have essentially converged ($0.9^{50}\approx0.005$); after 10 they are still 35 % off, which is why a model evaluated after very few training steps behaves strangely in eval mode.

</details>

### Exercise 11.13.4 ★ — LayerNorm from scratch

Write `MyLayerNorm(normalized_shape, eps=1e-5)` with learnable `weight` and `bias`, supporting a tuple `normalized_shape` over the trailing dimensions. Check forward outputs and the gradients of input, weight and bias against `nn.LayerNorm`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

class MyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.shape))
        self.bias = nn.Parameter(torch.zeros(self.shape))
    def forward(self, x):
        dims = tuple(range(-len(self.shape), 0))
        mu = x.mean(dims, keepdim=True)
        var = x.var(dims, unbiased=False, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias

torch.manual_seed(0)
x = torch.randn(3, 4, 5, 6)
ref, mine = nn.LayerNorm([5, 6]), MyLayerNorm((5, 6))
with torch.no_grad():
    ref.weight.normal_(); ref.bias.normal_()
mine.load_state_dict(ref.state_dict())
x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
w = torch.randn(3, 4, 5, 6)
(ref(x1) * w).sum().backward(); (mine(x2) * w).sum().backward()
print("forward:", torch.allclose(ref(x), mine(x), atol=1e-5))
print("grad x:", torch.allclose(x1.grad, x2.grad, atol=1e-5),
      " grad weight:", torch.allclose(ref.weight.grad, mine.weight.grad, atol=1e-4),
      " grad bias:", torch.allclose(ref.bias.grad, mine.bias.grad, atol=1e-4))
```

What you should see:

```text
forward: True
grad x: True  grad weight: True  grad bias: True
```

The statistics are computed over the trailing `len(normalized_shape)` dimensions with the biased variance; `weight` and `bias` have shape `normalized_shape` and broadcast over the leading dimensions.

</details>

### Exercise 11.13.5 ★ — The variance that dropout adds

For inverted dropout with rate $p$ on a constant input $x$, show $\mathbb E[y]=x$ and $\operatorname{Var}[y]=x^2\,p/(1-p)$. Verify for $p\in\{0.1,0.5,0.8\}$.

<details markdown="1"><summary>Solution</summary>

$y=x\,m/(1-p)$ with $m\sim\mathrm{Bernoulli}(1-p)$: $\mathbb E[y]=x$, $\mathbb E[y^2]=x^2(1-p)/(1-p)^2=x^2/(1-p)$, so $\operatorname{Var}[y]=x^2\big(\frac1{1-p}-1\big)=x^2\frac{p}{1-p}$.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
x = torch.full((1_000_000,), 2.0)
for p in (0.1, 0.5, 0.8):
    y = nn.functional.dropout(x, p)
    print(f"p={p}: mean {y.mean().item():.4f}  var {y.var().item():.4f}  theory {4 * p / (1 - p):.4f}")
```

What you should see:

```text
p=0.1: mean 2.0010  var 0.4427  theory 0.4444
p=0.5: mean 2.0009  var 4.0000  theory 4.0000
p=0.8: mean 1.9949  var 15.9693  theory 16.0000
```

At $p=0.8$ the noise variance is four times the squared signal: high dropout rates inject a lot of noise, which is why rates above 0.5 are rare except on inputs or embeddings.

</details>

### Exercise 11.13.6 ★★ — The leaky-ReLU gain

Show that for $z\sim\mathcal N(0,\sigma^2)$ and $\phi(z)=\max(z,az)$, $\mathbb E[\phi(z)^2]=\frac{1+a^2}{2}\sigma^2$, deduce the gain $\sqrt{2/(1+a^2)}$, and verify numerically for $a=0.01, 0.2, 1$ against `nn.init.calculate_gain`.

<details markdown="1"><summary>Solution</summary>

By symmetry half of the mass is positive: $\mathbb E[\phi^2]=\tfrac12\mathbb E[z^2\mid z>0]+\tfrac12a^2\mathbb E[z^2\mid z<0]=\tfrac12\sigma^2+\tfrac12a^2\sigma^2$. Keeping $n\sigma_w^2\mathbb E[\phi^2]/\sigma^2=1$ gives $\sigma_w=\sqrt{2/(1+a^2)}/\sqrt n$, i.e. gain $\sqrt{2/(1+a^2)}$. For $a=1$ (identity) the gain is 1.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
z = torch.randn(2_000_000) * 3.0
for a in (0.01, 0.2, 1.0):
    second = nn.functional.leaky_relu(z, a).pow(2).mean().item() / 9.0
    print(f"a={a:4.2f}: E[phi^2]/sigma^2 {second:.4f} theory {(1 + a * a) / 2:.4f}   "
          f"gain {(1 / second) ** 0.5:.4f}  torch {nn.init.calculate_gain('leaky_relu', a):.4f}")
```

What you should see:

```text
a=0.01: E[phi^2]/sigma^2 0.4992 theory 0.5000   gain 1.4154  torch 1.4141
a=0.20: E[phi^2]/sigma^2 0.5191 theory 0.5200   gain 1.3879  torch 1.3868
a=1.00: E[phi^2]/sigma^2 0.9996 theory 1.0000   gain 1.0002  torch 1.0000
```

</details>

### Exercise 11.13.7 ★★ — RMSNorm with a gradient check

Implement `MyRMSNorm(d, eps)` (learnable scale only), compare with `nn.RMSNorm`, and run `torch.autograd.gradcheck` on your implementation in double precision.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

class MyRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

torch.manual_seed(0)
x = torch.randn(4, 7, 16)
ref, mine = nn.RMSNorm(16, eps=1e-6), MyRMSNorm(16, 1e-6)
with torch.no_grad():
    ref.weight.uniform_(0.5, 1.5)
mine.load_state_dict(ref.state_dict())
print("matches nn.RMSNorm:", torch.allclose(ref(x), mine(x), atol=1e-6))

mine_d = MyRMSNorm(16).double()
xd = torch.randn(3, 16, dtype=torch.float64, requires_grad=True)
print("gradcheck input:", torch.autograd.gradcheck(lambda t: mine_d(t), (xd,)))
print("output RMS per row:", [round(v, 4) for v in MyRMSNorm(16)(x).pow(2).mean(-1).sqrt()[0, :3].tolist()])
```

What you should see:

```text
matches nn.RMSNorm: True
gradcheck input: True
output RMS per row: [1.0, 1.0, 1.0]
```

`torch.rsqrt` computes $1/\sqrt{\cdot}$ in one kernel. With unit weights, each row of the output has root-mean-square 1 (up to $\epsilon$).

</details>

### Exercise 11.13.8 ★★ — Folding `Linear` + `BatchNorm1d`

Write `fold_linear_bn(lin, bn)` that returns a single `nn.Linear` equal to `bn(lin(x))` in eval mode. Test it after giving the BatchNorm non-trivial running statistics and affine parameters, both with and without a bias in `lin`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

@torch.no_grad()
def fold_linear_bn(lin, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    out = nn.Linear(lin.in_features, lin.out_features, bias=True)
    out.weight.copy_(lin.weight * s[:, None])
    b = lin.bias if lin.bias is not None else torch.zeros(lin.out_features)
    out.bias.copy_(s * (b - bn.running_mean) + bn.bias)
    return out

torch.manual_seed(0)
for bias in (True, False):
    lin, bn = nn.Linear(10, 6, bias=bias), nn.BatchNorm1d(6)
    with torch.no_grad():
        bn.weight.uniform_(0.5, 2); bn.bias.normal_()
        bn.running_mean.normal_(); bn.running_var.uniform_(0.5, 3)
    bn.eval()
    x = torch.randn(32, 10)
    fused = fold_linear_bn(lin, bn)
    with torch.no_grad():
        err = (bn(lin(x)) - fused(x)).abs().max().item()
    print(f"bias={bias}: max abs error {err:.2e}")
```

What you should see:

```text
bias=True: max abs error 4.77e-07
bias=False: max abs error 7.15e-07
```

Errors are at float32 rounding level. The fold is valid only in eval mode, where BatchNorm is a fixed affine map.

</details>

### Exercise 11.13.9 ★★ — Coupled versus decoupled decay on a least-squares problem

On a linear regression with features of very different scales, train with SGD + `weight_decay`, SGD + explicit $L_2$ penalty, Adam + `weight_decay`, and AdamW with the same $\lambda$. Compare the final weights with the closed-form ridge solution and explain which optimizers land on it.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

torch.manual_seed(0)
n, lam = 200, 0.1
X = torch.randn(n, 3) * torch.tensor([1.0, 5.0, 0.2])
w_true = torch.tensor([1.0, -0.5, 2.0])
y = X @ w_true + 0.1 * torch.randn(n)
# ridge for loss (1/2n)||Xw - y||^2 + (lam/2)||w||^2:  (X^T X / n + lam I) w = X^T y / n
ridge = torch.linalg.solve(X.T @ X / n + lam * torch.eye(3), X.T @ y / n)

def fit(opt_cls, wd, penalty, lr, steps=4000):
    w = torch.zeros(3, requires_grad=True)
    opt = opt_cls([w], lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = 0.5 * ((X @ w - y) ** 2).mean() + 0.5 * penalty * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return [round(v, 4) for v in w.tolist()]

print("ridge (closed form):", [round(v, 4) for v in ridge.tolist()])
print("SGD weight_decay    :", fit(torch.optim.SGD, lam, 0.0, 0.03))
print("SGD explicit L2     :", fit(torch.optim.SGD, 0.0, lam, 0.03))
print("Adam weight_decay   :", fit(torch.optim.Adam, lam, 0.0, 0.01))
print("AdamW weight_decay  :", fit(torch.optim.AdamW, lam, 0.0, 0.01))
```

What you should see:

```text
ridge (closed form): [0.9215, -0.5013, 0.6072]
SGD weight_decay    : [0.9215, -0.5013, 0.6072]
SGD explicit L2     : [0.9215, -0.5013, 0.6072]
Adam weight_decay   : [0.9215, -0.5013, 0.6072]
AdamW weight_decay  : [0.9913, -0.5001, 1.9546]
```

SGD with `weight_decay` and SGD with an explicit $L_2$ term converge to the ridge solution: the decay is the gradient of the penalty. Adam with coupled `weight_decay` also minimizes the ridge objective — its fixed point is where the total gradient (data + $\lambda w$) vanishes — although its trajectory is different. AdamW's fixed point is *not* the ridge solution: at convergence the decoupled update requires $\mathrm{adam\_step}(\nabla\mathcal L_\text{data})=-\lambda w$, where the Adam step is normalized per coordinate, so AdamW regularizes each coordinate differently from ridge. Decoupled decay is a different regularizer, not a different optimizer for the same objective.

</details>

### Exercise 11.13.10 ★★ — The optimum under label smoothing

For $K=10$ and $\varepsilon\in\{0.05,0.1,0.3\}$, find the minimum of the smoothed cross-entropy over the probability simplex for a single example, show that it is attained at $p=q$, and compute the minimal loss. Verify by optimizing free logits.

<details markdown="1"><summary>Solution</summary>

$\mathcal L(p)=-\sum_kq_k\log p_k$ is minimized over the simplex at $p=q$ (Gibbs' inequality: $\mathcal L(p)-H(q)=\mathrm{KL}(q\|p)\ge0$), and the minimum is the entropy $H(q)$ with $q_y=1-\varepsilon+\varepsilon/K$, $q_{k\ne y}=\varepsilon/K$.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

K = 10
for eps in (0.05, 0.1, 0.3):
    qy, qo = 1 - eps + eps / K, eps / K
    H = -(qy * math.log(qy) + (K - 1) * qo * math.log(qo))
    z = torch.zeros(K, requires_grad=True)
    opt = torch.optim.LBFGS([z], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(z[None], torch.tensor([3]), label_smoothing=eps)
        loss.backward()
        return loss
    opt.step(closure)
    p = z.softmax(0)
    print(f"eps={eps}: min loss {closure().item():.5f}  H(q) {H:.5f}   p_y {p[3].item():.4f} (q_y {qy:.4f})")
```

What you should see:

```text
eps=0.05: min loss 0.28240  H(q) 0.28240   p_y 0.9549 (q_y 0.9550)
eps=0.1: min loss 0.50029  H(q) 0.50029   p_y 0.9099 (q_y 0.9100)
eps=0.3: min loss 1.17651  H(q) 1.17651   p_y 0.7301 (q_y 0.7300)
```

</details>

### Exercise 11.13.11 ★★ — EMA with a decay warmup

Implement an EMA whose decay ramps as $\beta_t=\min\big(\beta,\frac{1+t}{10+t}\big)$ (with $t$ the number of updates so far), using `AveragedModel` with a custom `avg_fn`. Compare how far the warmup EMA and a constant-$\beta=0.99$ EMA are from the live weights after 20 and 300 steps of training a small model.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
torch.set_num_threads(1)

beta = 0.99
def warmup_ema(avg_p, p, num_averaged):
    t = int(num_averaged)                               # updates done before this one
    b = min(beta, (1 + t) / (10 + t))
    return b * avg_p + (1 - b) * p

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 1))
ema_const = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(beta))
ema_warm = AveragedModel(model, avg_fn=warmup_ema)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
X = torch.randn(512, 8); y = torch.sin(X.sum(1, keepdim=True))

def dist(avg):
    return sum((a - b).pow(2).sum() for a, b in zip(avg.module.parameters(), model.parameters())).sqrt().item()

for step in range(1, 301):
    idx = torch.randint(0, 512, (64,))
    loss = nn.functional.mse_loss(model(X[idx]), y[idx])
    opt.zero_grad(); loss.backward(); opt.step()
    ema_const.update_parameters(model); ema_warm.update_parameters(model)
    if step in (20, 300):
        with torch.no_grad():
            lc = nn.functional.mse_loss(ema_const.module(X), y).item()
            lw = nn.functional.mse_loss(ema_warm.module(X), y).item()
            lm = nn.functional.mse_loss(model(X), y).item()
        print(f"step {step:3d}: distance to live (const, warmup) = ({dist(ema_const):.3f}, {dist(ema_warm):.3f})   "
              f"MSE live {lm:.4f} const {lc:.4f} warmup {lw:.4f}")
```

What you should see:

```text
step  20: distance to live (const, warmup) = (0.656, 0.083)   MSE live 0.5294 const 0.5301 warmup 0.5310
step 300: distance to live (const, warmup) = (1.661, 0.527)   MSE live 0.1337 const 0.2111 warmup 0.1347
```

After 20 steps the constant-decay EMA is still dominated by the random initial weights (distance 0.66 from the live model) while the warmup version tracks the live model closely (0.08). At step 300 the warmup decay is $(1+299)/(10+299)=0.97$, still below $\beta=0.99$ (it reaches $\beta$ only after about 890 updates), and the constant EMA still remembers the early weights with total weight $0.99^{300}\approx0.05$: its MSE (0.211) is clearly worse than the live model's, while the warmup EMA matches it. In long runs the two schemes converge; in short runs the warmup matters. `AveragedModel` passes the number of updates already averaged as the third argument of `avg_fn`.

</details>

### Exercise 11.13.12 ★★ — SWA with BatchNorm statistics

Train a small MLP with BatchNorm, average its weights over the last 10 epochs with `AveragedModel` (equal weights, parameters only), and compare the evaluation loss of the averaged model before and after `torch.optim.swa_utils.update_bn`. Explain the difference.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(1024, 10) * 3 + 2
y = (X[:, :3] ** 2).sum(1, keepdim=True) / 10
loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
model = nn.Sequential(nn.Linear(10, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
swa = AveragedModel(model)                     # equal-weight average, buffers NOT averaged
swa_sched = SWALR(opt, swa_lr=0.01, anneal_epochs=2)

for epoch in range(30):
    model.train()
    for xb, yb in loader:
        opt.zero_grad(); nn.functional.mse_loss(model(xb), yb).backward(); opt.step()
    if epoch >= 20:
        swa.update_parameters(model)
        swa_sched.step()

def eval_loss(m):
    m.eval()
    with torch.no_grad():
        return nn.functional.mse_loss(m(X), y).item()

print("averaged", swa.n_averaged.item(), "snapshots")
print(f"live model eval MSE           {eval_loss(model):.4f}")
print(f"SWA, BN buffers of live model {eval_loss(swa):.4f}")
update_bn(loader, swa)
print(f"SWA after update_bn           {eval_loss(swa):.4f}")
print("running_mean recomputed (first 3):", [round(v, 3) for v in swa.module[1].running_mean[:3].tolist()])
```

What you should see:

```text
averaged 10 snapshots
live model eval MSE           0.0945
SWA, BN buffers of live model 0.0913
SWA after update_bn           0.0808
running_mean recomputed (first 3): [2.105, 5.818, 0.81]
```

With `use_buffers=False`, `AveragedModel` averages only the parameters and, at every update, *copies* the live model's buffers. Before `update_bn`, the averaged weights are therefore evaluated with BatchNorm statistics that belong to the last live weights, not to the averaged ones. `update_bn` makes one pass over the training data in train mode with cumulative averaging and recomputes statistics consistent with the averaged weights, which lowers the loss further; here the averaged model then beats the live model. With other learning rates the size of both effects changes (try `lr=0.01, swa_lr=0.01`), but recomputing the statistics is always the consistent thing to do.

</details>

### Exercise 11.13.13 ★★★ — The BatchNorm backward by hand

Implement the analytic BatchNorm input gradient from 11.5,
$\partial\mathcal L/\partial x_i=\frac{\gamma}{\sigma}\big(g_i-\bar g-\hat x_i\,\overline{g\hat x}\big)$ with $g=\partial\mathcal L/\partial y$, and check it against autograd for a `(N, C)` input. Then verify the two orthogonality properties: the input gradient of each channel sums to zero and is orthogonal to $\hat x$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

torch.manual_seed(0)
N, C, eps = 16, 3, 1e-5
x = (torch.randn(N, C, dtype=torch.float64) * 2 + 1).requires_grad_()
gamma = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
beta = torch.zeros(C, dtype=torch.float64)
mu = x.mean(0)
var = x.var(0, unbiased=False)
xhat = (x - mu) / torch.sqrt(var + eps)
y = gamma * xhat + beta
g = torch.randn(N, C, dtype=torch.float64)            # upstream gradient dL/dy
y.backward(g)

with torch.no_grad():
    sigma = torch.sqrt(var + eps)
    gx = g * gamma                                    # dL/dxhat
    manual = (gx - gx.mean(0) - xhat * (gx * xhat).mean(0)) / sigma
print("analytic == autograd:", torch.allclose(manual, x.grad, atol=1e-12))
print("per-channel sum of dL/dx:", [f"{v:.1e}" for v in x.grad.sum(0).tolist()])
print("per-channel <dL/dx, xhat>:", [f"{v:.1e}" for v in (x.grad * xhat).sum(0).tolist()])
```

What you should see:

```text
analytic == autograd: True
per-channel sum of dL/dx: ['1.9e-16', '-4.4e-16', '1.7e-15']
per-channel <dL/dx, xhat>: ['-6.7e-07', '-1.3e-05', '-5.8e-06']
```

In double precision the analytic formula and autograd agree to $10^{-12}$. The per-channel sums vanish to rounding error ($10^{-15}$), but the projections onto $\hat x$ are of order $10^{-5}$–$10^{-7}$, not $10^{-15}$: the $\epsilon=10^{-5}$ inside the square root breaks exact scale invariance (scaling $x$ changes $\sigma^2+\epsilon$ slightly differently from $\sigma^2$), so orthogonality to $\hat x$ holds only up to terms of order $\epsilon/\sigma^2$. Rerun with `eps = 0` to see it drop to rounding level.

</details>

### Exercise 11.13.14 ★★★ — Effective learning rate of scale-invariant weights

Simulate SGD on a weight vector $w$ that only enters through $w/\|w\|$ (as for weights followed by BatchNorm) with loss $\mathcal L=-\langle u,w/\|w\|\rangle+\text{noise}$. Show that (a) without weight decay $\|w\|$ grows monotonically, (b) with weight decay it equilibrates, and (c) the angular progress per step is governed by $\eta/\|w\|^2$.

<details markdown="1"><summary>Solution</summary>

Because $\nabla_w$ is orthogonal to $w$, a step changes $\|w\|^2$ by $\eta^2\|\nabla\|^2>0$ (Pythagoras), so without decay the norm only grows; the gradient scales like $1/\|w\|$, so the angular step is $\eta\|\nabla\|/\|w\|\propto\eta/\|w\|^2$. Decay shrinks the norm by $(1-\eta\lambda)$ per step, and growth and shrinkage balance.

```python
import torch
torch.set_num_threads(1)

def simulate(wd, steps=3000, lr=0.1, d=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(d, generator=g); u /= u.norm()
    w = torch.randn(d, generator=g).requires_grad_()
    opt = torch.optim.SGD([w], lr=lr, weight_decay=wd)
    norms, angles = [], []
    for t in range(steps):
        noise = torch.randn(d, generator=g)
        loss = -(u + noise) @ (w / w.norm())
        opt.zero_grad(); loss.backward()
        prev = (w / w.norm()).detach().clone()
        opt.step()
        if t in (10, 300, 2999):
            cos = (prev @ (w / w.norm()).detach()).clamp(-1, 1)
            norms.append(round(w.norm().item(), 2)); angles.append(f"{torch.arccos(cos).item():.4f}")
    align = (u @ (w / w.norm())).item()
    return norms, angles, align

for wd in (0.0, 0.01):
    n, a, al = simulate(wd)
    print(f"wd={wd}: |w| at steps 10/300/3000 {n}  angle per step {a}  final cos(u, w) {al:.3f}")
```

What you should see:

```text
wd=0.0: |w| at steps 10/300/3000 [6.94, 7.15, 8.52]  angle per step ['0.0130', '0.0135', '0.0095']  final cos(u, w) 0.984
wd=0.01: |w| at steps 10/300/3000 [6.87, 5.43, 3.95]  angle per step ['0.0133', '0.0235', '0.0437']  final cos(u, w) 0.933
```

Without decay, $\|w\|$ keeps growing and the angular step shrinks (0.013 to 0.0095 rad), so learning slows down by itself — an implicit learning-rate decay. With decay, the norm shrinks towards an equilibrium (from 6.9 to 4.0 here, still settling at step 3000) and the angular step grows correspondingly (0.013 to 0.044 rad): the effective learning rate rises until norm growth from the gradient steps balances the shrinkage from decay. Both runs align $w$ with $u$; the decayed run, with its larger effective step, keeps fluctuating more around the optimum (final cosine 0.933 versus 0.984).

</details>

### Exercise 11.13.15 ★★★ — Orthogonal versus Gaussian recurrent weights

For the linear recurrence $h_{t+1}=Wh_t$ over $T=100$ steps with $n=64$, compare $\|\partial h_T/\partial h_0\|$ (spectral norm and smallest singular value of $W^T$) for (a) $W$ Gaussian with variance $1/n$, (b) $W$ orthogonal, and (c) $W$ orthogonal times 1.05. Relate the results to vanishing and exploding gradients in RNNs.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
n, T = 64, 100
cases = {
    "gaussian 1/sqrt(n)": torch.randn(n, n) / n ** 0.5,
    "orthogonal": nn.init.orthogonal_(torch.empty(n, n)),
    "orthogonal x 1.05": 1.05 * nn.init.orthogonal_(torch.empty(n, n)),
}
for name, W in cases.items():
    J = torch.linalg.matrix_power(W.double(), T)          # d h_T / d h_0 = W^T for a linear recurrence
    s = torch.linalg.svdvals(J)
    print(f"{name:20s} largest sv {s.max().item():9.3e}   smallest sv {s.min().item():9.3e}")
```

What you should see:

```text
gaussian 1/sqrt(n)   largest sv 6.524e+00   smallest sv 1.931e-18
orthogonal           largest sv 1.000e+00   smallest sv 1.000e+00
orthogonal x 1.05    largest sv 1.315e+02   smallest sv 1.315e+02
```

A Gaussian matrix with the "right" variance has spectral radius near 1 but singular values spread widely, and powers amplify the spread: some directions explode, most vanish. An orthogonal matrix keeps every singular value of $W^T$ at exactly 1. Scaling by 1.05 multiplies them all by $1.05^{100}\approx131$: exploding gradients. Real RNNs add non-linearities (whose derivative is $\le1$), which is why orthogonal initialization alone does not solve long-range credit assignment and gated cells are used ([Chapter 14](14-rnns.md)).

</details>

## 11.14 Projects

!!! example "Project 11.1 — A signal-propagation dashboard"
    Write a utility that, for any `nn.Module` and a batch, records with forward and backward hooks the mean, standard deviation, fraction of zeros and fraction of saturated units of every layer's output, and the norm of every layer's gradient ([Chapter 12](12-debugging-profiling.md) shows the hooks). Plot these as functions of depth at initialization and after training for MLPs, CNNs and transformers with different initializations and normalization placements. Reproduce the qualitative results of 11.1, 11.3 and 11.6.

!!! example "Project 11.2 — Normalization for small-batch scientific models"
    Many scientific models train with tiny batches (one large simulation cell, one 3D field per sample). Take a 3D convolutional model of a synthetic field (e.g. predicting the energy of a Gaussian random field under a $\phi^4$ functional) and compare BatchNorm, GroupNorm (several group counts), LayerNorm, RMSNorm and no normalization with batch sizes 1, 2, 4 and 32. Measure accuracy, the train/eval gap and the sensitivity to the learning rate.

!!! example "Project 11.3 — Regularization under label noise"
    Systematically study test accuracy versus label-noise rate (0–40 %) for: no regularization, dropout, weight decay, label smoothing, mixup, EMA, early stopping, and combinations, with five seeds each. Which methods are complementary? Where does memorization start (track the fraction of noisy labels the model fits)? Compare with "co-teaching" or loss-truncation methods from the label-noise literature.

!!! example "Project 11.4 — Symmetry by augmentation or by architecture (science angle)"
    Extend Worked example 11.12.4 to 3D clusters with forces as targets: rotate positions *and* forces in the augmentation, train energy+force models (forces via autograd, [Chapter 28](28-ml-interatomic-potentials.md)), and quantify the equivariance error $\|F(Rx)-RF(x)\|$ as a function of the number of augmented samples. Compare the data efficiency against an invariant descriptor model.

## 11.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Hyperparameter transfer across model scale | Maximal-update parameterization (µP) and its variants: scale initialization and per-layer learning rates with width/depth so optima transfer | ICML, NeurIPS, ICLR |
| Why normalization helps, and normalization-free networks | Landscape smoothing vs. effective-learning-rate theories; NF-Nets with adaptive gradient clipping; signal-propagation-guided init | ICLR, ICML, JMLR |
| Stable training of very deep / very large transformers | Pre-norm vs. post-norm hybrids, DeepNorm, QK-norm, residual scaling, z-loss | ICLR, NeurIPS, ACL |
| Weight averaging and flat minima | EMA/SWA theory, model soups, sharpness-aware minimization, links to generalization | NeurIPS, ICML, TMLR |
| Regularization for scientific ML with scarce, noisy data | Physics-based augmentation, symmetry-aware regularizers, uncertainty-aware label noise handling | npj Comput. Mater., Digital Discovery, Phys. Rev. Research |

## 11.16 Summary

* Weight scale decides whether signals survive depth: the per-layer factor $n\sigma_w^2c_\phi$ must be close to 1 for activations and $n\sigma_w^2\mathbb E[\phi'^2]$ for gradients.
* Xavier: $\sigma_w^2=2/(n_\text{in}+n_\text{out})$ (tanh/linear, with gain 5/3 for tanh); Kaiming: $\sigma_w^2=2/n_\text{in}$ for ReLU (gain $\sqrt{2/(1+a^2)}$ for leaky ReLU). Convolutions multiply fans by the kernel size; groups divide fan-in.
* PyTorch's default for `Linear`/`Conv` is $U(\pm1/\sqrt{n_\text{in}})$ (variance $1/(3n_\text{in})$): fine for shallow or normalized networks, too small for deep plain ReLU stacks.
* Orthogonal init preserves all singular values; zero-init residual branches make blocks start as identities; bias priors fix initial losses for imbalanced outputs; LSUV calibrates any network on data.
* BatchNorm normalizes per channel over the batch; it uses biased batch variance for normalization but stores the unbiased running variance with `momentum=0.1` weight on the new value; eval uses running statistics; it fails with tiny or non-i.i.d. batches; fold it for inference.
* LayerNorm, GroupNorm, InstanceNorm and RMSNorm use per-example statistics (no train/eval difference); pre-norm residual blocks keep an identity gradient path.
* Dropout is inverted (scale $1/(1-p)$ in training, identity in eval); use `F.dropout(..., training=self.training)`; channel dropout and DropPath for structured activations.
* Weight decay: SGD's `weight_decay` = $L_2$; Adam's `weight_decay` is coupled $L_2$; AdamW decouples it. Exclude biases and norm parameters. With normalization, decay controls the effective learning rate.
* Label smoothing caps logit margins; mixup mixes inputs and soft labels; augmentation encodes invariances (physical symmetries for science).
* EMA and SWA average weights for better final models; handle BatchNorm buffers with `use_buffers=True` or `update_bn`.

**Quiz:** [100 questions on this chapter](../quizzes/11-init-norm-regularization-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.init`, normalization layers (`BatchNorm*`, `LayerNorm`, `GroupNorm`, `InstanceNorm*`, `RMSNorm`), `nn.Dropout*`, `torch.optim.AdamW`, `torch.optim.swa_utils` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
* X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS (2010).
* K. He, X. Zhang, S. Ren and J. Sun, "Delving Deep into Rectifiers", ICCV (2015).
* A. Saxe, J. McClelland and S. Ganguli, "Exact solutions to the nonlinear dynamics of learning in deep linear neural networks", ICLR (2014).
* D. Mishkin and J. Matas, "All you need is a good init", ICLR (2016).
* S. Ioffe and C. Szegedy, "Batch Normalization", ICML (2015); J. L. Ba, J. R. Kiros and G. Hinton, "Layer Normalization" (2016); Y. Wu and K. He, "Group Normalization", ECCV (2018); B. Zhang and R. Sennrich, "Root Mean Square Layer Normalization", NeurIPS (2019).
* R. Xiong et al., "On Layer Normalization in the Transformer Architecture", ICML (2020).
* N. Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", JMLR (2014).
* I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization", ICLR (2019).
* R. Müller, S. Kornblith and G. Hinton, "When Does Label Smoothing Help?", NeurIPS (2019); H. Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR (2018).
* P. Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization", UAI (2018).
* G. Yang et al., "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer" (2022).
