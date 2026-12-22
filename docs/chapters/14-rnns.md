# Chapter 14 — Recurrent networks

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Write the recurrences of the Elman RNN, LSTM and GRU exactly as PyTorch implements them (gate order, double biases, reset-gate placement) and reproduce `nn.RNN`, `nn.LSTM` and `nn.GRU` outputs from scratch.
    2. Use the recurrent-layer API fluently: `(L, N, H)` vs `batch_first`, `h_0`/`c_0`, `output` vs `h_n`, stacked and bidirectional layouts, `proj_size`, parameter names and counts.
    3. Explain backpropagation through time, derive why gradients vanish or explode, and use clipping, gating and initialisation to control them.
    4. Handle variable-length batches correctly with padding, masking, `pack_padded_sequence` and `pad_packed_sequence`, and extract the last valid output.
    5. Build and train sequence classifiers, sequence taggers, encoder–decoder (seq2seq) models with teacher forcing, and autoregressive forecasters.
    6. Forecast physical time series (oscillators, chaotic systems), evaluate them against proper baselines and understand rollout error growth.
    7. Train stateful models on long streams with truncated BPTT, and know when to choose RNNs versus convolutions or transformers.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) (autograd, `detach`), [Chapter 7](07-nn-module.md), [Chapter 8](08-losses-optimizers.md) (losses, optimizers, gradient clipping), [Chapter 9](09-data-pipelines.md) (variable-length data, `collate_fn`), [Chapter 10](10-training-loop.md).

---

## 14.1 Sequences and recurrence

Many signals are sequences: text, speech, sensor streams, molecular-dynamics trajectories, the magnetisation of a sample under a time-dependent field. Three properties shape how we model them:

* **Variable length.** Sentences and experiments have different durations; a model should accept any length.
* **Order matters.** "dog bites man" ≠ "man bites dog"; causality matters for forecasting.
* **Stationarity in time.** The same local dynamics apply at every time step, so parameters should be *shared across time* — exactly as convolution shares them across space ([Chapter 13](13-cnns.md)).

A recurrent neural network keeps a **hidden state** $h_t$ that summarises the past and updates it with the same function at every step. The Elman RNN computed by `nn.RNN` is
$$
h_t=\tanh\big(W_{ih}x_t+b_{ih}+W_{hh}h_{t-1}+b_{hh}\big),
$$
with $x_t\in\mathbb R^{I}$, $h_t\in\mathbb R^{H}$, $W_{ih}\in\mathbb R^{H\times I}$, $W_{hh}\in\mathbb R^{H\times H}$. PyTorch keeps **two bias vectors** $b_{ih}$ and $b_{hh}$ for compatibility with cuDNN; mathematically only their sum matters. `nonlinearity='relu'` replaces $\tanh$.

Physicists can read this as a discrete-time nonlinear dynamical system driven by an input: $h_{t}=F(h_{t-1},x_t)$. Everything we learn about RNN training — vanishing gradients, memory, chaos — is the dynamics of this map and of its Jacobian.

Common **sequence-task shapes**:

| Pattern | Example | What we use from the RNN |
|---|---|---|
| many-to-one | classify a sequence, predict a material property from a spectrum read left to right | final hidden state $h_T$ (or a pooling of all states) |
| many-to-many, aligned | tag every time step, denoise a signal | all outputs $h_1\dots h_T$ |
| many-to-many, unaligned | translation, sequence reversal | encoder–decoder (Section 14.8) |
| one-to-many / autoregressive | generate text, roll out a forecast | feed predictions back as inputs |

Let us implement the recurrence with a Python loop, copy the weights of an `nn.RNN`, and check that both agree.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
L, N, I, H = 6, 3, 4, 5                        # length, batch, input size, hidden size
rnn = nn.RNN(I, H)                              # default layout: (L, N, I)
x = torch.randn(L, N, I)
h0 = torch.zeros(1, N, H)
out, h_n = rnn(x, h0)

def rnn_loop(x, h, W_ih, W_hh, b_ih, b_hh):
    outs = []
    for t in range(x.shape[0]):
        h = torch.tanh(x[t] @ W_ih.T + b_ih + h @ W_hh.T + b_hh)
        outs.append(h)
    return torch.stack(outs), h

out2, h2 = rnn_loop(x, h0[0], rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0)
print("output:", tuple(out.shape), " h_n:", tuple(h_n.shape))
print("max |loop - nn.RNN| :", (out - out2).abs().max().item())
print("h_n equals last output:", torch.equal(h_n[0], out[-1]))
print("parameters:", [(n, tuple(p.shape)) for n, p in rnn.named_parameters()])
```

What you should see:

```text
output: (6, 3, 5)  h_n: (1, 3, 5)
max |loop - nn.RNN| : 5.960464477539063e-08
h_n equals last output: True
parameters: [('weight_ih_l0', (5, 4)), ('weight_hh_l0', (5, 5)), ('bias_ih_l0', (5,)), ('bias_hh_l0', (5,))]
```

The loop and the fused layer agree to float32 round-off. For a single-layer unidirectional RNN, `h_n` is simply the last time step of `output`; we will see in Section 14.7 that this is no longer true for bidirectional layers or padded batches.

---

## 14.2 The recurrent-layer API in depth

`nn.RNN`, `nn.LSTM` and `nn.GRU` share one interface:

```text
nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False,
        dropout=0.0, bidirectional=False, proj_size=0)
output, (h_n, c_n) = lstm(input, (h_0, c_0))      # nn.RNN / nn.GRU: output, h_n = rnn(input, h_0)
```

with $D=2$ if bidirectional else 1:

| Tensor | Shape (`batch_first=False`) | Shape (`batch_first=True`) |
|---|---|---|
| `input` | $(L, N, I)$ | $(N, L, I)$ |
| `h_0`, `h_n` | $(D\cdot\text{num\_layers}, N, H_\text{out})$ | **same** — never batch-first |
| `c_0`, `c_n` (LSTM) | $(D\cdot\text{num\_layers}, N, H)$ | same |
| `output` | $(L, N, D\cdot H_\text{out})$ | $(N, L, D\cdot H_\text{out})$ |

$H_\text{out}=H$ unless `proj_size>0` (LSTM only), in which case $H_\text{out}=$ `proj_size`. Unbatched inputs $(L, I)$ are accepted, with `h_0` of shape $(D\cdot\text{num\_layers}, H_\text{out})$. If `h_0` is omitted it defaults to zeros.

**Parameter names** follow the pattern `weight_ih_l{k}`, `weight_hh_l{k}`, `bias_ih_l{k}`, `bias_hh_l{k}`, with suffix `_reverse` for the backward direction and `weight_hr_l{k}` for the LSTM projection. The gate matrices are **stacked**: an LSTM's `weight_ih_l0` has shape $(4H, I)$ holding $[W_{ii};W_{if};W_{ig};W_{io}]$ in that order; a GRU's holds $[W_{ir};W_{iz};W_{in}]$.

**Parameter counts** (single layer, single direction, with biases):
$$
\text{RNN}: H(I+H+2),\qquad \text{GRU}: 3H(I+H+2),\qquad \text{LSTM}: 4H(I+H+2).
$$
In layer $k\ge1$ of a stack the "input size" is $D\cdot H_\text{out}$.

```python
import warnings
import torch
import torch.nn as nn

torch.manual_seed(0)
I, H = 10, 20
count = lambda m: sum(p.numel() for p in m.parameters())
print("RNN :", count(nn.RNN(I, H)), "=", H * (I + H + 2))
print("GRU :", count(nn.GRU(I, H)), "=", 3 * H * (I + H + 2))
print("LSTM:", count(nn.LSTM(I, H)), "=", 4 * H * (I + H + 2))

lstm = nn.LSTM(I, H, num_layers=2, batch_first=True, bidirectional=True)
x = torch.randn(3, 7, I)                         # (N, L, I) because batch_first=True
out, (h_n, c_n) = lstm(x)
print("output:", tuple(out.shape), "h_n:", tuple(h_n.shape), "c_n:", tuple(c_n.shape))
print("layer-1 input weight:", tuple(lstm.weight_ih_l1.shape), "(input = 2*H from layer 0)")
print("names:", [n for n, _ in lstm.named_parameters()][:6])

proj = nn.LSTM(I, H, proj_size=8)
o, (h, c) = proj(torch.randn(7, 3, I))
print("proj_size=8 -> output", tuple(o.shape), "h_n", tuple(h.shape), "c_n", tuple(c.shape))

o, h = nn.GRU(I, H)(torch.randn(7, I))           # unbatched
print("unbatched GRU:", tuple(o.shape), tuple(h.shape))

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    nn.LSTM(I, H, num_layers=1, dropout=0.5)
    print("warning:", str(w[0].message)[:80], "...")
```

What you should see:

```text
RNN : 640 = 640
GRU : 1920 = 1920
LSTM: 2560 = 2560
output: (3, 7, 40) h_n: (4, 3, 20) c_n: (4, 3, 20)
layer-1 input weight: (80, 40) (input = 2*H from layer 0)
names: ['weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0', 'weight_ih_l0_reverse', 'weight_hh_l0_reverse']
proj_size=8 -> output (7, 3, 8) h_n (1, 3, 8) c_n (1, 3, 20)
unbatched GRU: (7, 20) (1, 20)
warning: dropout option adds dropout after all but last recurrent layer, so non-zero dropout ...
```

Note that `h_n` stays $(D\cdot\text{layers}, N, H)$ even with `batch_first=True` — a frequent source of silent bugs when people write `h_n[:, -1]` thinking it is "the last time step". The `dropout` argument applies *between* stacked layers only, so with one layer it does nothing and PyTorch warns.

!!! warning "API pitfalls"
    * `batch_first` affects `input` and `output` only, never `h_0`/`h_n`/`c_n`.
    * Passing `h_0` of shape $(N,H)$ to a batched RNN raises an error; it must be $(D\cdot\text{layers}, N, H)$.
    * LSTM takes and returns a *tuple* `(h, c)`; GRU and RNN take a single tensor. Swapping an LSTM for a GRU therefore requires code changes around the call.
    * On GPU with cuDNN, call `rnn.flatten_parameters()` after moving or modifying weights (e.g. after weight-norm or `DataParallel` replication) to avoid a "weights are not part of single contiguous chunk" warning and a slow path.

---

## 14.3 Backpropagation through time; vanishing and exploding gradients

Unrolled over $T$ steps, an RNN is a $T$-layer deep network with tied weights, and autograd differentiates it like any other graph — this is **backpropagation through time** (BPTT). For a loss at the final step, the gradient flowing back to step $t$ is
$$
\frac{\partial\mathcal L}{\partial h_t}=\frac{\partial\mathcal L}{\partial h_T}\prod_{s=t+1}^{T}\frac{\partial h_s}{\partial h_{s-1}},\qquad
\frac{\partial h_s}{\partial h_{s-1}}=\mathrm{diag}\big(1-h_s^2\big)\,W_{hh}.
$$
A product of $T-t$ Jacobians behaves like a matrix power. If the largest singular value of the Jacobians stays below 1, the product shrinks *exponentially* in the distance $T-t$ (**vanishing gradients**: the network cannot learn long-range dependencies); if it exceeds 1, the product can grow exponentially (**exploding gradients**: loss spikes and NaNs). Bengio, Simard and Frasconi (1994) and Pascanu, Mikolov and Bengio (2013) gave the classic analyses; the physicist's language is that the backward pass computes the tangent dynamics of the map, whose growth rate is set by Lyapunov exponents.

We measure $\|\partial h_T/\partial x_t\|$ as a function of the distance $T-t$ for an RNN whose recurrent matrix we scale to spectral radius $\rho$:

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
T, H = 60, 32
x = torch.randn(T, 1, H)
for rho in [0.5, 1.0, 1.5, 3.0]:
    rnn = nn.RNN(H, H, bias=False)
    with torch.no_grad():
        W = torch.randn(H, H) / H ** 0.5
        W *= rho / torch.linalg.eigvals(W).abs().max()        # spectral radius rho
        rnn.weight_hh_l0.copy_(W)
        rnn.weight_ih_l0.copy_(torch.eye(H) * 0.5)
    xx = x.clone().requires_grad_(True)
    out, h = rnn(xx)
    h[0, 0].sum().backward()                                  # scalar function of h_T
    g = xx.grad[:, 0].norm(dim=1)                             # ||d h_T / d x_t||
    print(f"rho={rho:3.1f}  grad norm at distance 0, 10, 30, 59: "
          + ", ".join(f"{g[T - 1 - d].item():.1e}" for d in (0, 10, 30, 59)))
```

What you should see:

```text
rho=0.5  grad norm at distance 0, 10, 30, 59: 2.4e+00, 1.8e-04, 2.4e-12, 0.0e+00
rho=1.0  grad norm at distance 0, 10, 30, 59: 2.2e+00, 1.2e-01, 4.8e-04, 7.0e-08
rho=1.5  grad norm at distance 0, 10, 30, 59: 1.9e+00, 8.7e-01, 9.9e-02, 2.4e-02
rho=3.0  grad norm at distance 0, 10, 30, 59: 1.3e+00, 1.1e+01, 2.6e+03, 5.7e+05
```

With $\rho=0.5$ the sensitivity of $h_T$ to an input 30 steps back is $10^{-12}$ — and at 59 steps it underflows to exactly zero in float32: the network is blind to anything that far in the past. At $\rho=1$ the decay is slower but still exponential (seven orders of magnitude over 59 steps, because $\tanh'<1$ shrinks the gain further). At $\rho=1.5$ the gradient decays only mildly, and at $\rho=3$ it *grows* by almost six orders of magnitude: inputs far in the past dominate the gradient, and a training step would be wildly unstable.

Two lessons. First, a vanilla RNN has a narrow window between forgetting everything and amplifying noise; the $\tanh$ saturation keeps the *forward* pass bounded even for large $\rho$, but saturated units have tiny derivatives $1-h^2$, so the backward pass still vanishes. Second, training does not escape this by itself: a gradient that is $10^{-10}$ of its neighbour's provides no learning signal for long-range structure.

### Remedies

* **Gradient clipping** handles explosions: rescale the gradient if its global norm exceeds a threshold, `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`, called after `backward()` and before `step()`. It returns the pre-clipping total norm, which is worth logging ([Chapter 8](08-losses-optimizers.md)).
* **Gating** (LSTM, GRU) handles vanishing: an additive memory path whose Jacobian is a learned, near-identity diagonal (next two sections).
* **Initialisation**: orthogonal $W_{hh}$ (all singular values 1), identity-initialised ReLU RNNs (Le et al., 2015), forget-gate bias of 1 for LSTMs.
* **Architecture**: skip connections in time, dilated RNNs, or switching to convolutions/attention ([Chapter 15](15-attention-transformers.md)) or modern linear recurrences (Exercise 14.11).

---

## 14.4 The LSTM, exactly as PyTorch computes it

The long short-term memory (Hochreiter & Schmidhuber, 1997; forget gate added by Gers et al., 2000) maintains a **cell state** $c_t$ alongside the hidden state $h_t$. PyTorch's equations, with $\sigma$ the logistic sigmoid and $\odot$ the element-wise product:
$$
\begin{aligned}
i_t&=\sigma(W_{ii}x_t+b_{ii}+W_{hi}h_{t-1}+b_{hi}) &&\text{input gate}\\
f_t&=\sigma(W_{if}x_t+b_{if}+W_{hf}h_{t-1}+b_{hf}) &&\text{forget gate}\\
g_t&=\tanh(W_{ig}x_t+b_{ig}+W_{hg}h_{t-1}+b_{hg}) &&\text{candidate}\\
o_t&=\sigma(W_{io}x_t+b_{io}+W_{ho}h_{t-1}+b_{ho}) &&\text{output gate}\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t\\
h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$
The four blocks are stacked in the order **i, f, g, o** in `weight_ih_l0` $(4H, I)$, `weight_hh_l0` $(4H, H)$ and both biases.

**Why it works.** The cell update is *additive*: $\partial c_t/\partial c_{t-1}=\mathrm{diag}(f_t)$ (plus terms through the gates). When the forget gate is near 1, the error signal flows back through many steps almost unchanged — Hochreiter's "constant error carousel". The network *learns* when to remember ($f\approx1$, $i\approx0$) and when to overwrite. A common trick (Jozefowicz et al., 2015) is to initialise the forget-gate bias to 1 so that the LSTM starts by remembering.

**Projection** (`proj_size=P`, Sak et al., 2014): $h_t=W_{hr}\,(o_t\odot\tanh c_t)$ with $W_{hr}\in\mathbb R^{P\times H}$, reducing the recurrent matrices to $(4H,P)$.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
L, N, I, H = 5, 2, 3, 4
lstm = nn.LSTM(I, H)
x = torch.randn(L, N, I)
out, (h_n, c_n) = lstm(x)

def lstm_loop(x, W_ih, W_hh, b_ih, b_hh):
    h = torch.zeros(x.shape[1], W_hh.shape[1]); c = torch.zeros_like(h)
    outs = []
    for t in range(x.shape[0]):
        gates = x[t] @ W_ih.T + b_ih + h @ W_hh.T + b_hh       # (N, 4H)
        i, f, g, o = gates.chunk(4, dim=1)                     # PyTorch order: i, f, g, o
        i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
        c = f * c + i * g
        h = o * c.tanh()
        outs.append(h)
    return torch.stack(outs), h, c

o2, h2, c2 = lstm_loop(x, lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0)
print("max |loop - nn.LSTM| output:", (out - o2).abs().max().item(),
      " c_n:", (c_n[0] - c2).abs().max().item())

# Forget-gate bias = 1: the slice [H:2H] of both biases (their sum is what matters)
with torch.no_grad():
    for name, p in lstm.named_parameters():
        if "bias" in name:
            p[H:2 * H].fill_(0.5)                             # 0.5 + 0.5 = 1
print("forget-gate bias sum:", (lstm.bias_ih_l0 + lstm.bias_hh_l0)[H:2 * H].tolist())

# With a forget gate near 1 and input gate near 0, the cell keeps its value
with torch.no_grad():
    lstm.weight_ih_l0.zero_(); lstm.weight_hh_l0.zero_()
    lstm.bias_ih_l0.zero_(); lstm.bias_hh_l0.zero_()
    lstm.bias_ih_l0[:H] = -10                                 # i ~ 0
    lstm.bias_ih_l0[H:2 * H] = 10                             # f ~ 1
c0 = torch.full((1, N, H), 0.7)
_, (h, c) = lstm(torch.randn(100, N, I), (torch.zeros(1, N, H), c0))
print("cell after 100 steps (started at 0.7):", round(c.mean().item(), 4))
```

What you should see:

```text
max |loop - nn.LSTM| output: 2.9802322387695312e-08  c_n: 5.960464477539063e-08
forget-gate bias sum: [1.0, 1.0, 1.0, 1.0]
cell after 100 steps (started at 0.7): 0.6968
```

The loop reproduces `nn.LSTM` to round-off, confirming the i, f, g, o ordering. In the last experiment the gates are forced to $f=\sigma(10)\approx0.99995$ and $i=\sigma(-10)\approx4.5\times10^{-5}$: after 100 steps the cell still holds $0.7\times0.99995^{100}\approx0.6968$. A vanilla RNN cannot hold a value like this, because its state is pushed through $W_{hh}$ and $\tanh$ at every step; the LSTM's additive path makes "do nothing" the easy default.

!!! warning "LSTM pitfalls"
    * The gate order is **i, f, g, o** in PyTorch (Keras uses i, f, c, o; some papers use other orders). When porting weights, permute the blocks.
    * Initialising "the forget bias" in only one of the two bias vectors is fine (the sum matters), but setting both to 1 gives an effective bias of 2.
    * `h_n` of an LSTM with `proj_size` has the projected size; `c_n` keeps the full hidden size.

---

## 14.5 The GRU, exactly as PyTorch computes it

The gated recurrent unit (Cho et al., 2014) merges cell and hidden state and uses two gates:
$$
\begin{aligned}
r_t&=\sigma(W_{ir}x_t+b_{ir}+W_{hr}h_{t-1}+b_{hr}) &&\text{reset gate}\\
z_t&=\sigma(W_{iz}x_t+b_{iz}+W_{hz}h_{t-1}+b_{hz}) &&\text{update gate}\\
n_t&=\tanh\big(W_{in}x_t+b_{in}+r_t\odot(W_{hn}h_{t-1}+b_{hn})\big) &&\text{candidate}\\
h_t&=(1-z_t)\odot n_t+z_t\odot h_{t-1}.
\end{aligned}
$$
Two details matter when you reimplement it. The reset gate multiplies $(W_{hn}h_{t-1}+b_{hn})$ — *including* the hidden bias — which is the cuDNN convention, slightly different from the original paper where $r_t$ multiplies $h_{t-1}$ before the matrix product. And $z_t$ weights the *old* state: $z\approx1$ means "keep". Gate blocks are stacked **r, z, n**.

A GRU has 3/4 of an LSTM's parameters and often performs comparably (Chung et al., 2014; Jozefowicz et al., 2015); neither dominates across tasks.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
L, N, I, H = 5, 2, 3, 4
gru = nn.GRU(I, H)
x = torch.randn(L, N, I)
h0 = torch.randn(1, N, H)
out, h_n = gru(x, h0)

def gru_loop(x, h, W_ih, W_hh, b_ih, b_hh, reset_after=True):
    outs = []
    for t in range(x.shape[0]):
        gi = x[t] @ W_ih.T + b_ih                    # (N, 3H): r, z, n blocks
        gh = h @ W_hh.T + b_hh
        i_r, i_z, i_n = gi.chunk(3, 1)
        h_r, h_z, h_n_ = gh.chunk(3, 1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        if reset_after:                              # PyTorch / cuDNN convention
            n = torch.tanh(i_n + r * h_n_)
        else:                                        # original paper: reset before the matmul
            W_hn = W_hh[2 * H:]
            n = torch.tanh(i_n + (r * h) @ W_hn.T + b_hh[2 * H:])
        h = (1 - z) * n + z * h
        outs.append(h)
    return torch.stack(outs)

args = (x, h0[0], gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0)
print("reset after matmul  (PyTorch):", (gru_loop(*args) - out).abs().max().item())
print("reset before matmul (paper)  :", round((gru_loop(*args, reset_after=False) - out).abs().max().item(), 4))
print("GRU params:", sum(p.numel() for p in gru.parameters()),
      " LSTM params:", sum(p.numel() for p in nn.LSTM(I, H).parameters()))
```

What you should see:

```text
reset after matmul  (PyTorch): 1.1920928955078125e-07
reset before matmul (paper)  : 0.2739
GRU params: 108  LSTM params: 144
```

The "reset-after" loop matches PyTorch to round-off; the paper's variant differs by more than 0.27 in some outputs — a different (equally valid) model, but not the one whose weights you loaded. The parameter counts follow $3H(I+H+2)=3\cdot4\cdot9=108$ and $4\cdot4\cdot9=144$. Always reproduce a layer's equations numerically before trusting a reimplementation.

---
## 14.6 Variable-length sequences: padding, masking and packing

A minibatch is a rectangular tensor, but sequences have different lengths. The standard pipeline ([Chapter 9](09-data-pipelines.md)) is:

1. **Pad** to the longest sequence in the batch with `torch.nn.utils.rnn.pad_sequence(seqs, batch_first=..., padding_value=0.0)` (PyTorch 2.x also accepts `padding_side="left"`), and keep the true `lengths`.
2. Either **mask** the padded steps in everything downstream (losses, pooling, attention), or **pack** the batch so the RNN never processes the padding at all.

### Why padding alone is wrong for RNNs

An RNN run over a padded batch keeps updating its state on the pad tokens. For a sequence of length 3 padded to 8, `h_n` is the state after 5 extra steps of feeding zeros — not the state at the end of the real sequence. (Right-padding does not corrupt the outputs at valid positions of a *unidirectional* RNN, because those are computed before the padding is reached; it does corrupt `h_n` and every output of the *backward* direction of a bidirectional RNN.)

### Packed sequences

`pack_padded_sequence(padded, lengths, batch_first=False, enforce_sorted=True)` builds a `PackedSequence`, a flat representation in which time step $t$ contains only the sequences that are still running. Its fields:

* `data` — all valid steps concatenated, time-major: shape $(\sum_n L_n, I)$;
* `batch_sizes` — how many sequences are active at each time step (a CPU int64 tensor);
* `sorted_indices`/`unsorted_indices` — the permutation used to sort by decreasing length (only when `enforce_sorted=False`).

RNN layers accept a `PackedSequence` directly, return a packed `output`, and return `h_n` holding each sequence's state **at its own last valid step**, already restored to the original batch order. `pad_packed_sequence(output, batch_first=..., total_length=...)` turns the output back into a padded tensor (with zeros at padded positions) and the lengths.

```python
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

torch.manual_seed(0)
I, H = 3, 4
seqs = [torch.randn(n, I) for n in (5, 2, 4)]                 # unsorted lengths
lengths = torch.tensor([len(s) for s in seqs])
padded = pad_sequence(seqs, batch_first=True)                  # (N, Lmax, I)
print("padded:", tuple(padded.shape), "lengths:", lengths.tolist())

gru = nn.GRU(I, H, batch_first=True)
packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
print("packed data:", tuple(packed.data.shape), "batch_sizes:", packed.batch_sizes.tolist(),
      "sorted_indices:", packed.sorted_indices.tolist())
out_p, h_p = gru(packed)
out, out_len = pad_packed_sequence(out_p, batch_first=True)
print("unpacked output:", tuple(out.shape), "lengths:", out_len.tolist())

# Reference: run each sequence alone
ref_h = torch.stack([gru(s.unsqueeze(0))[1][0, 0] for s in seqs])
print("packed h_n matches per-sequence runs:", torch.allclose(h_p[0], ref_h, atol=1e-6))
_, h_pad = gru(padded)                                         # naive: no packing
print("naive h_n error per sequence:", [round(e, 3) for e in (h_pad[0] - ref_h).abs().max(1).values.tolist()])
print("padded positions of unpacked output are zero:", out[1, 2:].abs().sum().item() == 0)

# Last valid output from a padded output tensor via gather
idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, H)            # (N, 1, H)
last = out.gather(1, idx).squeeze(1)
print("gather(last valid) == h_n:", torch.allclose(last, h_p[0], atol=1e-6))
```

What you should see:

```text
padded: (3, 5, 3) lengths: [5, 2, 4]
packed data: (11, 3) batch_sizes: [3, 3, 2, 2, 1] sorted_indices: [0, 2, 1]
unpacked output: (3, 5, 4) lengths: [5, 2, 4]
packed h_n matches per-sequence runs: True
naive h_n error per sequence: [0.0, 0.474, 0.154]
padded positions of unpacked output are zero: True
gather(last valid) == h_n: True
```

The packed batch holds $5+2+4=11$ valid steps; `batch_sizes` says that 3 sequences are active at steps 0–1, 2 at steps 2–3 and 1 at step 4, and `sorted_indices` records the length-sorted order (5, 4, 2). With packing, `h_n` equals the state of each sequence run on its own. Without packing, the longest sequence is unaffected (error 0.0) but the shorter ones continue through 3 and 1 pad steps, and their final states are off by up to 0.47 — a large, silent error in any classifier that uses `h_n`. The `gather` idiom recovers the last valid outputs from a padded output tensor.

### Masking losses and pooling

For many-to-many tasks on padded batches, exclude padded positions from the loss. Two equivalent idioms:

* build a boolean mask `mask = torch.arange(Lmax)[None, :] < lengths[:, None]` (shape $(N, L_\text{max})$) and average the per-element loss over `mask.sum()` (not over $N\cdot L_\text{max}$);
* for classification, set padded targets to `-100` and rely on `F.cross_entropy(..., ignore_index=-100)` (the default), which averages over non-ignored targets only.

Mean-pooling over time must likewise divide by the true lengths: `(out * mask[..., None]).sum(1) / lengths[:, None]`.

!!! warning "Packing pitfalls"
    * `lengths` must be a 1D CPU `int64` tensor or a list — passing a CUDA tensor raises an error.
    * `enforce_sorted=True` (the default) requires lengths in decreasing order; use `enforce_sorted=False` unless you sort yourself (e.g. for ONNX export).
    * Zero-length sequences are not allowed in a `PackedSequence`.
    * `pad_packed_sequence` returns a tensor whose time dimension is the longest length *in the batch*; pass `total_length=` when you need a fixed size (e.g. under `DataParallel` or to match targets).
    * Sorting the whole dataset by length (bucketing) reduces wasted computation on padding ([Chapter 9](09-data-pipelines.md)).

---

## 14.7 Bidirectional and stacked RNNs

### Stacking

With `num_layers=K`, layer $k$ takes the output sequence of layer $k-1$ as its input sequence. Depth in the *feature* direction increases representational power; two to four layers is typical. `dropout=p` applies dropout to the outputs of each layer except the last.

### Bidirectional

`bidirectional=True` runs a second RNN on the reversed sequence and concatenates the two at each time step: `output[t] = [h_fwd[t], h_bwd[t]]`. The forward half at $t$ has seen $x_1\dots x_t$, the backward half $x_t\dots x_T$, so each output summarises the whole sequence around $t$. Bidirectional models are the default for tagging and encoding *complete* sequences, and are **not** usable for forecasting or generation, where the future is unknown.

Layouts to memorise (single layer, `batch_first=True`):

* `output[:, t, :H]` — forward direction at time $t$; `output[:, t, H:]` — backward direction at time $t$.
* `h_n` has shape $(2\cdot K, N, H)$ ordered layer by layer, forward then backward: `h_n.view(K, 2, N, H)`.
* The forward final state equals `output[:, -1, :H]` (for unpadded or packed input); the backward final state equals `output[:, 0, H:]` — it is the state after reading the sequence *backwards* to its first element.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
N, L, I, H, K = 2, 6, 3, 4, 2
rnn = nn.GRU(I, H, num_layers=K, bidirectional=True, batch_first=True)
x = torch.randn(N, L, I)
out, h_n = rnn(x)
print("output:", tuple(out.shape), "h_n:", tuple(h_n.shape))
h = h_n.view(K, 2, N, H)                                # (layer, direction, batch, hidden)
print("top-layer forward  final == output[:, -1, :H]:", torch.allclose(h[-1, 0], out[:, -1, :H]))
print("top-layer backward final == output[:, 0, H:] :", torch.allclose(h[-1, 1], out[:, 0, H:]))
print("backward final == output[:, -1, H:]? ", torch.allclose(h[-1, 1], out[:, -1, H:]))

# The backward direction is a GRU run on the flipped sequence
uni = nn.GRU(I, H, batch_first=True)
one = nn.GRU(I, H, bidirectional=True, batch_first=True)
with torch.no_grad():
    for n in ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"]:
        getattr(uni, n).copy_(getattr(one, n + "_reverse"))
o_bi, _ = one(x)
o_rev, _ = uni(x.flip(1))
print("reverse half == GRU on flipped input (flipped back):",
      torch.allclose(o_bi[..., H:], o_rev.flip(1), atol=1e-6))

# A typical sentence embedding: concatenate both final states of the top layer
emb = torch.cat([h[-1, 0], h[-1, 1]], dim=1)
print("embedding:", tuple(emb.shape))
```

What you should see:

```text
output: (2, 6, 8) h_n: (4, 2, 4)
top-layer forward  final == output[:, -1, :H]: True
top-layer backward final == output[:, 0, H:] : True
backward final == output[:, -1, H:]?  False
reverse half == GRU on flipped input (flipped back): True
embedding: (2, 8)
```

The third line is the classic bug: taking `output[:, -1]` as "the final state" of a bidirectional RNN gives the backward direction after reading only *one* token.

!!! warning "Bidirectional pitfalls"
    * Never use a bidirectional RNN for forecasting or autoregressive generation: it peeks at the future, and validation numbers will be meaninglessly good.
    * With padding but without packing, the backward direction starts on pad tokens; always pack (or left-pad and mask carefully) for bidirectional encoders.
    * `h_n.view(K, 2, N, H)` is the documented ordering; `h_n[-1]` alone is the top layer's *backward* state.

---

## 14.8 Encoder–decoder models and teacher forcing

For many-to-many tasks where input and output are not aligned or have different lengths (translation, summarisation, symbolic regression, predicting a reaction product from reactants written as SMILES strings), Sutskever, Vinyals and Le (2014) and Cho et al. (2014) used two RNNs:

* the **encoder** reads the input and compresses it into its final state $h_T$ (the "context vector");
* the **decoder** is an autoregressive RNN language model initialised with that state: at each step it receives the previous output token and predicts a distribution over the next one, $p(y_t\mid y_{<t}, x)$.

**Training with teacher forcing.** The decoder input at step $t$ is the *ground-truth* token $y_{t-1}$ (shifted right, starting with a start-of-sequence token), so all steps can be trained in parallel from the correct prefix; the loss is the sum of cross-entropies. **At inference** there is no ground truth, so the decoder must consume its own predictions (greedy, sampling or beam search). The mismatch — training only on correct prefixes, testing on possibly wrong ones — is **exposure bias**. Remedies include scheduled sampling (Bengio et al., 2015: with probability $p$, feed the model's own prediction during training, increasing $p$ over time; Exercise 14.9), sequence-level training, and simply more data.

The fixed-size context vector is a bottleneck for long inputs; Bahdanau et al. (2015) let the decoder **attend** to all encoder states, which is where [Chapter 15](15-attention-transformers.md) begins.

We train a GRU encoder–decoder to *reverse* sequences of 7 digits. Reversal is a good test: the first output digit is the *last* input digit, so the context vector must store the whole sequence.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
V, SOS, L = 10, 10, 7                       # digits 0-9, start token id 10, length 7

class Seq2Seq(nn.Module):
    def __init__(self, emb=16, hid=64):
        super().__init__()
        self.emb_in = nn.Embedding(V, emb)
        self.emb_out = nn.Embedding(V + 1, emb)      # + start token
        self.enc = nn.GRU(emb, hid, batch_first=True)
        self.dec = nn.GRU(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, V)

    def forward(self, src, tgt, tf_ratio=1.0):
        _, h = self.enc(self.emb_in(src))            # context: (1, N, hid)
        inp = torch.full((src.shape[0], 1), SOS)
        logits = []
        for t in range(tgt.shape[1]):
            o, h = self.dec(self.emb_out(inp), h)
            step = self.out(o[:, -1])                # (N, V)
            logits.append(step)
            use_truth = torch.rand(src.shape[0], 1) < tf_ratio
            inp = torch.where(use_truth, tgt[:, t:t + 1], step.argmax(1, keepdim=True))
        return torch.stack(logits, 1)                # (N, T, V)

    @torch.no_grad()
    def greedy(self, src, T):
        return self(src, torch.zeros(src.shape[0], T, dtype=torch.long), tf_ratio=0.0).argmax(-1)

def batch(n):
    src = torch.randint(0, V, (n, L))
    return src, src.flip(1)

test_src, test_tgt = batch(1000)
for tf in (1.0, 0.5):
    torch.manual_seed(1)
    model = Seq2Seq()
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for step in range(300):
        src, tgt = batch(64)
        logits = model(src, tgt, tf_ratio=tf)
        loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    pred = model.greedy(test_src, L)
    tok = (pred == test_tgt).float().mean().item()
    seq = (pred == test_tgt).all(1).float().mean().item()
    pos = (pred == test_tgt).float().mean(0)
    print(f"teacher forcing {tf}: train loss {loss.item():.3f}  token acc {tok:.3f}  "
          f"exact-sequence acc {seq:.3f}  per-position acc {[round(v, 2) for v in pos.tolist()]}")
```

What you should see:

```text
teacher forcing 1.0: train loss 0.332  token acc 0.763  exact-sequence acc 0.455  per-position acc [0.99, 0.91, 0.83, 0.74, 0.68, 0.62, 0.57]
teacher forcing 0.5: train loss 0.599  token acc 0.724  exact-sequence acc 0.263  per-position acc [0.99, 0.86, 0.73, 0.67, 0.58, 0.56, 0.69]
```

After only 300 steps the model gets about 76% of the digits and 46% of whole sequences right with free-running greedy decoding. The per-position accuracies tell the story of the bottleneck: the first output digit is the *last* input digit, which is still fresh in the context vector (99%), while the last output digit is the *first* input digit, which had to survive six further encoder updates (57%). Training longer or with a larger hidden state improves all positions, but the decline along the sequence remains characteristic of a fixed-size context. Mixing in the model's own predictions from the very start (ratio 0.5) *hurts* here: early in training those predictions are mostly wrong, so the decoder learns from garbage prefixes. That is why scheduled sampling starts at ratio 1 and decreases it gradually (Exercise 14.9). Compare with the transformer of [Chapter 15](15-attention-transformers.md), whose decoder can attend directly to the input digit it needs.

!!! warning "Seq2seq pitfalls"
    * **Off-by-one in the targets.** Decoder inputs are the targets shifted right by one (start token first); the loss compares step $t$'s prediction with target $t$. Feeding target $t$ as input at step $t$ lets the model copy the answer and gives a perfect training loss with a useless model.
    * Evaluate with **free-running decoding**, never with teacher forcing — teacher-forced accuracy overestimates real performance.
    * Use `ignore_index` for padded target positions and stop decoding at an end-of-sequence token for variable-length outputs.

---

## 14.9 Time-series forecasting

Forecasting is where physicists most often meet RNNs: predict the future of a measured signal or a simulated system from its past. The workflow, which applies equally to CNN and transformer forecasters:

1. **Split in time**, never randomly: train on the earliest part, validate on a later part, test on the latest. Random splits of overlapping windows leak the future into training.
2. **Normalise** with statistics of the *training* segment only.
3. **Window** the series: inputs $x_{t-w+1:t}$, target $x_{t+1}$ (one-step) or $x_{t+1:t+h}$ (multi-step). `Tensor.unfold(0, size, step)` builds all windows as a view.
4. **Baselines first**: persistence ($\hat x_{t+1}=x_t$), seasonal persistence, linear autoregression (AR($p$) by least squares). A deep model that does not beat AR is not worth its complexity.
5. **Multi-step strategy**: *recursive* (feed one-step predictions back, errors compound), *direct* (predict all $h$ steps at once from the window), or seq2seq.
6. Evaluate **rollouts**, not only one-step error: for chaotic systems errors grow like $e^{\lambda t}$ no matter what, so report the "valid time" in Lyapunov units.

We forecast the Van der Pol oscillator $\ddot x-\mu(1-x^2)\dot x+x=0$ with $\mu=2$ — a strongly nonlinear limit cycle with fast and slow phases — observed only through noisy $x(t)$.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)

def van_der_pol(n, dt=0.05, mu=2.0):
    def f(s):
        x, v = s
        return torch.stack([v, mu * (1 - x ** 2) * v - x])
    s, xs = torch.tensor([2.0, 0.0]), []
    for _ in range(n):                                   # RK4
        k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs.append(s[0])
    return torch.stack(xs)

x = van_der_pol(4000) + 0.02 * torch.randn(4000)
train, test = x[:3000], x[3000:]
mu_, sd_ = train.mean(), train.std()
norm = lambda s: (s - mu_) / sd_
w = 30
def windows(s):
    W = norm(s).unfold(0, w + 1, 1)                      # (num_windows, w+1), a view
    return W[:, :w, None], W[:, w]                       # inputs (B, w, 1), next value (B,)
Xtr, ytr = windows(train)
Xte, yte = windows(test)

# Baselines
persist = F.mse_loss(Xte[:, -1, 0], yte).item()
A = torch.cat([Xtr[:, :, 0], torch.ones(len(Xtr), 1)], 1)
coef = torch.linalg.lstsq(A, ytr[:, None]).solution
ar = F.mse_loss((torch.cat([Xte[:, :, 0], torch.ones(len(Xte), 1)], 1) @ coef)[:, 0], yte).item()

class Forecaster(nn.Module):
    def __init__(self, hid=32):
        super().__init__()
        self.rnn = nn.GRU(1, hid, batch_first=True)
        self.head = nn.Linear(hid, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)

model = Forecaster()
opt = torch.optim.Adam(model.parameters(), 3e-3)
for step in range(500):
    idx = torch.randint(0, len(Xtr), (64,))
    loss = F.mse_loss(model(Xtr[idx]), ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    gru = F.mse_loss(model(Xte), yte).item()
print(f"one-step test MSE (normalised units): persistence {persist:.4f}  AR({w}) {ar:.4f}  GRU {gru:.4f}")

# Recursive rollout of 120 steps from the start of the test segment
with torch.no_grad():
    ctx = norm(test[:w]).view(1, w, 1)
    preds_g, preds_a = [], []
    ctx_a = ctx.clone()
    for t in range(120):
        p = model(ctx); preds_g.append(p)
        ctx = torch.cat([ctx[:, 1:], p.view(1, 1, 1)], 1)
        pa = torch.cat([ctx_a[0, :, 0], torch.ones(1)]) @ coef
        preds_a.append(pa)
        ctx_a = torch.cat([ctx_a[:, 1:], pa.view(1, 1, 1)], 1)
    truth = norm(test[w:w + 120])
    eg = (torch.cat(preds_g) - truth).abs()
    ea = (torch.cat(preds_a).flatten() - truth).abs()
for h in (10, 40, 120):
    print(f"rollout horizon {h:3d}: mean |error| GRU {eg[:h].mean():.3f}   AR {ea[:h].mean():.3f}")
```

What you should see:

```text
one-step test MSE (normalised units): persistence 0.0028  AR(30) 0.0005  GRU 0.0003
rollout horizon  10: mean |error| GRU 0.016   AR 0.170
rollout horizon  40: mean |error| GRU 0.020   AR 0.410
rollout horizon 120: mean |error| GRU 0.128   AR 0.434
```

On one-step error the linear AR(30) model already beats persistence by a factor of five, and the GRU improves on AR by a further factor of about 1.7 — a modest gain that would not by itself justify a neural network. The rollouts tell a different story: the AR model, being linear, cannot represent the relaxation oscillation and drifts off within ten steps (mean error 0.17 in normalised units), while the GRU, having learned the nonlinear dynamics, stays accurate over 40 steps and degrades only slowly over 120 (about 2.5 oscillation-phase-sensitive time units at $\Delta t=0.05$, beyond which small phase errors accumulate). One-step metrics can hide exactly the property you care about.

!!! warning "Forecasting pitfalls"
    * **Leakage**: normalising with statistics of the whole series, shuffling before splitting, or overlapping train and test windows all inflate test scores.
    * **One-step error flatters**: a model can have tiny one-step error and still diverge in rollout. Report both.
    * **Persistence is hard to beat** at short horizons with fine time steps; report skill relative to it.
    * Non-stationary series (trends, drifts) need differencing or per-window normalisation (e.g. "RevIN": normalise each input window and de-normalise the prediction).

---

## 14.10 Long streams: stateful RNNs and truncated BPTT

For very long sequences (a day of sensor data, a book), full BPTT is impossible: memory grows linearly with length. **Truncated BPTT** splits the stream into chunks of $k$ steps, carries the hidden state from one chunk to the next (so the forward pass still sees the whole past), but **detaches** it at chunk boundaries so gradients flow back at most $k$ steps:

```text
h = None
for chunk in stream.split(k):
    out, h = rnn(chunk, h)
    loss = ...; loss.backward(); opt.step(); opt.zero_grad()
    h = h.detach()               # cut the graph; keep the value
```

Without the `detach`, the second `backward()` tries to traverse the previous chunk's graph, whose buffers were freed, and raises `RuntimeError: Trying to backward through the graph a second time`. Adding `retain_graph=True` "fixes" the error but makes every step back-propagate through the entire history — quadratic cost and a memory leak ([Chapter 4](04-autograd-basics.md)).

For batched streams, split the long series into $N$ contiguous sub-streams placed side by side in the batch, so that row $n$ of chunk $j+1$ continues row $n$ of chunk $j$. For an LSTM, detach both `h` and `c`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
t = torch.arange(20000) * 0.05
stream = torch.sin(t) * torch.sin(0.05 * t)                   # slow envelope (period ~126 time units)
N, k = 8, 50
data = stream[: (len(stream) // N) * N].view(N, -1).T.unsqueeze(-1)   # (T, N, 1): N side-by-side streams
inp, tgt = data[:-1], data[1:]

rnn, head = nn.GRU(1, 32), nn.Linear(32, 1)
opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), 3e-3)
h, losses = None, []
for j, (xc, yc) in enumerate(zip(inp.split(k), tgt.split(k))):
    out, h = rnn(xc, h)
    loss = F.mse_loss(head(out), yc)
    opt.zero_grad(); loss.backward(); opt.step()
    h = h.detach()
    losses.append(loss.item())
print("chunks:", len(losses), " mean loss first 5:", round(sum(losses[:5]) / 5, 4),
      " last 5:", round(sum(losses[-5:]) / 5, 5))

# What happens without detach
h = None
try:
    for xc, yc in list(zip(inp.split(k), tgt.split(k)))[:2]:
        out, h = rnn(xc, h)
        F.mse_loss(head(out), yc).backward()
except RuntimeError as e:
    print("RuntimeError:", str(e)[:70], "...")
```

What you should see:

```text
chunks: 50  mean loss first 5: 0.0362  last 5: 0.00477
RuntimeError: Trying to backward through the graph a second time (or directly access ...
```

Fifty chunks of 50 steps each, with the state carried across chunks, reduce the one-step loss by almost an order of magnitude even though no gradient ever spans more than 50 steps; the forward pass still sees the whole history through the carried state. Removing the `detach` reproduces the classic error on the second chunk.

### Performance and when to use RNNs at all

* The fused `nn.LSTM`/`nn.GRU` layers are much faster than a Python loop over `nn.LSTMCell`/`nn.GRUCell` (one kernel launch per layer instead of per step, and cuDNN on GPU). Use the cells only when each step needs custom logic (attention, scheduled sampling, external memory).
* RNNs are inherently sequential in time: $T$ steps cannot be parallelised during training. Convolutions (TCNs, [Chapter 13](13-cnns.md)) and transformers ([Chapter 15](15-attention-transformers.md)) process all positions in parallel, which is why they replaced RNNs for large-scale language modelling.
* RNNs remain attractive for **streaming inference** (constant memory and $O(1)$ cost per new sample), small data, on-device models, control, and as the conceptual basis of modern **linear recurrent / state-space models** (S4, Mamba, RWKV, xLSTM), which recover parallel training through associative scans (Exercise 14.11).

```python
import time
import torch
import torch.nn as nn

torch.manual_seed(0)
L, N, I, H = 100, 32, 16, 64
x = torch.randn(L, N, I)
lstm = nn.LSTM(I, H)
cell = nn.LSTMCell(I, H)
with torch.no_grad():                                      # same weights
    cell.weight_ih.copy_(lstm.weight_ih_l0); cell.weight_hh.copy_(lstm.weight_hh_l0)
    cell.bias_ih.copy_(lstm.bias_ih_l0); cell.bias_hh.copy_(lstm.bias_hh_l0)

def loop(x):
    h = c = torch.zeros(N, H)
    outs = []
    for t in range(L):
        h, c = cell(x[t], (h, c))
        outs.append(h)
    return torch.stack(outs)

with torch.no_grad():
    print("same result:", torch.allclose(lstm(x)[0], loop(x), atol=1e-5))
    for name, fn in [("fused nn.LSTM", lambda: lstm(x)), ("LSTMCell loop", lambda: loop(x))]:
        fn(); t0 = time.perf_counter()
        for _ in range(5):
            fn()
        print(f"{name:14s} {(time.perf_counter() - t0) / 5 * 1e3:7.2f} ms per forward")
```

What you should see (timings depend on your machine and its load; the ratio is what matters):

```text
same result: True
fused nn.LSTM   182.20 ms per forward
LSTMCell loop  3801.77 ms per forward
```

Both compute the same function (to `1e-5`), but in our run the Python loop over `LSTMCell` was about 20 times slower than the fused layer for 100 time steps. The absolute numbers are inflated because the machine was shared with other jobs; the ratio is the point. The loop pays Python and dispatch overhead plus several small kernel launches per step, while the fused layer does one call per layer and can batch the input projections of all time steps into a single matrix multiplication.

---
## 14.11 Worked examples

### Worked example 14.11.1 — Long-range memory: the adding problem

The adding problem (Hochreiter & Schmidhuber, 1997) is the standard stress test of long-range memory. Each input step carries two numbers: a random value in $[0,1]$ and a marker that is 1 at exactly two positions (one in the first half, one in the second) and 0 elsewhere. The target is the sum of the two marked values. Predicting the constant 1.0 gives MSE $\approx1/6\approx0.167$; solving the task requires remembering a value for up to $T$ steps while ignoring everything else.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
T = 40

def adding_batch(n):
    vals = torch.rand(n, T)
    marks = torch.zeros(n, T)
    i = torch.randint(0, T // 2, (n,)); j = torch.randint(T // 2, T, (n,))
    marks[torch.arange(n), i] = 1; marks[torch.arange(n), j] = 1
    x = torch.stack([vals, marks], -1)                      # (n, T, 2)
    return x, (vals * marks).sum(1)

class Model(nn.Module):
    def __init__(self, cell, hid=32):
        super().__init__()
        self.rnn = getattr(nn, cell)(2, hid, batch_first=True)
        self.head = nn.Linear(hid, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)

xte, yte = adding_batch(1000)
print(f"baseline (predict 1.0) MSE: {F.mse_loss(torch.ones_like(yte), yte):.4f}")
for cell in ["RNN", "GRU", "LSTM"]:
    torch.manual_seed(1)
    m = Model(cell)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for step in range(400):
        x, y = adding_batch(64)
        loss = F.mse_loss(m(x), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        print(f"{cell:4s} test MSE after 400 steps: {F.mse_loss(m(xte), yte):.4f}")
```

What you should see:

```text
baseline (predict 1.0) MSE: 0.1591
RNN  test MSE after 400 steps: 0.1603
GRU  test MSE after 400 steps: 0.0127
LSTM test MSE after 400 steps: 0.1582
```

Predicting the constant 1.0 gives MSE 0.159. After 400 steps the vanilla RNN is still at that baseline: it has not discovered which inputs matter, because the gradient linking the target to a marked value 20–40 steps back has vanished. The GRU has solved most of the task (MSE 0.013, an order of magnitude below the baseline). The LSTM, with the same budget and PyTorch's default initialisation, is still on the plateau in this run. Gated models typically sit on such a plateau for a while before suddenly "finding" the markers; when the plateau ends depends on the seed, the learning rate and the initialisation, and initialising the LSTM's forget-gate bias to 1 (Section 14.4) or training longer usually gets it there. Treat a single short run as anecdote: in a real comparison use several seeds and report the spread ([Chapter 31](31-research-engineering.md)). The qualitative lesson is robust: the vanilla RNN does not learn the long-range dependency at all, gated units can.

### Worked example 14.11.2 — A bidirectional tagger

Sequence labelling assigns a label to every position, and often needs context from both sides. Our synthetic task: tokens are drawn from $\{0,\dots,5\}$, where token 1 is an "opening" marker and token 2 a "closing" marker; a position is labelled 1 if there is an opening marker somewhere *before* it **and** a closing marker somewhere *after* it. A unidirectional RNN cannot know the future at position $t$, so it must guess; a bidirectional one can solve the task exactly. Sequences have variable lengths, so we pack the batch and mask the loss with `ignore_index`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)

def make_batch(n, lo=8, hi=20):
    xs, ys = [], []
    for _ in range(n):
        L = torch.randint(lo, hi + 1, (1,)).item()
        x = torch.randint(0, 6, (L,))
        seen_open = torch.cumsum((x == 1).long(), 0) > 0                         # opener at or before t
        close_after = torch.cumsum((x == 2).long().flip(0), 0).flip(0) > 0      # closer at or after t
        y = (torch.cat([torch.tensor([False]), seen_open[:-1]]) &
             torch.cat([close_after[1:], torch.tensor([False])])).long()         # strictly before / after
        xs.append(x); ys.append(y)
    lengths = torch.tensor([len(x) for x in xs])
    return (pad_sequence(xs, batch_first=True), pad_sequence(ys, batch_first=True, padding_value=-100),
            lengths)

class Tagger(nn.Module):
    def __init__(self, bidirectional, hid=32):
        super().__init__()
        self.emb = nn.Embedding(6, 16)
        self.rnn = nn.LSTM(16, hid, batch_first=True, bidirectional=bidirectional)
        self.out = nn.Linear(hid * (2 if bidirectional else 1), 2)
    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.out(out)                                  # (N, L, 2)

xte, yte, lte = make_batch(500)
for bi in (False, True):
    torch.manual_seed(1)
    m = Tagger(bi)
    opt = torch.optim.Adam(m.parameters(), 5e-3)
    for step in range(300):
        x, y, l = make_batch(64)
        loss = F.cross_entropy(m(x, l).reshape(-1, 2), y.reshape(-1))   # -100 targets ignored
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = m(xte, lte).argmax(-1)
        valid = yte != -100
        acc = (pred[valid] == yte[valid]).float().mean().item()
    print(f"bidirectional={bi!s:5}  per-token accuracy on valid positions: {acc:.3f}")
print("fraction of positive labels:", round((yte[yte != -100] == 1).float().mean().item(), 3))
```

What you should see:

```text
bidirectional=False  per-token accuracy on valid positions: 0.774
bidirectional=True   per-token accuracy on valid positions: 1.000
fraction of positive labels: 0.324
```

The bidirectional tagger is perfect; the unidirectional one plateaus at 77%. It can know whether an opening marker occurred before position $t$, but it must *guess* whether a closing marker will follow, and the best guess depends on how many positions remain — information it does not have for variable lengths. About 32% of positions are positive, so always predicting 0 would give 68%; the unidirectional model is only modestly better than that. Note how little code the variable lengths cost: `pad_sequence` with `padding_value=-100` for the targets, packing with `enforce_sorted=False`, and `pad_packed_sequence(..., total_length=...)` so the output aligns with the padded targets.

### Worked example 14.11.3 — Forecasting a chaotic system: Lorenz-63

The Lorenz system $\dot x=\sigma(y-x)$, $\dot y=x(\rho-z)-y$, $\dot z=xy-\beta z$ with $\sigma=10,\rho=28,\beta=8/3$ is chaotic with largest Lyapunov exponent $\lambda_1\approx0.906$: nearby trajectories separate like $e^{0.906\,t}$, so *any* forecaster's error must eventually grow at that rate. We train an LSTM to predict the next state $(x,y,z)$ from a window of the previous 20, then roll it out autoregressively and measure the **valid time** — how long the rollout stays within a tolerance of the truth — in Lyapunov times $1/\lambda_1$.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
dt = 0.02

def lorenz(n, s0, sigma=10.0, rho=28.0, beta=8 / 3):
    def f(s):
        x, y, z = s
        return torch.stack([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])
    s, out = s0.clone(), []
    for _ in range(n):
        k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(s)
    return torch.stack(out)

traj = lorenz(6000, torch.tensor([1.0, 1.0, 1.0]))[500:]      # drop the transient
train, test = traj[:4500], traj[4500:]
mu_, sd_ = train.mean(0), train.std(0)
norm = lambda s: (s - mu_) / sd_
w = 20
W = norm(train).unfold(0, w + 1, 1).permute(0, 2, 1)            # (B, w+1, 3)
Xtr, ytr = W[:, :w], W[:, w]

class Net(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.rnn = nn.LSTM(3, hid, batch_first=True)
        self.head = nn.Linear(hid, 3)
    def forward(self, x):
        out, _ = self.rnn(x)
        return x[:, -1] + self.head(out[:, -1])                 # predict the increment (residual)

net = Net()
opt = torch.optim.Adam(net.parameters(), 2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
for step in range(800):
    idx = torch.randint(0, len(Xtr), (64,))
    loss = F.mse_loss(net(Xtr[idx]), ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
print(f"final one-step training MSE (normalised): {loss.item():.2e}")

lyap = 0.906
valid_times = []
with torch.no_grad():
    for start in range(0, 500, 100):                             # 5 test trajectories
        ctx = norm(test[start:start + w])[None]
        truth = norm(test[start + w:start + w + 400])
        preds = []
        for t in range(400):
            p = net(ctx); preds.append(p[0])
            ctx = torch.cat([ctx[:, 1:], p[:, None]], 1)
        err = (torch.stack(preds) - truth).norm(dim=1) / truth.norm(dim=1).mean()
        bad = (err > 0.3).nonzero()
        steps = bad[0].item() if len(bad) else 400
        valid_times.append(steps * dt * lyap)
print("valid time (Lyapunov times) on 5 test starts:", [round(v, 2) for v in valid_times])
```

What you should see:

```text
final one-step training MSE (normalised): 2.43e-06
valid time (Lyapunov times) on 5 test starts: [2.66, 2.23, 3.9, 2.19, 2.81]
```

The one-step error is tiny ($2\times10^{-6}$ in normalised units, after learning the increment rather than the state), yet autoregressive rollouts stay within 30% relative error for only 2–4 Lyapunov times, i.e. roughly 2.5–4.3 time units of the Lorenz system, depending on where on the attractor they start. That is the expected behaviour for chaos, not a failure of the network: even a perfect model with an initial error of $10^{-3}$ would lose track after $\ln(300)/\lambda_1\approx6$ Lyapunov times. Published reservoir-computing and RNN forecasters reach about 5–10 Lyapunov times on this system with far more training; Project 14.1 asks you to push the horizon and to check whether the *climate* (the attractor's statistics) is reproduced after pointwise divergence.

---

## 14.12 Exercises with full solutions

**Exercise 14.1 ★ — Parameter-count formulas.** Verify the formulas $H(I+H+2)$, $3H(I+H+2)$, $4H(I+H+2)$ for single-layer RNN/GRU/LSTM, extend them to `num_layers=2, bidirectional=True` and to `proj_size=P` for the LSTM, and check against PyTorch.

<details markdown="1"><summary>Solution</summary>

For a stack, layer 0 has input $I$ and layer $k\ge1$ has input $D\cdot H_\text{out}$, and every layer has $D$ directions. With a projection, the recurrent matrices are $(4H,P)$, there is an extra $W_{hr}\in\mathbb R^{P\times H}$, and later layers take input $D\cdot P$.

```python
import torch.nn as nn

def n_lstm(I, H, layers=1, bi=False, P=0):
    D, Hout, total = (2 if bi else 1), (P or H), 0
    for k in range(layers):
        inp = I if k == 0 else D * Hout
        per_dir = 4 * H * (inp + Hout) + 8 * H + (P * H if P else 0)
        total += D * per_dir
    return total

def n_gated(I, H, gates, layers=1, bi=False):
    D, total = (2 if bi else 1), 0
    for k in range(layers):
        inp = I if k == 0 else D * H
        total += D * gates * H * (inp + H + 2)
    return total

count = lambda m: sum(p.numel() for p in m.parameters())
for (I, H, L, bi) in [(10, 20, 1, False), (10, 20, 2, True), (3, 64, 3, True)]:
    print(f"I={I} H={H} layers={L} bi={bi}:",
          count(nn.RNN(I, H, L, bidirectional=bi)) == n_gated(I, H, 1, L, bi),
          count(nn.GRU(I, H, L, bidirectional=bi)) == n_gated(I, H, 3, L, bi),
          count(nn.LSTM(I, H, L, bidirectional=bi)) == n_lstm(I, H, L, bi))
print("LSTM proj:", count(nn.LSTM(10, 20, 2, bidirectional=True, proj_size=8)) == n_lstm(10, 20, 2, True, 8))
```

What you should see:

```text
I=10 H=20 layers=1 bi=False: True True True
I=10 H=20 layers=2 bi=True: True True True
I=3 H=64 layers=3 bi=True: True True True
LSTM proj: True
```

`per_dir` for the LSTM: input weights $4H\cdot\text{inp}$, recurrent weights $4H\cdot H_\text{out}$, two bias vectors $8H$, and the projection $PH$. The generic gated formula covers RNN (1 block), GRU (3) and LSTM without projection (4); the LSTM function is checked separately because of the projection.

</details>

**Exercise 14.2 ★ — `output` vs `h_n` with `batch_first=True`.** For a 2-layer unidirectional GRU with `batch_first=True`, show which slices of `output` and `h_n` coincide, and show what goes wrong with the tempting `h_n[:, -1]`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
gru = nn.GRU(3, 5, num_layers=2, batch_first=True)
x = torch.randn(4, 7, 3)                          # (N=4, L=7, I=3)
out, h_n = gru(x)
print("out:", tuple(out.shape), " h_n:", tuple(h_n.shape))
print("h_n[-1] == out[:, -1]:", torch.allclose(h_n[-1], out[:, -1]))
print("h_n[:, -1] shape:", tuple(h_n[:, -1].shape), "-> that is (layers, H) for the LAST SEQUENCE in the batch")
print("h_n[0] is layer 0's final state, not visible in out:", not torch.allclose(h_n[0], out[:, -1]))
```

What you should see:

```text
out: (4, 7, 5)  h_n: (2, 4, 5)
h_n[-1] == out[:, -1]: True
h_n[:, -1] shape: (2, 5) -> that is (layers, H) for the LAST SEQUENCE in the batch
h_n[0] is layer 0's final state, not visible in out: True
```

`output` contains only the *top* layer's states, at every time step; `h_n` contains the *final* state of *every* layer. They meet at `h_n[-1] == out[:, -1]`. Because `h_n` is never batch-first, `h_n[:, -1]` indexes the batch dimension and returns the states of the last example — a silent bug.

</details>

**Exercise 14.3 ★ — Last valid output without packing.** Given a padded output tensor `out` of shape $(N, L, H)$ and `lengths`, extract the output at each sequence's last valid step in two ways: with `gather` and with advanced indexing. Check against a per-sequence loop.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
N, L, H = 4, 6, 3
out = torch.randn(N, L, H)
lengths = torch.tensor([6, 2, 4, 1])

a = out.gather(1, (lengths - 1).view(N, 1, 1).expand(N, 1, H)).squeeze(1)
b = out[torch.arange(N), lengths - 1]
ref = torch.stack([out[n, lengths[n] - 1] for n in range(N)])
print(torch.equal(a, ref), torch.equal(b, ref), tuple(a.shape))
```

What you should see:

```text
True True (4, 3)
```

`gather` along dim 1 needs an index tensor of the same number of dimensions, so we expand the per-sequence index to $(N,1,H)$. Advanced indexing with two integer tensors `[arange(N), lengths-1]` picks one $(H,)$ row per sequence. Both work only for *unidirectional* outputs; for the backward direction of a bidirectional RNN the summary is at index 0 (and requires packing to be correct).

</details>

**Exercise 14.4 ★ — Masked losses.** For padded predictions `pred` $(N,L)$, targets `y` and `lengths`, compute (a) the masked MSE averaged over valid positions only, and (b) show that averaging over all positions with zeros in the padding gives a biased value.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
N, L = 3, 5
lengths = torch.tensor([5, 2, 3])
mask = torch.arange(L)[None, :] < lengths[:, None]          # (N, L) bool
pred = torch.randn(N, L) * mask
y = torch.randn(N, L) * mask
se = (pred - y) ** 2
masked = (se * mask).sum() / mask.sum()
naive = se.mean()
ref = torch.cat([se[n, :lengths[n]] for n in range(N)]).mean()
print(f"masked {masked:.4f}  reference {ref:.4f}  naive {naive:.4f}  (valid fraction {mask.float().mean():.2f})")
```

What you should see:

```text
masked 2.0783  reference 2.0783  naive 1.3856  (valid fraction 0.67)
```

The mask is built by broadcasting a row of positions against a column of lengths. The masked average divides by the number of valid entries (10), not $N\cdot L=15$; the naive mean includes 5 zero errors from the padding and is biased low by the factor $10/15$. The bias changes with the batch's length distribution, so it also adds noise to training.

</details>

**Exercise 14.5 ★★ — `GRUCell` from scratch.** Implement `MyGRUCell(nn.Module)` with parameters `weight_ih (3H, I)`, `weight_hh (3H, H)`, `bias_ih`, `bias_hh` and PyTorch's equations; load the weights of an `nn.GRUCell` and check outputs and gradients.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
class MyGRUCell(nn.Module):
    def __init__(self, I, H):
        super().__init__()
        k = H ** -0.5
        self.weight_ih = nn.Parameter(torch.empty(3 * H, I).uniform_(-k, k))
        self.weight_hh = nn.Parameter(torch.empty(3 * H, H).uniform_(-k, k))
        self.bias_ih = nn.Parameter(torch.empty(3 * H).uniform_(-k, k))
        self.bias_hh = nn.Parameter(torch.empty(3 * H).uniform_(-k, k))

    def forward(self, x, h):
        gi = x @ self.weight_ih.T + self.bias_ih
        gh = h @ self.weight_hh.T + self.bias_hh
        ir, iz, inn = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        n = torch.tanh(inn + r * hn)
        return (1 - z) * n + z * h

torch.manual_seed(0)
ref, mine = nn.GRUCell(4, 6), MyGRUCell(4, 6)
mine.load_state_dict(ref.state_dict())                     # same parameter names
x, h = torch.randn(3, 4), torch.randn(3, 6)
y1, y2 = ref(x, h), mine(x, h)
y1.square().sum().backward(); y2.square().sum().backward()
print("outputs match:", torch.allclose(y1, y2, atol=1e-6))
print("grads match  :", all(torch.allclose(p.grad, q.grad, atol=1e-6)
                            for p, q in zip(ref.parameters(), mine.parameters())))
```

What you should see:

```text
outputs match: True
grads match  : True
```

Using exactly the parameter names of `nn.GRUCell` lets `load_state_dict` copy the weights. The initialisation mirrors PyTorch's: uniform in $\pm1/\sqrt H$ for all recurrent-layer parameters. Matching gradients confirm that the reset gate multiplies the full $W_{hn}h+b_{hn}$ term.

</details>

**Exercise 14.6 ★★ — Exploding gradients and clipping.** Build an `nn.RNN(1, 32, nonlinearity="relu")` whose recurrent matrix is $1.2\times$ the identity, feed 100 steps of constant input, and print the total gradient norm returned by `clip_grad_norm_`. Show that after clipping the norm is the threshold and the direction is unchanged.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
rnn = nn.RNN(1, 32, nonlinearity="relu", bias=False)
with torch.no_grad():
    rnn.weight_hh_l0.copy_(1.2 * torch.eye(32))
    rnn.weight_ih_l0.fill_(0.1)
out, h = rnn(torch.ones(100, 1, 1))
h.sum().backward()
g_before = torch.cat([p.grad.flatten() for p in rnn.parameters()]).clone()
total = nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0)
g_after = torch.cat([p.grad.flatten() for p in rnn.parameters()])
print(f"norm before clipping: {total.item():.3e}")
print(f"norm after clipping : {g_after.norm().item():.4f}")
cos = torch.dot(g_before, g_after) / (g_before.norm() * g_after.norm())
print(f"cosine(before, after): {cos.item():.6f}")
```

What you should see:

```text
norm before clipping: 1.038e+11
norm after clipping : 1.0000
cosine(before, after): 1.000000
```

With a ReLU and $W_{hh}=1.2I$ the state grows like $1.2^t$, and so do the gradients: the norm is astronomically large. `clip_grad_norm_` computes the global norm over all parameters (returned *before* clipping), and if it exceeds `max_norm` rescales every gradient by `max_norm / total`, so the direction (cosine 1) is preserved. Clipping fixes the step size, not the underlying dynamics; if norms like this appear regularly, fix the initialisation or the architecture.

</details>

**Exercise 14.7 ★★ — Stateful inference matches full-sequence inference.** Show that running an LSTM over a sequence of length 60 in one call gives the same outputs as running it over three chunks of 20 while carrying `(h, c)` across chunks. Then show that resetting the state at each chunk changes the outputs.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
lstm = nn.LSTM(2, 8, batch_first=True)
x = torch.randn(3, 60, 2)
with torch.no_grad():
    full, _ = lstm(x)
    state, outs = None, []
    for chunk in x.split(20, dim=1):
        o, state = lstm(chunk, state)
        outs.append(o)
    carried = torch.cat(outs, 1)
    reset = torch.cat([lstm(c)[0] for c in x.split(20, dim=1)], 1)
print("carried state matches full run:", torch.allclose(full, carried, atol=1e-6))
print("reset state max deviation     :", round((full - reset).abs().max().item(), 3))
```

What you should see:

```text
carried state matches full run: True
reset state max deviation     : 0.316
```

The recurrence is a function of the previous state only, so carrying `(h, c)` reproduces the full run exactly — this is how RNNs do streaming inference with constant memory. Resetting the state at chunk boundaries throws away the memory and changes the outputs at the start of each chunk. During training (Section 14.10) we carry the *value* but `detach` the graph.

</details>

**Exercise 14.8 ★★ — Bidirectional encoders with padding.** Pack a batch of variable-length sequences through a bidirectional GRU, and show that (a) `h_n`'s backward state equals the backward output at position 0 of the unpacked output for every sequence, and (b) without packing, the backward final state is wrong for all but the longest sequence.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

torch.manual_seed(0)
H = 4
gru = nn.GRU(3, H, batch_first=True, bidirectional=True)
seqs = [torch.randn(n, 3) for n in (6, 3, 5)]
lengths = torch.tensor([6, 3, 5])
x = pad_sequence(seqs, batch_first=True)
out_p, h_p = gru(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
out, _ = pad_packed_sequence(out_p, batch_first=True)
print("(a) packed backward h_n == out[:, 0, H:]:", torch.allclose(h_p[1], out[:, 0, H:], atol=1e-6))
ref_bwd = torch.stack([gru(s[None])[1][1, 0] for s in seqs])
_, h_naive = gru(x)
err = (h_naive[1] - ref_bwd).abs().max(1).values
print("(b) naive backward-state error per sequence:", [round(e, 3) for e in err.tolist()])
```

What you should see:

```text
(a) packed backward h_n == out[:, 0, H:]: True
(b) naive backward-state error per sequence: [0.0, 0.069, 0.018]
```

With packing, the backward direction of each sequence starts at its own last valid element. Without packing, it starts at the end of the padded tensor and first consumes the pad zeros, so its state at position 0 differs — except for the longest sequence, which has no padding (error 0).

</details>

**Exercise 14.9 ★★ — Scheduled sampling.** Modify the `Seq2Seq` model of Section 14.8 so that the teacher-forcing ratio decays linearly from 1.0 to 0.3 during training, train for 300 steps on 7-digit reversal, and compare the free-running exact-sequence accuracy with constant teacher forcing (ratio 1.0).

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
V, SOS, L = 10, 10, 7

class Seq2Seq(nn.Module):
    def __init__(self, emb=16, hid=64):
        super().__init__()
        self.emb_in, self.emb_out = nn.Embedding(V, emb), nn.Embedding(V + 1, emb)
        self.enc = nn.GRU(emb, hid, batch_first=True)
        self.dec = nn.GRU(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, V)
    def forward(self, src, tgt, tf_ratio):
        _, h = self.enc(self.emb_in(src))
        inp, logits = torch.full((src.shape[0], 1), SOS), []
        for t in range(tgt.shape[1]):
            o, h = self.dec(self.emb_out(inp), h)
            step = self.out(o[:, -1]); logits.append(step)
            truth = torch.rand(src.shape[0], 1) < tf_ratio
            inp = torch.where(truth, tgt[:, t:t + 1], step.argmax(1, keepdim=True).detach())
        return torch.stack(logits, 1)

def batch(n, g):
    src = torch.randint(0, V, (n, L), generator=g)
    return src, src.flip(1)

g = torch.Generator().manual_seed(0)
test_src, test_tgt = batch(1000, g)
steps = 300
for name, schedule in [("constant 1.0", lambda s: 1.0),
                       ("linear 1.0 -> 0.3", lambda s: 1.0 - 0.7 * s / (steps - 1))]:
    torch.manual_seed(1)
    g = torch.Generator().manual_seed(1)
    m = Seq2Seq()
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for s in range(steps):
        src, tgt = batch(64, g)
        loss = F.cross_entropy(m(src, tgt, schedule(s)).reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    with torch.no_grad():
        pred = m(test_src, test_tgt, 0.0).argmax(-1)
    print(f"{name:18s} exact-sequence acc {(pred == test_tgt).all(1).float().mean():.3f}  "
          f"token acc {(pred == test_tgt).float().mean():.3f}")
```

What you should see:

```text
constant 1.0       exact-sequence acc 0.346  token acc 0.744
linear 1.0 -> 0.3  exact-sequence acc 0.081  token acc 0.626
```

The only change is the `tf_ratio` passed at each step. The model's own predictions are fed back through `argmax` (non-differentiable, hence `.detach()` for clarity). On this short budget scheduled sampling *hurts* clearly (8% vs 35% exact sequences): the ratio drops while the model is still poor, so much of training is spent on prefixes full of the model's own mistakes, and the gradient signal for the later positions becomes noisy. Scheduled sampling was proposed for models that are already good under teacher forcing; it pays off, if at all, late in long trainings where exposure bias is the main remaining error. The practical recipe is to keep the ratio at 1 for most of training and decay it only at the end, and to compare against the constant-ratio baseline — exactly what this exercise does.

</details>

**Exercise 14.10 ★★★ — Beam search.** Implement beam search for a model that gives next-token log-probabilities $\log p(y_t\mid y_{<t})$. Test it on a fixed *bigram* model (a $V\times V$ transition matrix) for which you can enumerate all sequences of length 4, and show that beam search with a large enough beam finds the most probable sequence, while greedy decoding may not.

<details markdown="1"><summary>Solution</summary>

```python
import itertools
import torch

torch.manual_seed(1)
V, T = 5, 4
logp0 = torch.log_softmax(torch.randn(V) * 2, 0)              # first-token distribution
logP = torch.log_softmax(torch.randn(V, V) * 2, 1)             # bigram: row = previous token

def score(seq):
    return logp0[seq[0]] + sum(logP[a, b] for a, b in zip(seq, seq[1:]))

def greedy():
    seq = [logp0.argmax().item()]
    for _ in range(T - 1):
        seq.append(logP[seq[-1]].argmax().item())
    return seq

def beam_search(k):
    beams = [([], 0.0)]
    for t in range(T):
        cand = []
        for seq, s in beams:
            lp = logp0 if t == 0 else logP[seq[-1]]
            top = torch.topk(lp, min(k, V))
            cand += [(seq + [i.item()], s + v.item()) for v, i in zip(top.values, top.indices)]
        beams = sorted(cand, key=lambda c: c[1], reverse=True)[:k]
    return beams[0]

best = max(itertools.product(range(V), repeat=T), key=score)
print("exhaustive best:", list(best), f"{score(best):.3f}")
g = greedy()
print("greedy        :", g, f"{score(g):.3f}")
for k in (1, 2, 3, 5):
    seq, s = beam_search(k)
    print(f"beam k={k}      :", seq, f"{s:.3f}")
```

What you should see:

```text
exhaustive best: [3, 3, 3, 3] -1.407
greedy        : [0, 1, 3, 3] -2.040
beam k=1      : [0, 1, 3, 3] -2.040
beam k=2      : [3, 3, 3, 3] -1.407
beam k=3      : [3, 3, 3, 3] -1.407
beam k=5      : [3, 3, 3, 3] -1.407
```

Greedy decoding commits to the most probable first token (0), after which every continuation is poor; the best sequence starts with a less probable token (3) but continues with very probable transitions. Beam search with $k=2$ keeps that second candidate alive and finds the optimum (log-probability −1.407 vs −2.040). Each beam is a partial sequence with its cumulative log-probability. At every step we expand each beam by its top-$k$ next tokens (expanding by more than $k$ cannot help, since only $k$ survive) and keep the $k$ best of all candidates. Beam width 1 is greedy decoding. With $k=V$ beam search is exact for a bigram model, because the best length-$t$ prefix ending in each token is kept. Real decoders add an end-of-sequence token and length normalisation, since log-probabilities favour short outputs.

</details>

**Exercise 14.11 ★★★ — Linear recurrences in parallel.** A *linear* recurrence $h_t=a_t\odot h_{t-1}+b_t$ (the core of S4/Mamba-style state-space models and of LSTM cell updates with fixed gates) can be computed for all $t$ without a Python loop. Derive a closed form using cumulative products, implement it in log space for positive $a_t$, and compare with the loop for $T=1000$.

<details markdown="1"><summary>Solution</summary>

Unrolling, $h_t=\sum_{s\le t}\big(\prod_{r=s+1}^{t}a_r\big)b_s+\big(\prod_{r=1}^{t}a_r\big)h_0$. With $A_t=\prod_{r\le t}a_r$, $\prod_{r=s+1}^ta_r=A_t/A_s$, so $h_t=A_t\big(h_0+\sum_{s\le t}b_s/A_s\big)$, a cumulative sum. Dividing by tiny $A_s$ overflows, so in practice one uses log space with a `logcumsumexp` for positive terms, or a parallel associative scan.

```python
import torch

torch.manual_seed(0)
T, H = 1000, 16
a = torch.rand(T, H, dtype=torch.float64) * 0.2 + 0.79       # decays in [0.79, 0.99]
b = torch.rand(T, H, dtype=torch.float64)                    # positive inputs
h0 = torch.rand(H, dtype=torch.float64)

def loop(a, b, h0):
    h, out = h0, []
    for t in range(len(a)):
        h = a[t] * h + b[t]
        out.append(h)
    return torch.stack(out)

def parallel(a, b, h0):
    logA = torch.cumsum(torch.log(a), 0)                     # log A_t
    # log of sum_{s<=t} b_s / A_s, stably with logcumsumexp
    log_terms = torch.logcumsumexp(torch.log(b) - logA, 0)
    return torch.exp(logA + log_terms) + torch.exp(logA) * h0

ref, par = loop(a, b, h0), parallel(a, b, h0)
print("max relative error:", ((par - ref).abs() / ref.abs()).max().item())
print("naive division overflows? A_T min =", torch.cumprod(a, 0)[-1].min().item())
```

What you should see:

```text
max relative error: 5.239463606540872e-14
naive division overflows? A_T min = 3.3280752123106914e-54
```

`logcumsumexp` computes $\log\sum_{s\le t}e^{x_s}$ stably, so the factor $1/A_s$ (which is astronomically large after 1000 decays of $\sim0.9$) never materialises. The relative error is at float64 round-off. The product $A_T$ of 1000 decay factors is as small as $3\times10^{-54}$, so the naive formula would divide by numbers this small and lose all precision in float32 (where it underflows to zero). The computation has $O(\log T)$ depth on parallel hardware, which is why modern linear-recurrent models train as fast as transformers while keeping $O(1)$-per-step inference. For signed inputs, split $b$ into positive and negative parts or use a parallel associative scan over the pairs $(a_t,b_t)$ with the operator $(a,b)\circ(a',b')=(aa',a'b+b')$.

</details>

**Exercise 14.12 ★★★ — Echo state network (reservoir computing).** Build a fixed random `nn.RNN` "reservoir" (hidden size 300, spectral radius 0.9, no training of recurrent weights), drive it with the Van der Pol signal of Section 14.9, and fit only a linear readout from the reservoir states to the next value with ridge regression. Compare the one-step test MSE with the persistence baseline, and see how the spectral radius affects it.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
def van_der_pol(n, dt=0.05, mu=2.0):
    s, xs = torch.tensor([2.0, 0.0]), []
    f = lambda s: torch.stack([s[1], mu * (1 - s[0] ** 2) * s[1] - s[0]])
    for _ in range(n):
        k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); xs.append(s[0])
    return torch.stack(xs)

x = van_der_pol(4000)
x = (x - x[:3000].mean()) / x[:3000].std()

def esn_mse(rho, H=300, washout=100, lam=1e-6):
    torch.manual_seed(1)
    res = nn.RNN(1, H, bias=False)
    with torch.no_grad():
        W = torch.randn(H, H)
        W *= rho / torch.linalg.eigvals(W).abs().max()
        res.weight_hh_l0.copy_(W)
        res.weight_ih_l0.uniform_(-0.5, 0.5)
        states, _ = res(x[:-1].view(-1, 1, 1))               # drive with the whole signal
    S = torch.cat([states[:, 0], torch.ones(len(states), 1)], 1)
    y = x[1:]
    tr = slice(washout, 3000)
    A = S[tr]
    w = torch.linalg.solve(A.T @ A + lam * torch.eye(H + 1), A.T @ y[tr])   # ridge regression
    pred = S[3000:] @ w
    return ((pred - y[3000:]) ** 2).mean().item()

print(f"persistence MSE: {((x[3000:-1] - x[3001:]) ** 2).mean():.5f}")
for rho in (0.5, 0.9, 1.2):
    print(f"ESN rho={rho}: one-step test MSE {esn_mse(rho):.2e}")
```

What you should see:

```text
persistence MSE: 0.00247
ESN rho=0.5: one-step test MSE 1.60e-06
ESN rho=0.9: one-step test MSE 3.94e-06
ESN rho=1.2: one-step test MSE 1.08e-05
```

With nothing trained except a linear readout, the reservoir beats persistence by three orders of magnitude on this smooth, noise-free signal. Here the smallest spectral radius is best, because one-step prediction of a smooth limit cycle needs only short memory; for tasks that need longer memory (multi-step forecasting, delayed recall) larger radii, closer to 1, usually win, and beyond 1 the reservoir drifts towards chaotic, less reproducible states, as the worse result at $\rho=1.2$ suggests. Only the readout $w$ is learned, by solving the normal equations of ridge regression — no backpropagation at all. The washout discards the initial transient that depends on the arbitrary zero initial state. The spectral radius controls the reservoir's memory (echo state property, Jaeger 2001): too small and it forgets the past quickly, too large and its states become chaotic and less useful as features. Reservoir computing is popular in physics because the reservoir can be a *physical* system (photonic, spintronic, memristive) with only a linear readout trained.

</details>

---

## 14.13 Projects

!!! example "Project 14.1 — Learning dynamics from noisy partial observations (science)"
    Simulate a damped, driven Duffing oscillator $\ddot x+\delta\dot x+\alpha x+\beta x^3=\gamma\cos\omega t$ in its periodic and chaotic regimes, observe only noisy $x(t)$, and train GRU/LSTM forecasters. Compare with AR models, an echo state network (Exercise 14.12), a causal TCN ([Chapter 13](13-cnns.md)) and a small transformer ([Chapter 15](15-attention-transformers.md)). Report one-step error, valid time in Lyapunov units (estimate $\lambda_1$ yourself from two nearby trajectories), and whether the rollouts reproduce the attractor's statistics (histogram of $x$, power spectrum) even after pointwise divergence.

!!! example "Project 14.2 — Sequence-to-sequence symbolic arithmetic"
    Train an encoder–decoder RNN to map strings like `"347+58"` to `"405"`, with variable-length inputs and outputs, an end-of-sequence token, padding and `ignore_index`. Study length generalisation (train on up to 3 digits, test on 4–5), compare reversed-digit and normal output order, and add Bahdanau attention to the decoder (preview of [Chapter 15](15-attention-transformers.md)). Document every failure mode you find.

!!! example "Project 14.3 — Streaming anomaly detection for an instrument"
    Generate a long multichannel "sensor" stream (e.g. temperatures and pressures following coupled ODEs with slow drift and occasional faults such as spikes, stuck sensors and drift jumps). Train a stateful LSTM with truncated BPTT to predict the next sample, use the prediction residual as an anomaly score, and evaluate precision/recall on injected faults. Deploy it as a function that processes one sample at a time with constant memory and measure latency.

!!! example "Project 14.4 — From LSTM to linear recurrent models"
    Implement a minimal diagonal linear recurrent layer $h_t=\lambda\odot h_{t-1}+Bx_t$, $y_t=\mathrm{Re}(Ch_t)$ with complex $\lambda$ inside the unit disc (an LRU, Orvieto et al., 2023), using the parallel formulation of Exercise 14.11 for training and the recurrent one for inference. Compare it with an LSTM on the adding problem for $T=100, 500, 1000$ in accuracy, wall-clock training time and memory.

---

## 14.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Recurrent models that train in parallel yet keep constant-memory inference and long memory | Linear recurrences and state-space models (S4, LRU, Mamba, xLSTM, RWKV), parallel scans, gating analysis | ICLR, NeurIPS, ICML |
| Long-horizon forecasting of chaotic and multiscale physical systems | Learned closures, reservoir computing, physics-constrained RNNs, ensemble and probabilistic rollouts, attractor-level metrics | Chaos, PRE/PRL, JCP, NeurIPS |
| Understanding what trained RNNs compute | Dynamical-systems analysis (fixed points, line attractors, linearisation), mechanistic interpretability of recurrent circuits | Neural Computation, NeurIPS, PLoS Comp Bio |
| Physical substrates for recurrent computation | Spintronic, photonic and memristive reservoirs with trained readouts; hardware-aware training | Nature Electronics, PRApplied, Nature Communications |
| Exposure bias and robust autoregressive generation | Scheduled sampling variants, sequence-level objectives, noise injection, consistency training | ACL, EMNLP, ICLR |

---

## 14.15 Summary

* An RNN applies the same update $h_t=F(h_{t-1},x_t)$ at every step; PyTorch's `nn.RNN` uses $\tanh(W_{ih}x+b_{ih}+W_{hh}h+b_{hh})$ with two bias vectors.
* API: inputs $(L,N,I)$ or batch-first $(N,L,I)$; `h_0/h_n/c_n` are always $(D\cdot\text{layers}, N, H)$; `output` holds the top layer at all steps; parameter counts $gH(I+H+2)$ with $g=1,3,4$.
* BPTT multiplies Jacobians $\mathrm{diag}(1-h^2)W_{hh}$, so gradients vanish or explode exponentially in time; clip norms, gate, initialise carefully.
* LSTM: gates i, f, g, o; additive cell update gives a near-identity gradient path. GRU: gates r, z, n; reset applied to $(W_{hn}h+b_{hn})$; $h_t=(1-z)n+zh_{t-1}$.
* Variable lengths: pad, keep lengths, pack (`enforce_sorted=False`, CPU lengths) and mask losses; `h_n` from a packed run is the last *valid* state.
* Bidirectional: `output[..., :H]` forward, `[..., H:]` backward; backward final state is at position 0; never use for forecasting.
* Seq2seq: encoder context → autoregressive decoder; train with teacher forcing, evaluate free-running; exposure bias motivates scheduled sampling, and the context bottleneck motivates attention.
* Forecasting: split in time, normalise with training statistics, beat persistence and AR baselines, evaluate rollouts; chaos limits horizons to a few Lyapunov times.
* Long streams: truncated BPTT with `detach()` between chunks; fused layers beat cell loops; RNNs remain ideal for streaming and underpin modern linear recurrent models.

**Quiz:** [100 questions on this chapter](../quizzes/14-rnns-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.RNN`, `torch.nn.LSTM`, `torch.nn.GRU`, `torch.nn.LSTMCell`, `torch.nn.utils.rnn` (`pack_padded_sequence`, `pad_packed_sequence`, `pad_sequence`), `torch.nn.utils.clip_grad_norm_`; tutorial "NLP From Scratch: Translation with a Sequence to Sequence Network and Attention" (pytorch.org/tutorials).
* J. Elman, "Finding structure in time", Cognitive Science (1990).
* Y. Bengio, P. Simard, P. Frasconi, "Learning long-term dependencies with gradient descent is difficult", IEEE Trans. Neural Networks (1994).
* S. Hochreiter, J. Schmidhuber, "Long short-term memory", Neural Computation (1997); F. Gers, J. Schmidhuber, F. Cummins, "Learning to forget", Neural Computation (2000).
* K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation", EMNLP (2014).
* I. Sutskever, O. Vinyals, Q. Le, "Sequence to sequence learning with neural networks", NeurIPS (2014).
* R. Pascanu, T. Mikolov, Y. Bengio, "On the difficulty of training recurrent neural networks", ICML (2013).
* R. Jozefowicz, W. Zaremba, I. Sutskever, "An empirical exploration of recurrent network architectures", ICML (2015).
* S. Bengio et al., "Scheduled sampling for sequence prediction with recurrent neural networks", NeurIPS (2015).
* H. Jaeger, "The 'echo state' approach to analysing and training recurrent neural networks", GMD report (2001); J. Pathak et al., "Model-free prediction of large spatiotemporally chaotic systems from data: a reservoir computing approach", PRL 120, 024102 (2018).
* A. Gu, T. Dao, "Mamba: linear-time sequence modeling with selective state spaces" (2023); A. Orvieto et al., "Resurrecting recurrent neural networks for long sequences", ICML (2023).
