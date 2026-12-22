# Chapter 15 — Attention and transformers from scratch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain attention as a differentiable, content-based lookup, derive scaled dot-product attention and the reason for the $1/\sqrt{d_k}$ factor, and implement it from scratch.
    2. Build and combine causal and padding masks, and know the (different!) boolean conventions of `F.scaled_dot_product_attention`, `nn.MultiheadAttention` and `nn.Transformer*`.
    3. Implement multi-head attention and reproduce `nn.MultiheadAttention` exactly, including its packed `in_proj_weight`.
    4. Explain why attention needs positional information, and implement sinusoidal, learned and rotary (RoPE) encodings, verifying RoPE's relative-position property.
    5. Assemble pre-LN and post-LN encoder and decoder blocks, reproduce `nn.TransformerEncoderLayer`, and use `nn.Transformer` correctly with masks.
    6. Use `F.scaled_dot_product_attention` (backends, `is_causal`, `enable_gqa`, dropout) and understand the memory and time cost of attention and its efficient variants (flash-style tiling, linear attention, GQA).
    7. Train transformers stably (warm-up, AdamW, clipping, initialisation) and apply them beyond text: vision transformers, sets and point clouds, scientific data.

**Prerequisites:** [Chapter 7](07-nn-module.md), [Chapter 8](08-losses-optimizers.md), [Chapter 11](11-init-norm-regularization.md) (LayerNorm, RMSNorm), [Chapter 14](14-rnns.md) (seq2seq and its bottleneck). Language modelling with transformers (tokenizers, GPT, sampling, KV caches) is the subject of [Chapter 16](16-language-models.md).

---

## 15.1 From recurrence to attention

The encoder–decoder RNN of [Chapter 14](14-rnns.md) squeezes an entire input sequence into one fixed-size vector. Bahdanau, Cho and Bengio (2015) removed this bottleneck: at every decoder step, compute a *relevance score* between the decoder state and **every** encoder state, turn the scores into weights with a softmax, and feed the weighted average of encoder states to the decoder. The decoder can "look back" at whichever input positions it needs. Vaswani et al. (2017) then asked: if attention gives every position direct access to every other position, do we need recurrence at all? The answer — "Attention is all you need" — is the transformer, now the dominant architecture for language, vision, audio, proteins and increasingly for physics.

### Attention as a soft dictionary lookup

A Python dictionary maps a query key to exactly one value. Attention is its differentiable relaxation. Given a query $q\in\mathbb R^{d_k}$, keys $k_1,\dots,k_n\in\mathbb R^{d_k}$ and values $v_1,\dots,v_n\in\mathbb R^{d_v}$:
$$
\mathrm{Attn}(q,K,V)=\sum_{j=1}^n\alpha_j v_j,\qquad \alpha_j=\frac{\exp\big(s(q,k_j)\big)}{\sum_{l}\exp\big(s(q,k_l)\big)} .
$$
The weights $\alpha$ are non-negative and sum to one; the output is a convex combination of values, dominated by the values whose keys best match the query. With a sharp score function the lookup becomes hard (one value); with a flat one it averages everything. Statisticians will recognise Nadaraya–Watson kernel regression (1964): $\hat f(q)=\sum_j K(q,k_j)y_j/\sum_lK(q,k_l)$ with a Gaussian kernel is exactly attention with score $s=-\|q-k\|^2/2h^2$.

Score functions: **additive** (Bahdanau) $s=w^\top\tanh(W_qq+W_kk)$; **dot-product** (Luong, 2015) $s=q^\top k$; **scaled dot-product** (Vaswani) $s=q^\top k/\sqrt{d_k}$. Dot products win in practice because a whole matrix of scores is one matrix multiplication.

```python
import torch

torch.manual_seed(0)
keys = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])     # 4 "addresses"
values = torch.tensor([[10.], [20.], [30.], [40.]])
query = torch.tensor([0.9, 0.2])                                     # close to key 0
for beta in [0.5, 2.0, 10.0]:                                        # sharpness of the lookup
    w = torch.softmax(beta * keys @ query, dim=0)
    print(f"beta={beta:4.1f}  weights={[round(x, 3) for x in w.tolist()]}  output={(w @ values).item():.2f}")

# Nadaraya-Watson kernel regression is attention with a Gaussian score
x_train = torch.linspace(0, 6, 40)
y_train = torch.sin(x_train) + 0.1 * torch.randn(40)
x_q = torch.tensor([1.0, 3.0, 5.0])
scores = -(x_q[:, None] - x_train[None, :]) ** 2 / (2 * 0.3 ** 2)
pred = torch.softmax(scores, dim=1) @ y_train
print("kernel-regression attention:", [round(p, 3) for p in pred.tolist()],
      " true sin:", [round(s, 3) for s in torch.sin(x_q).tolist()])
```

What you should see:

```text
beta= 0.5  weights=[0.372, 0.262, 0.151, 0.215]  output=22.08
beta= 2.0  weights=[0.722, 0.178, 0.02, 0.08]  output=14.58
beta=10.0  weights=[0.999, 0.001, 0.0, 0.0]  output=10.01
kernel-regression attention: [0.768, 0.131, -0.9]  true sin: [0.841, 0.141, -0.959]
```

As the inverse temperature $\beta$ grows, the soft lookup becomes a hard one and returns the value 10 of the best-matching key. The Gaussian-kernel "attention" over noisy samples of $\sin x$ returns smoothed function values: attention is a learnable, data-dependent smoother.

---

## 15.2 Scaled dot-product attention

Stack $n$ queries, $m$ keys and $m$ values as rows: $Q\in\mathbb R^{n\times d_k}$, $K\in\mathbb R^{m\times d_k}$, $V\in\mathbb R^{m\times d_v}$. Then
$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,
$$
where the softmax acts on each row, and $M$ is an optional additive mask ($0$ = allowed, $-\infty$ = forbidden). The cost is $O(nmd)$ time and $O(nm)$ memory for the score matrix — quadratic in sequence length for self-attention ($n=m=L$).

**Why divide by $\sqrt{d_k}$?** If the entries of $q$ and $k$ are independent with zero mean and unit variance, then $q^\top k=\sum_{i=1}^{d_k}q_ik_i$ has mean 0 and variance $d_k$. Without scaling, scores grow like $\sqrt{d_k}$; for $d_k=64$ typical score differences are about 8, the softmax saturates to nearly one-hot, and its Jacobian $\mathrm{diag}(\alpha)-\alpha\alpha^\top$ is nearly zero — gradients vanish. Dividing by $\sqrt{d_k}$ restores unit variance at initialisation.

**Self-attention vs cross-attention.** In self-attention $Q,K,V$ are all linear projections of the same sequence $X$: $Q=XW_Q$, $K=XW_K$, $V=XW_V$. In cross-attention (decoder attending to encoder), $Q$ comes from one sequence and $K,V$ from another.

**Permutation equivariance.** Without positional information, self-attention treats its input as a *set*: permuting the rows of $X$ permutes the rows of the output in the same way. We verify this below; it is why transformers need positional encodings (Section 15.5) for sequences, and why they are a natural fit for sets of atoms or particles (Section 15.11).

```python
import math
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(0)

def attention(q, k, v, mask=None):
    """q: (..., n, d), k: (..., m, d), v: (..., m, dv); mask: bool (..., n, m), True = allowed."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    w = scores.softmax(dim=-1)
    return w @ v, w

B, H, L, d = 2, 4, 6, 16
q, k, v = (torch.randn(B, H, L, d) for _ in range(3))
out, w = attention(q, k, v)
ref = F.scaled_dot_product_attention(q, k, v)
print("from scratch vs F.sdpa:", (out - ref).abs().max().item())
print("rows of the attention matrix sum to 1:", torch.allclose(w.sum(-1), torch.ones(B, H, L)))

# Variance of raw dot products grows like d_k; scaling restores ~1
for dk in [4, 64, 1024]:
    a, b = torch.randn(10000, dk), torch.randn(10000, dk)
    dots = (a * b).sum(1)
    print(f"d_k={dk:5d}  var(q.k)={dots.var():8.1f}   var(q.k/sqrt(d_k))={(dots / math.sqrt(dk)).var():.3f}")

# Saturation: entropy of the attention distribution and gradient size, with and without scaling
dk = 256
q1, k1 = torch.randn(1, 32, dk), torch.randn(1, 32, dk)
for scale in [1.0, 1 / math.sqrt(dk)]:
    s = (q1 @ k1.transpose(-2, -1) * scale).requires_grad_(True)
    p = s.softmax(-1)
    ent = -(p * p.clamp_min(1e-30).log()).sum(-1).mean()
    (p * torch.randn_like(p)).sum().backward()
    print(f"scale={scale:.4f}: mean entropy {ent:.3f} nats (uniform = {math.log(32):.3f}), "
          f"mean |grad of scores| {s.grad.abs().mean():.2e}")

# Self-attention without positions is permutation-equivariant
X = torch.randn(1, L, d)
Wq, Wk, Wv = (torch.randn(d, d) / 4 for _ in range(3))
sa = lambda X: attention(X @ Wq, X @ Wk, X @ Wv)[0]
perm = torch.randperm(L)
print("SA(X[perm]) == SA(X)[perm]:", torch.allclose(sa(X[:, perm]), sa(X)[:, perm], atol=1e-6))
```

What you should see:

```text
from scratch vs F.sdpa: 2.384185791015625e-07
rows of the attention matrix sum to 1: True
d_k=    4  var(q.k)=     4.0   var(q.k/sqrt(d_k))=1.004
d_k=   64  var(q.k)=    64.2   var(q.k/sqrt(d_k))=1.002
d_k= 1024  var(q.k)=  1029.7   var(q.k/sqrt(d_k))=1.006
scale=1.0000: mean entropy 0.255 nats (uniform = 3.466), mean |grad of scores| 5.92e-03
scale=0.0625: mean entropy 3.066 nats (uniform = 3.466), mean |grad of scores| 2.41e-02
SA(X[perm]) == SA(X)[perm]: True
```

Our ten-line implementation matches the fused kernel to round-off. The variance of a raw dot product equals $d_k$, and the scaled one is 1, independent of $d_k$. With $d_k=256$ and no scaling the attention distributions have an entropy of 0.26 nats (almost one-hot, out of a maximum of 3.47 for 32 keys) and the gradients reaching the scores are four times smaller than with scaling; for larger $d_k$ or larger-norm inputs the gap grows rapidly. Finally, permuting the input rows permutes the output rows: self-attention by itself has no notion of order.

!!! warning "Numerics"
    * Never compute $\exp$ of raw scores yourself: `softmax` subtracts the row maximum internally ([Chapter 6](06-numerics-linalg.md)). In half precision, compute attention scores in float32 or rely on fused kernels that do.
    * Masking with a large finite negative number like `-1e9` instead of `-inf` breaks in float16 (overflow to `-inf` anyway, or not small enough after scaling); `-inf` with `masked_fill` or boolean masks in `F.scaled_dot_product_attention` is the robust choice.

---

## 15.3 Masks: causal, padding and their conventions

Masks decide which keys each query may attend to.

* **Causal (look-ahead) mask.** For autoregressive models, position $i$ may attend only to positions $j\le i$: a lower-triangular boolean matrix `torch.ones(L, L, dtype=torch.bool).tril()`. Training on all positions in parallel while each position sees only its past is what makes decoder-only transformers efficient ([Chapter 16](16-language-models.md)).
* **Padding (key-padding) mask.** In a padded batch, no query should attend to pad positions of the *keys*. It has shape $(N, L_k)$ and is broadcast over queries and heads.
* **Combined.** Broadcast and AND them: `allowed = causal[None, None] & ~pad[:, None, None, :]` with shape $(N, 1, L_q, L_k)$.

The conventions differ between APIs, and this is one of the most common sources of silent transformer bugs:

| API | Boolean mask meaning | Float mask |
|---|---|---|
| `F.scaled_dot_product_attention(attn_mask=...)` | **True = attend** (allowed) | added to scores |
| `nn.MultiheadAttention(attn_mask=..., key_padding_mask=...)` | **True = do not attend** (masked out) | added to scores |
| `nn.Transformer*(src_mask, tgt_mask, *_key_padding_mask)` | **True = do not attend** | added to scores |
| `nn.Transformer.generate_square_subsequent_mask(L)` | returns a *float* mask: 0 on and below the diagonal, `-inf` above | — |

So the same boolean tensor means opposite things in `F.scaled_dot_product_attention` and in `nn.MultiheadAttention`. When in doubt, use float masks (0 / `-inf`), whose meaning is the same everywhere.

**Fully masked rows.** If a query is not allowed to attend to anything (e.g. a pad *query* whose row you masked entirely), the softmax sees only $-\infty$ and produces NaN in a naive implementation. Behaviour differs between implementations: in our PyTorch 2.x run, `F.scaled_dot_product_attention` returned zeros for such a row, while `nn.MultiheadAttention` returned NaN. Robust code never relies on either: mask keys, not queries, and ignore pad-query outputs in the loss.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
N, L, E, Hh = 2, 5, 8, 2
x = torch.randn(N, L, E)
lengths = torch.tensor([5, 3])
pad = torch.arange(L)[None, :] >= lengths[:, None]           # (N, L) True at padding
causal = torch.ones(L, L, dtype=torch.bool).tril()           # True = allowed
print("causal (True = allowed):\n", causal.int())
print("generate_square_subsequent_mask(3):\n", nn.Transformer.generate_square_subsequent_mask(3))

# F.sdpa: True = allowed
q = k = v = x.view(N, L, Hh, E // Hh).transpose(1, 2)        # (N, heads, L, d)
allowed = causal[None, None] & ~pad[:, None, None, :]          # (N, 1, L, L)
out_bool = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
float_mask = torch.zeros(N, 1, L, L).masked_fill(~allowed, float("-inf"))
out_float = F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask)
out_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("bool mask == float mask:", torch.allclose(out_bool, out_float, atol=1e-6))
print("is_causal == explicit causal mask for the unpadded sequence:",
      torch.allclose(out_causal[0], out_bool[0], atol=1e-6))

# nn.MultiheadAttention: True = NOT allowed
mha = nn.MultiheadAttention(E, Hh, batch_first=True)
o, w = mha(x, x, x, key_padding_mask=pad, attn_mask=~causal)
print("MHA weights, sequence 1 (length 3), query 4:", [round(a, 3) for a in w[1, 4].tolist()])
o_wrong, w_wrong = mha(x, x, x, key_padding_mask=~pad)        # convention mixed up
print("with the inverted padding mask, weight on real keys of seq 1:", round(w_wrong[1, 0, :3].sum().item(), 3))

# Fully masked query row
none = torch.zeros(1, 1, 3, 3, dtype=torch.bool); none[..., 0, :] = True; none[..., 2, :2] = True
qq, kk, vv = (torch.randn(1, 1, 3, 4) for _ in range(3))
print("F.sdpa output for a fully masked row:", F.scaled_dot_product_attention(qq, kk, vv, attn_mask=none)[0, 0, 1].tolist())
o2, _ = mha(x[:1], x[:1], x[:1], key_padding_mask=torch.ones(1, L, dtype=torch.bool))
print("nn.MultiheadAttention with every key padded:", o2[0, 0, :3].tolist())
```

What you should see:

```text
causal (True = allowed):
 tensor([[1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1]], dtype=torch.int32)
generate_square_subsequent_mask(3):
 tensor([[0., -inf, -inf],
        [0., 0., -inf],
        [0., 0., 0.]])
bool mask == float mask: True
is_causal == explicit causal mask for the unpadded sequence: True
MHA weights, sequence 1 (length 3), query 4: [0.417, 0.323, 0.26, 0.0, 0.0]
with the inverted padding mask, weight on real keys of seq 1: 0.0
F.sdpa output for a fully masked row: [0.0, 0.0, 0.0, 0.0]
nn.MultiheadAttention with every key padded: [nan, nan, nan]
```

The boolean and float forms of the same mask give identical results, and `is_causal=True` matches the explicit lower-triangular mask. In `nn.MultiheadAttention` we pass the *complement* `~causal` because there True means "masked"; query 4 of the second sequence (length 3) puts zero weight on the two pad keys, as it should (that query is itself a pad position, but it still has three allowed keys). Passing the inverted padding mask puts *all* the weight on the padding — no error, just a wrong model. The last two lines show that a fully masked row gives zeros from `F.scaled_dot_product_attention` but NaN from `nn.MultiheadAttention` in this PyTorch version; a NaN anywhere in a batch poisons the loss, so make sure every query has at least one allowed key.

!!! warning "Mask pitfalls"
    * Mixing conventions (Table above) silently inverts the mask: the model attends *only* to padding. Training may even "work", badly.
    * Masks must broadcast to $(N, H, L_q, L_k)$. A padding mask of shape $(N, L)$ passed as `attn_mask` to `F.scaled_dot_product_attention` broadcasts the wrong way (as $(1,1,N,L)$ or fails); reshape to $(N,1,1,L)$.
    * `is_causal=True` together with an explicit `attn_mask` raises an error in `F.scaled_dot_product_attention`; combine them into one mask yourself.
    * For cross-attention (decoder queries, encoder keys) the causal mask does not apply; only the encoder's padding mask does (`memory_key_padding_mask` in `nn.Transformer`).

---

## 15.4 Multi-head attention

A single attention head computes one weighted average per query: one "kind" of relation. **Multi-head attention** runs $h$ heads in parallel on lower-dimensional projections, letting different heads specialise (syntax vs coreference, nearest neighbours vs long-range partners):
$$
\mathrm{head}_i=\mathrm{Attention}(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)}),\qquad \mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W_O,
$$
with $W_Q^{(i)},W_K^{(i)},W_V^{(i)}\in\mathbb R^{E\times E/h}$ and $W_O\in\mathbb R^{E\times E}$. The total cost is the same as one head of full width. Implementation trick: do one $E\times 3E$ projection, reshape the last dimension into $(h, E/h)$, move the head axis next to the batch axis so heads become a batch dimension, and call batched attention.

`nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False)` stores, when $q,k,v$ have the same dimension, a packed `in_proj_weight` of shape $(3E, E)$ = $[W_Q;W_K;W_V]$ (PyTorch's $W$ multiplies from the left, $y=xW^\top$), `in_proj_bias` $(3E)$, and `out_proj` (`nn.Linear(E, E)`). Parameters: $4E^2+4E$. With different `kdim`/`vdim` it uses separate `q_proj_weight`, `k_proj_weight`, `v_proj_weight` instead. Its forward returns `(attn_output, attn_weights)`; the weights are averaged over heads unless `average_attn_weights=False`, and computing them can be skipped with `need_weights=False` (which enables faster fused kernels).

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class MyMHA(nn.Module):
    def __init__(self, E, heads):
        super().__init__()
        assert E % heads == 0
        self.h, self.d = heads, E // heads
        self.qkv = nn.Linear(E, 3 * E)
        self.out = nn.Linear(E, E)

    def forward(self, x, mask=None):                      # x: (N, L, E); mask: bool, True = allowed
        N, L, E = x.shape
        q, k, v = self.qkv(x).split(E, dim=-1)
        split = lambda t: t.view(N, L, self.h, self.d).transpose(1, 2)   # (N, h, L, d)
        q, k, v = split(q), split(k), split(v)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(N, L, E)            # concatenate heads
        return self.out(y)

E, heads = 16, 4
ref = nn.MultiheadAttention(E, heads, batch_first=True)
mine = MyMHA(E, heads)
with torch.no_grad():                                     # copy the packed projections
    mine.qkv.weight.copy_(ref.in_proj_weight); mine.qkv.bias.copy_(ref.in_proj_bias)
    mine.out.weight.copy_(ref.out_proj.weight); mine.out.bias.copy_(ref.out_proj.bias)
x = torch.randn(3, 7, E)
y_ref, w_ref = ref(x, x, x)
print("max |MyMHA - nn.MultiheadAttention|:", (mine(x) - y_ref).abs().max().item())
print("parameters:", sum(p.numel() for p in ref.parameters()), "= 4E^2 + 4E =", 4 * E * E + 4 * E)
print("averaged weights:", tuple(w_ref.shape),
      " per-head:", tuple(ref(x, x, x, average_attn_weights=False)[1].shape))
print("need_weights=False returns:", ref(x, x, x, need_weights=False)[1])

# Cross-attention with different key/value dimensions
cross = nn.MultiheadAttention(E, heads, kdim=10, vdim=12, batch_first=True)
mem_k, mem_v = torch.randn(3, 9, 10), torch.randn(3, 9, 12)
y, w = cross(x, mem_k, mem_v)
print("cross-attention:", tuple(y.shape), tuple(w.shape), [n for n, _ in cross.named_parameters()][:3])
```

What you should see:

```text
max |MyMHA - nn.MultiheadAttention|: 8.940696716308594e-08
parameters: 1088 = 4E^2 + 4E = 1088
averaged weights: (3, 7, 7)  per-head: (3, 4, 7, 7)
need_weights=False returns: None
cross-attention: (3, 7, 16) (3, 7, 9) ['q_proj_weight', 'k_proj_weight', 'v_proj_weight']
```

The packed `in_proj_weight` is literally the weight of a `Linear(E, 3E)` whose output we split into $q,k,v$; with the weights copied, our module reproduces `nn.MultiheadAttention` to round-off. The returned attention weights have shape $(N, L_q, L_k)$ averaged over heads, or $(N, h, L_q, L_k)$ per head. With `kdim`/`vdim` different from `embed_dim` the layer keeps three separate projection matrices, and the weights of the cross-attention have shape $(N, L_q, L_k)=(3,7,9)$.

!!! warning "Multi-head pitfalls"
    * `view(N, L, h, d).transpose(1, 2)` is correct; `view(N, h, L, d)` directly on the $(N,L,E)$ tensor scrambles positions and features, runs without error, and produces garbage.
    * After the transpose the tensor is non-contiguous; use `reshape` (or `.contiguous().view`) when merging heads back.
    * `nn.MultiheadAttention` defaults to `batch_first=False` (sequence-first) for historical reasons, like the RNN layers.

---

## 15.5 Positional information

Section 15.2 showed that self-attention is permutation-equivariant: without extra information, "dog bites man" and "man bites dog" produce the same multiset of outputs. Positional encodings break this symmetry.

### Sinusoidal encodings (absolute)

Vaswani et al. add a fixed vector to each token embedding:
$$
\mathrm{PE}_{p,2i}=\sin\!\big(p/10000^{2i/E}\big),\qquad \mathrm{PE}_{p,2i+1}=\cos\!\big(p/10000^{2i/E}\big).
$$
Each pair of dimensions is a clock with a different frequency, from period $2\pi$ to $2\pi\cdot10^4$. A key property: $\mathrm{PE}_{p+k}$ is a **rotation** of $\mathrm{PE}_p$ (each $(\sin,\cos)$ pair rotated by angle $k\omega_i$), i.e. a fixed linear function of $\mathrm{PE}_p$ for every offset $k$, so relative positions are easy for linear layers to read (Exercise 15.5).

### Learned encodings (absolute)

A learnable `nn.Parameter` of shape $(L_\text{max}, E)$ (BERT, GPT-2, ViT). Simple and effective, but cannot extrapolate beyond $L_\text{max}$.

### Rotary position embedding (RoPE, relative)

Su et al. (2021) rotate queries and keys instead of adding to the embeddings. Split each $d$-dimensional head vector into $d/2$ pairs; rotate pair $i$ of the vector at position $p$ by angle $p\,\theta_i$ with $\theta_i=10000^{-2i/d}$:
$$
\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos p\theta_i&-\sin p\theta_i\\\sin p\theta_i&\cos p\theta_i\end{pmatrix}\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix}.
$$
Since rotations are orthogonal and $R(a)^\top R(b)=R(b-a)$, the score $\langle R_mq,R_nk\rangle=\langle q,R_{n-m}k\rangle$ depends only on the **relative** offset $n-m$. RoPE is used in LLaMA, Mistral, Qwen and most modern language models. (Implementations differ in how they pair dimensions — interleaved $(2i,2i+1)$ as here, or "half-split" $(i, i+d/2)$ as in many open-source models; the two are equivalent up to a permutation of dimensions, but weights trained with one do not work with the other.)

### ALiBi and relative biases

ALiBi (Press et al., 2022) adds a head-specific linear penalty $-m_h|i-j|$ to the attention scores, with no learned parameters and good length extrapolation; T5 uses learned relative-position buckets added to the scores.

```python
import math
import torch

def sinusoidal(L, E):
    pos = torch.arange(L).unsqueeze(1)
    div = torch.exp(torch.arange(0, E, 2) * (-math.log(10000.0) / E))   # 1 / 10000^(2i/E)
    pe = torch.zeros(L, E)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

def rope(x, pos, base=10000.0):
    """x: (..., L, d) with d even; pos: (L,) positions. Interleaved-pair RoPE."""
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)   # (d/2,)
    ang = pos[:, None].double() * theta[None, :]                        # (L, d/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out

pe = sinusoidal(50, 16)
print("PE shape:", tuple(pe.shape), " |PE_p| =", round(pe[7].norm().item(), 4), "(= sqrt(E/2))")
sim = pe @ pe.T
print("similarity of position 20 to positions 18..22:", [round(s, 2) for s in sim[20, 18:23].tolist()])

torch.manual_seed(0)
d = 8
q, k = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
def score(m, n):
    qm = rope(q[None], torch.tensor([m]))[0]
    kn = rope(k[None], torch.tensor([n]))[0]
    return (qm @ kn).item()
print("RoPE scores for (m, n) = (3, 1), (10, 8), (100, 98):",
      [round(score(m, n), 6) for m, n in [(3, 1), (10, 8), (100, 98)]])
print("norm preserved:", torch.allclose(rope(q[None], torch.tensor([37]))[0].norm(), q.norm()))
```

What you should see:

```text
PE shape: (50, 16)  |PE_p| = 2.8284 (= sqrt(E/2))
similarity of position 20 to positions 18..22: [6.37, 7.49, 8.0, 7.49, 6.37]
RoPE scores for (m, n) = (3, 1), (10, 8), (100, 98): [0.033671, 0.033671, 0.033671]
norm preserved: True
```

Every sinusoidal encoding has the same norm $\sqrt{E/2}$ (each $(\sin,\cos)$ pair has norm 1), and the dot product between encodings depends only on the distance between positions and decays with it, symmetrically: $\mathrm{PE}_p\cdot\mathrm{PE}_{p'}=\sum_i\cos\big((p-p')\omega_i\big)$. With RoPE the query–key score for positions $(3,1)$, $(10,8)$ and $(100,98)$ is identical to six decimals, because only the offset $m-n=2$ matters; rotations also preserve vector norms, so RoPE does not change the scale of $q$ and $k$.

!!! warning "Positional-encoding pitfalls"
    * Add absolute encodings to the *embeddings* once, before the first block; apply RoPE to $q$ and $k$ inside *every* attention layer (never to $v$).
    * Scale matters: token embeddings initialised with small standard deviation can be swamped by sinusoidal encodings of norm $\sqrt{E/2}$; Vaswani et al. multiply embeddings by $\sqrt E$.
    * Store fixed encodings with `register_buffer(..., persistent=False)` so they move with `.to(device)` but are not saved in checkpoints ([Chapter 7](07-nn-module.md)).
    * Learned absolute encodings fail beyond the training length; RoPE degrades too unless its base frequency is rescaled (position interpolation, NTK/YaRN scaling).

---
## 15.6 Transformer blocks: encoder and decoder

A transformer **encoder block** alternates two sub-layers, each wrapped in a residual connection and a normalisation:

1. multi-head self-attention (mixes information *across positions*);
2. a position-wise feed-forward network (FFN), the same two-layer MLP applied to every position independently: $\mathrm{FFN}(x)=W_2\,\phi(W_1x+b_1)+b_2$ with hidden width typically $4E$ and $\phi$ = ReLU (original), GELU (BERT, GPT-2) or a gated variant such as SwiGLU (LLaMA).

Attention routes information; the FFN processes it. Most parameters and FLOPs at moderate sequence lengths are in the FFN ($8E^2$ weights vs $4E^2$ for attention).

### Post-LN vs pre-LN

* **Post-LN** (original): $x\leftarrow\mathrm{LN}(x+\mathrm{SA}(x))$, $x\leftarrow\mathrm{LN}(x+\mathrm{FFN}(x))$. The residual stream is normalised after every addition, so the gradient must pass through the LayerNorms; deep post-LN models need learning-rate warm-up and can diverge (Xiong et al., 2020).
* **Pre-LN** (GPT-2 onward): $x\leftarrow x+\mathrm{SA}(\mathrm{LN}(x))$, $x\leftarrow x+\mathrm{FFN}(\mathrm{LN}(x))$, plus a final LayerNorm after the last block. The residual path is a pure identity, exactly as in pre-activation ResNets ([Chapter 13](13-cnns.md)), so gradients flow freely; this is the modern default. Many recent models replace LayerNorm by RMSNorm ([Chapter 11](11-init-norm-regularization.md)).

In `nn.TransformerEncoderLayer` the choice is `norm_first=False` (post-LN, default) or `norm_first=True` (pre-LN).

### Decoder block

A decoder block (for encoder–decoder models) has three sub-layers: **causal** self-attention over the target prefix, **cross-attention** whose queries come from the decoder and whose keys/values come from the encoder output ("memory"), and the FFN. Decoder-only language models ([Chapter 16](16-language-models.md)) drop the cross-attention and are simply encoder blocks with a causal mask.

We build a pre-LN encoder block from scratch, copy its weights into `nn.TransformerEncoderLayer(norm_first=True)` and check that they agree; then we verify the decoder block's causality.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class Block(nn.Module):
    """Pre-LN encoder block with the same submodule names as nn.TransformerEncoderLayer."""
    def __init__(self, E, heads, ff):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(E, heads, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(E, ff), nn.Linear(ff, E)
        self.norm1, self.norm2 = nn.LayerNorm(E), nn.LayerNorm(E)

    def forward(self, x, key_padding_mask=None):
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.linear2(F.relu(self.linear1(self.norm2(x))))

E, heads, ff = 16, 4, 64
mine = Block(E, heads, ff)
ref = nn.TransformerEncoderLayer(E, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
ref.load_state_dict(mine.state_dict())                 # identical parameter names
x = torch.randn(2, 6, E)
print("pre-LN block == nn.TransformerEncoderLayer(norm_first=True):",
      torch.allclose(mine(x), ref(x), atol=1e-6))
print("block parameters:", sum(p.numel() for p in mine.parameters()),
      "= attention", 4 * E * E + 4 * E, "+ FFN", 2 * E * ff + ff + E, "+ norms", 4 * E)

# Decoder layer: causal self-attention + cross-attention
dec = nn.TransformerDecoderLayer(E, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
memory = torch.randn(2, 9, E)                          # encoder output, length 9
tgt = torch.randn(2, 5, E)
mask = nn.Transformer.generate_square_subsequent_mask(5)
y = dec(tgt, memory, tgt_mask=mask)
tgt2 = tgt.clone(); tgt2[:, 3:] = torch.randn(2, 2, E)  # change only future positions 3, 4
y2 = dec(tgt2, memory, tgt_mask=mask)
print("decoder output shape:", tuple(y.shape))
print("outputs at positions 0-2 unchanged by edits at 3-4:", torch.allclose(y[:, :3], y2[:, :3], atol=1e-6))
print("decoder layer submodules:", [n for n, _ in dec.named_children()][:4])
```

What you should see:

```text
pre-LN block == nn.TransformerEncoderLayer(norm_first=True): True
block parameters: 3280 = attention 1088 + FFN 2128 + norms 64
decoder output shape: (2, 5, 16)
outputs at positions 0-2 unchanged by edits at 3-4: True
decoder layer submodules: ['self_attn', 'multihead_attn', 'linear1', 'dropout']
```

Because our block uses the same submodule names as PyTorch's layer, `load_state_dict` transfers the weights directly, and the outputs agree to round-off: we now know exactly what `norm_first=True` computes. The parameter count splits as attention $4E^2+4E=1088$, FFN $2E\cdot ff+ff+E=2128$ and two LayerNorms $4E=64$. In the decoder layer, editing target positions 3 and 4 leaves the outputs at positions 0–2 untouched: the causal `tgt_mask` works. PyTorch names the cross-attention submodule `multihead_attn`.

---

## 15.7 `F.scaled_dot_product_attention`: the fused kernel

`torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)` computes the attention of Section 15.2 on tensors of shape $(\dots, L, E)$ (usually $(N, h, L, d)$) and dispatches to the fastest available backend:

| Backend | Where | Idea |
|---|---|---|
| FlashAttention (Dao et al., 2022; v2 2023) | CUDA (recent GPUs); a CPU flash kernel also exists | tile $Q,K,V$ into blocks that fit in fast on-chip memory and use an **online softmax**, so the $L\times L$ matrix is never stored: $O(L)$ memory, fewer memory reads |
| Memory-efficient (Rabe & Staats, 2021; xFormers) | CUDA | similar chunking, supports more mask types |
| cuDNN attention | recent NVIDIA GPUs | vendor kernel |
| Math | everywhere | the reference implementation: explicit scores, softmax, matmul |

You can restrict the choice with the context manager `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` (or a list of backends) for debugging or benchmarking. Fused backends have constraints (dtypes, head dimension, mask types); when no fast backend applies, PyTorch silently falls back to the math path.

Arguments worth knowing:

* `is_causal=True` applies a causal mask without materialising it (cannot be combined with `attn_mask`). Note that for $L_q\neq L_k$ the causal mask is aligned to the top-left corner (query $i$ sees keys $\le i$), which is *not* what you want when decoding with a KV cache; `torch.nn.attention.bias.causal_lower_right` provides the bottom-right alignment ([Chapter 16](16-language-models.md)).
* `dropout_p` is applied **whenever it is non-zero** — the function does not know whether your module is in training mode. Pass `dropout_p=self.p if self.training else 0.0`.
* `scale` overrides $1/\sqrt d$.
* `enable_gqa=True` allows fewer key/value heads than query heads (grouped-query attention, Section 15.10).

The memory argument is easy to check: the math path stores an $(N,h,L,L)$ float32 score matrix (and keeps it for the backward pass), $4NhL^2$ bytes — 1 GiB for $N=1,h=16,L=4096$.

```python
import time
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.set_num_threads(1)
torch.manual_seed(0)
N, h, L, d = 1, 4, 1024, 32
q, k, v = (torch.randn(N, h, L, d) for _ in range(3))

def naive(q, k, v):
    s = q @ k.transpose(-2, -1) / d ** 0.5
    mask = torch.ones(L, L, dtype=torch.bool).tril()
    return s.masked_fill(~mask, float("-inf")).softmax(-1) @ v

ref = naive(q, k, v)
fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
with sdpa_kernel(SDPBackend.MATH):
    math_only = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("max |fused - naive|:", (fused - ref).abs().max().item())
print("max |math backend - naive|:", (math_only - ref).abs().max().item())
print(f"score matrix the naive version stores: {N * h * L * L * 4 / 2**20:.0f} MiB")

for name, fn in [("naive", lambda: naive(q, k, v)),
                 ("F.sdpa", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))]:
    fn(); t0 = time.perf_counter()
    for _ in range(3):
        fn()
    print(f"{name:7s} {(time.perf_counter() - t0) / 3 * 1e3:7.1f} ms")

# dropout_p is applied regardless of train/eval
a = F.scaled_dot_product_attention(q[:, :1, :8], k[:, :1, :8], v[:, :1, :8], dropout_p=0.5)
b = F.scaled_dot_product_attention(q[:, :1, :8], k[:, :1, :8], v[:, :1, :8], dropout_p=0.5)
print("two calls with dropout_p=0.5 differ:", not torch.allclose(a, b))
```

What you should see (timings vary with the machine and its load):

```text
max |fused - naive|: 7.152557373046875e-07
max |math backend - naive|: 5.960464477539062e-07
score matrix the naive version stores: 16 MiB
naive     880.9 ms
F.sdpa    141.0 ms
two calls with dropout_p=0.5 differ: True
```

All three implementations agree to float32 round-off. In our run the fused call was about six times faster than the naive one on a single CPU thread, partly because a fused causal kernel can skip the fully masked blocks above the diagonal and never materialises the 16 MiB score tensor; on GPUs, where memory bandwidth is the bottleneck, the gap at long sequence lengths is larger still, and the memory saving is what lets you train with long contexts at all. The last line is a warning: two calls with `dropout_p=0.5` give different results even though nothing put the code in "training mode".

---

## 15.8 `nn.Transformer` and its building blocks

PyTorch provides the full original architecture and its parts:

* `nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=F.relu, layer_norm_eps=1e-5, batch_first=False, norm_first=False, bias=True)` and `nn.TransformerEncoder(encoder_layer, num_layers, norm=None, enable_nested_tensor=True)`, which **deep-copies** the given layer `num_layers` times (the layers do not share weights);
* `nn.TransformerDecoderLayer` / `nn.TransformerDecoder` (self-attention, cross-attention, FFN);
* `nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, ..., batch_first=False, norm_first=False)`, whose `forward(src, tgt, src_mask=None, tgt_mask=None, memory_mask=None, src_key_padding_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None, src_is_causal=None, tgt_is_causal=None, memory_is_causal=False)` runs encoder and decoder.

Things the classes do **not** do for you: token embeddings, positional encodings, the output projection to a vocabulary, and the causal mask for the decoder (you must pass `tgt_mask`). Defaults to check every time: `batch_first=False`, `dropout=0.1`, `dim_feedforward=2048`, post-LN.

**The inference fast path.** In eval mode, with no autograd and some other conditions met, `nn.TransformerEncoder` switches to a fused "BetterTransformer" path and, given a `src_key_padding_mask`, converts the batch to a nested tensor that skips padding entirely; padded positions of the output then come back as **zeros**, whereas the slow path returns (meaningless) values there. Never use outputs at padded positions; set `enable_nested_tensor=False` if you need identical behaviour in train and eval mode.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
E, heads = 16, 4
layer = nn.TransformerEncoderLayer(E, heads, dim_feedforward=32, dropout=0.0, batch_first=True)
enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
print("layers share weights?", enc.layers[0].linear1.weight.data_ptr() == enc.layers[1].linear1.weight.data_ptr())
print("encoder parameters:", sum(p.numel() for p in enc.parameters()),
      "= 2 x", sum(p.numel() for p in layer.parameters()))

x = torch.randn(2, 6, E)
lengths = torch.tensor([6, 4])
pad = torch.arange(6)[None] >= lengths[:, None]          # True = padding (nn.Transformer convention)
enc.eval()
with torch.no_grad():
    y = enc(x, src_key_padding_mask=pad)
    x2 = x.clone(); x2[1, 4:] = 100 * torch.randn(2, E)   # change the padding content
    y2 = enc(x2, src_key_padding_mask=pad)
print("valid outputs independent of padding content:", torch.allclose(y[1, :4], y2[1, :4], atol=1e-5))

model = nn.Transformer(d_model=E, nhead=heads, num_encoder_layers=2, num_decoder_layers=2,
                       dim_feedforward=32, dropout=0.0, batch_first=True)
src, tgt = torch.randn(2, 7, E), torch.randn(2, 5, E)
tgt_mask = nn.Transformer.generate_square_subsequent_mask(5)
out = model(src, tgt, tgt_mask=tgt_mask, src_key_padding_mask=torch.zeros(2, 7, dtype=torch.bool))
print("nn.Transformer output:", tuple(out.shape), " parameters:", sum(p.numel() for p in model.parameters()))
```

What you should see:

```text
layers share weights? False
encoder parameters: 4448 = 2 x 2224
valid outputs independent of padding content: True
nn.Transformer output: (2, 5, 16)  parameters: 11200
```

`nn.TransformerEncoder` clones the layer, so the two layers have separate weights (4,448 parameters $=2\times2224$). With a correct key-padding mask, filling the padded positions with huge random values has no effect on the valid outputs — the pads are never attended to. The full `nn.Transformer` with 2+2 layers has 11,200 parameters, including the final LayerNorms of both stacks and the cross-attention in each decoder layer.

!!! warning "`nn.Transformer` pitfalls"
    * Forgetting `tgt_mask`: the decoder sees the future tokens it must predict; training loss drops to near zero and generation is garbage.
    * Passing `src_key_padding_mask` with True for *valid* tokens (the `F.scaled_dot_product_attention` convention) masks out the real tokens.
    * `nn.Transformer` applies a final LayerNorm in both encoder and decoder stacks; `nn.TransformerEncoder` does not unless you pass `norm=`. With `norm_first=True` you almost always want that final norm.
    * The default `activation=F.relu` and `dropout=0.1` differ from most modern recipes (GELU, dropout 0 for large models).

---

## 15.9 Training transformers

Transformers are less forgiving than CNNs. A recipe that works for small and medium models:

* **Optimizer:** AdamW with $\beta=(0.9,0.98)$ or $(0.9,0.95)$, weight decay 0.01–0.1 applied to weight matrices but **not** to biases, LayerNorm parameters and (often) embeddings (parameter groups, [Chapter 8](08-losses-optimizers.md)).
* **Learning-rate warm-up:** increase the LR linearly over the first few hundred to few thousand steps, then decay (cosine, linear, or the original inverse square root $\eta\propto d^{-0.5}\min(t^{-0.5},t\,t_w^{-1.5})$). Early on, Adam's second-moment estimates are poor and post-LN gradients near the output are large; warm-up prevents a few bad steps from wrecking the model.
* **Gradient clipping** at norm 1.0.
* **Initialisation:** normal with std 0.02 for linear and embedding weights (GPT-2), often scaling the output projections of residual branches by $1/\sqrt{2L}$.
* **Regularisation:** dropout 0.1 for small data, label smoothing 0.1 for classification/translation ([Chapter 11](11-init-norm-regularization.md)).
* **Masks and shifts:** decoder input = target shifted right with a start token; causal `tgt_mask`; padding masks; `ignore_index` for padded targets.

We apply the recipe to the 7-digit reversal task that a GRU encoder–decoder found hard in [Chapter 14](14-rnns.md). Attention removes the bottleneck: output position $t$ can look directly at input position $L-1-t$.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(0)
V, SOS, L, E = 10, 10, 7, 64

class Reverser(nn.Module):
    def __init__(self):
        super().__init__()
        self.src_emb, self.tgt_emb = nn.Embedding(V, E), nn.Embedding(V + 1, E)
        self.pos = nn.Parameter(torch.randn(1, L, E) * 0.02)          # learned positions
        self.tf = nn.Transformer(E, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
                                 dim_feedforward=128, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Linear(E, V)
        self.register_buffer("causal", nn.Transformer.generate_square_subsequent_mask(L), persistent=False)

    def forward(self, src, tgt_in):
        h = self.tf(self.src_emb(src) + self.pos, self.tgt_emb(tgt_in) + self.pos[:, :tgt_in.shape[1]],
                    tgt_mask=self.causal[:tgt_in.shape[1], :tgt_in.shape[1]])
        return self.out(h)

    @torch.no_grad()
    def greedy(self, src):
        ys = torch.full((src.shape[0], 1), SOS)
        for _ in range(L):
            nxt = self(src, ys)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
        return ys[:, 1:]

def batch(n):
    src = torch.randint(0, V, (n, L))
    tgt = src.flip(1)
    tgt_in = torch.cat([torch.full((n, 1), SOS), tgt[:, :-1]], 1)     # shifted right
    return src, tgt_in, tgt

model = Reverser()
decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "pos" not in n]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2 or "pos" in n]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                         {"params": no_decay, "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.98))
steps, warmup = 400, 40
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))
for step in range(steps):
    src, tgt_in, tgt = batch(64)
    loss = F.cross_entropy(model(src, tgt_in).reshape(-1, V), tgt.reshape(-1), label_smoothing=0.05)
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 100 == 0 or step == steps - 1:
        print(f"step {step:3d}  lr {sched.get_last_lr()[0]:.2e}  loss {loss.item():.3f}")
model.eval()
src, _, tgt = batch(1000)
pred = model.greedy(src)
print(f"free-running exact-sequence accuracy: {(pred == tgt).all(1).float().mean():.3f}")
print("parameters:", sum(p.numel() for p in model.parameters()))
```

What you should see:

```text
step   0  lr 1.50e-04  loss 2.460
step 100  lr 2.55e-03  loss 0.984
step 200  lr 1.49e-03  loss 0.367
step 300  lr 4.31e-04  loss 0.299
step 399  lr 0.00e+00  loss 0.292
free-running exact-sequence accuracy: 0.998
parameters: 170122
```

The learning rate ramps up linearly for 40 steps and then follows a cosine to zero. The loss plateaus near 0.29 rather than 0 because of label smoothing (the minimum of the smoothed cross-entropy over 10 classes with $\varepsilon=0.05$ is the entropy of the smoothed target, $-0.955\ln0.955-9\cdot0.005\ln0.005\approx0.28$). With free-running greedy decoding the model reverses 99.8% of the 1,000 test sequences exactly, after 400 steps — compare the GRU encoder–decoder of [Chapter 14](14-rnns.md), which had about 46% exact accuracy after 300 steps, with its accuracy falling off towards the end of the output. Each output position simply attends to the mirrored input position; the learned positional embeddings are what make that possible.

---

## 15.10 The cost of attention and efficient variants

Self-attention over $L$ tokens with width $E$ costs $O(L^2E)$ time and, if scores are stored, $O(L^2)$ memory per head; the FFN costs $O(LE^2)$. Attention dominates once $L\gtrsim E$. Main remedies:

| Approach | Idea | Exact? |
|---|---|---|
| Flash/memory-efficient attention | tiling + online softmax, never store $L\times L$ (Exercise 15.11) | yes |
| Multi-query / grouped-query attention (MQA, GQA; Shazeer 2019, Ainslie et al. 2023) | many query heads share few key/value heads; shrinks the KV cache | changes the model |
| Sliding-window / local attention (Longformer, Mistral) | each query sees only $w$ neighbours: $O(Lw)$ | changes the model |
| Sparse patterns (BigBird, Sparse Transformer) | local + global + random blocks | changes the model |
| Linear attention (Katharopoulos et al., 2020; Performer) | replace $\exp(q^\top k)$ by $\phi(q)^\top\phi(k)$, reorder to $\phi(Q)(\phi(K)^\top V)$: $O(LE^2)$ | approximation |
| State-space / linear recurrent models | Mamba, RWKV ([Chapter 14](14-rnns.md)) | different model |

PyTorch 2.5+ also has **FlexAttention** (`torch.nn.attention.flex_attention`), where you write the score modification and the block-sparsity pattern as small Python functions (`score_mod`, `mask_mod`) and `torch.compile` generates a fused kernel. A sliding-window causal mask looks like this:

```python
# no-check  (FlexAttention is designed to run under torch.compile; best on GPU)
import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def sliding_window_causal(b, h, q_idx, kv_idx):
    return (q_idx >= kv_idx) & (q_idx - kv_idx <= 256)

B, H, L, D = 4, 8, 4096, 64
q, k, v = (torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
block_mask = create_block_mask(sliding_window_causal, B=None, H=None, Q_LEN=L, KV_LEN=L)
out = torch.compile(flex_attention)(q, k, v, block_mask=block_mask)
```

Grouped-query attention with `enable_gqa` and its equivalence to repeating the key/value heads:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
N, Hq, Hkv, L, d = 2, 8, 2, 10, 16
q = torch.randn(N, Hq, L, d)
k, v = torch.randn(N, Hkv, L, d), torch.randn(N, Hkv, L, d)
gqa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
rep = Hq // Hkv                                       # each KV head serves 4 query heads
ref = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True)
print("GQA == repeated KV heads:", torch.allclose(gqa, ref, atol=1e-6))
print("KV cache size relative to full MHA:", Hkv / Hq)
```

What you should see:

```text
GQA == repeated KV heads: True
KV cache size relative to full MHA: 0.25
```

Query heads $4g,\dots,4g+3$ share key/value head $g$ (`repeat_interleave`, not `repeat`, which would interleave the groups the wrong way). Since the keys and values cached during generation shrink by $H_{kv}/H_q$, GQA is standard in large language models ([Chapter 16](16-language-models.md)).

---

## 15.11 Transformers beyond text: images, sets and scientific data

### Vision transformers

ViT (Dosovitskiy et al., 2021) cuts an image into $P\times P$ patches, linearly embeds each flattened patch, adds learned position embeddings and a learnable `[CLS]` token, and runs a standard encoder; the `[CLS]` output (or the mean of all tokens) feeds the classifier. The patch embedding is exactly a convolution with `kernel_size=stride=P` ([Chapter 13](13-cnns.md)). ViTs have weaker inductive biases than CNNs (no locality, no translation equivariance beyond the patch grid), so they need more data or augmentation, but they scale very well.

### Sets, point clouds and particles

Without positional encodings, a transformer encoder is permutation-*equivariant*, and with mean pooling (or a learned pooling query, "pooling by multi-head attention", Lee et al., 2019) it is permutation-*invariant* — exactly the symmetry of a set of atoms, particles, detector hits or galaxies. Attention between elements is a learned pairwise interaction, which suits many-body physics: the score $q_i^\top k_j$ plays the role of an interaction strength, the softmax normalises over neighbours. Geometric versions add distances or equivariant features (SE(3)-transformers, Equiformer; [Chapter 17](17-graph-neural-networks.md), [Chapter 28](28-ml-interatomic-potentials.md)). Transformers over sequences of amino acids (AlphaFold's Evoformer), crystal compositions, spectra and simulation snapshots are now routine.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

class PatchEmbed(nn.Module):
    def __init__(self, img=24, patch=4, cin=1, E=32):
        super().__init__()
        self.proj = nn.Conv2d(cin, E, kernel_size=patch, stride=patch)   # one linear map per patch
        self.cls = nn.Parameter(torch.zeros(1, 1, E))
        self.pos = nn.Parameter(torch.randn(1, (img // patch) ** 2 + 1, E) * 0.02)
    def forward(self, x):
        t = self.proj(x).flatten(2).transpose(1, 2)                      # (N, num_patches, E)
        return torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos

pe = PatchEmbed()
x = torch.randn(2, 1, 24, 24)
tokens = pe(x)
print("tokens:", tuple(tokens.shape), "(1 CLS + 36 patches)")
# The conv patch embedding equals a Linear layer on flattened patches
patches = x.unfold(2, 4, 4).unfold(3, 4, 4).reshape(2, 1, 36, 16).squeeze(1)   # (N, 36, 16)
lin = patches @ pe.proj.weight.view(32, 16).T + pe.proj.bias
print("conv patchify == linear on flattened patches:",
      torch.allclose(lin, pe.proj(x).flatten(2).transpose(1, 2), atol=1e-5))

# Permutation invariance of an encoder + mean pooling on a set of 10 particles in 3D
enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(16, 4, 32, dropout=0.0, batch_first=True),
                            2, enable_nested_tensor=False).eval()
embed = nn.Linear(3, 16)
pts = torch.randn(1, 10, 3)
f = lambda p: enc(embed(p)).mean(1)
perm = torch.randperm(10)
with torch.no_grad():
    print("set function invariant to permutations:", torch.allclose(f(pts), f(pts[:, perm]), atol=1e-5))
```

What you should see:

```text
tokens: (2, 37, 32) (1 CLS + 36 patches)
conv patchify == linear on flattened patches: True
set function invariant to permutations: True
```

Patchify-by-convolution is the standard ViT implementation; the `unfold` version makes explicit that each patch is flattened and multiplied by the same matrix. The set function is invariant because attention is permutation-equivariant and the mean is invariant.

---
## 15.12 Worked examples

### Worked example 15.12.1 — A vision transformer on synthetic shapes

We train a small ViT on the four-shape task of [Chapter 13](13-cnns.md) ($24\times24$ images, $4\times4$ patches, 36 tokens plus `[CLS]`), using a pre-LN encoder and a classifier on the `[CLS]` output.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(0)
S = 24
yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")

def shapes(n, g, noise=0.3):
    k = torch.randint(0, 4, (n, 1, 1), generator=g)
    c = torch.randint(8, S - 8, (2, n, 1, 1), generator=g)
    r = torch.randint(4, 8, (n, 1, 1), generator=g)
    dx, dy = xx - c[0], yy - c[1]
    d2 = dx ** 2 + dy ** 2
    m = torch.stack([d2 <= r * r, (dx.abs() <= r) & (dy.abs() <= r),
                     ((dx.abs() <= r) & (dy.abs() <= 1)) | ((dy.abs() <= r) & (dx.abs() <= 1)),
                     (d2 <= r * r) & (d2 >= (r - 2) ** 2)], 1)[torch.arange(n), k.flatten()]
    return (m.float() + noise * torch.randn(n, S, S, generator=g)).unsqueeze(1), k.flatten()

class ViT(nn.Module):
    def __init__(self, patch=4, E=48, depth=2, heads=4, n_classes=4):
        super().__init__()
        n = (S // patch) ** 2
        self.patch = nn.Conv2d(1, E, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, E))
        self.pos = nn.Parameter(torch.randn(1, n + 1, E) * 0.02)
        layer = nn.TransformerEncoderLayer(E, heads, 2 * E, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(E), enable_nested_tensor=False)
        self.head = nn.Linear(E, n_classes)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos
        return self.head(self.encoder(t)[:, 0])                # classify from [CLS]

g = torch.Generator().manual_seed(1)
Xtr, ytr = shapes(3000, g)
Xte, yte = shapes(500, g)
model = ViT()
print("parameters:", sum(p.numel() for p in model.parameters()))
steps = 500
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
for step in range(steps):
    idx = torch.randint(0, len(Xtr), (64,))
    loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 100 == 99:
        model.eval()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean().item()
        model.train()
        print(f"step {step + 1}: loss {loss.item():.3f}  test acc {acc:.3f}")
```

What you should see:

```text
parameters: 40852
step 100: loss 0.574  test acc 0.732
step 200: loss 0.521  test acc 0.734
step 300: loss 0.355  test acc 0.810
step 400: loss 0.156  test acc 0.840
step 500: loss 0.265  test acc 0.846
```

The ViT learns the task, reaching about 85% test accuracy after 500 steps on 3,000 images. Compare the 9,004-parameter CNN of [Chapter 13](13-cnns.md), which reached about 96% on a similar task in 124 steps on 2,000 images: with little data and compute, the CNN's built-in locality and translation equivariance are worth more than the transformer's flexibility. A shape that straddles patch boundaries looks different to the ViT depending on its exact position, and the model must learn from data what the CNN gets for free. With more data, augmentation and training (or a convolutional stem), ViTs close and eventually reverse the gap — Project 15.2 measures where.

### Worked example 15.12.2 — Learning a pairwise energy on a set of particles

Many-body physics is full of permutation-invariant functions of particle positions. We generate configurations of 6 particles in a $3\times3$ box with a soft pairwise energy $E=\sum_{i<j}e^{-r_{ij}^2}$ and compare two permutation-invariant models with similar parameter counts:

* **DeepSets** (Zaheer et al., 2017): $E\approx\rho\big(\sum_i\phi(x_i)\big)$ — each particle is embedded on its own, then summed;
* **Set transformer**: embed each particle, apply two self-attention blocks (particles exchange information pairwise), then sum-pool and read out.

DeepSets is universal in principle but must encode all pairwise geometry in the summed embedding; attention models pairwise interactions directly.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(0)
Np = 6

def configs(n, g):
    x = 3 * torch.rand(n, Np, 2, generator=g)
    r2 = ((x[:, :, None] - x[:, None]) ** 2).sum(-1)              # (n, Np, Np)
    iu = torch.triu_indices(Np, Np, 1)
    return x, torch.exp(-r2[:, iu[0], iu[1]]).sum(1)

class DeepSets(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.rho = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
    def forward(self, x):
        return self.rho(self.phi(x).sum(1)).squeeze(-1)

class SetTransformer(nn.Module):
    def __init__(self, E=32, heads=4):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(2, E), nn.SiLU(), nn.Linear(E, E))
        layer = nn.TransformerEncoderLayer(E, heads, 2 * E, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(E), nn.Linear(E, E), nn.SiLU(), nn.Linear(E, 1))
    def forward(self, x):
        return self.out(self.enc(self.embed(x))).sum(1).squeeze(-1)   # per-particle energies, summed

g = torch.Generator().manual_seed(1)
Xtr, ytr = configs(4000, g)
Xte, yte = configs(1000, g)
print(f"energy mean {ytr.mean():.3f}, std {ytr.std():.3f}")
for name, model in [("DeepSets", DeepSets()), ("SetTransformer", SetTransformer())]:
    torch.manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    for step in range(800):
        idx = torch.randint(0, len(Xtr), (128,))
        loss = F.mse_loss(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        rmse = F.mse_loss(model(Xte), yte).sqrt().item()
        perm = torch.randperm(Np)
        inv = (model(Xte[:5]) - model(Xte[:5, perm])).abs().max().item()
    print(f"{name:14s} params {sum(p.numel() for p in model.parameters()):6d}  "
          f"test RMSE {rmse:.4f} ({rmse / yte.std():.1%} of std)  permutation error {inv:.1e}")
```

What you should see:

```text
energy mean 3.455, std 1.263
DeepSets       params  12737  test RMSE 0.7335 (59.4% of std)  permutation error 4.8e-07
SetTransformer params  19393  test RMSE 0.2172 (17.6% of std)  permutation error 1.4e-06
```

Both models are permutation-invariant to float round-off, as designed. With the same training budget, the set transformer's error is about 3.4 times smaller than DeepSets' (18% vs 59% of the energy's standard deviation): attention lets each particle's representation depend on the positions of the others, which is exactly what a pairwise energy needs, while DeepSets must squeeze all pair information through a sum of independent per-particle features. (The set transformer also has about 50% more parameters, so a careful comparison should match model sizes and training budgets and use several seeds; Project 15.3 is the place to do it.) Neither model is told that the energy is a sum over pairs — building that in, as message-passing potentials do ([Chapter 17](17-graph-neural-networks.md)), helps further.

Because both models are differentiable in the particle coordinates, forces $F_i=-\partial E/\partial x_i$ come for free with `torch.autograd.grad` — the basis of machine-learned interatomic potentials ([Chapter 28](28-ml-interatomic-potentials.md)).

### Worked example 15.12.3 — Watching attention do a lookup

Attention weights are not always explanations, but in simple tasks they are literally the mechanism. Task: a "memory" of 8 key–value pairs (keys and values are symbols 0–15, keys distinct) and a query key; the model must output the value stored under that key. Each memory slot is embedded as `key_embedding + value_embedding`; the query attends to the slots with one `nn.MultiheadAttention` layer, and a linear layer reads out the value.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(0)
K, M, E = 16, 8, 64

def batch(n):
    keys = torch.rand(n, K).argsort(1)[:, :M]                 # M distinct keys per example
    vals = torch.randint(0, K, (n, M))
    pick = torch.randint(0, M, (n,))
    return keys, vals, keys[torch.arange(n), pick], vals[torch.arange(n), pick], pick

class Lookup(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_emb, self.v_emb, self.q_emb = nn.Embedding(K, E), nn.Embedding(K, E), nn.Embedding(K, E)
        self.attn = nn.MultiheadAttention(E, 1, batch_first=True)
        self.out = nn.Linear(E, K)
    def forward(self, keys, vals, query):
        mem = self.k_emb(keys) + self.v_emb(vals)                # (N, M, E)
        q = self.q_emb(query)[:, None]                           # (N, 1, E)
        y, w = self.attn(q, mem, mem)
        return self.out(y[:, 0]), w[:, 0]                        # logits, attention over slots

model = Lookup()
opt = torch.optim.Adam(model.parameters(), 3e-3)
for step in range(600):
    keys, vals, q, target, _ = batch(128)
    logits, _ = model(keys, vals, q)
    loss = F.cross_entropy(logits, target)
    opt.zero_grad(); loss.backward(); opt.step()

keys, vals, q, target, pick = batch(2000)
with torch.no_grad():
    logits, w = model(keys, vals, q)
print(f"accuracy: {(logits.argmax(1) == target).float().mean():.3f}")
print(f"mean attention weight on the slot holding the query key: {w[torch.arange(2000), pick].mean():.3f}")
print(f"argmax of attention == correct slot: {(w.argmax(1) == pick).float().mean():.3f}")
print("example: keys", keys[0].tolist(), "query", q[0].item(), "-> weights", [round(a, 2) for a in w[0].tolist()])
```

What you should see:

```text
accuracy: 1.000
mean attention weight on the slot holding the query key: 0.997
argmax of attention == correct slot: 1.000
example: keys [11, 7, 13, 0, 15, 12, 6, 9] query 9 -> weights [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
```

The model answers every test query correctly, and it does so in the interpretable way: on average 99.7% of the attention mass sits on the slot whose key equals the query, and the most attended slot is always the right one. In the example, key 9 sits in the last slot and the query puts all its weight there. Learning made $W_Q$ and $W_K$ map equal symbols to strongly aligned vectors, and $W_V$ and the output layer read the value part of the slot embedding — a minimal "induction"-style retrieval circuit. In large models attention patterns are much less clean, and attention weights alone are not a faithful explanation; but for retrieval-like subtasks they often are.

---

## 15.13 Exercises with full solutions

**Exercise 15.1 ★ — Shapes with the default layout.** `nn.MultiheadAttention(32, 4)` (default `batch_first=False`) is called with `query` of shape $(5, 2, 32)$ and `key`/`value` of shape $(9, 2, 32)$. Predict the shapes of the output and of the attention weights with `average_attn_weights=True` and `False`, then check.

<details markdown="1"><summary>Solution</summary>

With `batch_first=False`, inputs are $(L, N, E)$: $L_q=5$, $L_k=9$, $N=2$. The output follows the query: $(5,2,32)$. The weights are always batch-first: $(N, L_q, L_k)=(2,5,9)$ averaged, $(N,h,L_q,L_k)=(2,4,5,9)$ per head.

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(32, 4)
q, kv = torch.randn(5, 2, 32), torch.randn(9, 2, 32)
out, w = mha(q, kv, kv)
_, w_heads = mha(q, kv, kv, average_attn_weights=False)
print(tuple(out.shape), tuple(w.shape), tuple(w_heads.shape))
print("averaged == mean over heads:", torch.allclose(w, w_heads.mean(1), atol=1e-6))
```

What you should see:

```text
(5, 2, 32) (2, 5, 9) (2, 4, 5, 9)
averaged == mean over heads: True
```

The attention weights are returned batch-first even when the inputs are sequence-first — one more reason to use `batch_first=True` everywhere.

</details>

**Exercise 15.2 ★ — Parameter counts of `nn.MultiheadAttention`.** Derive the number of parameters for (a) `MultiheadAttention(E, h)`, (b) with `bias=False`, (c) with `kdim=k, vdim=v`, (d) with `add_bias_kv=True`. Verify for $E=64$, $h=8$, $k=20$, $v=30$.

<details markdown="1"><summary>Solution</summary>

(a) Input projections $3E^2$ + biases $3E$, output projection $E^2+E$: $4E^2+4E$. (b) $4E^2$. (c) $W_Q$: $E^2$, $W_K$: $Ek$, $W_V$: $Ev$, in-projection bias $3E$, output $E^2+E$: $2E^2+E(k+v)+4E$. (d) adds two learned vectors `bias_k`, `bias_v` of shape $(1,1,E)$: $+2E$.

```python
import torch.nn as nn

E, h, k, v = 64, 8, 20, 30
n = lambda m: sum(p.numel() for p in m.parameters())
print("(a)", n(nn.MultiheadAttention(E, h)), 4 * E * E + 4 * E)
print("(b)", n(nn.MultiheadAttention(E, h, bias=False)), 4 * E * E)
print("(c)", n(nn.MultiheadAttention(E, h, kdim=k, vdim=v)), 2 * E * E + E * (k + v) + 4 * E)
print("(d)", n(nn.MultiheadAttention(E, h, add_bias_kv=True)), 4 * E * E + 4 * E + 2 * E)
```

What you should see:

```text
(a) 16640 16640
(b) 16384 16384
(c) 11648 11648
(d) 16768 16768
```

The number of heads does not appear in any formula: heads split the width, they do not add parameters.

</details>

**Exercise 15.3 ★ — One mask, three conventions.** For a batch with lengths $[4, 2]$ padded to 4, build the combined causal + key-padding mask and verify that (a) a boolean mask in `F.scaled_dot_product_attention`, (b) a float mask in `F.scaled_dot_product_attention` and (c) `attn_mask` + `key_padding_mask` in `nn.MultiheadAttention` (using its packed projections manually for (a) and (b)) give the same outputs at all non-pad query positions.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
N, L, E, h = 2, 4, 8, 2
x = torch.randn(N, L, E)
lengths = torch.tensor([4, 2])
pad = torch.arange(L)[None] >= lengths[:, None]               # True = pad
causal = torch.ones(L, L, dtype=torch.bool).tril()            # True = allowed

mha = nn.MultiheadAttention(E, h, batch_first=True)
ref, _ = mha(x, x, x, attn_mask=~causal, key_padding_mask=pad)   # True = NOT allowed here

q, k, v = (x @ mha.in_proj_weight.T + mha.in_proj_bias).split(E, -1)
sp = lambda t: t.view(N, L, h, E // h).transpose(1, 2)
allowed = causal[None, None] & ~pad[:, None, None, :]            # (N,1,L,L), True = allowed
fmask = torch.zeros(N, 1, L, L).masked_fill(~allowed, float("-inf"))
outs = {}
for name, m in [("bool", allowed), ("float", fmask)]:
    y = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), attn_mask=m)
    outs[name] = mha.out_proj(y.transpose(1, 2).reshape(N, L, E))
valid = ~pad
for name, y in outs.items():
    print(name, "matches nn.MultiheadAttention on valid queries:", torch.allclose(y[valid], ref[valid], atol=1e-6))
```

What you should see:

```text
bool matches nn.MultiheadAttention on valid queries: True
float matches nn.MultiheadAttention on valid queries: True
```

`nn.MultiheadAttention` takes the "not allowed" convention, so we pass `~causal` and `pad`; the functional API takes the "allowed" convention, so we combine `causal & ~pad`. Pad *queries* still have allowed keys (the real ones before them), so no row is fully masked; we compare only valid queries because outputs at pad positions are meaningless anyway.

</details>

**Exercise 15.4 ★ — The original learning-rate schedule.** Implement the schedule of Vaswani et al., $\eta(t)=E^{-0.5}\min(t^{-0.5},\,t\cdot t_w^{-1.5})$ with $t$ starting at 1, as a `LambdaLR` (base LR 1). For $E=512$ and $t_w=4000$ print the LR at steps 1, 1000, 4000, 16000 and find the peak.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
E, warm = 512, 4000
p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([p], lr=1.0, betas=(0.9, 0.98), eps=1e-9)
noam = lambda s: E ** -0.5 * min((s + 1) ** -0.5, (s + 1) * warm ** -1.5)   # LambdaLR passes s = 0, 1, ...
sched = torch.optim.lr_scheduler.LambdaLR(opt, noam)
lrs = []
for s in range(16000):
    lrs.append(opt.param_groups[0]["lr"])
    opt.step(); sched.step()
for t in [1, 1000, 4000, 16000]:
    print(f"step {t:5d}: lr = {lrs[t - 1]:.3e}")
print(f"peak at step {max(range(16000), key=lambda i: lrs[i]) + 1}, value {max(lrs):.3e}"
      f" (formula: {(E * warm) ** -0.5:.3e})")
```

What you should see:

```text
step     1: lr = 1.747e-07
step  1000: lr = 1.747e-04
step  4000: lr = 6.988e-04
step 16000: lr = 3.494e-04
peak at step 4000, value 6.988e-04 (formula: 6.988e-04)
```

`LambdaLR` multiplies the base LR by the lambda of the step counter, which starts at 0, hence `s + 1`. The two branches meet at $t=t_w$, where $\eta=(E\,t_w)^{-0.5}$; after that the LR decays as $t^{-0.5}$ (halving from step 4000 to 16000). Setting the base LR to 1.0 is how the original schedule is expressed in PyTorch.

</details>

**Exercise 15.5 ★★ — Sinusoidal encodings encode offsets linearly.** Show numerically that for every offset $k$ there is a fixed matrix $R_k$ (block-diagonal with $2\times2$ rotations) such that $\mathrm{PE}_{p+k}=R_k\mathrm{PE}_p$ for all $p$. Construct $R_k$ explicitly and check it for $k=5$.

<details markdown="1"><summary>Solution</summary>

For the pair $(\sin p\omega,\cos p\omega)$, the angle-addition formulas give $\sin(p+k)\omega=\sin p\omega\cos k\omega+\cos p\omega\sin k\omega$ and $\cos(p+k)\omega=\cos p\omega\cos k\omega-\sin p\omega\sin k\omega$, a rotation that depends only on $k$.

```python
import math
import torch

def sinusoidal(L, E):
    pos = torch.arange(L, dtype=torch.float64)[:, None]
    w = torch.exp(torch.arange(0, E, 2, dtype=torch.float64) * (-math.log(10000.0) / E))
    pe = torch.zeros(L, E, dtype=torch.float64)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * w), torch.cos(pos * w)
    return pe, w

L, E, k = 64, 16, 5
pe, w = sinusoidal(L, E)
R = torch.zeros(E, E, dtype=torch.float64)
for i, om in enumerate(w):
    c, s = math.cos(k * om), math.sin(k * om)
    R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]], dtype=torch.float64)
pred = pe[:-k] @ R.T                       # R_k PE_p for all p at once
print("max |PE_{p+k} - R_k PE_p|:", (pred - pe[k:]).abs().max().item())
print("R_k orthogonal:", torch.allclose(R @ R.T, torch.eye(E, dtype=torch.float64)))
```

What you should see:

```text
max |PE_{p+k} - R_k PE_p|: 2.3314683517128287e-15
R_k orthogonal: True
```

The matrix acts on (sin, cos) pairs: the new sine is $c\cdot\sin+s\cdot\cos$ and the new cosine $-s\cdot\sin+c\cdot\cos$, which is what the $2\times2$ block encodes. Because $R_k$ is the same for every $p$, a linear layer can learn to "look $k$ positions back" — the motivation given in the original paper.

</details>

**Exercise 15.6 ★★ — RoPE makes attention shift-invariant.** Using the `rope` function of Section 15.5, compute the full $L\times L$ attention-weight matrix of random $q,k$ with positions $0..L-1$ and with positions $17..L+16$. Show the weights are identical with RoPE but differ with learned absolute embeddings added to the inputs.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def rope(x, pos, base=10000.0):
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = pos[:, None].double() * theta[None, :]
    cos, sin = ang.cos(), ang.sin()
    out = torch.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out

torch.manual_seed(0)
L, d = 10, 16
q, k = torch.randn(L, d, dtype=torch.float64), torch.randn(L, d, dtype=torch.float64)
def weights(pos):
    s = rope(q, pos) @ rope(k, pos).T / d ** 0.5
    return s.softmax(-1)
p0 = torch.arange(L)
print("RoPE: max change of attention weights after shifting positions by 17:",
      (weights(p0) - weights(p0 + 17)).abs().max().item())

table = torch.randn(64, d, dtype=torch.float64) * 0.5          # learned absolute positions
def weights_abs(pos):
    qq, kk = q + table[pos], k + table[pos]
    return (qq @ kk.T / d ** 0.5).softmax(-1)
print("absolute: max change:", round((weights_abs(p0) - weights_abs(p0 + 17)).abs().max().item(), 3))
```

What you should see:

```text
RoPE: max change of attention weights after shifting positions by 17: 2.220446049250313e-16
absolute: max change: 0.387
```

With RoPE each score depends on $n-m$ only, so a global shift leaves every score, and hence every attention weight, unchanged up to round-off. Absolute embeddings change the inputs themselves, so the attention pattern depends on where the sequence starts. This translation invariance is why relative schemes extrapolate better, and why RoPE lets a KV cache keep its keys rotated once ([Chapter 16](16-language-models.md)).

</details>

**Exercise 15.7 ★★ — Pre-LN vs post-LN at initialisation.** Stack 12 `nn.TransformerEncoderLayer`s with `norm_first=False` and with `norm_first=True` (plus a final LayerNorm for pre-LN). For a random input and the loss `out.pow(2).mean()`, compare the gradient norms of the first and last layers' `linear1.weight`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
E, depth = 64, 12
x = torch.randn(8, 32, E)
for norm_first in (False, True):
    torch.manual_seed(1)
    layer = nn.TransformerEncoderLayer(E, 4, 4 * E, dropout=0.0, batch_first=True, norm_first=norm_first)
    enc = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(E) if norm_first else None,
                                enable_nested_tensor=False)
    enc(x).pow(2).mean().backward()
    g = [l.linear1.weight.grad.norm().item() for l in enc.layers]
    print(f"norm_first={norm_first!s:5}  first layer {g[0]:.2e}  last layer {g[-1]:.2e}  ratio last/first {g[-1] / g[0]:.2f}")
```

What you should see:

```text
norm_first=False  first layer 2.57e-07  last layer 4.89e-06  ratio last/first 19.05
norm_first=True   first layer 1.53e-07  last layer 1.04e-07  ratio last/first 0.68
```

With post-LN, the gradient reaching the last layer is about 19 times larger than at the first layer: every LayerNorm on the residual path rescales the backward signal, so gradients are largest near the output. Xiong et al. (2020) showed that this imbalance is what makes large learning rates unstable for post-LN at the start of training, and why it needs warm-up. With pre-LN the residual stream is an identity path, and the gradient norms of first and last layers are within a factor of 1.5. (The absolute values are small because the toy loss `out.pow(2).mean()` after a final normalisation is nearly constant; the ratio is what matters.)

</details>

**Exercise 15.8 ★★ — Incremental decoding with a key/value cache.** For a single causal self-attention layer with projections $W_Q, W_K, W_V$, generate outputs one position at a time, caching the keys and values of past positions, and show the result equals the full causal forward pass. Count the score computations in both approaches.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
L, E = 12, 16
x = torch.randn(1, L, E)
Wq, Wk, Wv = (torch.randn(E, E) / 4 for _ in range(3))

full = F.scaled_dot_product_attention(x @ Wq, x @ Wk, x @ Wv, is_causal=True)

K_cache = torch.empty(1, 0, E); V_cache = torch.empty(1, 0, E)
outs, n_scores = [], 0
for t in range(L):
    xt = x[:, t:t + 1]                                    # only the new token
    K_cache = torch.cat([K_cache, xt @ Wk], 1)            # append, never recompute
    V_cache = torch.cat([V_cache, xt @ Wv], 1)
    outs.append(F.scaled_dot_product_attention(xt @ Wq, K_cache, V_cache))   # no mask needed
    n_scores += K_cache.shape[1]
inc = torch.cat(outs, 1)
print("incremental == full causal:", torch.allclose(inc, full, atol=1e-6))
print("score computations: incremental", n_scores, " full matrix", L * L, " (causal half:", L * (L + 1) // 2, ")")
```

What you should see:

```text
incremental == full causal: True
score computations: incremental 78  full matrix 144  (causal half: 78 )
```

At step $t$ the new query attends to all cached keys $0..t$, which is exactly row $t$ of the causal attention matrix, so no mask is needed. Each step costs $O(t)$ instead of recomputing the whole prefix ($O(t^2)$ per step without the cache). Chapter 16 builds the multi-layer version for GPT-style generation; note that `is_causal=True` would be *wrong* here for the single query (top-left alignment would let it see only key 0).

</details>

**Exercise 15.9 ★★ — Additive (Bahdanau) attention.** Implement additive attention $s_{ij}=w^\top\tanh(W_qq_i+W_kk_j)$ with masking, as an `nn.Module`, and verify its output shape and that masked keys get exactly zero weight.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

class AdditiveAttention(nn.Module):
    def __init__(self, dq, dk, hidden):
        super().__init__()
        self.Wq, self.Wk = nn.Linear(dq, hidden, bias=False), nn.Linear(dk, hidden)
        self.w = nn.Linear(hidden, 1, bias=False)
    def forward(self, q, k, v, mask=None):            # q (N,Lq,dq), k (N,Lk,dk), mask (N,Lk) True=keep
        s = self.w(torch.tanh(self.Wq(q)[:, :, None] + self.Wk(k)[:, None])).squeeze(-1)  # (N,Lq,Lk)
        if mask is not None:
            s = s.masked_fill(~mask[:, None], float("-inf"))
        a = s.softmax(-1)
        return a @ v, a

torch.manual_seed(0)
att = AdditiveAttention(6, 5, 16)
q, k, v = torch.randn(2, 3, 6), torch.randn(2, 4, 5), torch.randn(2, 4, 7)
mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
out, a = att(q, k, v, mask)
print(tuple(out.shape), tuple(a.shape))
print("weights on masked keys:", a[1, :, 2:].abs().max().item(), " rows sum to 1:", torch.allclose(a.sum(-1), torch.ones(2, 3)))
```

What you should see:

```text
(2, 3, 7) (2, 3, 4)
weights on masked keys: 0.0  rows sum to 1: True
```

Broadcasting `(N, Lq, 1, H) + (N, 1, Lk, H)` forms all query–key pairs, which costs $O(L_qL_kH)$ memory — the practical reason dot-product attention replaced additive attention. Masked scores become $-\infty$ and their softmax weights exactly zero.

</details>

**Exercise 15.10 ★★★ — Causal linear attention.** With feature map $\phi(x)=\mathrm{elu}(x)+1$, linear attention computes $y_i=\phi(q_i)^\top\sum_{j\le i}\phi(k_j)v_j^\top\big/\phi(q_i)^\top\sum_{j\le i}\phi(k_j)$. Implement it in $O(L)$ with cumulative sums and verify against the explicit $O(L^2)$ masked form.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
N, L, d, dv = 2, 50, 8, 6
q, k, v = torch.randn(N, L, d, dtype=torch.float64), torch.randn(N, L, d, dtype=torch.float64), torch.randn(N, L, dv, dtype=torch.float64)
phi = lambda x: F.elu(x) + 1

# O(L^2) reference: similarity matrix with a causal mask, normalised by row sums
A = phi(q) @ phi(k).transpose(1, 2)                       # (N, L, L)
A = A * torch.ones(L, L, dtype=torch.bool).tril()
ref = (A @ v) / A.sum(-1, keepdim=True)

# O(L) version: running sums of phi(k) v^T and phi(k)
S = torch.cumsum(phi(k)[..., :, None] * v[..., None, :], dim=1)   # (N, L, d, dv)
z = torch.cumsum(phi(k), dim=1)                                    # (N, L, d)
num = torch.einsum("nld,nlde->nle", phi(q), S)
den = torch.einsum("nld,nld->nl", phi(q), z)[..., None]
lin = num / den
print("max |O(L) - O(L^2)|:", (lin - ref).abs().max().item())
```

What you should see:

```text
max |O(L) - O(L^2)|: 4.440892098500626e-16
```

Because $\phi(q_i)^\top\phi(k_j)$ factorises, the sum over $j\le i$ can be accumulated as a $d\times d_v$ state — linear attention is an RNN whose state is a matrix (Katharopoulos et al., 2020), which links this chapter back to the linear recurrences of [Chapter 14](14-rnns.md). The cumulative sum materialises $L$ states of size $d\times d_v$; real implementations use chunking to save memory. Linear attention approximates softmax attention poorly on recall-heavy tasks, which motivates gating and state-space refinements (Mamba, DeltaNet).

</details>

**Exercise 15.11 ★★★ — Flash-style attention in pure PyTorch.** Implement attention that processes keys and values in blocks of size $B_k$, keeping a running maximum $m$, a running normaliser $\ell$ and a running output, so that the full score matrix is never stored (the online softmax of Milakov & Gimelshein, 2018, used by FlashAttention). Verify it against `F.scaled_dot_product_attention` for causal and non-causal cases.

<details markdown="1"><summary>Solution</summary>

When a new block of scores $s$ arrives, the new maximum is $m'=\max(m,\max s)$; the old accumulators are rescaled by $e^{m-m'}$ and the new block contributes $e^{s-m'}$.

```python
import torch
import torch.nn.functional as F

def tiled_attention(q, k, v, block=16, causal=False):
    N, L, d = q.shape
    scale = d ** -0.5
    m = torch.full((N, L, 1), float("-inf"), dtype=q.dtype)
    l = torch.zeros(N, L, 1, dtype=q.dtype)
    acc = torch.zeros(N, L, v.shape[-1], dtype=q.dtype)
    rows = torch.arange(L)[:, None]
    for start in range(0, k.shape[1], block):
        kb, vb = k[:, start:start + block], v[:, start:start + block]
        s = q @ kb.transpose(1, 2) * scale                        # (N, L, block): one tile only
        if causal:
            cols = torch.arange(start, start + kb.shape[1])[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        m_new = torch.maximum(m, s.amax(-1, keepdim=True))
        alpha = torch.exp(m - m_new)                              # rescale old accumulators
        p = torch.exp(s - m_new)
        l = alpha * l + p.sum(-1, keepdim=True)
        acc = alpha * acc + p @ vb
        m = m_new
    return acc / l

torch.manual_seed(0)
q, k, v = (torch.randn(2, 70, 16, dtype=torch.float64) for _ in range(3))
for causal in (False, True):
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out = tiled_attention(q, k, v, block=16, causal=causal)
    print(f"causal={causal!s:5}  max |tiled - sdpa| = {(out - ref).abs().max().item():.2e}")
```

What you should see:

```text
causal=False  max |tiled - sdpa| = 5.55e-16
causal=True   max |tiled - sdpa| = 4.44e-16
```

Only one $L\times B_k$ tile of scores exists at a time, plus $O(L)$ statistics. Initially $m=-\infty$, so `alpha = exp(-inf - m_new) = 0` and the empty accumulators are discarded correctly; in the causal case the first query has a finite score in the first block, so no row is ever all $-\infty$ when it matters (rows whose first block is fully masked would need extra care). The real FlashAttention also tiles the queries, keeps tiles in on-chip SRAM, and recomputes the tiles in the backward pass instead of storing them.

</details>

**Exercise 15.12 ★★ — Weight-decay parameter groups.** Write `param_groups(model, wd)` that puts all weight matrices of `Linear`, `Conv` and `MultiheadAttention` projections (tensors with `dim >= 2`) in a decayed group and biases, LayerNorm parameters, and embeddings/positional parameters in a non-decayed group. Apply it to `nn.Transformer(64, 4, 2, 2, 128)` plus an embedding, and report the counts.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
def param_groups(model, wd):
    decay, no_decay = [], []
    emb_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or id(p) in emb_ids or "pos" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]

model = nn.ModuleDict({"emb": nn.Embedding(100, 64),
                       "tf": nn.Transformer(64, 4, 2, 2, 128, batch_first=True)})
groups = param_groups(model, 0.1)
for g in groups:
    print(f"weight_decay={g['weight_decay']}: {len(g['params'])} tensors, {sum(p.numel() for p in g['params'])} parameters")
opt = torch.optim.AdamW(groups, lr=1e-3)
print("total matches:", sum(p.numel() for g in groups for p in g["params"]) == sum(p.numel() for p in model.parameters()))
```

What you should see:

```text
weight_decay=0.1: 20 tensors, 163840 parameters
weight_decay=0.0: 45 tensors, 10240 parameters
total matches: True
```

Matrices (`in_proj_weight`, `out_proj.weight`, `linear1/2.weight`) are decayed; biases and LayerNorm gains/biases are not (decaying a LayerNorm gain towards zero fights the normalisation, and decaying biases has no regularising benefit). Embeddings are excluded here by identity, a common choice for small models; large-model recipes differ, so treat it as a hyper-parameter.

</details>

---

## 15.14 Projects

!!! example "Project 15.1 — A transformer for crystal-property prediction from composition (science)"
    Represent a material by its composition as a *set* of (element, fraction) tokens: an element embedding (or a vector of tabulated elemental properties) plus a fraction encoding. Train a permutation-invariant transformer (no positional encodings, attention pooling) to predict a target such as formation energy or band gap from a public dataset you download separately, or from a synthetic target you design with known physics (e.g. a Vegard's-law-plus-bowing model for alloy band gaps). Compare with a DeepSets baseline and a gradient-boosted model on hand-crafted features; analyse attention weights between elements and check whether they reflect chemistry (e.g. electronegativity differences).

!!! example "Project 15.2 — ViT vs CNN: data efficiency and inductive bias"
    On a synthetic image task you design (textures and shapes with controllable translation, rotation and scale variation), train a CNN ([Chapter 13](13-cnns.md)) and a ViT of matched parameter count on 500, 2,000, 10,000 and 50,000 images, with and without augmentation. Plot accuracy vs data size, and test generalisation to translations larger than those seen in training. Add a convolutional stem to the ViT and a 2D relative-position bias, and quantify which inductive bias closes the gap at small data.

!!! example "Project 15.3 — Attention-based interatomic potential with forces"
    Extend Worked example 15.12.2 to 3D particles interacting with a Lennard-Jones potential under periodic boundary conditions. Make the model invariant to rotations by feeding only pairwise distances (as attention biases, $s_{ij}\mathrel{+}=f_\theta(r_{ij})$) and use a smooth cutoff. Train on energies *and* forces ($F=-\nabla E$ via autograd, [Chapter 28](28-ml-interatomic-potentials.md)), and run a short NVE molecular-dynamics simulation with the learned potential to check energy conservation.

!!! example "Project 15.4 — Efficient attention benchmark"
    Implement softmax attention (naive), your tiled attention (Exercise 15.11), causal linear attention (Exercise 15.10), sliding-window attention and GQA. Benchmark time and peak memory versus sequence length (256 to 16,384) on CPU (and GPU if available, using `F.scaled_dot_product_attention` backends via `sdpa_kernel`). Then evaluate quality on a synthetic associative-recall task (Worked example 15.12.3 scaled up) to expose the accuracy cost of each approximation.

---

## 15.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Quadratic cost of attention for very long contexts (genomes, long documents, high-resolution fields) | IO-aware exact kernels (FlashAttention 2/3), sparse and sliding-window attention, linear attention with gating, state-space hybrids | ICLR, NeurIPS, ICML, MLSys |
| Length generalisation and positional encodings | RoPE scaling (position interpolation, YaRN), ALiBi, NoPE, theoretical analyses of what positions transformers can represent | ICLR, NeurIPS, ACL |
| Understanding what attention heads compute | Mechanistic interpretability: induction heads, circuits, sparse dictionary features; limits of attention-as-explanation | NeurIPS, ICLR, Transformer Circuits threads |
| Symmetry-aware transformers for physical systems | E(3)/SE(3)-equivariant attention, attention with distance biases, transformers on lattices and fields with gauge or crystal symmetry | NeurIPS, ICML, npj Computational Materials, PRL |
| Training stability at scale | Normalisation placement (pre-LN, sandwich, QK-norm), initialisation and parametrisation (μP), learning-rate transfer, loss spikes | ICML, NeurIPS, ICLR |

---

## 15.16 Summary

* Attention is a differentiable lookup: softmax-weighted averages of values, with weights from query–key similarity; scaled dot-product attention divides by $\sqrt{d_k}$ to keep score variance 1 and the softmax unsaturated.
* Self-attention is permutation-equivariant; positional information (sinusoidal, learned, RoPE, ALiBi) must be added for sequences, and left out for sets.
* Masks: causal (lower triangular) and key-padding. `F.scaled_dot_product_attention` booleans mean "allowed"; `nn.MultiheadAttention` and `nn.Transformer*` booleans mean "masked". Float masks (0/−∞) mean the same everywhere. Avoid fully masked rows.
* Multi-head attention splits the width into heads ($4E^2+4E$ parameters, independent of the head count); `nn.MultiheadAttention` packs $W_Q,W_K,W_V$ in `in_proj_weight`.
* Blocks: attention + FFN with residuals; pre-LN (`norm_first=True`) trains more stably than post-LN; decoders add causal self-attention and cross-attention.
* `F.scaled_dot_product_attention` dispatches to fused flash/memory-efficient/math kernels; mind `dropout_p` in eval, `is_causal` alignment and `enable_gqa`.
* `nn.Transformer` needs your embeddings, positions, output head and `tgt_mask`; defaults are sequence-first, post-LN, dropout 0.1.
* Train with AdamW, warm-up + decay, clipping, small init, decay only weight matrices.
* Efficient variants (tiling, GQA, local, linear attention) trade exactness or flexibility for memory and speed; ViTs, set transformers and attention-based potentials carry the architecture into vision and science.

**Quiz:** [100 questions on this chapter](../quizzes/15-attention-transformers-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.attention` (`sdpa_kernel`, `SDPBackend`, `flex_attention`), `torch.nn.MultiheadAttention`, `torch.nn.Transformer`, `torch.nn.TransformerEncoderLayer`; tutorials "(Beta) Implementing High-Performance Transformers with Scaled Dot Product Attention" and "FlexAttention" (pytorch.org/tutorials).
* D. Bahdanau, K. Cho, Y. Bengio, "Neural machine translation by jointly learning to align and translate", ICLR (2015); M.-T. Luong, H. Pham, C. Manning, "Effective approaches to attention-based neural machine translation", EMNLP (2015).
* A. Vaswani et al., "Attention is all you need", NeurIPS (2017).
* R. Xiong et al., "On layer normalization in the transformer architecture", ICML (2020).
* J. Su et al., "RoFormer: enhanced transformer with rotary position embedding" (2021); O. Press, N. Smith, M. Lewis, "Train short, test long: attention with linear biases" (ALiBi), ICLR (2022).
* T. Dao et al., "FlashAttention: fast and memory-efficient exact attention with IO-awareness", NeurIPS (2022); T. Dao, "FlashAttention-2" (2023).
* A. Katharopoulos et al., "Transformers are RNNs: fast autoregressive transformers with linear attention", ICML (2020).
* N. Shazeer, "Fast transformer decoding: one write-head is all you need" (MQA, 2019); J. Ainslie et al., "GQA", EMNLP (2023).
* A. Dosovitskiy et al., "An image is worth 16×16 words: transformers for image recognition at scale", ICLR (2021).
* J. Lee et al., "Set transformer", ICML (2019); M. Zaheer et al., "Deep sets", NeurIPS (2017).
* J. Jumper et al., "Highly accurate protein structure prediction with AlphaFold", Nature 596, 583 (2021).
