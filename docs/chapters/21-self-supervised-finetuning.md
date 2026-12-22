# Chapter 21 — Self-supervised learning and fine-tuning

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain why self-supervised pretraining works, name the main families (contrastive, non-contrastive, masked modelling), and evaluate representations with linear probes, $k$-NN and fine-tuning.
    2. Write batched, differentiable data augmentations in pure PyTorch (`affine_grid`/`grid_sample`, jitter, noise, cutout) and explain why augmentations define what a representation ignores.
    3. Derive the InfoNCE loss and its mutual-information bound, implement NT-Xent (SimCLR) efficiently, and reason about the temperature.
    4. Implement BYOL/SimSiam-style non-contrastive learning, Barlow Twins and VICReg, and detect representation collapse quantitatively.
    5. Implement a masked autoencoder (patchify, random masking with `argsort`/`gather`, mask tokens) on small images.
    6. Choose a transfer strategy (linear probe, full fine-tuning, LP-FT, discriminative learning rates) and implement freezing correctly, including BatchNorm.
    7. Implement LoRA from scratch (wrapping, injection, merging, adapter-only checkpoints) and other parameter-efficient methods (adapters, BitFit, (IA)³, prompt tuning, quantized base weights), and compare them by accuracy and trainable parameters.

**Prerequisites:** [Chapter 7](07-nn-module.md) (modules, parametrizations, hooks), [Chapter 8](08-losses-optimizers.md) (cross-entropy, param groups), [Chapter 11](11-init-norm-regularization.md) (BatchNorm, EMA), [Chapter 13](13-cnns.md) (CNNs, basic transfer learning), [Chapter 15](15-attention-transformers.md) (transformers) and [Chapter 16](16-language-models.md) (language models).

---

## 21.1 Why self-supervision, and how to evaluate a representation

Labels are expensive; raw data are cheap. **Self-supervised learning (SSL)** invents a training signal from the data itself — "these two crops come from the same image", "fill in the masked patches", "predict the next token" — and trains an encoder $f_\theta$ whose **representation** $\mathbf{h}=f_\theta(\mathbf{x})$ makes downstream tasks easy with few labels. Language models ([Chapter 16](16-language-models.md)) are the most successful example; in vision and science the main families are:

| Family | Signal | Representative methods | Collapse risk handled by |
|---|---|---|---|
| Contrastive | pull two views of one sample together, push other samples apart | SimCLR, MoCo, CLIP | negatives |
| Non-contrastive (distillation) | predict one view's embedding from another | BYOL, SimSiam, DINO | predictor + stop-gradient (+ EMA teacher) |
| Redundancy reduction | decorrelate embedding dimensions | Barlow Twins, VICReg | variance/covariance terms |
| Masked modelling | reconstruct masked input | BERT, MAE, data2vec | the reconstruction target itself |
| Generative | model $p(\mathbf{x})$ | GPT, diffusion models ([Chapter 20](20-diffusion-flow-matching.md)) | likelihood |

**Evaluation protocols.** A representation is only as good as what it enables. Four standard protocols, from cheapest to most expensive:

1. **Linear probe**: freeze $f_\theta$, train a linear classifier on $\mathbf{h}$. Measures linear separability; cheap and standard for contrastive methods.
2. **$k$-NN classifier**: label a test point by majority vote of its $k$ nearest labelled neighbours in (cosine) embedding space. No training at all; good for monitoring during pretraining.
3. **Few-shot / low-label probe**: as 1 or 2 with very few labels per class — the regime SSL is meant for.
4. **Fine-tuning**: unfreeze and train everything on the downstream task. Usually best accuracy; favours methods (like MAE) whose features are not linearly separable but are a good *initialisation*.

Our running dataset is a procedurally generated set of $16\times16$ grayscale images of four shapes — disk, square, triangle, cross — with random position, size, brightness and pixel noise. A good representation must be invariant to position, size and brightness but sensitive to shape. The first block generates the data and measures how far a **randomly initialised** CNN gets with a linear probe: random convolutional features are surprisingly useful, so every SSL result must beat this baseline, not chance.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)

def shapes(n, size=16):
    """Random disks (0), squares (1), triangles (2) and crosses (3) with nuisance variation."""
    y = torch.randint(0, 4, (n,))
    c = 5 + 6 * torch.rand(n, 2)                       # centre
    r = 2.5 + 2.0 * torch.rand(n)                      # size
    g = torch.arange(size).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dx, dy, R = xx[None] - c[:, 0, None, None], yy[None] - c[:, 1, None, None], r[:, None, None]
    disk = dx ** 2 + dy ** 2 <= R ** 2
    square = (dx.abs() <= 0.85 * R) & (dy.abs() <= 0.85 * R)
    triangle = (dy.abs() <= 0.8 * R) & (dx.abs() <= (dy + 0.8 * R) * 0.6)
    cross = ((dx.abs() <= 0.3 * R) & (dy.abs() <= R)) | ((dy.abs() <= 0.3 * R) & (dx.abs() <= R))
    mask = torch.stack([disk, square, triangle, cross], 1)[torch.arange(n), y].float()
    brightness = 0.5 + 0.5 * torch.rand(n, 1, 1)
    return (mask * brightness + 0.1 * torch.randn(n, size, size)).unsqueeze(1), y

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x):
        return self.net(x)                              # (n, 64) representation

def linear_probe(encoder, x_tr, y_tr, x_te, y_te, steps=300):
    encoder.eval()
    with torch.no_grad():
        f_tr, f_te = encoder(x_tr), encoder(x_te)
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6          # standardise features with training statistics
    f_tr, f_te = (f_tr - mu) / sd, (f_te - mu) / sd
    clf = nn.Linear(f_tr.size(1), 4)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(clf(f_tr), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    encoder.train()
    return (clf(f_te).argmax(1) == y_te).float().mean().item()

x_tr, y_tr = shapes(1000)
x_te, y_te = shapes(1000)
print("images:", tuple(x_tr.shape), " class counts:", torch.bincount(y_tr).tolist())
print(f"mean pixel area per class: {[round(((x_tr[y_tr == k] > 0.3).float().mean() * 256).item(), 1) for k in range(4)]}")
torch.manual_seed(0)
print(f"linear probe on a RANDOM encoder: {linear_probe(Encoder(), x_tr, y_tr, x_te, y_te):.3f}  (chance 0.25)")
flat = nn.Flatten()
print(f"linear probe on raw pixels      : {linear_probe(flat, x_tr, y_tr, x_te, y_te):.3f}")
```

What you should see: the training set has shape `(1000, 1, 16, 16)` with roughly balanced classes (`[255, 253, 241, 251]`) and shapes of different typical area (disks and squares about 37–38 bright pixels, crosses 26, triangles 19 — so area alone is a weak cue). A linear probe on a **random** CNN already reaches `0.743`, while a linear classifier on raw pixels gets only `0.374`: random convolutions plus pooling build a degree of translation invariance for free. These are the two baselines every method below must beat.

!!! warning "Pitfalls when evaluating representations"
    * **Always report the random-init baseline** (and raw pixels). On easy data a random CNN can be a strong feature extractor; an SSL method that does not beat it learned nothing useful.
    * **Standardise probe features with training statistics only**, and keep the encoder in `eval()` mode while extracting them (BatchNorm/Dropout).
    * **Probe hyper-parameters change conclusions.** Fix the probe's optimiser, steps and regularisation across all methods you compare.

---

## 21.2 Augmentations: what the representation should ignore

Contrastive and distillation methods learn **invariance to the augmentations**: two augmented views of the same image must map to nearby embeddings. The augmentation family is therefore the main inductive bias — SimCLR's ablations showed that random cropping plus colour distortion matters more than the loss. Augmentations should destroy nuisance information (position, scale, brightness, noise) but **preserve the semantic content** (shape). Rotating a "6" by $180°$ makes a "9"; for crystal images, some rotations are symmetries and others are not.

For speed we write augmentations that act on a whole batch at once, on the CPU or GPU, with per-sample random parameters:

* **Geometric**: build a $2\times3$ affine matrix per sample (scale $s$, rotation $a$, flip, translation $\mathbf{t}$), then `F.affine_grid(theta, size)` produces a sampling grid in normalised coordinates $[-1,1]$, and `F.grid_sample` interpolates the input there. Random resized cropping is the special case of scale $<1$ plus translation.
* **Photometric**: brightness/contrast jitter by per-sample affine maps of intensity; Gaussian noise; blur (a depthwise convolution).
* **Occlusion**: cutout / random erasing — zero a random rectangle.

All of these are differentiable in the input (useful for differentiable augmentation in GANs, [Chapter 19](19-gans-flows.md)).

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)

def augment(x, max_rot=0.3, scale=(0.8, 1.2), shift=0.25):
    """Batched random affine (scale, rotation, flip, shift) + brightness jitter + noise."""
    n = x.size(0)
    s = scale[0] + (scale[1] - scale[0]) * torch.rand(n)
    a = (2 * torch.rand(n) - 1) * max_rot
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = s * torch.cos(a) * flip, -s * torch.sin(a)
    theta[:, 1, 0], theta[:, 1, 1] = s * torch.sin(a) * flip, s * torch.cos(a)
    theta[:, :, 2] = (2 * torch.rand(n, 2) - 1) * shift
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)   # (n, H, W, 2) sampling locations
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    x = x * (0.6 + 0.8 * torch.rand(n, 1, 1, 1))                       # brightness jitter
    return x + 0.1 * torch.randn_like(x)                                # pixel noise

def cutout(x, size=5):
    n, _, H, W = x.shape
    cy, cx = torch.randint(0, H, (n,)), torch.randint(0, W, (n,))
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    box = ((yy[None] - cy[:, None, None]).abs() <= size // 2) & ((xx[None] - cx[:, None, None]).abs() <= size // 2)
    return x * (~box).unsqueeze(1)

# 1) the identity affine matrix reproduces the input exactly
img = torch.rand(2, 1, 16, 16)
eye = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]).repeat(2, 1, 1)
same = F.grid_sample(img, F.affine_grid(eye, [2, 1, 16, 16], align_corners=False), align_corners=False)
print("identity warp error:", (same - img).abs().max().item())

# 2) a shift of +0.25 in normalised units moves content by 0.25 * W / 2 = 2 pixels
bar = torch.zeros(1, 1, 16, 16)
bar[..., 8] = 1.0
shift = torch.tensor([[[1.0, 0, 0.25], [0, 1.0, 0]]])
moved = F.grid_sample(bar, F.affine_grid(shift, [1, 1, 16, 16], align_corners=False), align_corners=False)
print("bar column before:", int(bar[0, 0, 0].argmax()), " after shift theta_x=+0.25:", int(moved[0, 0, 0].argmax()))

# 3) augmentations change pixels a lot but keep views of the same image closer than different images
base = torch.zeros(64, 1, 16, 16)
base[:, :, 5:11, 5:11] = torch.rand(64, 1, 1, 1) + 0.5
v1, v2 = augment(base), augment(base)
d_same = (v1 - v2).flatten(1).norm(dim=1).mean()
d_diff = (v1 - v2.roll(1, 0)).flatten(1).norm(dim=1).mean()
print(f"pixel distance: two views of one image {d_same:.3f}  vs  views of different images {d_diff:.3f}")
print("cutout zeroes", int((cutout(torch.ones(1, 1, 16, 16)) == 0).sum()), "pixels (5x5 box, clipped at borders)")
```

What you should see: the identity warp reproduces the image to `6e-07`; a translation of $+0.25$ in normalised units moves a vertical bar from column 8 to column 6 (two pixels, to the *left* — see the pitfall); and in pixel space two augmented views of the same image are `5.504` apart on average, hardly closer than views of different images (`5.754`). Cutout zeroes a $5\times5=25$-pixel box.

The third result is the point of SSL in one line: in **pixel space** two views of the same object are about as far apart as views of different objects, so pixel distances are useless for recognising shape. A good encoder must map the two views together while keeping different objects apart — exactly what the losses below ask for.

!!! warning "Pitfalls"
    * **`affine_grid` maps output coordinates to input coordinates.** A positive translation moves the *sampling window* right, so the content moves left (above: column 8 → 6). Think "where do I read from?", not "where do I write to?".
    * **`align_corners` must agree** between `affine_grid` and `grid_sample`, or every warp is shifted by half a pixel.
    * **Augmentations that break the label** (rotating digits 6/9, flipping text, changing colour when colour is the label) teach the encoder to ignore exactly what the downstream task needs.
    * **Do augmentations on the batch, not per sample in `__getitem__`** when you can: vectorised augmentation is orders of magnitude faster than Python loops ([Chapter 9](09-data-pipelines.md)).

---

## 21.3 Contrastive learning and the InfoNCE loss

**Setup.** For a minibatch of $N$ images, create two augmented views each, encode them and project with a small MLP head $g$: $\mathbf{z}_i=g(f(\tilde{\mathbf{x}}_i))$. The two views of image $i$ form a **positive pair** $(i,i^+)$; all other $2N-2$ embeddings are **negatives**. With cosine similarity $\mathrm{sim}(\mathbf{u},\mathbf{v})=\mathbf{u}^\top\mathbf{v}/\|\mathbf{u}\|\|\mathbf{v}\|$ and temperature $\tau$, the **NT-Xent** loss (normalised temperature-scaled cross-entropy; Chen et al. 2020) for anchor $i$ is
$$
\ell_i=-\log\frac{\exp(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_{i^+})/\tau)}{\sum_{k\ne i}\exp(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_k)/\tau)},
$$
averaged over all $2N$ anchors. It is a $(2N-1)$-way classification: "which of the other embeddings is my partner?" — so it is implemented with `F.cross_entropy` on a similarity matrix whose diagonal (self-similarity) is masked out.

**InfoNCE and mutual information.** Oord et al. (2018) showed that with one positive and $K-1$ negatives,
$$
I(\mathbf{x};\mathbf{x}^+)\ \ge\ \log K-\mathcal{L}_{\text{InfoNCE}},
$$
so minimising the loss maximises a lower bound on the mutual information between views — a bound that **cannot exceed $\log K$**, one reason large batches (or memory queues, MoCo) help.

**Temperature.** The gradient of $\ell_i$ with respect to the similarity of negative $k$ is proportional to its softmax weight $p_{ik}=\exp(s_{ik}/\tau)/\sum_j\exp(s_{ij}/\tau)$. Small $\tau$ concentrates the gradient on the **hardest negatives** (most similar ones); large $\tau$ spreads it uniformly. Typical values are $0.07$–$0.5$.

**Alignment and uniformity** (Wang & Isola 2020). At large $N$ the loss decomposes into *alignment* (positives close: $\mathbb{E}\|\mathbf{z}-\mathbf{z}^+\|^2$ small) and *uniformity* (normalised embeddings spread over the sphere: $\log\mathbb{E}\,e^{-2\|\mathbf{z}-\mathbf{z}'\|^2}$ small). Both are cheap diagnostics to log during training.

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)

def nt_xent(z1, z2, tau=0.2):
    """SimCLR loss. z1[i] and z2[i] are the two views of sample i."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)                  # (2N, d) on the unit sphere
    n = z1.size(0)
    sim = z @ z.T / tau                                          # (2N, 2N) scaled cosine similarities
    sim.fill_diagonal_(float("-inf"))                            # never pick yourself
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])   # index of each anchor's partner
    return F.cross_entropy(sim, target)

def nt_xent_loop(z1, z2, tau=0.2):                                # the definition, written literally
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n2, n = len(z), len(z1)
    total = 0.0
    for i in range(n2):
        j = (i + n) % n2
        denom = sum(torch.exp(z[i] @ z[k] / tau) for k in range(n2) if k != i)
        total = total - torch.log(torch.exp(z[i] @ z[j] / tau) / denom)
    return total / n2

z1, z2 = torch.randn(8, 16), torch.randn(8, 16)
print(f"vectorised {nt_xent(z1, z2).item():.6f}   loop {nt_xent_loop(z1, z2).item():.6f}")

# perfect alignment with well-separated samples gives a loss near 0; random embeddings near log(2N-1)
N = 256
z = F.normalize(torch.randn(N, 128), dim=1)
print(f"identical views, random directions: {nt_xent(z, z, tau=0.1).item():.4f}")
print(f"unrelated views                   : {nt_xent(torch.randn(N, 128), torch.randn(N, 128)).item():.4f}"
      f"   log(2N-1) = {math.log(2 * N - 1):.4f}")
print(f"InfoNCE bound: I(x; x+) >= log(2N-1) - loss, never more than {math.log(2 * N - 1):.3f} nats")

# temperature: softmax weight carried by the hardest of 4 negatives with cosine similarities
sims = torch.tensor([0.9, 0.5, 0.2, 0.0])
for tau in [0.05, 0.2, 1.0]:
    print(f"tau={tau:4}: negative weights {torch.softmax(sims / tau, 0).numpy().round(3)}")

def align_uniform(za, zb):
    za, zb = F.normalize(za, dim=1), F.normalize(zb, dim=1)
    align = (za - zb).pow(2).sum(1).mean()
    uniform = torch.log(torch.exp(-2 * torch.pdist(za).pow(2)).mean())
    return align.item(), uniform.item()

print("align/uniform, good embeddings     :", [round(v, 3) for v in align_uniform(z, z + 0.05 * torch.randn_like(z))])
print("align/uniform, collapsed embeddings:", [round(v, 3) for v in align_uniform(torch.ones(N, 128) + 0.01 * torch.randn(N, 128), torch.ones(N, 128))])
```

What you should see: the vectorised and literal implementations agree (`2.798286`). Identical views pointing in random directions give a loss of only `0.0340` at $\tau=0.1$ (each partner is far more similar than any negative), while unrelated views give `6.3287`, close to the random-guess level $\log(2N-1)=6.2364$ — so the InfoNCE bound on mutual information can never exceed 6.24 nats with $N=256$. The temperature table shows the hard-negative effect: at $\tau=0.05$ the most similar negative carries essentially all the weight, at $\tau=0.2$ it carries `0.85`, at $\tau=1$ the weights are nearly uniform. Good embeddings have alignment `0.259` and uniformity `-3.934`; collapsed embeddings have perfect alignment (`0.0`) but the worst possible uniformity (`-0.0`), which is why alignment alone is not a training objective.

!!! warning "Pitfalls"
    * **Normalise before the dot product.** Without `F.normalize` the "cosine" similarities are unbounded, the temperature loses its meaning and training diverges.
    * **Mask the diagonal with $-\infty$, not 0.** A zero entry still contributes $e^0=1$ to the denominator.
    * **Targets are partners, not the diagonal.** The partner of row $i<N$ is $i+N$ and vice versa; using `arange(2N)` silently asks every anchor to pick itself, which is masked, giving a constant infinite loss.
    * **Distributed training**: negatives must be gathered across processes (all-gather with gradient), or the effective batch is the per-device batch ([Chapter 24](24-distributed-training.md)).

---

## 21.4 SimCLR on the shapes dataset

SimCLR (Chen et al. 2020) has four parts: the augmentation pipeline, an encoder $f$, a **projection head** $g$ (an MLP), and NT-Xent on $g(f(\cdot))$. After pretraining the head is **discarded** and the encoder output is used: the head absorbs the information destroyed by the invariance objective, and the layer before it keeps more general features (SimCLR's linear probes are 10+ points better before the head than after it).

We pretrain for 600 steps on unlabeled shapes, then evaluate with a linear probe at 1,000 labels and at 40 labels (10 per class), and with a $k$-NN classifier, against the random-init encoder.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)

def shapes(n, size=16):
    y = torch.randint(0, 4, (n,))
    c, r = 5 + 6 * torch.rand(n, 2), 2.5 + 2.0 * torch.rand(n)
    g = torch.arange(size).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dx, dy, R = xx[None] - c[:, 0, None, None], yy[None] - c[:, 1, None, None], r[:, None, None]
    masks = torch.stack([dx ** 2 + dy ** 2 <= R ** 2,
                         (dx.abs() <= 0.85 * R) & (dy.abs() <= 0.85 * R),
                         (dy.abs() <= 0.8 * R) & (dx.abs() <= (dy + 0.8 * R) * 0.6),
                         ((dx.abs() <= 0.3 * R) & (dy.abs() <= R)) | ((dy.abs() <= 0.3 * R) & (dx.abs() <= R))], 1)
    mask = masks[torch.arange(n), y].float()
    return (mask * (0.5 + 0.5 * torch.rand(n, 1, 1)) + 0.1 * torch.randn(n, size, size)).unsqueeze(1), y

def augment(x):
    n = x.size(0)
    s, a, flip = 0.8 + 0.4 * torch.rand(n), (torch.rand(n) - 0.5) * 0.6, torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = s * torch.cos(a) * flip, -s * torch.sin(a)
    theta[:, 1, 0], theta[:, 1, 1] = s * torch.sin(a) * flip, s * torch.cos(a)
    theta[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.5
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
    return x * (0.6 + 0.8 * torch.rand(n, 1, 1, 1)) + 0.1 * torch.randn_like(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x):
        return self.net(x)

def nt_xent(z1, z2, tau=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = z1.size(0)
    sim = (z @ z.T / tau).fill_diagonal_(float("-inf"))
    return F.cross_entropy(sim, torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]))

@torch.no_grad()
def features(enc, x):
    enc.eval()
    f = enc(x)
    enc.train()
    return f

def linear_probe(enc, x_tr, y_tr, x_te, y_te):
    f_tr, f_te = features(enc, x_tr), features(enc, x_te)
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    f_tr, f_te = (f_tr - mu) / sd, (f_te - mu) / sd
    clf = nn.Linear(64, 4)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(300):
        loss = F.cross_entropy(clf(f_tr), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    return (clf(f_te).argmax(1) == y_te).float().mean().item()

def knn(enc, x_tr, y_tr, x_te, y_te, k=10):
    f_tr, f_te = F.normalize(features(enc, x_tr), dim=1), F.normalize(features(enc, x_te), dim=1)
    votes = y_tr[(f_te @ f_tr.T).topk(min(k, len(x_tr)), dim=1).indices]
    return (votes.mode(1).values == y_te).float().mean().item()

x_tr, y_tr = shapes(1000)
x_te, y_te = shapes(1000)
few = torch.cat([torch.nonzero(y_tr == c)[:10, 0] for c in range(4)])       # 10 labels per class
def report(name, enc):
    print(f"{name:10s} probe@1000 {linear_probe(enc, x_tr, y_tr, x_te, y_te):.3f}   "
          f"probe@40 {linear_probe(enc, x_tr[few], y_tr[few], x_te, y_te):.3f}   "
          f"kNN@1000 {knn(enc, x_tr, y_tr, x_te, y_te):.3f}")

encoder = Encoder()
report("random", encoder)
head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))     # projection head
opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-3)
for step in range(1, 601):
    x, _ = shapes(128)                                                     # labels are never used
    loss = nt_xent(head(encoder(augment(x))), head(encoder(augment(x))))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 300 == 0:
        print(f"step {step}: NT-Xent {loss.item():.3f}  (log(2N-1) = {torch.log(torch.tensor(255.0)).item():.3f})")
report("SimCLR", encoder)
```

What you should see: the random encoder gives `0.751` with 1,000 labels, `0.511` with 40 labels and `0.633` with $k$-NN. The NT-Xent loss falls from the random level $\log 255=5.541$ to `4.293` after 300 steps and `3.919` after 600. After SimCLR pretraining the same encoder reaches `0.987` with 1,000 labels, **`0.945` with only 40 labels**, and `0.984` with $k$-NN — the representation now separates shapes almost linearly and puts same-shape images next to each other, although no label was used during pretraining.

!!! warning "Pitfalls"
    * **Evaluate the encoder, not the head.** Probing $g(f(\mathbf{x}))$ instead of $f(\mathbf{x})$ typically costs accuracy because the head is trained to discard augmentation-related information.
    * **The loss value is not comparable across batch sizes** (its random-guess level is $\log(2N-1)$); compare probes, not losses.
    * **Too-easy augmentations** let the network solve the pretext task with shortcuts (e.g. matching exact brightness or noise statistics); SimCLR's colour distortion exists to remove the colour-histogram shortcut.

---

## 21.5 Non-contrastive methods: BYOL, SimSiam, Barlow Twins, VICReg

Negatives are expensive (large batches) and can push apart samples that are semantically identical. Can we just pull views together? The naive loss $\|\mathbf{z}_1-\mathbf{z}_2\|^2$ has a trivial minimiser: map every input to the same vector — **representation collapse**. Three families avoid it without negatives.

**Asymmetric networks (BYOL, SimSiam).** BYOL (Grill et al. 2020) has an *online* network (encoder, projector, **predictor** $q$) and a *target* network (encoder, projector) whose weights are an **EMA** of the online weights, $\xi\leftarrow\beta\xi+(1-\beta)\theta$. The loss is $\big\|\overline{q(\mathbf{z}^{\text{on}}_1)}-\overline{\mathbf{z}^{\text{tgt}}_2}\big\|^2=2-2\cos(q(\mathbf{z}_1),\mathbf{z}_2^{\text{tgt}})$, symmetrised, with **no gradient through the target**. SimSiam (Chen & He 2021) showed the EMA is optional: a shared encoder with a predictor and a **stop-gradient** on the target branch is enough. Why this avoids collapse is subtle (the predictor and stop-gradient make the dynamics avoid the collapsed fixed point, Tian et al. 2021); empirically, removing either the predictor or the stop-gradient collapses training.

**Redundancy reduction.** Barlow Twins (Zbontar et al. 2021) computes the cross-correlation matrix $C$ between the batch-standardised embeddings of the two views and pushes it to the identity: $\sum_i(1-C_{ii})^2+\lambda\sum_{i\ne j}C_{ij}^2$ — diagonal 1 means invariance, off-diagonal 0 means no redundancy. VICReg (Bardes et al. 2022) uses three explicit terms: **variance** (a hinge keeping each dimension's standard deviation above 1), **invariance** (MSE between views) and **covariance** (off-diagonal covariance penalty). Both make collapse impossible by construction.

The first experiment shows collapse in SimSiam with the predictor or the stop-gradient removed. To keep it fast we use 32-dimensional vectors drawn from 8 overlapping latent clusters, with masking-plus-noise augmentation, and report three collapse diagnostics: the final loss (a negative cosine; $-1$ is "perfect" agreement), the **per-dimension standard deviation of the normalised embeddings** (healthy $\approx1/\sqrt{d}=0.25$ for $d=16$; collapse $\to0$), and $k$-NN accuracy on the latent cluster labels.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
W = torch.randn(8, 32)

def data(n):
    y = torch.randint(0, 8, (n,))
    z = 0.7 * torch.randn(n, 8) + 1.5 * F.one_hot(y, 8).float()
    return torch.tanh(z @ W) + 0.1 * torch.randn(n, 32), y

def augment(x):
    return x * (torch.rand_like(x) > 0.2).float() + 0.2 * torch.randn_like(x)

def simsiam(stop_gradient=True, predictor=True, steps=1500):
    torch.manual_seed(0)
    f = nn.Sequential(nn.Linear(32, 64), nn.BatchNorm1d(64), nn.ReLU(),
                      nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 16))
    h = nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 16))
    params = list(f.parameters()) + (list(h.parameters()) if predictor else [])
    opt = torch.optim.SGD(params, lr=0.05, momentum=0.9)
    D = lambda p, z: -F.cosine_similarity(p, z.detach() if stop_gradient else z, dim=1).mean()
    for _ in range(steps):
        x, _ = data(256)
        z1, z2 = f(augment(x)), f(augment(x))
        p1, p2 = (h(z1), h(z2)) if predictor else (z1, z2)
        loss = 0.5 * D(p1, z2) + 0.5 * D(p2, z1)
        opt.zero_grad(); loss.backward(); opt.step()
    f.eval()
    (x_ref, y_ref), (x_te, y_te) = data(2000), data(2000)
    with torch.no_grad():
        z_ref, z_te = F.normalize(f(x_ref), dim=1), F.normalize(f(x_te), dim=1)
    votes = y_ref[(z_te @ z_ref.T).topk(10, dim=1).indices].mode(1).values
    return loss.item(), z_te.std(0).mean().item(), (votes == y_te).float().mean().item()

for name, sg, pred in [("SimSiam (stop-grad + predictor)", True, True),
                       ("no stop-gradient", False, True),
                       ("no predictor", True, False)]:
    loss, std, acc = simsiam(sg, pred)
    print(f"{name:32s} final loss {loss:+.4f}   std of normalised z {std:.4f}   kNN acc {acc:.3f}")
print("healthy std for d=16 is about 1/sqrt(16) =", 0.25)
```

What you should see: full SimSiam ends at loss `-0.9110` with a per-dimension standard deviation of `0.2363` (close to the healthy $0.25$) and $k$-NN accuracy `0.662` on this deliberately hard, overlapping 8-cluster problem. Removing the stop-gradient drives the loss to `-0.9996`, the standard deviation to `0.0090` and the accuracy to `0.502`; removing the predictor gives `-0.9995`, `0.0079` and `0.527`. The *better* loss belongs to the *collapsed* runs: the embeddings all point in nearly the same direction, and what little structure survives is in tiny residual variations.

The Barlow Twins and VICReg losses are a few lines each. The check below confirms that both are large for collapsed embeddings and small for good ones, whereas a pure invariance loss cannot tell the difference.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)

def barlow_twins(z1, z2, lam=5e-3):
    n = z1.size(0)
    z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-6)
    z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-6)
    c = z1.T @ z2 / n                                       # (d, d) cross-correlation
    on_diag = (torch.diagonal(c) - 1).pow(2).sum()
    off_diag = (c - torch.diag(torch.diagonal(c))).pow(2).sum()
    return (on_diag + lam * off_diag).item()

def vicreg(z1, z2, lam=25.0, mu=25.0, nu=1.0):
    n, d = z1.shape
    invariance = F.mse_loss(z1, z2)
    def variance(z):
        return F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()
    def covariance(z):
        z = z - z.mean(0)
        cov = z.T @ z / (n - 1)
        return (cov - torch.diag(torch.diagonal(cov))).pow(2).sum() / d
    return (lam * invariance + mu * (variance(z1) + variance(z2)) + nu * (covariance(z1) + covariance(z2))).item()

d, n = 32, 512
good = torch.randn(n, d)
cases = {"good (two noisy views)": (good, good + 0.1 * torch.randn(n, d)),
         "complete collapse": (torch.ones(n, d) + 0.01 * torch.randn(n, d), torch.ones(n, d) + 0.01 * torch.randn(n, d)),
         "dimensional collapse (rank 2)": (torch.randn(n, 2) @ torch.randn(2, d),) * 2}
for name, (a, b) in cases.items():
    print(f"{name:30s} invariance MSE {F.mse_loss(a, b).item():7.4f}   Barlow {barlow_twins(a, b):8.3f}   VICReg {vicreg(a, b):8.3f}")
```

What you should see: the invariance MSE is *smallest* for the collapsed cases (`0.0002` and `0.0000`) and cannot detect collapse. Barlow Twins gives `0.012` for good embeddings, `31.678` for complete collapse and `2.724` for rank-2 dimensional collapse; VICReg gives `0.884`, `49.299` and `260.490`. Both redundancy-reduction losses penalise collapse heavily; VICReg's covariance term reacts especially strongly to dimensional collapse, where many dimensions are copies of two underlying ones.

!!! warning "Pitfalls"
    * **`torch.no_grad()` or `.detach()` on the target branch is not optional** in BYOL/SimSiam; forgetting it is the most common reason such code "converges" to a loss of exactly $-1$ (or $0$ for the $2-2\cos$ form).
    * **Update the EMA target after `optimizer.step()`**, with `torch.no_grad()`, and never pass target parameters to the optimizer.
    * **BatchNorm in the projector/predictor matters**: it leaks batch statistics, which several analyses found to act as implicit negatives; removing it can cause collapse.
    * **A low loss is a warning sign** for non-contrastive methods. Log the embedding standard deviation (or the singular-value spectrum) and a $k$-NN accuracy.

---

## 21.6 Masked modelling: masked autoencoders

**BERT** (Devlin et al. 2019) masks 15% of input tokens and predicts them with cross-entropy; the same idea applied to image patches gives the **masked autoencoder** (MAE; He et al. 2022):

1. **Patchify** the image into non-overlapping $p\times p$ patches and embed each linearly (plus a position embedding).
2. **Randomly mask a large fraction** (75%) of patches. Implementation trick: draw uniform noise per patch, `argsort` it, and keep the first $k$ indices; `torch.gather` selects the visible tokens. This samples a uniformly random subset per image, fully vectorised.
3. **Encode only the visible patches** with a transformer — four times cheaper than encoding all patches.
4. **Decode** with a small transformer over the full sequence, in which masked positions receive a shared learned **mask token** (placed back with `scatter`), and predict the pixels of each patch.
5. **Loss only on masked patches** (often on per-patch normalised pixels).

A high masking ratio makes the task non-trivial (images are spatially redundant; with 15% masking a patch is easy to interpolate from its neighbours) and makes pretraining cheap. MAE features are known to be weak under linear probing but strong as an **initialisation for fine-tuning** at scale — we test both claims at our tiny scale.

```python
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)

def shapes(n, size=16):
    y = torch.randint(0, 4, (n,))
    c, r = 5 + 6 * torch.rand(n, 2), 2.5 + 2.0 * torch.rand(n)
    g = torch.arange(size).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dx, dy, R = xx[None] - c[:, 0, None, None], yy[None] - c[:, 1, None, None], r[:, None, None]
    masks = torch.stack([dx ** 2 + dy ** 2 <= R ** 2,
                         (dx.abs() <= 0.85 * R) & (dy.abs() <= 0.85 * R),
                         (dy.abs() <= 0.8 * R) & (dx.abs() <= (dy + 0.8 * R) * 0.6),
                         ((dx.abs() <= 0.3 * R) & (dy.abs() <= R)) | ((dy.abs() <= 0.3 * R) & (dx.abs() <= R))], 1)
    mask = masks[torch.arange(n), y].float()
    return (mask * (0.5 + 0.5 * torch.rand(n, 1, 1)) + 0.1 * torch.randn(n, size, size)).unsqueeze(1), y

def augment(x):                               # same augmentation as Section 21.4, used while fine-tuning
    n = x.size(0)
    s, a, flip = 0.8 + 0.4 * torch.rand(n), (torch.rand(n) - 0.5) * 0.6, torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = s * torch.cos(a) * flip, -s * torch.sin(a)
    theta[:, 1, 0], theta[:, 1, 1] = s * torch.sin(a) * flip, s * torch.cos(a)
    theta[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.5
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
    return x * (0.6 + 0.8 * torch.rand(n, 1, 1, 1)) + 0.1 * torch.randn_like(x)

def patchify(x, p=4):                         # (n, 1, H, W) -> (n, L, p*p)
    n, c, H, W = x.shape
    t = x.unfold(2, p, p).unfold(3, p, p)     # (n, c, H/p, W/p, p, p)
    return t.permute(0, 2, 3, 1, 4, 5).reshape(n, (H // p) * (W // p), c * p * p)

def unpatchify(t, p=4, H=16):
    n, L, D = t.shape
    g = H // p
    return t.reshape(n, g, g, 1, p, p).permute(0, 3, 1, 4, 2, 5).reshape(n, 1, H, H)

def block(d):
    return nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)

class MAE(nn.Module):
    def __init__(self, d=64, L=16, patch_dim=16):
        super().__init__()
        self.embed, self.pos = nn.Linear(patch_dim, d), nn.Parameter(0.02 * torch.randn(1, L, d))
        self.encoder = nn.TransformerEncoder(block(d), 2, enable_nested_tensor=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.dec_pos = nn.Parameter(0.02 * torch.randn(1, L, d))
        self.decoder = nn.TransformerEncoder(block(d), 1, enable_nested_tensor=False)
        self.to_pixels = nn.Linear(d, patch_dim)
    def encode(self, patches, keep=None):
        h = self.embed(patches) + self.pos
        if keep is not None:                                            # keep only visible tokens
            h = torch.gather(h, 1, keep[..., None].expand(-1, -1, h.size(2)))
        return self.encoder(h)
    def forward(self, x, ratio=0.75):
        P = patchify(x)
        n, L, _ = P.shape
        k = int(L * (1 - ratio))
        keep = torch.rand(n, L).argsort(1)[:, :k]                       # random subset of k patches per image
        h = self.encode(P, keep)
        full = self.mask_token.expand(n, L, -1).clone()
        full = full.scatter(1, keep[..., None].expand(-1, -1, h.size(2)), h)   # put visible tokens back in place
        pred = self.to_pixels(self.decoder(full + self.dec_pos))
        masked = torch.ones(n, L).scatter(1, keep, 0.0)                 # 1 where the patch was hidden
        return (((pred - P) ** 2).mean(2) * masked).sum() / masked.sum()

class Features(nn.Module):                                              # encoder on all patches, mean-pooled
    def __init__(self, mae):
        super().__init__()
        self.mae = mae
    def forward(self, x):
        return self.mae.encode(patchify(x)).mean(1)

x, _ = shapes(3)
print("patchify:", tuple(patchify(x).shape), " round trip exact:", torch.equal(unpatchify(patchify(x)), x))
keep = torch.rand(2, 16).argsort(1)[:, :4]
print("visible patch indices per image (unique, random):", keep.sort(1).values.tolist())

x_tr, y_tr = shapes(1000)
x_te, y_te = shapes(1000)

def fine_tune(features, n_labels=200, steps=300):
    torch.manual_seed(1)
    head = nn.Linear(64, 4)
    opt = torch.optim.AdamW(list(features.parameters()) + list(head.parameters()), lr=5e-4, weight_decay=0.05)
    for _ in range(steps):
        i = torch.randint(0, n_labels, (64,))
        loss = F.cross_entropy(head(features(augment(x_tr[i]))), y_tr[i])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (head(features(x_te)).argmax(1) == y_te).float().mean().item()

def linear_probe(features):
    with torch.no_grad():
        f_tr, f_te = features(x_tr), features(x_te)
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    clf = nn.Linear(64, 4)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    for _ in range(300):
        loss = F.cross_entropy(clf((f_tr - mu) / sd), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    return (clf((f_te - mu) / sd).argmax(1) == y_te).float().mean().item()

torch.manual_seed(5)
scratch = MAE()                                    # same architecture, never pretrained
torch.manual_seed(0)
mae = MAE()
print(f"random-init encoder: linear probe {linear_probe(Features(mae)):.3f}")
opt = torch.optim.AdamW(mae.parameters(), lr=1e-3, weight_decay=0.05)
for step in range(1, 601):
    loss = mae(shapes(128)[0])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 300 == 0:
        print(f"step {step}: masked-patch MSE {loss.item():.4f}")
print(f"baseline MSE of predicting 0 for every pixel: {patchify(shapes(500)[0]).pow(2).mean().item():.4f}")
print(f"MAE encoder: linear probe {linear_probe(Features(mae)):.3f}")
import copy
print(f"fine-tune with 200 labels: from scratch {fine_tune(Features(copy.deepcopy(scratch))):.3f}   "
      f"from MAE {fine_tune(Features(copy.deepcopy(mae))):.3f}")
```

What you should see: patchify maps `(3, 1, 16, 16)` to `(3, 16, 16)` (16 patches of 16 pixels) and the round trip is exact; each image gets its own random set of 4 visible patches. The masked-patch MSE falls to `0.0479` after 300 steps and `0.0400` after 600, well below the `0.0755` of predicting zeros: the model really reconstructs hidden patches from visible ones. But the representation is not more useful here. The linear probe moves from `0.544` (random init) to only `0.560`, and fine-tuning with 200 labels gives `0.752` from scratch and `0.722` from the MAE initialisation — *no* benefit at this scale.

This negative result is worth understanding. Reconstruction here is not trivial (Exercise 21.11 shows that non-learned predictors do no better than zeros), so the MAE does learn spatial structure; but continuing a blob's edges into a hidden patch does not require — and does not produce — a linearly accessible code of the shape *class* in a 16-token, two-layer model. MAE's advantages appear with large vision transformers, hundreds of patches and long pretraining (He et al. pretrained for 800–1600 epochs on ImageNet). Compare with SimCLR in Section 21.4, whose augmentation-invariance objective is aligned with the downstream shape task. Choosing an SSL objective is choosing what the representation must know.

!!! warning "Pitfalls"
    * **`unfold`-based patchify must be matched exactly by `unpatchify`**; always test the round trip (as above) before training, because a wrong permutation still "trains" but learns scrambled images.
    * **Compute the loss only on masked patches.** Including visible ones lets the model copy its input and reduces the useful signal by 25%.
    * **Position embeddings are essential**: the encoder sees an unordered subset of tokens; without positions it cannot tell where a patch came from.
    * **Do not judge MAE by linear probing alone**; fine-tuning (or a probe on intermediate layers, or attentive pooling) is the fair evaluation.

---
## 21.7 Transfer learning: freezing, probing and fine-tuning strategies

[Chapter 13](13-cnns.md) introduced transfer learning with a pretrained CNN. Here we look at the mechanics and the choices more carefully. Given a pretrained backbone $f_\theta$ and a new head $h_\phi$ for a downstream task:

| Strategy | What is trained | When it works |
|---|---|---|
| Linear probe | $h_\phi$ only (backbone frozen) | features already linearly separable; very few labels |
| Full fine-tuning | everything | enough labels; domain shift that requires new features |
| **LP-FT** (Kumar et al. 2022) | probe first, then fine-tune all with a small LR | fine-tuning with a random head first distorts good features; LP-FT avoids that |
| Discriminative LRs (ULMFiT) | all, with smaller LR for earlier layers | earlier layers are more general; later layers more task-specific |
| Gradual unfreezing | unfreeze from the top down over epochs | small data, risk of catastrophic forgetting |
| Parameter-efficient (Sections 21.8–21.9) | small added or selected parameters | many tasks, memory limits, preserving the base model |

**Freezing in PyTorch** has three separate parts, and forgetting any one is a classic bug:

1. `p.requires_grad_(False)` for the frozen parameters, so no gradients are computed or stored for them.
2. Give the optimizer **only trainable parameters** (`[p for p in model.parameters() if p.requires_grad]`). PyTorch's optimizers skip parameters whose `.grad` is `None`, but a parameter that was trained before (so it has momentum state, or a stale zero-filled `.grad` from `zero_grad(set_to_none=False)`) keeps being moved by momentum and weight decay. Filtering is the robust rule.
3. **BatchNorm running statistics** are buffers, not parameters: `requires_grad_(False)` does not stop them from updating in `train()` mode. Put frozen BatchNorm layers in `eval()` mode (and re-apply it after every `model.train()` call).

**Parameter groups** give different learning rates (and weight decay) to different parts of the model in one optimizer ([Chapter 8](08-losses-optimizers.md)).

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
backbone = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
head = nn.Linear(16, 3)
model = nn.Sequential(backbone, head)

# 1) freeze the backbone
for p in backbone.parameters():
    p.requires_grad_(False)
trainable = [n for n, p in model.named_parameters() if p.requires_grad]
print("trainable:", trainable)
print(f"trainable / total parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)} / "
      f"{sum(p.numel() for p in model.parameters())}")

# 2) BatchNorm statistics still change in train() mode even though its parameters are frozen
bn = backbone[1]
before = bn.running_mean.clone()
model.train()
model(torch.randn(32, 8) + 3.0)
print("frozen BN running_mean changed in train():", not torch.equal(before, bn.running_mean))
def freeze_bn(module):
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
model.train(); freeze_bn(backbone)
before = bn.running_mean.clone()
model(torch.randn(32, 8) + 3.0)
print("after freeze_bn():                          ", not torch.equal(before, bn.running_mean))

# 3) the frozen weights do not move during training when only trainable parameters are optimised
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
w0 = backbone[0].weight.clone()
for _ in range(5):
    loss = nn.functional.cross_entropy(model(torch.randn(32, 8)), torch.randint(0, 3, (32,)))
    opt.zero_grad(); loss.backward(); opt.step()
print("frozen weight unchanged:", torch.equal(w0, backbone[0].weight), "| grad stored:", backbone[0].weight.grad)

# 4) discriminative learning rates with parameter groups
for p in backbone.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW([
    {"params": backbone[0].parameters(), "lr": 1e-5},
    {"params": backbone[3].parameters(), "lr": 1e-4},
    {"params": head.parameters(), "lr": 1e-3, "weight_decay": 0.0}], weight_decay=0.01)
print("group LRs:", [g["lr"] for g in opt.param_groups], " weight decay:", [g["weight_decay"] for g in opt.param_groups])
```

What you should see: after freezing, only the head's `1.weight` and `1.bias` are trainable (51 of 499 parameters). The frozen BatchNorm's running mean *still changes* in `train()` mode (`True`); after `freeze_bn()` it no longer does (`False`). Five AdamW steps with weight decay leave the frozen weight bit-for-bit unchanged and store no gradient for it (`None`). The optimizer with parameter groups reports learning rates `[1e-05, 0.0001, 0.001]` and weight decay `[0.01, 0.01, 0.0]` — the group-level `weight_decay=0.0` overrides the default for the head.

Now a controlled comparison. A **pretraining task A** (10 classes, 20,000 labels) and a **downstream task B** (5 classes, only 40 labels) both depend on the same hidden 8-dimensional latent variable, observed through a fixed non-linear map into 32 dimensions — the situation in which pretraining should help. We average over three random draws of the 40 labels.

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
W1, W2, W3 = torch.randn(8, 64) / 8 ** 0.5, torch.randn(64, 32) / 8, torch.randn(64, 64) / 8
UA, UB = torch.randn(8, 10), torch.randn(8, 5)

def make(n, task):
    z = torch.randn(n, 8)                                    # hidden factors shared by both tasks
    x = torch.tanh(2 * torch.tanh(z @ W1) @ W3) @ W2 + 0.05 * torch.randn(n, 32)
    return x, (z @ (UA if task == "A" else UB)).argmax(1)

def backbone():
    return nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())

def train(model, x, y, steps, lr=1e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()

def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()

xa, ya = make(20000, "A")
pretrained = nn.Sequential(backbone(), nn.Linear(64, 10))
train(pretrained, xa, ya, 2000)
print(f"task A accuracy after pretraining: {accuracy(pretrained, *make(2000, 'A')):.3f}")
xb_test, yb_test = make(4000, "B")

def run(strategy, xb, yb):
    torch.manual_seed(1)
    bb = backbone() if strategy == "scratch" else copy.deepcopy(pretrained[0])
    model = nn.Sequential(bb, nn.Linear(64, 5))
    if strategy in ("linear probe", "LP-FT"):
        for p in bb.parameters():
            p.requires_grad_(False)
    if strategy == "LP-FT":
        train(model, xb, yb, 200)                            # stage 1: probe
        for p in bb.parameters():
            p.requires_grad_(True)
        train(model, xb, yb, 200, lr=2e-4)                   # stage 2: gentle full fine-tuning
    else:
        train(model, xb, yb, 400)
    return accuracy(model, xb_test, yb_test)

results = {s: [] for s in ["scratch", "linear probe", "full fine-tune", "LP-FT"]}
for seed in range(3):
    torch.manual_seed(100 + seed)
    xb, yb = make(40, "B")
    for s in results:
        results[s].append(run(s, xb, yb))
for s, accs in results.items():
    print(f"{s:15s} task-B accuracy {sum(accs) / 3:.3f}   (per draw: {[round(a, 3) for a in accs]})")
```

What you should see: pretraining reaches `0.869` on task A. On task B with 40 labels, averaged over three label draws: training from scratch `0.661`, linear probe `0.599`, full fine-tuning `0.682`, LP-FT `0.644`. Full fine-tuning wins, but by only two points over scratch, and the per-draw numbers (e.g. scratch `[0.686, 0.632, 0.666]`) vary by five points between draws. The linear probe loses because task B needs directions of the latent space that task A's 10-way classifier did not need to keep linearly accessible; LP-FT's short, gentle second stage does not move far enough from the probe solution here. Which strategy wins depends on how related the tasks are and on the label budget — measure, with several draws, rather than assume.

!!! warning "Pitfalls"
    * **Fine-tuning with a high learning rate destroys pretrained features** in the first few hundred steps ("catastrophic forgetting"), before the new head has learned anything. Use a smaller LR than for training from scratch, warm-up, or LP-FT.
    * **Freezing only via `torch.no_grad()` in `forward`** works for compute but hides intent and breaks if someone later wants to fine-tune; prefer `requires_grad_(False)` plus an explicit parameter filter.
    * **Report variance over label draws.** With 40 labels, the choice of *which* 40 moves accuracy by several points; one draw can reverse a ranking.

---

## 21.8 LoRA from scratch

Fine-tuning a large model updates every weight and stores a full copy per task. **LoRA** (low-rank adaptation; Hu et al. 2022) freezes the pretrained weight $W_0\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$ and learns a low-rank update:
$$
W=W_0+\Delta W,\qquad \Delta W=\frac{\alpha}{r}\,BA,\qquad B\in\mathbb{R}^{d_{\text{out}}\times r},\ A\in\mathbb{R}^{r\times d_{\text{in}}},\ r\ll\min(d_{\text{in}},d_{\text{out}}).
$$
* **Parameter count** per adapted matrix: $r(d_{\text{in}}+d_{\text{out}})$ instead of $d_{\text{in}}d_{\text{out}}$ — for a $4096\times4096$ projection with $r=8$, 65,536 instead of 16.8 million (0.4%).
* **Initialisation**: $A$ random (Kaiming/Gaussian), $B=0$, so $\Delta W=0$ and the adapted model starts *exactly* at the pretrained one.
* **Scaling** $\alpha/r$ keeps the update's magnitude roughly independent of the rank, so changing $r$ does not require retuning the learning rate (rsLoRA argues for $\alpha/\sqrt r$ at large ranks).
* **Merging**: after training, $W\leftarrow W_0+\frac{\alpha}{r}BA$ gives a plain linear layer with **zero inference overhead**; unmerging subtracts it again, so many adapters can share one base model.
* **Why low rank works**: fine-tuning updates of large pretrained models have low "intrinsic dimension" (Aghajanyan et al. 2021).

We implement LoRA two ways: as a wrapper module around `nn.Linear`, and as a **parametrization** ([Chapter 7](07-nn-module.md)) that works for any weight (convolutions included). Then we inject it into a model by name, merge it, and save an adapter-only checkpoint.

```python
import math
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

torch.manual_seed(0)

class LoRALinear(nn.Module):
    """y = x W0^T + b + (alpha / r) * x A^T B^T, with W0 and b frozen."""
    def __init__(self, base: nn.Linear, r=4, alpha=8.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        self.merged = False
    def forward(self, x):
        out = self.base(x)
        if not self.merged:
            out = out + self.scale * (x @ self.lora_A.T) @ self.lora_B.T   # never form the d_out x d_in matrix
        return out
    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.scale * self.lora_B @ self.lora_A
            self.merged = True
    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.scale * self.lora_B @ self.lora_A
            self.merged = False

def inject_lora(model, target_names, r=4, alpha=8.0):
    """Replace every nn.Linear whose qualified name ends with one of target_names."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in target_names):
                setattr(module, child_name, LoRALinear(child, r, alpha))
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad_(False)
    return model

model = nn.Sequential()
model.add_module("encoder", nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()))
model.add_module("classifier", nn.Linear(256, 10))
x = torch.randn(5, 64)
y_before = model(x)
inject_lora(model, ["encoder.0", "encoder.2"], r=4)
print(model.encoder)
print("output unchanged at initialisation:", torch.allclose(model(x), y_before))
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"trainable {trainable} of {total} parameters ({100 * trainable / total:.2f}%)")

# train the adapters briefly on a random target, then merge and compare
opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
target = torch.randn(5, 10)
for _ in range(50):
    loss = (model(x) - target).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
y_adapted = model(x).detach()
for m in model.modules():
    if isinstance(m, LoRALinear):
        m.merge()
print("merged output equals adapted output:", torch.allclose(model(x), y_adapted, atol=1e-5))
for m in model.modules():
    if isinstance(m, LoRALinear):
        m.unmerge()
print("unmerge restores the adapted (unmerged) model:", torch.allclose(model(x), y_adapted, atol=1e-5))
print("rank of the learned update B@A:", torch.linalg.matrix_rank(model.encoder[0].lora_B @ model.encoder[0].lora_A).item())

# adapter-only checkpoint: a few kilobytes instead of the full model
adapter_state = {k: v for k, v in model.state_dict().items() if "lora_" in k}
print("adapter checkpoint keys:", list(adapter_state), " numel:", sum(v.numel() for v in adapter_state.values()))

# the same idea as a parametrization: works for any weight tensor, e.g. a convolution
class LoRAParametrization(nn.Module):
    def __init__(self, weight, r=2, alpha=4.0):
        super().__init__()
        fan_in = weight[0].numel()
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, fan_in) / math.sqrt(fan_in))
        self.B = nn.Parameter(torch.zeros(weight.shape[0], r))
    def forward(self, W):
        return W + self.scale * (self.B @ self.A).view_as(W)

conv = nn.Conv2d(3, 8, 3)
parametrize.register_parametrization(conv, "weight", LoRAParametrization(conv.weight))
conv.parametrizations.weight.original.requires_grad_(False)
print("conv parameters:", [(n, tuple(p.shape), p.requires_grad) for n, p in conv.named_parameters()])
```

What you should see: the wrapped `encoder` shows two `LoRALinear` modules; the output is unchanged at initialisation (`True`) because $B=0$. Only 3,328 of 88,330 parameters (3.77%) are trainable: $4\cdot(64+256)+4\cdot(256+256)=1280+2048$. After 50 steps, merging gives the same outputs as the unmerged adapted model, unmerging restores it, and the learned update $BA$ has rank exactly `4`. The adapter-only checkpoint holds four tensors with 3,328 numbers. For the convolution, the parametrization keeps the original weight frozen (`requires_grad False`) and adds trainable factors `A` of shape `(2, 27)` and `B` of shape `(8, 2)` — LoRA for any layer type, without writing a new module.

!!! warning "Pitfalls"
    * **Initialise $B=0$ (not $A$).** With $A=0$ and $B=0$ both gradients vanish ($\partial/\partial A\propto B^\top$, $\partial/\partial B\propto A$); with only $B=0$ the first step moves $B$ and training starts.
    * **Never materialise $BA$ in the forward pass** of a large layer during training; compute `(x @ A.T) @ B.T`, which costs $O(r(d_{\text{in}}+d_{\text{out}}))$ per token.
    * **Merging is not exact in low precision.** Adding a small update to bf16/fp16 or quantized weights rounds it; merge in fp32 and re-quantize, or keep adapters unmerged.
    * **Dropout, weight decay and LR for adapters** are separate hyper-parameters; LoRA usually needs a *higher* learning rate than full fine-tuning (e.g. $10^{-4}$–$10^{-3}$ for LLMs).
    * **`requires_grad_(False)` on the base before building the optimizer**; otherwise the optimizer holds (and, with weight decay, may move) all base weights.

---

## 21.9 The parameter-efficient fine-tuning (PEFT) zoo

LoRA is one member of a family. All of them freeze the pretrained weights and train a small number of new or selected parameters:

| Method | Trainable parameters | Mechanism |
|---|---|---|
| **Adapters** (Houlsby et al. 2019) | small bottleneck MLPs inserted after sublayers | $\mathbf{h}\leftarrow\mathbf{h}+W_{\text{up}}\,\sigma(W_{\text{down}}\mathbf{h})$, $W_{\text{up}}=0$ at init |
| **BitFit** (Ben Zaken et al. 2022) | bias vectors only | shifts pre-activations |
| **(IA)³** (Liu et al. 2022) | per-channel scaling vectors | $\mathbf{h}\leftarrow\boldsymbol\ell\odot\mathbf{h}$, $\boldsymbol\ell=\mathbf{1}$ at init |
| **Prompt / prefix tuning** (Lester et al. 2021; Li & Liang 2021) | learned input embeddings (or per-layer key/value prefixes) | the frozen transformer attends to trainable "virtual tokens" |
| **LoRA** | low-rank factors per weight | $W_0+\frac{\alpha}{r}BA$ |
| **DoRA** (Liu et al. 2024) | LoRA + per-column magnitude | decomposes $W$ into magnitude and direction, applies LoRA to the direction |
| **QLoRA** (Dettmers et al. 2023) | LoRA factors | base weights stored in 4-bit (NF4), dequantized on the fly; adapters in bf16 |

The next block implements adapters, BitFit, (IA)³ and LoRA on the transfer problem of Section 21.7, plus a **QLoRA-style** variant in which the frozen base weights are fake-quantized to 4 bits per output channel. We compare test accuracy and trainable parameters, averaged over three draws of the 40 labels.

```python
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
W1, W2, W3 = torch.randn(8, 64) / 8 ** 0.5, torch.randn(64, 32) / 8, torch.randn(64, 64) / 8
UA, UB = torch.randn(8, 10), torch.randn(8, 5)

def make(n, task):
    z = torch.randn(n, 8)
    x = torch.tanh(2 * torch.tanh(z @ W1) @ W3) @ W2 + 0.05 * torch.randn(n, 32)
    return x, (z @ (UA if task == "A" else UB)).argmax(1)

def backbone():
    return nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())

def train(model, x, y, steps=400, lr=1e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()

xa, ya = make(20000, "A")
pretrained = nn.Sequential(backbone(), nn.Linear(64, 10))
train(pretrained, xa, ya, 2000)
xb_test, yb_test = make(4000, "B")

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

class Adapter(nn.Module):                      # residual bottleneck after a layer
    def __init__(self, layer, d, bottleneck=8):
        super().__init__()
        self.layer, self.down, self.up = layer, nn.Linear(d, bottleneck), nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)
    def forward(self, x):
        h = self.layer(x)
        return h + self.up(F.relu(self.down(h)))

class IA3(nn.Module):                          # learned per-feature rescaling
    def __init__(self, layer, d):
        super().__init__()
        self.layer, self.scale = layer, nn.Parameter(torch.ones(d))
    def forward(self, x):
        return self.layer(x) * self.scale

@torch.no_grad()
def fake_quantize_4bit(linear):                # symmetric per-output-channel int4, stored back as float
    w = linear.weight
    step = w.abs().amax(1, keepdim=True) / 7
    linear.weight.copy_((w / step).round().clamp(-8, 7) * step)

def build(method):
    bb = copy.deepcopy(pretrained[0])
    if method != "full fine-tune":
        for p in bb.parameters():
            p.requires_grad_(False)
    linears = [0, 2, 4]
    if method in ("LoRA r=4", "QLoRA-style r=4"):
        for i in linears:
            if method.startswith("QLoRA"):
                fake_quantize_4bit(bb[i])
            bb[i] = LoRALinear(bb[i])
    elif method == "adapters":
        for i, d in zip(linears, [128, 128, 64]):
            bb[i] = Adapter(bb[i], d)
    elif method == "BitFit":
        for i in linears:
            bb[i].bias.requires_grad_(True)
    elif method == "(IA)3":
        for i, d in zip(linears, [128, 128, 64]):
            bb[i] = IA3(bb[i], d)
    return nn.Sequential(bb, nn.Linear(64, 5))

methods = ["linear probe", "BitFit", "(IA)3", "adapters", "LoRA r=4", "QLoRA-style r=4", "full fine-tune"]
scores = {m: [] for m in methods}
n_params = {}
for seed in range(3):
    torch.manual_seed(100 + seed)
    xb, yb = make(40, "B")
    for m in methods:
        torch.manual_seed(seed)
        model = build(m)
        n_params[m] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        train(model, xb, yb)
        with torch.no_grad():
            scores[m].append((model(xb_test).argmax(1) == yb_test).float().mean().item())
for m in methods:
    print(f"{m:16s} accuracy {sum(scores[m]) / 3:.3f}   trainable params {n_params[m]:6d}")
```

What you should see: averaged over three label draws: linear probe `0.597` (325 trainable parameters), BitFit `0.604` (645), (IA)³ `0.601` (645), adapters `0.634` (5,789), LoRA `0.643` (2,757), QLoRA-style LoRA on a 4-bit base `0.642` (2,757) and full fine-tuning `0.668` (29,317). The methods that can change the *features* through a low-rank or bottleneck path (adapters, LoRA) recover most of the gap between probing and full fine-tuning with about a tenth of the parameters; methods that only shift or rescale existing features (BitFit, (IA)³) barely beat the probe on this task. Fake-quantizing the frozen base to 4 bits per output channel costs nothing measurable here — the low-rank update can compensate for the quantization error, which is the premise of QLoRA.

**Prompt tuning** needs a transformer. With a frozen encoder ([Chapter 15](15-attention-transformers.md)), we prepend $P$ trainable vectors to the token embeddings; only those vectors (and a head) are trained. The mechanics in a few lines:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

class PromptTuned(nn.Module):
    def __init__(self, encoder, d_model, n_prompts=4, n_classes=3):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.prompts = nn.Parameter(0.02 * torch.randn(1, n_prompts, d_model))
        self.head = nn.Linear(d_model, n_classes)
    def forward(self, tokens):                          # tokens: (batch, seq, d_model) embeddings
        x = torch.cat([self.prompts.expand(tokens.size(0), -1, -1), tokens], dim=1)
        return self.head(self.encoder(x)[:, 0])        # read out at the first prompt position

layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
model = PromptTuned(encoder, 32)
out = model(torch.randn(8, 10, 32))
print("output:", tuple(out.shape))
print("trainable:", [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad])
print("frozen encoder parameters:", sum(p.numel() for p in model.encoder.parameters()))
out.sum().backward()
print("gradient reaches prompts:", model.prompts.grad.abs().sum().item() > 0,
      "| encoder weights have no grad:", model.encoder.layers[0].linear1.weight.grad is None)
```

What you should see: the output has shape `(8, 3)`; the only trainable tensors are the 4 prompt vectors (`128` numbers) and the head (`96 + 3`), while the 17,088 encoder parameters are frozen. After `backward()` the gradient reaches the prompts through the frozen attention layers, and the encoder weights have no gradient (`None`).

With the Hugging Face `peft` library the same LoRA injection is a configuration object; the concepts map one to one onto our code (`r`, `lora_alpha`, `target_modules`, `merge_and_unload`):

```python
# no-check  (requires the transformers and peft packages and a downloaded model)
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("gpt2")
config = LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"], lora_dropout=0.05, task_type="CAUSAL_LM")
model = get_peft_model(model, config)
model.print_trainable_parameters()       # roughly 0.24% of GPT-2's parameters
# ... train ...
model = model.merge_and_unload()         # fold B@A into the weights, as in our LoRALinear.merge()
```

!!! warning "Pitfalls"
    * **Which modules to adapt matters more than the rank.** For transformers, adapting all linear layers (attention and MLP) usually beats a high rank on the query/value projections only.
    * **Zero-initialise the last layer of adapters** (`up`) and initialise (IA)³ scales to 1; otherwise the model no longer starts at the pretrained function.
    * **Quantized bases change the starting point.** QLoRA's 4-bit NF4 format is designed to keep the quantization error small; naive per-tensor int4 can damage the base model before training starts.
    * **Counting trainable parameters is not counting memory**: activations and optimizer states for the (frozen) base still dominate memory unless you also use activation checkpointing ([Chapter 23](23-performance.md)).

---

## 21.10 Science angle: pretrain on simulation, adapt to experiment

A recurring situation in the physical sciences: **simulations are cheap and labelled, experiments are expensive and few**, and the two differ by a *domain shift* (instrument response, background, lineshape, noise). The recipe: pretrain on many simulated examples, then adapt to a handful of labelled experimental ones — exactly the transfer setting of this chapter.

Our toy version uses 1-D spectra of 64 channels containing 1–3 peaks, and the task is to **count the peaks**. The simulator produces narrow Lorentzian peaks on a flat background with little noise. The "experiment" has broader **Gaussian** peaks, a sloped background and twice the noise, and we have only **30 labelled experimental spectra**. We compare training from scratch on those 30, training only the head of the pretrained model, full fine-tuning, and LoRA on **every** layer (convolutions included) via the parametrization of Section 21.8. Results are averaged over three draws of the 30 labels.

```python
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize

torch.manual_seed(0)
torch.set_num_threads(1)
grid = torch.linspace(0, 1, 64)

def spectra(n, domain="sim"):
    k = torch.randint(1, 4, (n,))                                   # number of peaks: 1, 2 or 3
    pos, amp = 0.1 + 0.8 * torch.rand(n, 3), 0.5 + 0.5 * torch.rand(n, 3)
    present = (torch.arange(3)[None] < k[:, None]).float()
    d = grid[None, None] - pos[..., None]
    if domain == "sim":                                             # narrow Lorentzians, flat background
        w = 0.02 + 0.02 * torch.rand(n, 3, 1)
        shape, background, noise = w ** 2 / (d ** 2 + w ** 2), 0.1 * torch.rand(n, 1), 0.03
    else:                                                           # broader Gaussians, sloped background
        w = 0.03 + 0.02 * torch.rand(n, 3, 1)
        shape = torch.exp(-d ** 2 / (2 * w ** 2))
        background, noise = 0.2 * torch.rand(n, 1) + 0.3 * torch.rand(n, 1) * grid[None], 0.06
    s = (amp[..., None] * present[..., None] * shape).sum(1) + background + noise * torch.randn(n, 64)
    return s.unsqueeze(1), k - 1

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveMaxPool1d(8), nn.Flatten(),
            nn.Linear(256, 64), nn.ReLU())
        self.head = nn.Linear(64, 3)
    def forward(self, x):
        return self.head(self.features(x))

def train(model, x, y, steps, lr=1e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()

def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()

class LoRAParametrization(nn.Module):
    def __init__(self, weight, r=4, alpha=8.0):
        super().__init__()
        fan_in = weight[0].numel()
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, fan_in) / math.sqrt(fan_in))
        self.B = nn.Parameter(torch.zeros(weight.shape[0], r))
    def forward(self, W):
        return W + self.scale * (self.B @ self.A).view_as(W)

x_sim, y_sim = spectra(20000)
pretrained = Net()
train(pretrained, x_sim, y_sim, 1500)
x_exp_test, y_exp_test = spectra(2000, "exp")
print(f"pretrained model: simulation accuracy {accuracy(pretrained, *spectra(2000)):.3f}, "
      f"experiment accuracy without adaptation {accuracy(pretrained, x_exp_test, y_exp_test):.3f}")

def adapt(method, x, y, seed):
    torch.manual_seed(seed)
    model = Net() if method == "scratch" else copy.deepcopy(pretrained)
    if method in ("head only", "LoRA (all layers)"):
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.head.parameters():
            p.requires_grad_(True)
    if method == "LoRA (all layers)":
        for m in model.features:
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                parametrize.register_parametrization(m, "weight", LoRAParametrization(m.weight))
    train(model, x, y, 300)
    return accuracy(model, x_exp_test, y_exp_test), sum(p.numel() for p in model.parameters() if p.requires_grad)

methods = ["scratch", "head only", "full fine-tune", "LoRA (all layers)"]
scores, sizes = {m: [] for m in methods}, {}
for seed in range(3):
    torch.manual_seed(100 + seed)
    x_exp, y_exp = spectra(30, "exp")                               # only 30 labelled experimental spectra
    for m in methods:
        acc, sizes[m] = adapt(m, x_exp, y_exp, seed)
        scores[m].append(acc)
for m in methods:
    print(f"{m:18s} accuracy {sum(scores[m]) / 3:.3f}  {[round(a, 3) for a in scores[m]]}   trainable {sizes[m]}")
```

What you should see: the pretrained model is `0.953` accurate on simulated spectra but only `0.412` on the experimental domain (chance is 0.33): the domain shift breaks it. With 30 experimental labels, training from scratch gives `0.592`, retraining only the head `0.682`, full fine-tuning `0.835`, and LoRA on all layers `0.831` with 2,775 trainable parameters instead of 24,483. Because the lineshape changed, the *convolutional* features must adapt — head-only training cannot do that, while LoRA on every layer matches full fine-tuning (and an earlier variant with LoRA only on the last linear layer, in our tests, did no better than head-only training).

!!! warning "Pitfalls in sim-to-real transfer"
    * **Validate on real experimental data**, never only on held-out simulations: the pretrained model scored well on simulations and near chance on the "experiment".
    * **Make the simulator diverse** (domain randomisation over lineshapes, backgrounds, noise models); the narrower the simulator, the more labelled experimental data adaptation needs.
    * **Beware label shift**: if experiments contain classes or regimes the simulator never produced, no fine-tuning strategy recovers them from a handful of labels.

---
## 21.11 Worked examples

### Worked example 21.1 — Diagnosing representation collapse from embedding statistics

Collapse comes in two forms: **complete collapse** (all embeddings identical) and **dimensional collapse** (embeddings vary only within a low-dimensional subspace; Jing et al. 2022). Losses do not reveal either reliably, but four statistics of a batch of embeddings do. We compute them for a healthy embedding, a completely collapsed one and a dimensionally collapsed one (rank 3 out of 64).

1. Mean per-dimension standard deviation of the $\ell_2$-normalised embeddings (healthy $\approx1/\sqrt d$).
2. The singular-value spectrum of the centred embedding matrix.
3. The **effective rank** $\exp\big(-\sum_ip_i\log p_i\big)$ with $p_i=\sigma_i/\sum_j\sigma_j$ (Roy & Vetterli 2007).
4. The uniformity $\log\mathbb{E}\,e^{-2\|\mathbf{z}-\mathbf{z}'\|^2}$ on the sphere (lower is more uniform).

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
n, d = 1024, 64
cases = {
    "healthy": torch.randn(n, d),
    "complete collapse": torch.ones(n, d) + 1e-3 * torch.randn(n, d),
    "dimensional collapse": torch.randn(n, 3) @ torch.randn(3, d) + 1e-3 * torch.randn(n, d),
}

def diagnostics(z):
    zn = F.normalize(z, dim=1)
    std = zn.std(0).mean().item()
    sv = torch.linalg.svdvals(z - z.mean(0))
    p = sv / sv.sum()
    eff_rank = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    top3_share = (sv[:3].pow(2).sum() / sv.pow(2).sum()).item()
    uniformity = torch.log(torch.exp(-2 * torch.pdist(zn).pow(2)).mean()).item()
    return std, eff_rank, top3_share, uniformity

print(f"reference: 1/sqrt(d) = {1 / d ** 0.5:.4f}")
for name, z in cases.items():
    std, er, top3, uni = diagnostics(z)
    print(f"{name:21s} std {std:.4f}   effective rank {er:6.2f}   variance in top-3 directions {top3:.3f}   uniformity {uni:+.3f}")
```

What you should see: $1/\sqrt{d}=0.1250$. Healthy: std `0.1250`, effective rank `63.50`, `0.070` of the variance in the top three directions, uniformity `-3.876`. Complete collapse: std `0.0001`, effective rank `63.47`, `0.071`, uniformity `-0.000`. Dimensional collapse: std `0.1144`, effective rank `3.05`, `1.000` of the variance in three directions, uniformity `-2.053`.

The two kinds of collapse fool different statistics. The completely collapsed embedding has a vanishing normalised standard deviation (`0.0001`) and uniformity `0`, but its *centred* effective rank is `63.47`, as high as the healthy one, because what remains after removing the common vector is tiny isotropic noise. The dimensionally collapsed embedding looks healthy by standard deviation (`0.1144` vs `0.1250`) but has effective rank `3.05` with all its variance in three directions. No single number suffices: log the scale (standard deviation), the spectrum (effective rank) and uniformity of a fixed evaluation batch during every SSL run.

### Worked example 21.2 — One base model, many adapters

Because LoRA leaves the base weights untouched, one frozen model can serve many tasks: load a small adapter per task, switch between them, or even mix adapters **within one batch** by gathering per-sample $A,B$ factors (the idea behind multi-tenant LoRA serving systems). We pretrain a backbone on one task, train two LoRA adapters for two different downstream tasks, save each adapter alone, and check that (1) switching adapters reproduces each task's accuracy and (2) a mixed batch computed in one pass matches the per-adapter outputs.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
W = torch.randn(8, 32) / 8 ** 0.5
U = {"A": torch.randn(8, 6), "B": torch.randn(8, 4), "C": torch.randn(8, 4)}

def make(n, task):
    z = torch.randn(n, 8)
    return torch.tanh(z @ W) + 0.05 * torch.randn(n, 32), (z @ U[task]).argmax(1)

class MultiLoRALinear(nn.Module):
    """A frozen linear layer with a dictionary of LoRA adapters."""
    def __init__(self, base, r=4, alpha=8.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in base.parameters():
            p.requires_grad_(False)
        self.A, self.B = nn.ParameterDict(), nn.ParameterDict()
        self.active = None
    def add_adapter(self, name):
        self.A[name] = nn.Parameter(torch.randn(self.r, self.base.in_features) / math.sqrt(self.base.in_features))
        self.B[name] = nn.Parameter(torch.zeros(self.base.out_features, self.r))
    def forward(self, x, adapter_ids=None):
        out = self.base(x)
        if adapter_ids is not None:                                  # per-sample adapters in one batch
            names = list(self.A.keys())
            A = torch.stack([self.A[k] for k in names])[adapter_ids]   # (n, r, d_in)
            B = torch.stack([self.B[k] for k in names])[adapter_ids]   # (n, d_out, r)
            return out + self.scale * torch.einsum("nor,nr->no", B, torch.einsum("nri,ni->nr", A, x))
        if self.active is not None:
            out = out + self.scale * (x @ self.A[self.active].T) @ self.B[self.active].T
        return out

body = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
pre_head = nn.Linear(64, 6)
opt = torch.optim.Adam(list(body.parameters()) + list(pre_head.parameters()), lr=1e-3)
xa, ya = make(10000, "A")
for _ in range(1500):
    i = torch.randint(0, 10000, (128,))
    loss = F.cross_entropy(pre_head(body(xa[i])), ya[i])
    opt.zero_grad(); loss.backward(); opt.step()

lora1, lora2 = MultiLoRALinear(body[0]), MultiLoRALinear(body[2])
heads = nn.ModuleDict({"B": nn.Linear(64, 4), "C": nn.Linear(64, 4)})

def forward(x, task=None, ids=None):
    h = F.relu(lora1(x, ids))
    return F.relu(lora2(h, ids))

for task in ["B", "C"]:
    lora1.add_adapter(task); lora2.add_adapter(task)
    lora1.active = lora2.active = task
    params = [lora1.A[task], lora1.B[task], lora2.A[task], lora2.B[task], *heads[task].parameters()]
    opt = torch.optim.Adam(params, lr=3e-3)
    x, y = make(300, task)
    for _ in range(400):
        i = torch.randint(0, 300, (64,))
        loss = F.cross_entropy(heads[task](forward(x[i])), y[i])
        opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    for task in ["B", "C"]:
        lora1.active = lora2.active = task
        xt, yt = make(3000, task)
        print(f"task {task}: accuracy with its own adapter {(heads[task](forward(xt)).argmax(1) == yt).float().mean():.3f}")
    lora1.active = lora2.active = None
    xt, yt = make(3000, "B")
    print(f"task B head on the base model without adapter: {(heads['B'](forward(xt)).argmax(1) == yt).float().mean():.3f}")
    # mixed batch: samples 0-3 use adapter B (id 0), samples 4-7 use adapter C (id 1)
    x = torch.randn(8, 32)
    ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    mixed = forward(x, ids=ids)
    lora1.active = lora2.active = "B"; ref_b = forward(x[:4])
    lora1.active = lora2.active = "C"; ref_c = forward(x[4:])
    print("mixed batch matches per-adapter outputs:", torch.allclose(mixed, torch.cat([ref_b, ref_c]), atol=1e-5))

def adapter_state(task):                                        # only this task's factors and head
    state = {f"layer1.{n}.{task}": getattr(lora1, n)[task] for n in ("A", "B")}
    state.update({f"layer2.{n}.{task}": getattr(lora2, n)[task] for n in ("A", "B")})
    state.update({f"head.{k}": v for k, v in heads[task].state_dict().items()})
    return {k: v.detach().clone() for k, v in state.items()}

saved = adapter_state("B")
print("adapter B checkpoint:", sum(v.numel() for v in saved.values()), "numbers vs frozen base",
      sum(p.numel() for p in body.parameters()))
```

What you should see: each adapter solves its own task (`0.886` on B, `0.905` on C), while task B's head on the base model without its adapter gets only `0.502`: the adapters carry real task-specific changes. A mixed batch with per-sample adapter indices reproduces the per-adapter outputs exactly (`True`), and the checkpoint for adapter B (both layers' factors plus its head) holds 1,156 numbers against 6,272 in the frozen base it plugs into.

### Worked example 21.3 — Catastrophic forgetting: full fine-tuning versus LoRA

After adapting a model to a new task, can it still do the old one? With full fine-tuning the shared weights move and the old task degrades; with LoRA we can **unload** the adapter and recover the original model exactly. We pretrain on task A, adapt to task B with each method, and then measure task-A accuracy with the *original* task-A head.

```python
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
W = torch.randn(8, 32) / 8 ** 0.5
UA, UB = torch.randn(8, 6), torch.randn(8, 4)

def make(n, U):
    z = torch.randn(n, 8)
    return torch.tanh(z @ W) + 0.05 * torch.randn(n, 32), (z @ U).argmax(1)

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8.0):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / r, True
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        out = self.base(x)
        return out + self.scale * (x @ self.A.T) @ self.B.T if self.enabled else out

def fit(params, model_fn, x, y, steps, lr):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(x), (128,))
        loss = F.cross_entropy(model_fn(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()

body = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
head_A = nn.Linear(64, 6)
xa, ya = make(10000, UA)
fit(list(body.parameters()) + list(head_A.parameters()), lambda x: head_A(body(x)), xa, ya, 1500, 1e-3)
xa_t, ya_t = make(3000, UA)
xb, yb = make(2000, UB)
xb_t, yb_t = make(3000, UB)
acc = lambda f, x, y: (f(x).argmax(1) == y).float().mean().item()
with torch.no_grad():
    print(f"after pretraining: task A {acc(lambda x: head_A(body(x)), xa_t, ya_t):.3f}")

# (1) full fine-tuning on task B
full = copy.deepcopy(body)
head_B1 = nn.Linear(64, 4)
fit(list(full.parameters()) + list(head_B1.parameters()), lambda x: head_B1(full(x)), xb, yb, 1500, 1e-3)
with torch.no_grad():
    print(f"full fine-tune: task B {acc(lambda x: head_B1(full(x)), xb_t, yb_t):.3f}   "
          f"task A with old head {acc(lambda x: head_A(full(x)), xa_t, ya_t):.3f}")

# (2) LoRA on task B, base frozen
lora = copy.deepcopy(body)
for p in lora.parameters():
    p.requires_grad_(False)
lora[0], lora[2] = LoRALinear(lora[0]), LoRALinear(lora[2])
head_B2 = nn.Linear(64, 4)
fit([p for p in lora.parameters() if p.requires_grad] + list(head_B2.parameters()),
    lambda x: head_B2(lora(x)), xb, yb, 1500, 3e-3)
with torch.no_grad():
    b_acc = acc(lambda x: head_B2(lora(x)), xb_t, yb_t)
    a_with = acc(lambda x: head_A(lora(x)), xa_t, ya_t)
    lora[0].enabled = lora[2].enabled = False
    a_without = acc(lambda x: head_A(lora(x)), xa_t, ya_t)
print(f"LoRA          : task B {b_acc:.3f}   task A with adapter on {a_with:.3f}   adapter off {a_without:.3f}")
```

What you should see: after pretraining, task A is `0.927` accurate. Full fine-tuning on task B reaches `0.935` on B, but task A with the old head collapses to `0.567`: the shared features moved. LoRA reaches `0.929` on B; with the adapter switched on, task A also degrades (`0.494`) — the adapted features no longer suit the old head — but switching the adapter off restores task A exactly (`0.927`). Forgetting is avoided not because LoRA changes the features less, but because the change is *removable*.

---

## 21.12 Exercises with full solutions

**Exercise 21.1 (★).** For a batch of $N=3$ samples, write the NT-Xent target vector and explain each entry. What would go wrong with `target = torch.arange(6)`?

<details markdown="1"><summary>Solution</summary>

Rows $0,1,2$ are the first views and rows $3,4,5$ the second; the partner of row $i$ is $i+3$ for $i<3$ and $i-3$ otherwise.

```python
import torch
import torch.nn.functional as F

n = 3
target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
print("target:", target.tolist())
sim = torch.randn(2 * n, 2 * n).fill_diagonal_(float("-inf"))
print("loss with correct targets :", F.cross_entropy(sim, target).item())
print("loss with arange(2N)      :", F.cross_entropy(sim, torch.arange(2 * n)).item())
```

The correct targets are `[3, 4, 5, 0, 1, 2]`. With `arange(6)` each row's target is its own (masked) diagonal entry, whose logit is $-\infty$: the loss is `inf` and gradients are NaN. Printed: `target: [3, 4, 5, 0, 1, 2]`, a finite loss `2.112234` with correct targets and `inf` with `arange(2N)`.

</details>

**Exercise 21.2 (★).** Count LoRA parameters for adapting the four attention projections ($q,k,v,o$, each $4096\times4096$) in all 32 layers of a 7-billion-parameter transformer with $r=8$, and compare with the base model.

<details markdown="1"><summary>Solution</summary>

```python
d, layers, r, base = 4096, 32, 8, 7e9
per_matrix = r * (d + d)
total = per_matrix * 4 * layers
print(f"per matrix: {per_matrix:,}   total: {total:,}   fraction of base: {100 * total / base:.3f}%")
print(f"adapter size in bf16: {total * 2 / 2**20:.1f} MiB  vs base in bf16: {base * 2 / 2**30:.1f} GiB")
```

Each matrix needs $r(d_{\text{in}}+d_{\text{out}})=65{,}536$ parameters, so the whole adapter has about 8.4 million (0.12% of the base), a 16 MiB file instead of 13 GiB. Optimizer states (two Adam moments) exist only for these. Printed: `per matrix: 65,536   total: 8,388,608   fraction of base: 0.120%` and `adapter size in bf16: 16.0 MiB  vs base in bf16: 13.0 GiB`.

</details>

**Exercise 21.3 (★).** Implement a batched **random resized crop** with `affine_grid`: choose a scale $s\in[0.5,1]$ and a centre so that the crop stays inside the image, then resample to the original size. Verify on an image whose pixel value equals its column index that a crop with $s=0.5$ centred on the image maps columns $4..11$ of a $16$-wide image onto the full width.

<details markdown="1"><summary>Solution</summary>

In normalised coordinates, a crop of relative size $s$ centred at $(c_x,c_y)$ is the affine map $\theta=\begin{bmatrix}s&0&c_x\\0&s&c_y\end{bmatrix}$; to stay inside, $|c|\le1-s$.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)

def random_resized_crop(x, smin=0.5, smax=1.0):
    n = x.size(0)
    s = smin + (smax - smin) * torch.rand(n)
    c = (2 * torch.rand(n, 2) - 1) * (1 - s)[:, None]
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = s
    theta[:, :, 2] = c
    return F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)

cols = torch.arange(16.0).repeat(16, 1)[None, None]           # pixel value = column index
theta = torch.tensor([[[0.5, 0, 0], [0, 0.5, 0]]])
crop = F.grid_sample(cols, F.affine_grid(theta, [1, 1, 16, 16], align_corners=False), align_corners=False)
print("first row after centred 0.5 crop:", crop[0, 0, 0].numpy().round(2))
print("random crops:", tuple(random_resized_crop(torch.rand(4, 1, 16, 16)).shape))
```

The output row runs from about $3.75$ to $11.25$ in steps of $0.5$: the central half of the image (columns 4–11, plus interpolation at the edges) stretched over 16 pixels. Printed: `[3.75 4.25 ... 10.75 11.25]` and a random-crop batch of shape `(4, 1, 16, 16)`.

</details>

**Exercise 21.4 (★).** Implement a **temperature-weighted $k$-NN** classifier (each neighbour votes with weight $e^{\mathrm{sim}/\tau}$, as in Wu et al. 2018) and compare it with majority voting on synthetic clustered embeddings with overlapping clusters.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
centres = F.normalize(torch.randn(5, 16), dim=1)
def sample(n):
    y = torch.randint(0, 5, (n,))
    return F.normalize(centres[y] + 0.35 * torch.randn(n, 16), dim=1), y

(z_tr, y_tr), (z_te, y_te) = sample(2000), sample(2000)
sim = z_te @ z_tr.T
top_sim, top_idx = sim.topk(20, dim=1)
majority = y_tr[top_idx].mode(1).values
weights = torch.exp(top_sim / 0.07)
votes = torch.zeros(len(z_te), 5).scatter_add_(1, y_tr[top_idx], weights)
print(f"majority vote accuracy  {(majority == y_te).float().mean():.3f}")
print(f"weighted vote accuracy  {(votes.argmax(1) == y_te).float().mean():.3f}")
```

`scatter_add_` accumulates each neighbour's weight into the column of its label. Here the plain majority vote is slightly *better* (`0.924` vs `0.914`): with $\tau=0.07$ the weights are so sharp that the single nearest neighbour dominates, which is noisier when clusters overlap. Weighting helps when similarities among the $k$ neighbours vary meaningfully, and $\tau$ must be tuned like any other hyper-parameter.

</details>

**Exercise 21.5 (★★).** Show that for InfoNCE with logits $s_{ik}/\tau$, $\partial\ell_i/\partial s_{ik}=(p_{ik}-\mathbb{1}[k=i^+])/\tau$, and verify with autograd.

<details markdown="1"><summary>Solution</summary>

$\ell_i=-s_{ii^+}/\tau+\log\sum_ke^{s_{ik}/\tau}$, so $\partial\ell_i/\partial s_{ik}=-\mathbb{1}[k=i^+]/\tau+p_{ik}/\tau$ — the standard softmax cross-entropy gradient, scaled by $1/\tau$. Negatives are pushed with force proportional to their softmax weight.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
tau = 0.2
s = torch.randn(1, 6, requires_grad=True)          # similarities of one anchor to 6 candidates
pos = 2
loss = F.cross_entropy(s / tau, torch.tensor([pos]))
loss.backward()
p = torch.softmax(s.detach() / tau, 1)
manual = (p - F.one_hot(torch.tensor([pos]), 6)) / tau
print("autograd:", s.grad.numpy().round(4))
print("formula :", manual.numpy().round(4))
```

The two rows agree; the positive's gradient is negative (increase its similarity), all negatives' gradients are positive and largest for the most similar negatives. Printed: two identical rows, `[4.9611, 0.0005, -5.0, 0.0383, 0.0, 0.0]`: the positive (index 2) has a softmax weight close to 0, so its gradient is $(p-1)/\tau\approx-5$, and the most similar negative (index 0) receives almost the entire push ($+4.96$).

</details>

**Exercise 21.6 (★★).** Implement a **MoCo-style negative queue**: a fixed-size FIFO buffer of past key embeddings, updated after each step with the current keys, and a momentum (EMA) key encoder. Check the queue's FIFO behaviour and the EMA update.

<details markdown="1"><summary>Solution</summary>

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class Queue:
    def __init__(self, size, dim):
        self.buf = F.normalize(torch.randn(size, dim), dim=1)
        self.ptr = 0
    @torch.no_grad()
    def push(self, keys):
        n = keys.size(0)
        idx = (self.ptr + torch.arange(n)) % len(self.buf)        # wrap around
        self.buf[idx] = keys
        self.ptr = (self.ptr + n) % len(self.buf)

q = Queue(size=8, dim=2)
for step in range(3):
    q.push(torch.full((3, 2), float(step)))
print("queue contents (first coordinate):", q.buf[:, 0].tolist(), " pointer:", q.ptr)

query_enc = nn.Linear(4, 2)
key_enc = copy.deepcopy(query_enc)
for p in key_enc.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    query_enc.weight.add_(1.0)                                    # pretend an optimizer step happened
    for pk, pq in zip(key_enc.parameters(), query_enc.parameters()):
        pk.mul_(0.99).add_(pq, alpha=0.01)                        # momentum update m=0.99
print("key encoder moved by 1% of the change:", torch.allclose(key_enc.weight - (query_enc.weight - 1.0), torch.full((2, 4), 0.01)))

def moco_loss(q_emb, k_emb, queue, tau=0.2):
    q_emb, k_emb = F.normalize(q_emb, dim=1), F.normalize(k_emb, dim=1)
    l_pos = (q_emb * k_emb).sum(1, keepdim=True)                  # (n, 1)
    l_neg = q_emb @ queue.buf.T                                   # (n, K)
    logits = torch.cat([l_pos, l_neg], 1) / tau
    return F.cross_entropy(logits, torch.zeros(len(q_emb), dtype=torch.long))   # positive is column 0

print("MoCo loss on random embeddings:", round(moco_loss(torch.randn(3, 2), torch.randn(3, 2), q).item(), 4))
```

After three pushes of three keys into a queue of size 8, the third push wraps around and overwrites the oldest entry: the buffer holds `[2, 0, 0, 1, 1, 1, 2, 2]` (first coordinate) and the pointer is at 1. The queue decouples the number of negatives from the batch size, and the slowly moving key encoder keeps the queued keys consistent with each other. Printed: `queue contents (first coordinate): [2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0]  pointer: 1`, `key encoder moved by 1% of the change: True` and a MoCo loss of `5.524` on random embeddings.

</details>

**Exercise 21.7 (★★).** If the online weights stay fixed at $\theta$ and the target starts at $\xi_0$, show that after $k$ EMA updates with decay $\beta$ the target is $\xi_k=\theta+\beta^k(\xi_0-\theta)$, and verify with `torch.lerp_`. How many steps until the target is within 1% of $\theta$ for $\beta=0.996$ (BYOL's default)?

<details markdown="1"><summary>Solution</summary>

$\xi_{k}-\theta=\beta(\xi_{k-1}-\theta)$, so the gap shrinks geometrically. Within 1%: $\beta^k\le0.01\Rightarrow k\ge\ln0.01/\ln\beta$.

```python
import math
import torch

theta, xi0, beta = torch.tensor([2.0]), torch.tensor([0.0]), 0.996
xi = xi0.clone()
for _ in range(500):
    xi.lerp_(theta, 1 - beta)                  # xi <- beta * xi + (1 - beta) * theta
print(f"after 500 steps: {xi.item():.6f}   formula: {(theta + beta ** 500 * (xi0 - theta)).item():.6f}")
print("steps to reach 1% gap:", math.ceil(math.log(0.01) / math.log(beta)))
```

`lerp_(theta, w)` computes `xi + w * (theta - xi)`, i.e. the EMA with weight $1-\beta$ on the new value. The target lags the online network by roughly $1/(1-\beta)=250$ steps and needs about 1,150 steps to close a gap to 1%. Printed: `after 500 steps: 1.730414   formula: 1.730413` and `steps to reach 1% gap: 1149`.

</details>

**Exercise 21.8 (★★).** DINO (Caron et al. 2021) avoids collapse with teacher **centering** (subtract a running mean of teacher outputs) and **sharpening** (low teacher temperature). Show numerically that centering removes a dominant constant direction while sharpening lowers the entropy of the teacher distribution.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
logits = torch.randn(256, 10) + torch.tensor([4.0] + [0.0] * 9)   # dimension 0 dominates for every input
entropy = lambda p: -(p * torch.log(p + 1e-12)).sum(1).mean().item()
for name, l, t in [("raw, t=1", logits, 1.0),
                   ("centered, t=1", logits - logits.mean(0), 1.0),
                   ("centered, t=0.04", logits - logits.mean(0), 0.04)]:
    p = torch.softmax(l / t, 1)
    print(f"{name:17s} mean prob of dim 0 {p[:, 0].mean():.3f}   mean entropy {entropy(p):.3f}   "
          f"argmax spread over dims {torch.bincount(p.argmax(1), minlength=10).tolist()}")
```

Without centering every input puts most of its mass on dimension 0 (a collapse mode: one "prototype" for everything). Centering removes the batch-wide bias, so the argmax spreads over all dimensions; sharpening with a low temperature then makes each teacher output confident (low entropy) so the student has a non-uniform target — the two forces balance each other. Printed: raw logits put mean probability `0.750` on dimension 0 and its argmax wins for 248 of 256 inputs; after centering the probability of dimension 0 drops to `0.099` and argmaxes spread evenly (22–28 per dimension) with entropy `1.903`; sharpening at $t=0.04$ keeps that spread but lowers the entropy to `0.088`.

</details>

**Exercise 21.9 (★★).** Compare the scaling rules $\alpha/r$ (LoRA) and $\alpha/\sqrt r$ (rsLoRA). With $A$ initialised as in our code and $B$ drawn with entries of a fixed size (as after some training), measure the Frobenius norm of $\Delta W$ as $r$ grows from 1 to 64.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch

torch.manual_seed(0)
d, alpha = 256, 8.0
for r in [1, 4, 16, 64]:
    A = torch.randn(r, d) / math.sqrt(d)
    B = 0.01 * torch.randn(d, r)
    BA = B @ A
    print(f"r={r:3d}: ||dW|| with alpha/r {torch.linalg.norm(alpha / r * BA):.4f}   "
          f"with alpha/sqrt(r) {torch.linalg.norm(alpha / math.sqrt(r) * BA):.4f}")
```

$\|BA\|_F$ grows like $\sqrt r$ for random factors of fixed entry size, so with $\alpha/r$ the update *shrinks* like $1/\sqrt r$ as the rank grows — large ranks then learn slowly unless the learning rate is raised. With $\alpha/\sqrt r$ the update size is stable across ranks, which is the argument of Kalajdzievski (2023). Printed: norms `1.3094, 0.6470, 0.3180, 0.1603` for $\alpha/r$ at $r=1,4,16,64$, against `1.3094, 1.2941, 1.2722, 1.2825` for $\alpha/\sqrt r$.

</details>

**Exercise 21.10 (★★).** Implement **DoRA**: $W=\mathbf{m}\odot\frac{W_0+BA}{\|W_0+BA\|_c}$ where $\|\cdot\|_c$ is the norm of each column (input dimension) — here we follow the paper's convention of a per-output magnitude vector using row norms of `nn.Linear.weight` — with $\mathbf{m}$ initialised to the norms of $W_0$. Check that at initialisation $W=W_0$ and count trainable parameters.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)

class DoRALinear(nn.Module):
    def __init__(self, base, r=4):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.m = nn.Parameter(base.weight.norm(dim=1, keepdim=True).clone())   # one magnitude per output row
    def weight(self):
        V = self.base.weight + self.B @ self.A
        return self.m * V / V.norm(dim=1, keepdim=True)
    def forward(self, x):
        return nn.functional.linear(x, self.weight(), self.base.bias)

base = nn.Linear(32, 16)
dora = DoRALinear(base)
x = torch.randn(4, 32)
print("equals base at init:", torch.allclose(dora(x), base(x), atol=1e-6))
print("trainable:", sum(p.numel() for p in dora.parameters() if p.requires_grad), "= r*(in+out) + out =", 4 * (32 + 16) + 16)
```

The direction $V/\|V\|$ is adapted by the low-rank update and the magnitude by $\mathbf{m}$ separately, which Liu et al. (2024) found to mimic full fine-tuning's learning pattern more closely than LoRA. Printed: `equals base at init: True` and `trainable: 208 = r*(in+out) + out = 208`.

</details>

**Exercise 21.11 (★★★).** In Section 21.6 the MAE reached a masked-patch MSE of about 0.040 against 0.0755 for predicting zeros. How much of that gain do **non-learned** predictors achieve? Compute the masked-patch MSE of (a) predicting zeros, (b) predicting, for every pixel of a hidden patch, the mean of all visible pixels of the image, and (c) copying the nearest visible patch (in patch-grid distance).

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)

def shapes(n, size=16):
    y = torch.randint(0, 4, (n,))
    c, r = 5 + 6 * torch.rand(n, 2), 2.5 + 2.0 * torch.rand(n)
    g = torch.arange(size).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dx, dy, R = xx[None] - c[:, 0, None, None], yy[None] - c[:, 1, None, None], r[:, None, None]
    masks = torch.stack([dx ** 2 + dy ** 2 <= R ** 2,
                         (dx.abs() <= 0.85 * R) & (dy.abs() <= 0.85 * R),
                         (dy.abs() <= 0.8 * R) & (dx.abs() <= (dy + 0.8 * R) * 0.6),
                         ((dx.abs() <= 0.3 * R) & (dy.abs() <= R)) | ((dy.abs() <= 0.3 * R) & (dx.abs() <= R))], 1)
    mask = masks[torch.arange(n), y].float()
    return (mask * (0.5 + 0.5 * torch.rand(n, 1, 1)) + 0.1 * torch.randn(n, size, size)).unsqueeze(1)

def patchify(x, p=4):
    n, c, H, W = x.shape
    return x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(n, (H // p) * (W // p), c * p * p)

P = patchify(shapes(2000))                              # (n, 16, 16)
n, L, D = P.shape
keep = torch.rand(n, L).argsort(1)[:, :4]
hidden = torch.ones(n, L, dtype=torch.bool).scatter(1, keep, False)
visible = torch.gather(P, 1, keep[..., None].expand(-1, -1, D))
grid = torch.stack(torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij"), -1).reshape(16, 2).float()

pred_zero = torch.zeros_like(P)
pred_mean = visible.mean((1, 2))[:, None, None].expand(n, L, D)
dist = torch.cdist(grid[None].expand(n, -1, -1), grid[keep])             # (n, 16, 4) patch-grid distances
nearest = dist.argmin(2)                                                 # index into the 4 visible patches
pred_copy = torch.gather(visible, 1, nearest[..., None].expand(-1, -1, D))
for name, pred in [("zeros", pred_zero), ("mean of visible pixels", pred_mean), ("copy nearest visible patch", pred_copy)]:
    mse = ((pred - P) ** 2).mean(2)[hidden].mean()
    print(f"{name:27s} masked-patch MSE {mse:.4f}")
```

Neither non-learned predictor beats predicting zeros (`0.0793` for zeros, `0.0799` for the mean of visible pixels), and copying the nearest visible patch is much worse (`0.1495`) because it pastes noise and shape fragments into the wrong place. So the MAE's reduction to about 0.040 is genuinely *learned* spatial structure — where a blob's edges continue — and the weak probe of Section 21.6 is not because reconstruction was trivial, but because what reconstruction requires is not a linearly accessible code of the shape class at this scale.

</details>

**Exercise 21.12 (★★★).** Show that LoRA's gradients are the full fine-tuning gradient projected onto the low-rank factors: if $G=\partial L/\partial W$ for $W=W_0+sBA$, then $\partial L/\partial B=s\,GA^\top$ and $\partial L/\partial A=s\,B^\top G$. Verify with autograd.

<details markdown="1"><summary>Solution</summary>

By the chain rule for $W=W_0+sBA$: $dL=\langle G,s\,dB\,A+s\,B\,dA\rangle=\langle sGA^\top,dB\rangle+\langle sB^\top G,dA\rangle$.

```python
import torch

torch.manual_seed(0)
s = 2.0
W0 = torch.randn(6, 5)
A = torch.randn(2, 5, requires_grad=True)
B = torch.randn(6, 2, requires_grad=True)
x, y = torch.randn(10, 5), torch.randn(10, 6)

W = (W0 + s * B @ A)
W.retain_grad()
loss = ((x @ W.T - y) ** 2).mean()
loss.backward()
G = W.grad
print("dL/dB matches s G A^T:", torch.allclose(B.grad, s * G @ A.detach().T, atol=1e-5))
print("dL/dA matches s B^T G:", torch.allclose(A.grad, s * B.detach().T @ G, atol=1e-5))
```

`retain_grad()` keeps the gradient of the non-leaf tensor $W$ so we can compare. A consequence: at initialisation ($B=0$) only $B$ receives a gradient, $s\,GA^\top$ — the projection of the full gradient onto the random row space of $A$. Printed: `True` for both identities.

</details>

**Exercise 21.13 (★★★).** Merge a trained LoRA update into base weights stored in **bfloat16** and in float32, and measure the error of the merged layer's output against the unmerged (float32) computation. Why does the bf16 merge lose the update?

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
W0 = torch.randn(512, 512)
delta = 1e-3 * torch.randn(512, 16) @ torch.randn(16, 512) / 4      # a small low-rank update
x = torch.randn(64, 512)
reference = x @ (W0 + delta).T                                      # unmerged, float32
for dtype in [torch.float32, torch.bfloat16]:
    merged = (W0.to(dtype) + delta.to(dtype)).float()
    err = (x @ merged.T - reference).abs().max().item()
    lost = ((W0.to(dtype) + delta.to(dtype)) == W0.to(dtype)).float().mean().item()
    print(f"merge in {str(dtype):15s}: max output error {err:.5f}   fraction of weights unchanged by the merge {lost:.3f}")
```

bfloat16 has an 8-bit significand, so adding an update much smaller than about $2^{-8}$ of a weight's magnitude rounds back to the original value: a large fraction of entries do not change at all, and the merged layer's error is of the same order as the update itself. Merge in float32 (then cast), or keep adapters unmerged in low-precision deployments ([Chapter 6](06-numerics-linalg.md)). Printed: `merge in torch.float32: max output error 0.00000, fraction unchanged 0.000` and `merge in torch.bfloat16: max output error 0.18546, fraction unchanged 0.779`.

</details>

**Exercise 21.14 (★★★).** A linear probe can be fitted in closed form: ridge regression of one-hot labels on features, $W=(F^\top F+\lambda I)^{-1}F^\top Y$. Implement it with `torch.linalg.solve`, compare accuracy and time with a 300-step Adam probe on random-CNN features of the shapes data.

<details markdown="1"><summary>Solution</summary>

```python
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)

def shapes(n, size=16):
    y = torch.randint(0, 4, (n,))
    c, r = 5 + 6 * torch.rand(n, 2), 2.5 + 2.0 * torch.rand(n)
    g = torch.arange(size).float()
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dx, dy, R = xx[None] - c[:, 0, None, None], yy[None] - c[:, 1, None, None], r[:, None, None]
    masks = torch.stack([dx ** 2 + dy ** 2 <= R ** 2,
                         (dx.abs() <= 0.85 * R) & (dy.abs() <= 0.85 * R),
                         (dy.abs() <= 0.8 * R) & (dx.abs() <= (dy + 0.8 * R) * 0.6),
                         ((dx.abs() <= 0.3 * R) & (dy.abs() <= R)) | ((dy.abs() <= 0.3 * R) & (dx.abs() <= R))], 1)
    mask = masks[torch.arange(n), y].float()
    return (mask * (0.5 + 0.5 * torch.rand(n, 1, 1)) + 0.1 * torch.randn(n, size, size)).unsqueeze(1), y

enc = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                    nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten())
(x_tr, y_tr), (x_te, y_te) = shapes(1000), shapes(1000)
with torch.no_grad():
    f_tr, f_te = enc(x_tr), enc(x_te)
mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
f_tr, f_te = (f_tr - mu) / sd, (f_te - mu) / sd

t0 = time.perf_counter()
X = torch.cat([f_tr, torch.ones(len(f_tr), 1)], 1)                   # bias column
Y = F.one_hot(y_tr, 4).float()
W = torch.linalg.solve(X.T @ X + 1.0 * torch.eye(X.size(1)), X.T @ Y)
acc_ridge = ((torch.cat([f_te, torch.ones(len(f_te), 1)], 1) @ W).argmax(1) == y_te).float().mean().item()
t_ridge = time.perf_counter() - t0

t0 = time.perf_counter()
clf = nn.Linear(64, 4)
opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
for _ in range(300):
    loss = F.cross_entropy(clf(f_tr), y_tr)
    opt.zero_grad(); loss.backward(); opt.step()
acc_sgd = (clf(f_te).argmax(1) == y_te).float().mean().item()
t_sgd = time.perf_counter() - t0
print(f"ridge (closed form) accuracy {acc_ridge:.3f}  |  Adam logistic probe accuracy {acc_sgd:.3f}")
print(f"ridge is faster: {t_ridge < t_sgd}")
```

Least squares on one-hot targets is a slightly worse loss for classification than cross-entropy, but it needs a single $65\times65$ solve and no hyper-parameters except $\lambda$; it is a good fast probe for monitoring pretraining, with the logistic probe reserved for final numbers. Printed: `ridge (closed form) accuracy 0.687  |  Adam logistic probe accuracy 0.721` and `ridge is faster: True`.

</details>

---

## 21.13 Projects

!!! example "Project 21.1 — A self-supervised benchmark on procedural images"
    Extend the shapes generator to 10 classes, colour, textures and distractor objects. Implement SimCLR, MoCo (queue), BYOL, SimSiam, Barlow Twins, VICReg and MAE behind a common interface (encoder, augmentation, loss). For each, report linear-probe, $k$-NN and 1%-label fine-tuning accuracy, training time, and collapse diagnostics over training (Worked example 21.1), with three seeds. Which augmentation is most important for which method? Is there a method whose ranking changes between linear probe and fine-tuning?

!!! example "Project 21.2 — Self-supervised pretraining for materials spectra (science)"
    Simulate X-ray diffraction or Raman/IR spectra for a family of compositions with a simple physical model (peak positions from lattice parameters, Lorentzian/Voigt broadening, instrumental background, noise, preferred orientation). Pretrain a 1-D CNN or transformer with SimCLR-style augmentations that respect the physics (small peak shifts from strain, intensity rescaling, background variation, *not* reordering of peaks), then fine-tune with LoRA on a small labelled set (e.g. phase identification). Compare with supervised training on the simulated labels and quantify the gain as a function of the number of labelled "experimental" spectra.

!!! example "Project 21.3 — LoRA for a small language model"
    Train a character-level GPT from [Chapter 16](16-language-models.md) on one text corpus, then adapt it to a second corpus (a different style or language) with (a) full fine-tuning, (b) LoRA on attention only, (c) LoRA on all linear layers, (d) prompt tuning. Plot validation loss on the new corpus against trainable parameters and wall-clock time, and measure forgetting on the original corpus. Implement adapter merging and check that generation is bit-for-bit unchanged in float32 after merging.

!!! example "Project 21.4 — Contrastive alignment of two modalities (CLIP-style)"
    Build a paired dataset of procedurally generated images and short text descriptions ("small red disk at top left"). Train an image encoder and a character-level text encoder with a symmetric InfoNCE loss over the image–text similarity matrix and a learned temperature. Evaluate zero-shot classification by embedding class prompts, retrieval recall@k in both directions, and the effect of batch size on accuracy (the $\log N$ bound).

---

## 21.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Why do non-contrastive methods avoid collapse, and when do they fail? | Dynamical analysis of predictor/stop-gradient training, spectral views of SSL, theory of dimensional collapse | NeurIPS, ICML, ICLR |
| Self-supervised foundation models for scientific data (spectra, microscopy, simulations) | Physics-aware augmentations, masked modelling on graphs and fields, multi-modal alignment with text/structure | Nature Machine Intelligence, npj Computational Materials, NeurIPS (AI4Science) |
| Better parameter-efficient fine-tuning | Rank allocation (AdaLoRA), weight decomposition (DoRA), orthogonal fine-tuning, adapters for state-space models, theory of low intrinsic dimension | ICLR, ICML, ACL |
| Fine-tuning without forgetting or misalignment | LP-FT, model soups and weight averaging, task arithmetic with adapters, continual learning | NeurIPS, ICML, TMLR |
| Data-efficient SSL at small scale | Strong augmentations, distillation from large models, scaling laws for SSL with limited compute | CVPR, ICLR |

---

## 21.15 Summary

* Self-supervised learning creates labels from data; representations are judged by linear probes, $k$-NN, low-label probes and fine-tuning — always against a random-init baseline.
* **Augmentations define invariances.** Batched `affine_grid`/`grid_sample` warps plus photometric jitter, noise and cutout implement them efficiently; they must not destroy the label.
* **InfoNCE/NT-Xent** is cross-entropy over a masked similarity matrix with partner targets; it lower-bounds mutual information by at most $\log(2N-1)$; the temperature weights hard negatives.
* **SimCLR** pretraining on unlabeled shapes raised 40-label probe accuracy from about 0.51 to 0.95; probe the encoder, not the projection head.
* **Non-contrastive methods** need a predictor plus stop-gradient (BYOL/SimSiam) or explicit variance/covariance terms (Barlow Twins, VICReg); a suspiciously low loss and vanishing embedding variance signal collapse.
* **MAE** masks most patches (`argsort` + `gather`), encodes only visible ones and reconstructs the rest; it needs scale, and linear probes understate it.
* **Freezing** requires `requires_grad_(False)`, a filtered optimizer and BatchNorm in `eval()`; LP-FT and discriminative LRs protect pretrained features.
* **LoRA** adds $\frac{\alpha}{r}BA$ with $B=0$ at init; it can be injected by name, merged with zero inference cost, saved as a tiny adapter, applied to any weight via a parametrization, and unloaded to avoid forgetting.
* Adapters, BitFit, (IA)³, prompt tuning, DoRA and QLoRA trade accuracy against trainable parameters and memory; adapting all layers often matters more than the rank.
* Pretraining on simulations and adapting with a few experimental labels is a powerful scientific workflow — validate on real data.

**Quiz:** [100 questions on this chapter](../quizzes/21-self-supervised-finetuning-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn.functional.affine_grid`, `grid_sample`, `cross_entropy`, `torch.nn.utils.parametrize`, `torch.optim` parameter groups, `nn.TransformerEncoder` — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
* A. van den Oord, Y. Li, O. Vinyals, "Representation Learning with Contrastive Predictive Coding" (InfoNCE), 2018.
* T. Chen, S. Kornblith, M. Norouzi, G. Hinton, "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR), ICML 2020.
* K. He et al., "Momentum Contrast for Unsupervised Visual Representation Learning" (MoCo), CVPR 2020.
* J.-B. Grill et al., "Bootstrap Your Own Latent" (BYOL), NeurIPS 2020; X. Chen, K. He, "Exploring Simple Siamese Representation Learning" (SimSiam), CVPR 2021.
* J. Zbontar et al., "Barlow Twins", ICML 2021; A. Bardes, J. Ponce, Y. LeCun, "VICReg", ICLR 2022.
* M. Caron et al., "Emerging Properties in Self-Supervised Vision Transformers" (DINO), ICCV 2021.
* T. Wang, P. Isola, "Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere", ICML 2020.
* J. Devlin et al., "BERT", NAACL 2019; K. He et al., "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022.
* A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021.
* A. Kumar et al., "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution" (LP-FT), ICLR 2022.
* N. Houlsby et al., "Parameter-Efficient Transfer Learning for NLP" (adapters), ICML 2019; E. Ben Zaken et al., "BitFit", ACL 2022; H. Liu et al., "Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning" ((IA)³), NeurIPS 2022; B. Lester et al., "The Power of Scale for Parameter-Efficient Prompt Tuning", EMNLP 2021.
* E. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022; T. Dettmers et al., "QLoRA", NeurIPS 2023; S.-Y. Liu et al., "DoRA", ICML 2024.
