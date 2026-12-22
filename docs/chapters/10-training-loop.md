# Chapter 10 — The training loop done right

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Write a correct training step from memory and explain why each of its five lines sits where it does (zero the gradients, forward, loss, backward, step), including the role of `model.train()` / `model.eval()` and `torch.no_grad()`.
    2. Split data into train, validation and test sets without leakage, including stratified splits and $k$-fold cross-validation, and explain what each split is allowed to influence.
    3. Accumulate metrics over an epoch correctly (sample-weighted means, confusion matrices, precision/recall/F1, AUROC, MAE/RMSE/$R^2$) and log them in a form you can analyze later.
    4. Save and resume training so that the resumed run is bit-for-bit identical to an uninterrupted one: model, optimizer, scheduler, step counters and every random-number generator.
    5. Implement early stopping with best-model restoration, and avoid the classic `state_dict()`-aliasing bug.
    6. Make runs reproducible (seeds, generators, worker seeding, deterministic algorithms) and know the limits of reproducibility.
    7. Implement gradient accumulation that is mathematically equivalent to a larger batch, including uneven micro-batches, and know when it is *not* equivalent.
    8. Package all of this into a small, readable, reusable `Trainer` with callbacks, and use it for multi-seed, cross-validated model selection.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) (autograd), [Chapter 7](07-nn-module.md) (`nn.Module`), [Chapter 8](08-losses-optimizers.md) (losses, optimizers, schedulers, clipping), [Chapter 9](09-data-pipelines.md) (`Dataset`, `DataLoader`).

---

The previous chapters gave us every ingredient: tensors, autograd, modules, losses, optimizers and data loaders. This chapter is about the *glue*. Almost every bug that costs a research group a week lives in the glue: a validation metric averaged the wrong way, a checkpoint that cannot be resumed, a "best" model that silently kept training, a random seed that was set but did not control the data order, a gradient accumulation that changed the effective learning rate. We build the loop up from first principles, test each part against an independent calculation, and finish with a compact `Trainer` that we reuse in later chapters.

Throughout the chapter we keep the data synthetic and the models tiny so that every block runs in a few seconds on one CPU core. The patterns are identical for a billion-parameter model; only the device and the patience change. Every block is self-contained and starts with `torch.set_num_threads(1)`: for models this small, a single thread is the fastest setting and avoids oversubscribing a shared machine (remove the line for real workloads).

## 10.1 Anatomy of a training step

Supervised training minimizes an empirical risk
$$
\mathcal{L}(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell\big(f_\theta(x_i),y_i\big)
$$
by stochastic gradient methods. One *step* uses a mini-batch $B\subset\{1,\dots,N\}$ to form the estimate $\hat{\mathcal L}_B=\frac{1}{|B|}\sum_{i\in B}\ell(f_\theta(x_i),y_i)$, computes $\nabla_\theta\hat{\mathcal L}_B$ by reverse-mode autodiff, and hands it to an update rule $\theta\leftarrow\theta-\eta\,u(\nabla_\theta\hat{\mathcal L}_B,\text{state})$. In PyTorch that is five lines:

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
# synthetic regression data: y = 3 x0 - 2 x1 + noise
X = torch.randn(512, 2)
y = (3 * X[:, 0] - 2 * X[:, 1] + 0.1 * torch.randn(512)).unsqueeze(1)

model = nn.Linear(2, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

for step in range(1, 201):
    idx = torch.randint(0, 512, (32,))           # sample a mini-batch
    xb, yb = X[idx], y[idx]
    opt.zero_grad()                               # 1. clear old gradients
    pred = model(xb)                              # 2. forward
    loss = loss_fn(pred, yb)                      # 3. scalar loss
    loss.backward()                               # 4. fill p.grad for every parameter
    opt.step()                                    # 5. update parameters in place
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")
print("weights", [round(w, 3) for w in model.weight.data.flatten().tolist()], "bias", round(model.bias.item(), 3))
```

What you should see:

```text
step  50  loss 0.0093
step 100  loss 0.0088
step 150  loss 0.0107
step 200  loss 0.0119
weights [3.0, -1.989] bias 0.01
```

By step 50 the loss already sits at the noise floor $0.1^2=0.01$ and then fluctuates around it (each mini-batch is a different noisy sample); the learned weights are `[3.0, -1.989]` against the true `[3, -2]`, and the bias is `0.01` against the true 0.

Each line has a reason to be where it is:

1. **`opt.zero_grad()`** — `backward()` *accumulates* into `.grad` (it adds, never overwrites; [Chapter 4](04-autograd-basics.md)). Accumulation is a feature (see 10.8), so the loop must clear gradients explicitly. Since PyTorch 2.0 the default is `zero_grad(set_to_none=True)`: the `.grad` attribute becomes `None` rather than a tensor of zeros. That saves a memory write, lets the next `backward()` *allocate* rather than *add*, and lets optimizers skip parameters that received no gradient at all. It can be called anywhere between the previous `step()` and the next `backward()`; many codebases put it first, some right after `step()`.
2. **Forward** — builds the autograd graph as a side effect, because the parameters have `requires_grad=True`.
3. **Loss** — must be a scalar (or you must pass a `gradient=` argument to `backward`). Reduction `mean` makes the gradient scale independent of the batch size, which is why learning rates transfer between batch sizes at all.
4. **`loss.backward()`** — traverses the graph once, writes $\partial\hat{\mathcal L}_B/\partial\theta$ into each `p.grad`, then frees the graph's saved tensors.
5. **`opt.step()`** — reads `p.grad`, updates `p` in place under `no_grad`, and updates its own state (momentum buffers, Adam moments, step counters).

Logging the loss with `loss.item()` converts a 0-d tensor to a Python float. On a GPU this forces a device-to-host synchronization, so calling it every step throttles throughput; log every $k$ steps or accumulate on device (10.3).

### Forgetting `zero_grad` and what `set_to_none` means

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
lin = nn.Linear(3, 1)
x = torch.randn(4, 3)

lin(x).sum().backward()
g1 = lin.weight.grad.clone()
lin(x).sum().backward()                      # no zero_grad in between
print("accumulated == 2 * first:", torch.allclose(lin.weight.grad, 2 * g1))

opt = torch.optim.SGD(lin.parameters(), lr=0.1)
opt.zero_grad()                              # default set_to_none=True
print("after zero_grad():", lin.weight.grad)
lin(x).sum().backward()
opt.zero_grad(set_to_none=False)
print("after zero_grad(set_to_none=False):", lin.weight.grad)
```

What you should see:

```text
accumulated == 2 * first: True
after zero_grad(): None
after zero_grad(set_to_none=False): tensor([[0., 0., 0.]])
```

The first line proves accumulation; the second shows `None`; the third shows a tensor of zeros that still occupies memory.

!!! warning "Code that reads `.grad` after `zero_grad()`"
    With `set_to_none=True`, any code that does `p.grad.norm()` or `p.grad += ...` between `zero_grad()` and `backward()` crashes with `AttributeError: 'NoneType' object has no attribute ...`. Parameters that are not used in the forward pass also keep `grad=None` after `backward()`. Robust code writes `if p.grad is not None:`.

### `train()` / `eval()` and gradient-free evaluation

`model.train()` and `model.eval()` flip the boolean `self.training` on the module and all its children ([Chapter 7](07-nn-module.md)). Only modules whose forward reads `self.training` change behavior: dropout (random masking in train, identity in eval), batch normalization (batch statistics + running-stat updates in train, running statistics in eval), and a few others. `eval()` does **not** turn off gradient tracking; that is the job of `torch.no_grad()` or the stricter `torch.inference_mode()`. The two switches are orthogonal and an evaluation loop needs both.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 1))
x = torch.randn(16, 4)

net.train()
a, b = net(x), net(x)
print("train mode, two calls equal:", torch.equal(a, b))
print("BN batches tracked:", net[1].num_batches_tracked.item())

net.eval()
c, d = net(x), net(x)
print("eval mode, two calls equal:", torch.equal(c, d))
print("eval output requires_grad:", c.requires_grad)

with torch.no_grad():
    e = net(x)
print("under no_grad requires_grad:", e.requires_grad)
with torch.inference_mode():
    f = net(x)
print("inference tensor:", f.is_inference(), " BN batches tracked:", net[1].num_batches_tracked.item())
```

What you should see:

```text
train mode, two calls equal: False
BN batches tracked: 2
eval mode, two calls equal: True
eval output requires_grad: True
under no_grad requires_grad: False
inference tensor: True  BN batches tracked: 2
```

In train mode dropout makes the two calls differ and every forward bumps `num_batches_tracked`; in eval mode outputs are deterministic and the running statistics are frozen, but the output still requires grad until we wrap the call in `no_grad` or `inference_mode`.

!!! warning "Three classic mode bugs"
    1. **Evaluating in train mode** — validation numbers fluctuate and, worse, BatchNorm's running statistics are updated *with validation data*, leaking it into the model.
    2. **Forgetting to switch back** — after a validation pass inside the epoch, the next training batches run in eval mode: dropout is silently off. Always call `model.train()` at the top of each training epoch, not once before the loop.
    3. **`inference_mode` tensors leaking into training** — a tensor created under `inference_mode` cannot later be used in an autograd-recorded operation; cache such tensors under `no_grad` instead if they will be reused for training.

### Where the time goes in a step

A healthy loop on a GPU spends almost all its time inside `forward`, `backward` and `step`. The usual overheads are Python-side: per-step `.item()` calls, printing, building tensors from Python lists, and a data loader that cannot keep up ([Chapter 9](09-data-pipelines.md)). [Chapter 12](12-debugging-profiling.md) shows how to measure this with `torch.profiler`; [Chapter 23](23-performance.md) shows how to remove it. The order of operations we will use for the rest of the course is:

```text
for epoch:
    model.train()
    for batch in train_loader:
        move batch to device
        optimizer.zero_grad(set_to_none=True)
        with autocast (optional, Chapter 23):
            loss = loss_fn(model(x), y)
        loss.backward()
        clip gradients (optional, Chapter 8)
        optimizer.step()
        scheduler.step()      # if the scheduler is per-iteration
        update running metrics on device
    scheduler.step()          # if the scheduler is per-epoch
    validation pass under model.eval() + torch.no_grad()
    log, checkpoint, early-stopping check
```

## 10.2 Train, validation and test splits

The three splits answer three different questions:

| Split | What it may influence | Question it answers |
|---|---|---|
| **Train** | the parameters $\theta$ (gradients) | "How well can the model fit?" |
| **Validation** (dev) | hyperparameters, architecture, early-stopping epoch, checkpoint choice | "Which configuration generalizes best?" |
| **Test** | nothing — looked at once, at the end | "How well will the chosen system do on new data?" |

Every decision that uses a split *fits* to it. If you choose among 200 hyperparameter settings by validation accuracy, the best validation number is optimiztically biased (it is the maximum of 200 noisy estimates). The test set exists to give one unbiased number after all decisions are frozen. Touching it repeatedly turns it into a second validation set.

### Random splits with a dedicated generator

```python
import torch
from torch.utils.data import TensorDataset, random_split
torch.set_num_threads(1)

X = torch.arange(100, dtype=torch.float32).unsqueeze(1)
y = (X.squeeze() % 3).long()
ds = TensorDataset(X, y)

g = torch.Generator().manual_seed(42)
train_ds, val_ds, test_ds = random_split(ds, [0.7, 0.15, 0.15], generator=g)
print(len(train_ds), len(val_ds), len(test_ds))
print("first val indices:", val_ds.indices[:5])

g2 = torch.Generator().manual_seed(42)
again = random_split(ds, [0.7, 0.15, 0.15], generator=g2)
print("same split with same seed:", again[1].indices == val_ds.indices)
print("disjoint:", set(train_ds.indices).isdisjoint(val_ds.indices) and set(val_ds.indices).isdisjoint(test_ds.indices))
```

What you should see:

```text
70 15 15
first val indices: [47, 41, 29, 80, 57]
same split with same seed: True
disjoint: True
```

`random_split` accepts absolute lengths or fractions that sum to 1 (any remainder from rounding is distributed round-robin). It returns `Subset` objects that hold an `indices` list and a reference to the original dataset — no copying. Passing an explicit `generator` makes the split independent of whatever else consumed the global RNG before it; save the seed (or the index lists themselves) with your results.

### Stratified splits

With imbalanced classes a random 15 % validation set can contain very few examples of the rare class, which makes its recall estimate noisy. A stratified split samples the same fraction from each class:

```python
import torch
torch.set_num_threads(1)

def stratified_split(labels, fractions, generator):
    """Return one index tensor per fraction, preserving class proportions."""
    parts = [[] for _ in fractions]
    for c in labels.unique():
        idx = (labels == c).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=generator)]
        n = len(idx)
        cuts = [round(sum(fractions[:k + 1]) * n) for k in range(len(fractions))]
        start = 0
        for k, stop in enumerate(cuts):
            parts[k].append(idx[start:stop])
            start = stop
    return [torch.cat(p)[torch.randperm(sum(len(q) for q in p), generator=generator)] for p in parts]

torch.manual_seed(0)
labels = torch.cat([torch.zeros(950), torch.ones(50)]).long()     # 5 % positives
g = torch.Generator().manual_seed(1)
tr, va, te = stratified_split(labels, [0.7, 0.15, 0.15], g)
for name, ix in [("train", tr), ("val", va), ("test", te)]:
    print(f"{name:5s} n={len(ix):4d}  positives={labels[ix].sum().item():3d}  rate={labels[ix].float().mean():.3f}")
```

What you should see:

```text
train n= 700  positives= 35  rate=0.050
val   n= 150  positives=  7  rate=0.047
test  n= 150  positives=  8  rate=0.053
```

Each split keeps the 5 % positive rate. With a purely random split the validation positive count would fluctuate around 7.5 with a standard deviation of about 2.7.

### Leakage

Leakage is any path by which information from validation or test data reaches the training process. The common forms:

* **Preprocessing fitted on all data** — computing feature means and standard deviations (or a PCA, a vocabulary, a tokenizer) on the full dataset before splitting. Fit preprocessing on the training split only, then apply the same transform to the others.
* **Duplicates and near-duplicates** — the same molecule in two conformers, the same crystal in two supercells, the same patient in two scans, augmented copies of one image. Split by *group* (molecule, patient, composition), not by row.
* **Temporal leakage** — for time series, a random split lets the model "see the future". Split by time: train on the past, validate on a later window, test on a still later one.
* **Target leakage** — a feature computed from the label (for example, a DFT band gap used as an input when predicting whether the material is metallic).

```python
import torch
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(1000, 5) * 4 + 10
perm = torch.randperm(1000)
tr, va = perm[:800], perm[800:]

# correct: statistics from the training split only
mu, sd = X[tr].mean(0), X[tr].std(0)
Xtr, Xva = (X[tr] - mu) / sd, (X[va] - mu) / sd
print("train mean ~0:", Xtr.mean(0).abs().max().item() < 1e-5)
print("val mean (not exactly 0):", [round(v, 3) for v in Xva.mean(0).tolist()])
```

What you should see:

```text
train mean ~0: True
val mean (not exactly 0): [-0.062, 0.207, 0.066, -0.067, -0.025]
```

The training features are exactly standardized; validation features are only approximately standardized, which is the honest situation the deployed model will face.

!!! tip "Group splits for scientific data"
    For molecules or materials, compute a group key (e.g. the reduced chemical formula, a scaffold, or a structure fingerprint), shuffle the *unique keys*, and assign whole groups to splits. The [Chapter 28](28-ml-interatomic-potentials.md) potentials are a case where random frame-level splits of one MD trajectory give wildly optimiztic errors because consecutive frames are almost identical.

### $k$-fold cross-validation

When data are scarce (common in science: a few hundred DFT calculations), a single validation split is noisy. $k$-fold cross-validation partitions the non-test data into $k$ folds, trains $k$ models each validated on one fold, and averages:
$$
\widehat{\mathrm{CV}}=\frac{1}{k}\sum_{j=1}^{k}\mathrm{metric}\big(\text{model trained on }D\setminus D_j,\ D_j\big).
$$
It costs $k$ trainings; it reduces the variance of the estimate, not its bias. We implement it with index arithmetic:

```python
import torch
torch.set_num_threads(1)

def kfold_indices(n, k, generator):
    perm = torch.randperm(n, generator=generator)
    folds = perm.tensor_split(k)
    for j in range(k):
        val = folds[j]
        train = torch.cat([folds[i] for i in range(k) if i != j])
        yield train, val

g = torch.Generator().manual_seed(0)
sizes = [(len(tr), len(va)) for tr, va in kfold_indices(103, 5, g)]
print(sizes)
g = torch.Generator().manual_seed(0)
all_val = torch.cat([va for _, va in kfold_indices(103, 5, g)])
print("every index validated exactly once:", torch.equal(all_val.sort().values, torch.arange(103)))
```

What you should see:

```text
[(82, 21), (82, 21), (82, 21), (83, 20), (83, 20)]
every index validated exactly once: True
```

`tensor_split` divides 103 into fold sizes 21, 21, 21, 20, 20; every example is validated exactly once. A full cross-validated training run appears in Worked example 10.12.3.

## 10.3 Evaluation loops and metrics done correctly

### Averaging over batches: weight by batch size

If the last batch is smaller, the mean of per-batch means is *not* the dataset mean. With batch means $m_b$ over $n_b$ examples, the correct epoch mean is $\sum_b n_b m_b/\sum_b n_b$. With `drop_last=False` and $N$ not divisible by the batch size, the unweighted average over-weights the last batch:

```python
import torch
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

torch.manual_seed(0)
losses_per_example = torch.cat([torch.full((64,), 1.0), torch.full((64,), 1.0), torch.full((2,), 10.0)])
loader = DataLoader(TensorDataset(losses_per_example), batch_size=64)

naive, total, count = [], 0.0, 0
for (l,) in loader:
    naive.append(l.mean().item())
    total += l.sum().item()
    count += l.numel()
print("batch sizes:", [len(b[0]) for b in loader])
print(f"mean of batch means = {sum(naive) / len(naive):.4f}")
print(f"true per-example mean = {total / count:.4f}")
print(f"reference           = {losses_per_example.mean().item():.4f}")
```

What you should see:

```text
batch sizes: [64, 64, 2]
mean of batch means = 4.0000
true per-example mean = 1.1385
reference           = 1.1385
```

The naive average is 4.0 instead of the true 1.1385: two outliers in a size-2 last batch got the same weight as 64 ordinary examples. In real data the effect is smaller but systematic, and it makes validation numbers depend on the batch size.

### Keep accumulators on the device

`loss.item()` inside the loop forces a sync each batch. Accumulate tensors and convert once:

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Linear(10, 3)
X, y = torch.randn(1000, 10), torch.randint(0, 3, (1000,))
loss_fn = nn.CrossEntropyLoss(reduction="sum")     # sum, so we can divide by N exactly

model.eval()
loss_sum = torch.zeros(())
correct = torch.zeros((), dtype=torch.long)
with torch.no_grad():
    for xb, yb in zip(X.split(128), y.split(128)):
        logits = model(xb)
        loss_sum += loss_fn(logits, yb)
        correct += (logits.argmax(1) == yb).sum()
n = len(y)
print(f"val loss {loss_sum.item() / n:.4f}  acc {correct.item() / n:.4f}")
print(f"check    {nn.functional.cross_entropy(model(X), y).item():.4f}")
```

What you should see:

```text
val loss 1.1837  acc 0.3320
check    1.1837
```

The model is untrained, so the accuracy is near chance ($1/3$); the point is that the streamed loss equals the full-batch check exactly. Using `reduction="sum"` and dividing by the number of examples at the end is the cleanest way to get an exact epoch mean.

### Classification metrics from a confusion matrix

Almost every classification metric is a function of the confusion matrix $C_{ij}=\#\{\text{true}=i,\ \text{pred}=j\}$. With `torch.bincount` it is a one-liner, and it composes across batches by addition:

$$
\text{precision}_c=\frac{C_{cc}}{\sum_i C_{ic}},\quad
\text{recall}_c=\frac{C_{cc}}{\sum_j C_{cj}},\quad
F_1=\frac{2PR}{P+R},\quad
\text{accuracy}=\frac{\operatorname{tr}C}{\sum_{ij}C_{ij}}.
$$

*Macro* averages treat each class equally (good for imbalance); *micro* averages pool all decisions (for single-label multi-class, micro-F1 equals accuracy); *weighted* averages weight by class support.

```python
import torch
torch.set_num_threads(1)

def confusion_matrix(y_true, y_pred, num_classes):
    idx = y_true * num_classes + y_pred
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)

def prf_from_cm(cm, eps=1e-12):
    tp = cm.diag().float()
    precision = tp / (cm.sum(0).float() + eps)
    recall = tp / (cm.sum(1).float() + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return precision, recall, f1

y_true = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
y_pred = torch.tensor([0, 0, 1, 0, 1, 2, 1, 2, 2, 0])
cm = confusion_matrix(y_true, y_pred, 3)
print(cm)
p, r, f = prf_from_cm(cm)
print("precision", [round(v, 3) for v in p.tolist()])
print("recall   ", [round(v, 3) for v in r.tolist()])
print("macro F1 ", round(f.mean().item(), 4))
print("accuracy ", round((cm.diag().sum() / cm.sum()).item(), 4))

# batch-wise accumulation gives the same matrix
cm2 = sum(confusion_matrix(a, b, 3) for a, b in zip(y_true.split(3), y_pred.split(3)))
print("accumulated equal:", torch.equal(cm, cm2))
```

What you should see:

```text
tensor([[3, 1, 0],
        [0, 2, 1],
        [1, 0, 2]])
precision [0.75, 0.667, 0.667]
recall    [0.75, 0.667, 0.667]
macro F1  0.6944
accuracy  0.7
accumulated equal: True
```

Precision and recall are computed per class from column and row sums. Because confusion matrices add, a streaming evaluation needs only a $K\times K$ integer accumulator.

!!! warning "Averaging F1 over batches is wrong"
    F1, precision, recall and AUROC are *not* linear in the examples. Averaging per-batch F1 gives a different (and batch-size-dependent) number. Accumulate the confusion matrix (or the raw scores and labels for AUROC) and compute the metric once at the end.

### AUROC by hand

The area under the ROC curve equals the probability that a randomly chosen positive is scored higher than a randomly chosen negative (the Mann–Whitney $U$ statistic, ties counted as ½):
$$
\mathrm{AUROC}=\frac{1}{n_+n_-}\sum_{i\in+}\sum_{j\in-}\Big(\mathbb 1[s_i>s_j]+\tfrac12\mathbb 1[s_i=s_j]\Big).
$$
Using ranks it costs one sort: $\mathrm{AUROC}=\big(\sum_{i\in+}\mathrm{rank}_i-n_+(n_++1)/2\big)/(n_+n_-)$ with average ranks for ties.

```python
import torch
from scipy.stats import rankdata
torch.set_num_threads(1)

def auroc(scores, labels):
    ranks = torch.from_numpy(rankdata(scores.numpy())).double()   # average ranks handle ties
    pos = labels.bool()
    n_pos, n_neg = pos.sum().item(), (~pos).sum().item()
    return ((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()

def auroc_pairs(scores, labels):
    s_pos, s_neg = scores[labels == 1], scores[labels == 0]
    diff = s_pos[:, None] - s_neg[None, :]
    return ((diff > 0).double() + 0.5 * (diff == 0).double()).mean().item()

torch.manual_seed(0)
labels = (torch.rand(2000) < 0.3).long()
scores = torch.randn(2000) + 1.2 * labels          # positives shifted up
print(f"rank AUROC  {auroc(scores, labels):.5f}")
print(f"pair AUROC  {auroc_pairs(scores, labels):.5f}")
print(f"theory      {torch.distributions.Normal(0, 1).cdf(torch.tensor(1.2 / 2 ** 0.5)).item():.5f}")
```

What you should see:

```text
rank AUROC  0.81097
pair AUROC  0.81097
theory      0.80193
```

The two estimators agree exactly; both are close to the theoretical value $\Phi(\Delta/\sqrt 2)$ for two unit Gaussians separated by $\Delta=1.2$.

### Regression metrics

For regression we report the mean absolute error, the root-mean-square error and the coefficient of determination
$$
\mathrm{MAE}=\tfrac1N\textstyle\sum|y-\hat y|,\quad
\mathrm{RMSE}=\sqrt{\tfrac1N\sum(y-\hat y)^2},\quad
R^2=1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}.
$$
RMSE is not the mean of per-batch RMSEs: accumulate the sum of squared errors, divide by $N$ and take the square root at the end. $R^2$ needs $\sum y$ and $\sum y^2$ (or Welford's update) over the whole split. In materials science the convention is to quote MAE in physical units (meV/atom, eV/Å) alongside a parity plot.

### A tiny streaming-metric interface

The pattern `reset() / update(batch) / compute()` (popularized by `torchmetrics`) keeps the loop clean:

```python
import torch
torch.set_num_threads(1)

class RegressionMetrics:
    def __init__(self):
        self.reset()
    def reset(self):
        self.n = 0
        self.abs_err = self.sq_err = self.sum_y = self.sum_y2 = 0.0
    @torch.no_grad()
    def update(self, pred, target):
        err = (pred - target).double()
        self.n += target.numel()
        self.abs_err += err.abs().sum().item()
        self.sq_err += (err ** 2).sum().item()
        self.sum_y += target.double().sum().item()
        self.sum_y2 += (target.double() ** 2).sum().item()
    def compute(self):
        ss_tot = self.sum_y2 - self.sum_y ** 2 / self.n
        return {"mae": self.abs_err / self.n,
                "rmse": (self.sq_err / self.n) ** 0.5,
                "r2": 1 - self.sq_err / ss_tot}

torch.manual_seed(0)
y = torch.randn(1003)
pred = y + 0.3 * torch.randn(1003)
m = RegressionMetrics()
for a, b in zip(pred.split(100), y.split(100)):
    m.update(a, b)
print({k: round(v, 5) for k, v in m.compute().items()})
full_r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print("full-batch rmse", round(((pred - y) ** 2).mean().sqrt().item(), 5), "r2", round(full_r2.item(), 5))
```

What you should see:

```text
{'mae': 0.23402, 'rmse': 0.29504, 'r2': 0.91784}
full-batch rmse 0.29504 r2 0.91784
```

Streaming and full-batch values agree to five decimals. (For huge datasets in float32, accumulate in float64 as here to avoid cancellation in $\sum y^2-(\sum y)^2/N$.)

## 10.4 Logging

Logs are data. Write them so you can load them into a plotting script months later and compare runs.

* **What to log per step** (every $k$ steps): training loss, learning rate, gradient norm, throughput (samples/s), optionally the loss scale for mixed precision.
* **What to log per epoch**: all validation metrics, epoch time, the best-so-far metric, whether a checkpoint was saved.
* **What to log once**: the full configuration (hyperparameters, seed, git commit, PyTorch version, device), dataset sizes and split seeds.

### A history dictionary plus JSON lines

The simplest robust format is one JSON object per line (JSONL): appending is atomic enough, partial files remain readable, and `pandas.read_json(path, lines=True)` loads it.

```python
import json, os, tempfile, time, platform
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X, y = torch.randn(600, 8), torch.randint(0, 2, (600,))
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)

logdir = tempfile.mkdtemp()
path = os.path.join(logdir, "metrics.jsonl")
config = {"lr": 1e-2, "batch_size": 50, "seed": 0, "torch": torch.__version__, "python": platform.python_version()}
with open(path, "w") as f:
    f.write(json.dumps({"type": "config", **config}) + "\n")

step = 0
for epoch in range(3):
    t0 = time.perf_counter()
    for xb, yb in zip(X.split(50), y.split(50)):
        loss = nn.functional.cross_entropy(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 4 == 0:
            with open(path, "a") as f:
                f.write(json.dumps({"type": "train", "step": step, "loss": round(loss.item(), 4),
                                    "lr": opt.param_groups[0]["lr"]}) + "\n")
    with open(path, "a") as f:
        f.write(json.dumps({"type": "epoch", "epoch": epoch, "seconds": round(time.perf_counter() - t0, 3)}) + "\n")

records = [json.loads(line) for line in open(path)]
print("records:", len(records), " types:", sorted({r["type"] for r in records}))
print("train steps logged:", [r["step"] for r in records if r["type"] == "train"])
print("first train record:", [r for r in records if r["type"] == "train"][0])
```

What you should see:

```text
records: 13  types: ['config', 'epoch', 'train']
train steps logged: [4, 8, 12, 16, 20, 24, 28, 32, 36]
first train record: {'type': 'train', 'step': 4, 'loss': 0.7048, 'lr': 0.01}
```

The configuration line comes first, followed by train and epoch records. Because each line is complete JSON, a crash mid-run loses at most the line being written.

### The `logging` module and smoothed losses

Python's standard `logging` gives timestamps, levels and simultaneous output to console and file. For display, a raw mini-batch loss is noisy; show an exponential moving average $\bar\ell_t=\beta\bar\ell_{t-1}+(1-\beta)\ell_t$ with bias correction $\bar\ell_t/(1-\beta^t)$ (the same correction Adam uses for its moments; [Chapter 8](08-losses-optimizers.md)).

```python
import logging, sys
import torch
torch.set_num_threads(1)

logger = logging.getLogger("trainer")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
logger.addHandler(handler)

class SmoothedValue:
    def __init__(self, beta=0.9):
        self.beta, self.avg, self.t = beta, 0.0, 0
    def update(self, x):
        self.t += 1
        self.avg = self.beta * self.avg + (1 - self.beta) * x
        return self.avg / (1 - self.beta ** self.t)    # bias-corrected

torch.manual_seed(0)
sm = SmoothedValue(0.9)
for t in range(1, 31):
    raw = 1.0 / t + 0.2 * torch.randn(()).item()       # noisy, decreasing "loss"
    s = sm.update(raw)
    if t in (1, 10, 30):
        logger.info("step %d raw %.3f smoothed %.3f", t, raw, s)
```

What you should see (no timestamps here because we chose a short format; add `%(asctime)s` in real runs):

```text
INFO trainer: step 1 raw 1.308 smoothed 1.308
INFO trainer: step 10 raw 0.019 smoothed 0.176
INFO trainer: step 30 raw -0.110 smoothed 0.039
```

At step 1 the bias-corrected average equals the raw value; later it tracks the trend with far less noise.

### External trackers

TensorBoard, Weights & Biases, MLflow and Aim all follow the same pattern: create a writer/run with the config, call `log(scalar, step)` repeatedly, close at the end. They are not required for this course, and we never let a tracker be the only copy of the results. The TensorBoard API looks like this:

```python
# no-check  (needs the tensorboard package)
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir="runs/exp1")
writer.add_text("config", str(config))
for step, loss in enumerate(losses):
    writer.add_scalar("train/loss", loss, step)
writer.add_scalar("val/acc", val_acc, epoch)
writer.close()
```

!!! warning "Logging pitfalls"
    * Logging `loss` (the tensor) instead of `loss.item()` into a Python list keeps every step's autograd graph alive: a memory leak ([Chapter 12](12-debugging-profiling.md)).
    * Logging the learning rate *before* `scheduler.step()` in one place and after it in another makes curves misaligned by one step.
    * Logging the step counter as `epoch * len(loader) + i` breaks when you resume with a different batch size; keep a global step counter in the checkpoint.

## 10.5 Checkpointing and resuming

A checkpoint has two jobs with different requirements:

* **A model artifact** for inference or fine-tuning: the `state_dict` of the model (plus the config needed to rebuild the architecture). Small, portable, loadable with `weights_only=True`.
* **A training snapshot** to resume after a crash, a pre-emption on a cluster, or a wall-time limit: everything that influences the future of the run.

The training snapshot must contain:

| Item | Why |
|---|---|
| `model.state_dict()` | parameters **and buffers** (BatchNorm running statistics) |
| `optimizer.state_dict()` | momentum buffers, Adam moments, per-parameter step counts, param-group hyperparameters |
| `scheduler.state_dict()` | its `last_epoch` counter and internal state (e.g. `ReduceLROnPlateau` patience) |
| `scaler.state_dict()` | mixed-precision loss scale ([Chapter 23](23-performance.md)) |
| epoch, global step, best metric, early-stopping counter | loop state |
| RNG states: `torch`, `numpy`, `random`, data-loader generator(s) | data order, dropout masks, augmentations |
| config, code version | to know what produced it |

### Save and load with `torch.save` / `torch.load`

`torch.save` pickles an arbitrary Python object, storing tensors efficiently (zip archive, one record per storage, shared storages preserved). `torch.load` unpickles it. Since PyTorch 2.6 `torch.load` defaults to `weights_only=True`, which uses a restricted unpickler that only accepts tensors, primitive types, dicts, lists, tuples and a small allow-list of classes. This protects you from arbitrary code execution when loading a checkpoint someone sent you — a pickle can run any code — and it forces you to store state in plain types.

```python
import io, random
import numpy as np
import torch
torch.set_num_threads(1)

state = {"step": 10, "rng_numpy": np.random.get_state()}
buf = io.BytesIO(); torch.save(state, buf); buf.seek(0)
try:
    torch.load(buf, weights_only=True)
except Exception as e:
    print("weights_only refuses numpy objects:", type(e).__name__)

def numpy_state_to_plain(st):
    name, keys, pos, has_gauss, cached = st
    return {"name": name, "keys": torch.from_numpy(keys.astype(np.int64)), "pos": int(pos),
            "has_gauss": int(has_gauss), "cached": float(cached)}

def numpy_state_from_plain(d):
    return (d["name"], d["keys"].numpy().astype(np.uint32), d["pos"], d["has_gauss"], d["cached"])

np.random.seed(3)
state = {"step": 10, "rng_numpy": numpy_state_to_plain(np.random.get_state()),
         "rng_python": random.getstate(), "rng_torch": torch.get_rng_state()}
buf = io.BytesIO(); torch.save(state, buf); buf.seek(0)
loaded = torch.load(buf, weights_only=True)
expected = np.random.rand(3)
np.random.set_state(numpy_state_from_plain(loaded["rng_numpy"]))
print("numpy stream restored:", np.allclose(np.random.rand(3), expected))
print("python state type after load:", type(loaded["rng_python"]).__name__)
```

What you should see:

```text
weights_only refuses numpy objects: UnpicklingError
numpy stream restored: True
python state type after load: tuple
```

The NumPy RNG state contains a NumPy array, which the safe loader refuses; converting it to a tensor plus plain Python values makes the checkpoint loadable with `weights_only=True`, and the restored stream continues exactly where it left off.

!!! warning "`weights_only=False` is a security decision"
    Only pass `weights_only=False` for files you created yourself. For third-party files prefer `weights_only=True` or the `safetensors` format. If you need to allow a specific class, use `torch.serialization.add_safe_globals([...])` rather than turning the protection off.

### Bit-exact resume: the test that matters

The definitive test of a checkpointing implementation: train for $2E$ epochs straight; separately, train $E$ epochs, save, throw everything away, rebuild from scratch with a *different* seed, load, train $E$ more. The final parameters must be **identical** (not merely close). The script below uses dropout (consumes the global torch RNG), a shuffling `DataLoader` with its own generator, Adam (has state) and a step scheduler (has state).

```python
import os, tempfile
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

def make_data():
    g = torch.Generator().manual_seed(123)
    X = torch.randn(256, 6, generator=g)
    y = (X[:, :3].sum(1) > 0).long()
    return TensorDataset(X, y)

def build(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(make_data(), batch_size=32, shuffle=True, generator=gen)
    return model, opt, sched, gen, loader

def train_epochs(model, opt, sched, loader, n):
    model.train()
    for _ in range(n):
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            opt.step()
        sched.step()

def save_ckpt(path, model, opt, sched, gen, epoch):
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "epoch": epoch}
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)                       # atomic on POSIX

def load_ckpt(path, model, opt, sched, gen):
    state = torch.load(path, weights_only=True)
    model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"]); gen.set_state(state["gen"])
    torch.set_rng_state(state["torch_rng"])
    return state["epoch"]

# A: 6 epochs straight
mA, oA, sA, gA, lA = build(seed=0)
train_epochs(mA, oA, sA, lA, 6)

# B: 3 epochs, save, rebuild with another seed, load, 3 more
mB, oB, sB, gB, lB = build(seed=0)
train_epochs(mB, oB, sB, lB, 3)
path = os.path.join(tempfile.mkdtemp(), "ckpt.pt")
save_ckpt(path, mB, oB, sB, gB, epoch=3)
del mB, oB, sB, gB, lB
mB, oB, sB, gB, lB = build(seed=999)           # deliberately different
start = load_ckpt(path, mB, oB, sB, gB)
train_epochs(mB, oB, sB, lB, 6 - start)

same = all(torch.equal(a, b) for a, b in zip(mA.state_dict().values(), mB.state_dict().values()))
print("resumed run bit-identical:", same)
print("lr after 6 epochs:", oA.param_groups[0]["lr"], oB.param_groups[0]["lr"])
```

What you should see:

```text
resumed run bit-identical: True
lr after 6 epochs: 0.000375 0.000375
```

Both runs end with the learning rate $3\times10^{-3}\cdot0.5^3=3.75\times10^{-4}$ (the `StepLR` halved it after epochs 2, 4 and 6). Delete any one item from the checkpoint and the test fails: without `"gen"` the data order differs, without `"torch_rng"` the dropout masks differ, without `"opt"` Adam restarts its moments, without `"sched"` the scheduler's epoch counter restarts, so the decays happen at the wrong epochs (the current LR value itself comes back with the optimizer's `param_groups`). Try it (Exercise 10.13.6).

Three details in that script deserve attention:

* **Atomic writes.** `torch.save` to the final path can be interrupted half-way (wall-time kill, full disk), leaving a corrupt file that *replaces* your last good checkpoint. Writing to a temporary file in the same directory and then calling `os.replace` makes the switch atomic on POSIX filesystems: you either have the old file or the new one.
* **Order of `load_state_dict` calls.** The optimizer must be constructed with the *same parameters in the same order* before loading its state: the optimizer `state_dict` refers to parameters by integer position, not by name.
* **When the loader's generator is consumed.** A `DataLoader` with `shuffle=True` draws from its generator when you call `iter(loader)` (at the start of each epoch), so saving the generator state at an epoch boundary captures the next epoch's permutation. With `num_workers > 0`, worker seeds are also derived from it (10.7).

### Mid-epoch resumption

For long epochs (large datasets, pre-emptible cluster jobs) you also want to resume *inside* an epoch. Save the epoch's permutation seed (or the generator state at the start of the epoch) and the number of batches already consumed; on resume, regenerate the same permutation and skip that many batches. Skipping by iterating the loader is wasteful when data loading is expensive; a custom sampler that starts at an offset is better:

```python
import torch
from torch.utils.data import Sampler
torch.set_num_threads(1)

class ResumableRandomSampler(Sampler):
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0
    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)   # permutation is a pure function of (seed, epoch)
        perm = torch.randperm(self.n, generator=g).tolist()
        return iter(perm[self.start:])
    def __len__(self):
        return self.n - self.start

s = ResumableRandomSampler(10, seed=7)
s.set_epoch(2)
full = list(s)
s.set_epoch(2, start=6)                 # "crashed" after 6 samples
print(full)
print(list(s), "== tail:", list(s) == full[6:])
```

What you should see:

```text
[0, 5, 8, 7, 6, 2, 9, 1, 4, 3]
[9, 1, 4, 3] == tail: True
```

The permutation is a pure function of `(seed, epoch)`, so nothing but two integers needs to be saved. This is the same idea as `DistributedSampler.set_epoch` ([Chapter 24](24-distributed-training.md)).

### Loading in a different setting

* **`map_location`** — a checkpoint saved on GPU stores device tags; `torch.load(path, map_location="cpu")` remaps all storages on load. Then move the model with `.to(device)`; build the optimizer *after* moving the model, or load the optimizer state after moving (optimizer `load_state_dict` casts state to the device and dtype of the matching parameters).
* **Prefixes** — `nn.DataParallel`/DDP wrappers store keys as `module.xxx`; `torch.compile` stores `_orig_mod.xxx`. Strip prefixes or save `model.module.state_dict()` / the uncompiled model's state.
* **Partial loading** — `load_state_dict(sd, strict=False)` returns `missing_keys` and `unexpected_keys`; always inspect them rather than ignoring them.

```python
import torch
from torch import nn
torch.set_num_threads(1)

src = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
wrapped_sd = {"module." + k: v for k, v in src.state_dict().items()}    # as saved from a DDP wrapper
print(list(wrapped_sd)[:2])

dst = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
try:
    dst.load_state_dict(wrapped_sd)
except RuntimeError as e:
    print("strict load fails:", str(e).splitlines()[0])

clean = {k.removeprefix("module."): v for k, v in wrapped_sd.items()}
print(dst.load_state_dict(clean))

# fine-tuning: new head with a different number of classes
ft = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 5))
body = {k: v for k, v in clean.items() if not k.startswith("2.")}
res = ft.load_state_dict(body, strict=False)
print("missing:", res.missing_keys, " unexpected:", res.unexpected_keys)
```

What you should see:

```text
['module.0.weight', 'module.0.bias']
strict load fails: Error(s) in loading state_dict for Sequential:
<All keys matched successfully>
missing: ['2.weight', '2.bias']  unexpected: []
```

`load_state_dict` returns a named tuple; with `strict=True` and a perfect match it prints `<All keys matched successfully>`.

!!! tip "Keep the last *k* checkpoints, plus the best"
    A reasonable policy: save `last.pt` every epoch (or every $N$ minutes, which is what matters for pre-emption), keep the last two or three (in case the newest is the corrupt one), and save `best.pt` (model weights only) whenever the validation metric improves. On SLURM, ask for a signal before the wall-time kill (`#SBATCH --signal=USR1@300`), catch it in Python with `signal.signal`, save, and requeue ([Appendix C](../appendices/c-gpu-cluster-setup.md)).

## 10.6 Early stopping and model selection

Validation loss typically falls, flattens, then rises as the model starts to fit noise. **Early stopping** monitors a validation metric and stops after it has failed to improve by at least `min_delta` for `patience` consecutive evaluations, then restores the best weights. Viewed as regularization, early stopping limits how far the parameters travel from initialization; for linear least squares with gradient descent it is closely related to $L_2$ regularization with strength $\propto 1/(\eta t)$ ([Chapter 11](11-init-norm-regularization.md)).

```python
import copy
import torch
torch.set_num_threads(1)

class EarlyStopping:
    """Stop when `metric` has not improved by min_delta for `patience` checks."""
    def __init__(self, patience=5, min_delta=0.0, mode="min"):
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best = float("inf") if mode == "min" else -float("inf")
        self.counter, self.best_state, self.best_epoch = 0, None, -1

    def improved(self, value):
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def step(self, value, model, epoch):
        """Return True if training should stop."""
        if self.improved(value):
            self.best, self.counter, self.best_epoch = value, 0, epoch
            self.best_state = copy.deepcopy(model.state_dict())     # a real copy
        else:
            self.counter += 1
        return self.counter >= self.patience

    def state_dict(self):          # so that early stopping survives a resume
        return {"best": self.best, "counter": self.counter, "best_epoch": self.best_epoch}
    def load_state_dict(self, d):
        self.best, self.counter, self.best_epoch = d["best"], d["counter"], d["best_epoch"]

es = EarlyStopping(patience=3, min_delta=0.01)
model = torch.nn.Linear(1, 1)
val_curve = [1.0, 0.8, 0.7, 0.695, 0.69, 0.72, 0.75]
for epoch, v in enumerate(val_curve):
    stop = es.step(v, model, epoch)
    print(f"epoch {epoch} val {v:.3f} best {es.best:.3f} counter {es.counter} stop {stop}")
    if stop:
        break
```

What you should see:

```text
epoch 0 val 1.000 best 1.000 counter 0 stop False
epoch 1 val 0.800 best 0.800 counter 0 stop False
epoch 2 val 0.700 best 0.700 counter 0 stop False
epoch 3 val 0.695 best 0.700 counter 1 stop False
epoch 4 val 0.690 best 0.700 counter 2 stop False
epoch 5 val 0.720 best 0.700 counter 3 stop True
```

Epochs 3 and 4 improve the raw value but not by `min_delta=0.01`, so they count toward patience; epoch 5 is the third non-improving check and training stops, with the best epoch being 2 (value 0.70). Note that 0.69 would have been the best *raw* value: `min_delta` deliberately ignores improvements smaller than the noise you expect.

### The `state_dict()` aliasing bug

`model.state_dict()` returns an `OrderedDict` whose tensors **share storage with the live parameters** (they are detached views, not copies). Saving it in a variable and continuing to train silently changes your "best" snapshot:

```python
import copy
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Linear(2, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.5)
best_alias = model.state_dict()                       # BUG: references
best_copy = copy.deepcopy(model.state_dict())         # correct
best_clone = {k: v.detach().clone() for k, v in model.state_dict().items()}   # also correct
w0 = model.weight.detach().clone()

model(torch.randn(8, 2)).pow(2).mean().backward()
opt.step()

print("alias still equals the initial weights:", torch.equal(best_alias["weight"], w0))
print("alias follows the live weights:      ", torch.equal(best_alias["weight"], model.weight))
print("deepcopy kept the initial weights:   ", torch.equal(best_copy["weight"], w0))
print("clone kept the initial weights:      ", torch.equal(best_clone["weight"], w0))
print("shares memory:", best_alias["weight"].data_ptr() == model.weight.data_ptr())
```

What you should see:

```text
alias still equals the initial weights: False
alias follows the live weights:       True
deepcopy kept the initial weights:    True
clone kept the initial weights:       True
shares memory: True
```

The aliased "snapshot" moved with the model. `torch.save(model.state_dict(), path)` is safe (it writes the current values to disk); keeping the dict in memory is not.

!!! warning "Early-stopping pitfalls"
    * Restoring the best weights is easy to forget: after the loop, call `model.load_state_dict(es.best_state)` (or load `best.pt`), otherwise you evaluate the last, worse model.
    * Noisy validation metrics trigger premature stopping; increase `patience`, smooth the metric, or evaluate on a larger validation set.
    * With a learning-rate schedule that decays to zero (cosine, linear), the final model is often the best one and early stopping mostly serves as a budget guard. With `ReduceLROnPlateau`, make the early-stopping patience larger than the scheduler's patience, so the LR gets a chance to drop first.
    * Selecting the best epoch with the *test* set is leakage.

## 10.7 Reproducibility

"Reproducible" has levels:

1. **Same machine, same software, same seed → bitwise identical results.** Achievable on CPU; on GPU it needs deterministic algorithms.
2. **Different hardware or library versions → statistically equivalent results.** Bitwise equality is not expected: floating-point addition is not associative, so different reduction orders (different BLAS kernels, thread counts, GPU models) give different rounding.
3. **Scientific reproducibility → same conclusions across seeds.** Report mean ± standard deviation (or a confidence interval) over several seeds (10.11).

### Sources of randomness and how to control them

| Source | Control |
|---|---|
| parameter initialization, dropout, `torch.rand*` | `torch.manual_seed(s)` (seeds CPU and all CUDA devices) |
| NumPy-based augmentation | `np.random.seed(s)` or better a local `np.random.default_rng(s)` |
| Python `random` | `random.seed(s)` |
| `DataLoader` shuffling | `generator=torch.Generator().manual_seed(s)` |
| `DataLoader` workers | worker seeds derive from the base seed; NumPy/`random` inside workers need `worker_init_fn` |
| non-deterministic kernels (GPU atomics, cuDNN autotuning) | `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.benchmark = False`, env `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| `PYTHONHASHSEED` (set iteration order) | set in the environment before Python starts |

```python
import os, random
import numpy as np
import torch
torch.set_num_threads(1)

def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                 # also seeds every CUDA device
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed for deterministic cuBLAS
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    # torch already seeds each worker with base_seed + worker_id; propagate to numpy and random
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def run(seed):
    seed_everything(seed)
    model = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.Dropout(0.2), torch.nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    X, y = torch.randn(200, 5), torch.randn(200, 1)
    noise = np.random.rand()                # numpy-based randomness also controlled
    for _ in range(20):
        opt.zero_grad()
        ((model(X) - y) ** 2).mean().backward()
        opt.step()
    return model[0].weight.sum().item(), noise

a, b, c = run(0), run(0), run(1)
print("seed 0 twice identical:", a == b)
print("seed 1 differs:        ", a != c)
print("deterministic mode on: ", torch.are_deterministic_algorithms_enabled())
```

What you should see:

```text
seed 0 twice identical: True
seed 1 differs:         True
deterministic mode on:  True
```

!!! warning "Reproducibility pitfalls"
    * **Seeding once at import time** and then calling code whose RNG consumption depends on configuration (e.g. an extra layer) shifts every later random number. Use *separate* generators for data order, augmentation and initialization if you want to vary one without perturbing the others.
    * `torch.use_deterministic_algorithms(True)` raises a `RuntimeError` when an operation has no deterministic implementation (on GPU, e.g. some `index_add_`/`scatter_add_` backward paths, `histc`); `warn_only=True` turns errors into warnings during exploration.
    * Thread count changes CPU reduction order: `torch.set_num_threads(1)` versus 8 may change the last bits of a sum.
    * Determinism costs speed on GPU (no autotuned cuDNN algorithms, no atomics). Use it for debugging and regression tests; for big sweeps, rely on multi-seed statistics.

### Worker seeding with NumPy augmentation

Each `DataLoader` worker is a separate process; PyTorch seeds the worker's `torch` RNG with `base_seed + worker_id`, where `base_seed` is drawn from the loader's generator every epoch. NumPy's global RNG is not reseeded, so with the `fork` start method every worker inherits the *same* NumPy state and produces identical "random" augmentations. Since PyTorch 1.9 the default worker initialization also seeds Python's `random`, and NumPy is seeded too in recent releases, but an explicit `worker_init_fn` like `seed_worker` above documents intent and protects you across versions. In-process (`num_workers=0`) this is a non-issue, which is why our examples use the main process.

## 10.8 Gradient accumulation

When a batch of size $B$ does not fit in memory, split it into $k$ micro-batches of size $b=B/k$, run forward and backward on each without stepping, and step once. Because `backward()` accumulates, the summed gradient is
$$
\sum_{j=1}^{k}\nabla_\theta\Big(\frac{1}{b}\sum_{i\in B_j}\ell_i\Big)=k\cdot\nabla_\theta\Big(\frac1B\sum_{i\in B}\ell_i\Big),
$$
so each micro-batch loss must be divided by $k$ to reproduce the large-batch mean gradient exactly. With unequal micro-batches (the last one is short, or token counts differ in language models), divide each micro-batch's *summed* loss by the total count $B=\sum_j b_j$ instead.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 1))
X, y = torch.randn(96, 10), torch.randn(96, 1)

# reference: one big batch of 96
model.zero_grad()
nn.functional.mse_loss(model(X), y).backward()
g_ref = [p.grad.clone() for p in model.parameters()]

# accumulation over k=4 equal micro-batches, loss / k
k = 4
model.zero_grad()
for xb, yb in zip(X.chunk(k), y.chunk(k)):
    (nn.functional.mse_loss(model(xb), yb) / k).backward()
print("equal micro-batches match:", all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(g_ref, model.parameters())))

# unequal micro-batches 40 + 40 + 16: divide summed loss by total N
model.zero_grad()
N = len(X)
for xb, yb in zip(X.split(40), y.split(40)):
    (nn.functional.mse_loss(model(xb), yb, reduction="sum") / N).backward()
print("unequal, sum/N matches:   ", all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(g_ref, model.parameters())))

# the common mistake with unequal sizes: mean per micro-batch / number of micro-batches
model.zero_grad()
chunks = list(zip(X.split(40), y.split(40)))
for xb, yb in chunks:
    (nn.functional.mse_loss(model(xb), yb) / len(chunks)).backward()
err = max((a - p.grad).abs().max().item() for a, p in zip(g_ref, model.parameters()))
print(f"unequal, mean/k max error:  {err:.4f}")
```

What you should see:

```text
equal micro-batches match: True
unequal, sum/N matches:    True
unequal, mean/k max error:  0.1517
```

Equal micro-batches with `loss / k` and unequal micro-batches with `sum / N` reproduce the big-batch gradient to rounding error; the naive `mean / k` on unequal chunks gives the short chunk too much weight.

### A training loop with accumulation

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(500, 10)
y = (X @ torch.randn(10, 1) + 0.1 * torch.randn(500, 1))
loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True,
                    generator=torch.Generator().manual_seed(0))
model = nn.Linear(10, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.05)
accum = 4                                    # effective batch 64
n_updates = 0
for epoch in range(15):
    model.train()
    opt.zero_grad()
    for i, (xb, yb) in enumerate(loader, start=1):
        loss = nn.functional.mse_loss(model(xb), yb) / accum
        loss.backward()
        if i % accum == 0 or i == len(loader):   # also step on the leftover micro-batches
            opt.step()
            opt.zero_grad()
            n_updates += 1
print("micro-batches per epoch:", len(loader), " optimizer updates per epoch:", n_updates // 15)
print(f"final full-data MSE: {nn.functional.mse_loss(model(X), y).item():.4f}")
```

What you should see:

```text
micro-batches per epoch: 32  optimizer updates per epoch: 8
final full-data MSE: 0.0104
```

32 micro-batches per epoch give 8 optimizer updates. The final MSE is close to the noise level $0.01$.

!!! warning "When accumulation is *not* equivalent to a big batch"
    * **BatchNorm** normalizes with micro-batch statistics, so the forward pass itself differs. Use GroupNorm/LayerNorm ([Chapter 11](11-init-norm-regularization.md)) or accept the difference.
    * The **leftover** micro-batches at the end of an epoch form a smaller effective batch (the `i == len(loader)` branch above); with `loss / accum` that last update is also scaled down. Either drop it, or use the `sum / N` normalization per update.
    * **Schedulers and step counters** count optimizer updates, not micro-batches: `OneCycleLR(total_steps=...)` must be given `epochs * ceil(len(loader) / accum)`.
    * **Gradient clipping** must happen once, just before `opt.step()`, on the accumulated gradient.
    * In **DDP**, wrap the non-final micro-batches in `with model.no_sync():` to avoid an all-reduce per micro-batch ([Chapter 24](24-distributed-training.md)).

## 10.9 Schedulers, clipping and other per-step machinery

[Chapter 8](08-losses-optimizers.md) explained each learning-rate scheduler and clipping method; here we only fix *where* they go in the loop.

* **Per-iteration schedulers** (`OneCycleLR`, `CyclicLR`, warmup + cosine with `LambdaLR` defined over steps) are stepped after every `optimizer.step()`.
* **Per-epoch schedulers** (`StepLR`, `MultiStepLR`, `CosineAnnealingLR` defined over epochs) are stepped once per epoch, after the training batches.
* **`ReduceLROnPlateau`** is stepped with a metric, after validation: `sched.step(val_loss)`.
* Always call `optimizer.step()` **before** `scheduler.step()`; the opposite order skips the first value of the schedule and PyTorch warns about it.
* **Clipping** goes between `backward()` and `step()`; `clip_grad_norm_` returns the total norm *before* clipping, which is worth logging.

```python
import math
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
model = nn.Linear(4, 1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
total, warmup = 100, 10
def lr_lambda(step):                       # linear warmup then cosine decay, as a multiplier
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

lrs, norms = [], []
for step in range(total):
    x, y = torch.randn(32, 4), torch.randn(32, 1)
    opt.zero_grad()
    nn.functional.mse_loss(model(x), y).backward()
    norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())
    lrs.append(opt.param_groups[0]["lr"])    # lr actually used for this step
    opt.step()
    sched.step()
print("lr at steps 0, 9, 10, 55, 99:", [f"{lrs[i]:.2e}" for i in (0, 9, 10, 55, 99)])
print(f"mean pre-clip grad norm: {sum(norms) / len(norms):.3f}")
```

What you should see:

```text
lr at steps 0, 9, 10, 55, 99: ['1.00e-04', '1.00e-03', '1.00e-03', '5.00e-04', '3.05e-07']
mean pre-clip grad norm: 1.404
```

The learning rate is $10^{-4}$ at step 0, ramps linearly to $10^{-3}$ over 10 steps, then follows a half cosine to almost zero at step 99. Recording `param_groups[0]["lr"]` *before* `opt.step()` logs the value actually used for that update.

## 10.10 A reusable `Trainer`

Every project ends up with a trainer. The goal is not a framework (PyTorch Lightning, Hugging Face `Trainer`, Ignite and Composer exist), but a short, readable class you fully understand and can modify for research. Ours follows three principles:

1. **The loop stays visible.** `fit` → `train_epoch` → `train_step` are plain methods you can read top to bottom and override.
2. **Extensions are callbacks.** Early stopping, checkpointing, logging and custom diagnostics hook into named events (`on_fit_start`, `on_epoch_end`, ...) instead of growing `if` statements in the loop.
3. **State is explicit.** Everything needed to resume lives in `trainer.state_dict()`.

```python
import copy, math, os, tempfile, time
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

class Callback:
    def on_fit_start(self, trainer): pass
    def on_epoch_end(self, trainer, logs): pass
    def on_fit_end(self, trainer): pass
    def state_dict(self): return {}
    def load_state_dict(self, d): pass

class Trainer:
    def __init__(self, model, optimizer, loss_fn, train_loader, val_loader=None,
                 scheduler=None, sched_interval="epoch", metric_fns=None, accum_steps=1,
                 clip_norm=None, max_epochs=10, callbacks=(), device="cpu"):
        self.model, self.opt, self.loss_fn = model.to(device), optimizer, loss_fn
        self.train_loader, self.val_loader = train_loader, val_loader
        self.sched, self.sched_interval = scheduler, sched_interval
        self.metric_fns = metric_fns or {}
        self.accum, self.clip_norm, self.max_epochs = accum_steps, clip_norm, max_epochs
        self.callbacks, self.device = list(callbacks), device
        self.epoch, self.global_step, self.history, self.stop = 0, 0, [], False

    # ---- one optimization step over `accum` micro-batches is handled in train_epoch
    def train_epoch(self):
        self.model.train()
        total, n, n_batches = torch.zeros(()), 0, len(self.train_loader)
        self.opt.zero_grad(set_to_none=True)
        for i, (xb, yb) in enumerate(self.train_loader, start=1):
            xb, yb = xb.to(self.device), yb.to(self.device)
            loss = self.loss_fn(self.model(xb), yb)
            (loss / self.accum).backward()
            total += loss.detach() * len(xb)
            n += len(xb)
            if i % self.accum == 0 or i == n_batches:
                if self.clip_norm is not None:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.global_step += 1
                if self.sched is not None and self.sched_interval == "step":
                    self.sched.step()
        return {"train_loss": (total / n).item()}

    @torch.no_grad()
    def evaluate(self, loader, prefix="val"):
        self.model.eval()
        total, n, preds, targets = torch.zeros(()), 0, [], []
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            out = self.model(xb)
            total += self.loss_fn(out, yb) * len(xb)
            n += len(xb)
            preds.append(out.cpu()); targets.append(yb.cpu())
        logs = {f"{prefix}_loss": (total / n).item()}
        out, tgt = torch.cat(preds), torch.cat(targets)
        for name, fn in self.metric_fns.items():
            logs[f"{prefix}_{name}"] = fn(out, tgt)
        return logs

    def fit(self):
        for cb in self.callbacks: cb.on_fit_start(self)
        while self.epoch < self.max_epochs and not self.stop:
            t0 = time.perf_counter()
            logs = self.train_epoch()
            if self.val_loader is not None:
                logs.update(self.evaluate(self.val_loader))
            if self.sched is not None and self.sched_interval == "epoch":
                if isinstance(self.sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.sched.step(logs["val_loss"])
                else:
                    self.sched.step()
            logs.update(epoch=self.epoch, lr=self.opt.param_groups[0]["lr"],
                        seconds=round(time.perf_counter() - t0, 3))
            self.history.append(logs)
            self.epoch += 1                      # epoch counts *completed* epochs
            for cb in self.callbacks: cb.on_epoch_end(self, logs)
        for cb in self.callbacks: cb.on_fit_end(self)
        return self.history

    # ---- full training state for resumption
    def state_dict(self):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                "sched": self.sched.state_dict() if self.sched else None,
                "epoch": self.epoch, "global_step": self.global_step, "history": self.history,
                "torch_rng": torch.get_rng_state(),
                "callbacks": [cb.state_dict() for cb in self.callbacks]}
    def load_state_dict(self, d):
        self.model.load_state_dict(d["model"]); self.opt.load_state_dict(d["opt"])
        if self.sched: self.sched.load_state_dict(d["sched"])
        self.epoch, self.global_step, self.history = d["epoch"], d["global_step"], d["history"]
        torch.set_rng_state(d["torch_rng"])
        for cb, s in zip(self.callbacks, d["callbacks"]): cb.load_state_dict(s)

class EarlyStop(Callback):
    def __init__(self, monitor="val_loss", mode="min", patience=5, min_delta=0.0, restore_best=True):
        self.monitor, self.mode, self.patience, self.min_delta = monitor, mode, patience, min_delta
        self.restore_best, self.best, self.counter, self.best_state, self.best_epoch = restore_best, None, 0, None, -1
    def on_epoch_end(self, trainer, logs):
        v = logs[self.monitor]
        better = self.best is None or (v < self.best - self.min_delta if self.mode == "min" else v > self.best + self.min_delta)
        if better:
            self.best, self.counter, self.best_epoch = v, 0, logs["epoch"]
            self.best_state = copy.deepcopy(trainer.model.state_dict())
        else:
            self.counter += 1
            trainer.stop = self.counter >= self.patience
    def on_fit_end(self, trainer):
        if self.restore_best and self.best_state is not None:
            trainer.model.load_state_dict(self.best_state)
    def state_dict(self):
        return {"best": self.best, "counter": self.counter, "best_epoch": self.best_epoch, "best_state": self.best_state}
    def load_state_dict(self, d):
        self.best, self.counter, self.best_epoch, self.best_state = d["best"], d["counter"], d["best_epoch"], d["best_state"]

class Checkpoint(Callback):
    def __init__(self, directory, every=1):
        self.dir, self.every = directory, every
    def on_epoch_end(self, trainer, logs):
        if trainer.epoch % self.every == 0:
            tmp = os.path.join(self.dir, "last.pt.tmp")
            torch.save(trainer.state_dict(), tmp)
            os.replace(tmp, os.path.join(self.dir, "last.pt"))

def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()

# ---------------- demo: two-moons-like classification ----------------
def make_moons(n, noise, g):
    t = torch.rand(n, generator=g) * math.pi
    lab = torch.randint(0, 2, (n,), generator=g)
    x = torch.stack([torch.cos(t), torch.sin(t)], 1)
    x[lab == 1] = torch.stack([1 - torch.cos(t[lab == 1]), 0.5 - torch.sin(t[lab == 1])], 1)
    return x + noise * torch.randn(n, 2, generator=g), lab

g = torch.Generator().manual_seed(0)
X, y = make_moons(1200, 0.15, g)
tr, va = TensorDataset(X[:900], y[:900]), TensorDataset(X[900:], y[900:])

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
train_loader = DataLoader(tr, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))
val_loader = DataLoader(va, batch_size=256)
ckdir = tempfile.mkdtemp()
es = EarlyStop(monitor="val_acc", mode="max", patience=4)
trainer = Trainer(model, opt, nn.CrossEntropyLoss(), train_loader, val_loader,
                  scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30),
                  metric_fns={"acc": accuracy}, accum_steps=2, clip_norm=5.0, max_epochs=30,
                  callbacks=[es, Checkpoint(ckdir)])
hist = trainer.fit()
for h in hist[::5]:
    print(f"epoch {h['epoch']:2d} train {h['train_loss']:.3f} val {h['val_loss']:.3f} acc {h['val_acc']:.3f} lr {h['lr']:.2e}")
print("stopped after", len(hist), "epochs; best epoch", es.best_epoch, "best acc", round(es.best, 4))
print("restored model acc:", round(trainer.evaluate(val_loader)["val_acc"], 4))
print("checkpoint exists:", os.path.exists(os.path.join(ckdir, "last.pt")))
```

What you should see:

```text
epoch  0 train 0.540 val 0.397 acc 0.810 lr 2.99e-03
epoch  5 train 0.074 val 0.114 acc 0.947 lr 2.71e-03
epoch 10 train 0.029 val 0.070 acc 0.970 lr 2.11e-03
stopped after 12 epochs; best epoch 7 best acc 0.97
restored model acc: 0.97
checkpoint exists: True
```

Training stops once validation accuracy has not improved for four epochs; `on_fit_end` restores the best weights, so re-evaluating the restored model reproduces the best validation accuracy exactly. The checkpoint holds the full trainer state, including the early-stopping callback's counter and best weights, so a resumed run continues the patience count rather than starting it over.

!!! tip "Design notes"
    * The trainer collects predictions on CPU during evaluation so arbitrary metrics (AUROC, F1) can be computed on the full split; for huge validation sets, switch to streaming metrics (10.3).
    * `epoch` counts *completed* epochs. Off-by-one bugs between "epoch I am in" and "epochs done" are the most common resume bug; pick one convention and test it.
    * For multi-GPU or mixed precision, extend `train_epoch` (autocast + `GradScaler`, `no_sync`) — see [Chapter 23](23-performance.md) and [Chapter 24](24-distributed-training.md). For `torch.compile`, compile the model before passing it in.
    * Resist adding every feature. When the trainer needs fifty arguments, a research project is better served by copying the loop and editing it.

## 10.11 The final evaluation protocol: test sets, seeds and uncertainty

A single number from a single run hides two sources of variability: **sampling noise** of the test set (finite $N$) and **training noise** (seed-dependent initialization and data order). Report both.

**Test-set noise.** For accuracy $\hat p$ on $N$ independent test examples, the binomial standard error is $\sqrt{\hat p(1-\hat p)/N}$. At $\hat p=0.9$ and $N=1000$ that is about $0.0095$ — a 95 % interval of roughly $\pm1.9$ percentage points. Differences smaller than this between two models evaluated on the *same* test set can still be significant if you use a **paired** test (both models see the same examples), e.g. McNemar's test on the discordant pairs, or a paired bootstrap.

**Seed noise.** Train $S$ runs with different seeds and report mean $\pm$ standard deviation, or a $t$-interval $\bar x\pm t_{0.975,S-1}\,s/\sqrt S$. Compare two configurations with a paired design (same seeds for both).

```python
import torch
from scipy import stats
torch.set_num_threads(1)

torch.manual_seed(0)
# pretend accuracies of two configurations over 8 seeds (paired by seed)
base = 0.900 + 0.006 * torch.randn(8)
new = base + 0.004 + 0.003 * torch.randn(8)       # true improvement 0.4 points
for name, v in [("baseline", base), ("new", new)]:
    m, s = v.mean().item(), v.std().item()
    half = stats.t.ppf(0.975, len(v) - 1) * s / len(v) ** 0.5
    print(f"{name:8s} {m:.4f} +- {s:.4f}  (95% CI [{m - half:.4f}, {m + half:.4f}])")
t_unpaired = stats.ttest_ind(new.numpy(), base.numpy())
t_paired = stats.ttest_rel(new.numpy(), base.numpy())
print(f"unpaired t-test p = {t_unpaired.pvalue:.4f}")
print(f"paired   t-test p = {t_paired.pvalue:.4f}")
```

What you should see:

```text
baseline 0.8988 +- 0.0076  (95% CI [0.8924, 0.9051])
new      0.9020 +- 0.0076  (95% CI [0.8956, 0.9083])
unpaired t-test p = 0.4183
paired   t-test p = 0.0041
```

The two confidence intervals overlap and the unpaired test cannot separate the configurations, but the paired test — which cancels the seed-to-seed variation shared by both configurations — detects the improvement. Pairing is free statistical power: always run competing configurations on the same seeds and the same splits.

!!! warning "Protocol pitfalls"
    * **Choosing the seed** that looks best and reporting only it is a form of test-set overfitting.
    * **Retraining on train+val** after model selection is fine (and common when data are scarce), but then you cannot early-stop on validation: fix the number of epochs from the selection runs (scaled by the data ratio if needed).
    * **Hyperparameter search on the test set**, even "just to check", invalidates the final number. If it happened, say so, or collect a fresh test set.
    * **Distribution shift** — the test set must resemble deployment. For science, consider out-of-distribution test sets (new chemistry, larger systems, other temperatures) in addition to an in-distribution one.

## 10.12 Worked examples

### 10.12.1 A physical law, end to end: the period of a large-amplitude pendulum

The period of a simple pendulum of length $L$ released from angle $\theta_0$ is exactly
$$
T(L,\theta_0)=4\sqrt{L/g}\;K\!\big(\sin^2(\theta_0/2)\big),
$$
where $K(m)$ is the complete elliptic integral of the first kind (`scipy.special.ellipk` uses the parameter $m=k^2$). For small angles $K\to\pi/2$ and $T\to2\pi\sqrt{L/g}$. We learn $T$ from noisy "measurements" with the full protocol: split, train-only standardization, early stopping with best restoration, a single final test evaluation, and comparison against the small-angle formula.

```python
import copy, math
import torch
from torch import nn
from scipy.special import ellipk
torch.set_num_threads(1)

torch.manual_seed(0)
g_acc = 9.81
N = 3000
L = 0.2 + 1.8 * torch.rand(N)                         # meters
theta0 = (5 + 165 * torch.rand(N)) * math.pi / 180    # 5 to 170 degrees
T_true = 4 * torch.sqrt(L / g_acc) * torch.from_numpy(ellipk(torch.sin(theta0 / 2).pow(2).numpy())).float()
T_meas = T_true * (1 + 0.005 * torch.randn(N))        # 0.5 % measurement noise
X = torch.stack([L, theta0], 1)

perm = torch.randperm(N)
tr, va, te = perm[:2100], perm[2100:2550], perm[2550:]
mu, sd = X[tr].mean(0), X[tr].std(0)                  # train-only statistics
ymu, ysd = T_meas[tr].mean(), T_meas[tr].std()
norm = lambda x: (x - mu) / sd

model = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
best, best_state, patience, bad = float("inf"), None, 15, 0
gen = torch.Generator().manual_seed(0)
for epoch in range(300):
    model.train()
    for idx in tr[torch.randperm(len(tr), generator=gen)].split(64):
        loss = nn.functional.mse_loss(model(norm(X[idx])).squeeze(1), (T_meas[idx] - ymu) / ysd)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        val = nn.functional.mse_loss(model(norm(X[va])).squeeze(1), (T_meas[va] - ymu) / ysd).item()
    sched.step(val)
    if val < best - 1e-5:
        best, best_state, bad, best_epoch = val, copy.deepcopy(model.state_dict()), 0, epoch
    else:
        bad += 1
        if bad >= patience:
            break
model.load_state_dict(best_state)
print(f"stopped at epoch {epoch}, best epoch {best_epoch}, final lr {opt.param_groups[0]['lr']:.1e}")

with torch.no_grad():                                   # the one and only test evaluation
    pred = model(norm(X[te])).squeeze(1) * ysd + ymu
mae_ms = (pred - T_true[te]).abs().mean().item() * 1000
small = 2 * math.pi * torch.sqrt(L[te] / g_acc)
print(f"test MAE vs true period: {mae_ms:.2f} ms  (noise level ~{0.005 * T_true[te].mean().item() * 1000 * 0.8:.1f} ms)")
print(f"small-angle formula MAE: {(small - T_true[te]).abs().mean().item() * 1000:.1f} ms")
big = theta0[te] > 2.6
print(f"MAE for theta0 > 149 deg: net {(pred - T_true[te])[big].abs().mean().item() * 1000:.2f} ms, "
      f"small-angle {(small - T_true[te])[big].abs().mean().item() * 1000:.0f} ms")
```

What you should see:

```text
stopped at epoch 122, best epoch 107, final lr 9.4e-05
test MAE vs true period: 8.40 ms  (noise level ~10.6 ms)
small-angle formula MAE: 641.3 ms
MAE for theta0 > 149 deg: net 21.49 ms, small-angle 2088 ms
```

Walk-through:

* **Data.** $T$ grows without bound as $\theta_0\to\pi$, so the hard region is large amplitudes; we cap at 170°. Measurements carry 0.5 % noise.
* **Splits and scaling.** 70/15/15 random split; input and target standardization use training statistics only. Standardizing the target matters: periods are around 1–5 s, and an unscaled MSE would set a different effective learning rate.
* **Loop.** `ReduceLROnPlateau` halves the learning rate when validation stalls; early stopping with patience 15 (larger than the scheduler's 5, so the LR gets several chances to drop) and `deepcopy` of the best state.
* **Result.** The network's test MAE against the *true* period (8.4 ms) is below the mean absolute measurement noise (about 10.6 ms, i.e. $0.8\times0.5\,\%\times\bar T$, since $\mathbb E|z|\approx0.8$ for a standard normal): the network averages the noise of neighboring examples, while the small-angle formula is off by about 0.6 s on average (our angles go up to 170°) and by about 2 s at the largest amplitudes, where the network's error is still about 20 ms. The model has learned the elliptic-integral correction from data.

### 10.12.2 Surviving pre-emption: signal-driven checkpointing and requeue

On shared clusters a job can be killed at the wall-time limit or pre-empted. SLURM can send a signal (e.g. `SIGUSR1`) a few minutes before killing the job. The robust pattern: a signal handler sets a flag; the loop checks the flag at a safe point (after an optimizer step), saves an atomic checkpoint, and exits with a status that tells the job script to requeue. The next job finds `last.pt` and resumes. We simulate the signal by sending it to ourselves.

```python
import os, signal, tempfile
import torch
from torch import nn
torch.set_num_threads(1)

STOP = {"flag": False}
def handler(signum, frame):
    STOP["flag"] = True                         # do nothing heavy inside a signal handler
signal.signal(signal.SIGUSR1, handler)

ckpt_dir = tempfile.mkdtemp()
last = os.path.join(ckpt_dir, "last.pt")

def make():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    return model, opt

g_data = torch.Generator().manual_seed(1)
X = torch.randn(400, 3, generator=g_data)
y = torch.sin(X.sum(1, keepdim=True))
TOTAL_STEPS = 300

def job(preempt_at=None):
    model, opt = make()
    step, gen = 0, torch.Generator().manual_seed(2)
    if os.path.exists(last):
        st = torch.load(last, weights_only=True)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step = st["step"]; gen.set_state(st["gen"])
        print(f"  resumed at step {step}")
    while step < TOTAL_STEPS:
        idx = torch.randint(0, 400, (32,), generator=gen)
        loss = nn.functional.mse_loss(model(X[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step == preempt_at:
            os.kill(os.getpid(), signal.SIGUSR1)   # simulate the scheduler's warning
        if STOP["flag"]:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "gen": gen.get_state()}, last + ".tmp")
            os.replace(last + ".tmp", last)
            STOP["flag"] = False
            print(f"  signal received: saved at step {step}, exiting for requeue")
            return None
    return model

print("job 1"); job(preempt_at=120)
print("job 2"); m_resumed = job()
os.remove(last)
print("reference job"); m_ref = job()
same = all(torch.equal(a, b) for a, b in zip(m_resumed.parameters(), m_ref.parameters()))
print("pre-empted + resumed == uninterrupted:", same)
```

What you should see:

```text
job 1
  signal received: saved at step 120, exiting for requeue
job 2
  resumed at step 120
reference job
pre-empted + resumed == uninterrupted: True
```

In a real job script, exit with a dedicated code (say 3) after saving and let the batch script run `scontrol requeue $SLURM_JOB_ID` when it sees that code; see [Appendix C](../appendices/c-gpu-cluster-setup.md) for the `#SBATCH --signal` and `--requeue` options.

### 10.12.3 Cross-validated hyperparameter selection, then one test evaluation

We choose the weight decay of a small MLP on a scarce, noisy regression problem (300 points) with 5-fold cross-validation, then retrain on all non-test data with the chosen value and evaluate on the test set once.

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
def target(x):
    return torch.sin(3 * x[:, 0]) + 0.5 * x[:, 1] ** 2
X = torch.rand(380, 2) * 2 - 1
y = target(X) + 0.3 * torch.randn(380)
X_dev, y_dev, X_test, y_test = X[:300], y[:300], X[300:], y[300:]

def train_eval(Xtr, ytr, Xva, yva, wd, epochs=40, seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xtr), generator=g).split(60):
            opt.zero_grad()
            nn.functional.mse_loss(m(Xtr[idx]).squeeze(1), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        return nn.functional.mse_loss(m(Xva).squeeze(1), yva).item(), m

k = 5
folds = torch.randperm(300, generator=torch.Generator().manual_seed(0)).tensor_split(k)
results = {}
for wd in [0.0, 1.0, 10.0]:
    scores = []
    for j in range(k):
        va = folds[j]
        tr = torch.cat([folds[i] for i in range(k) if i != j])
        scores.append(train_eval(X_dev[tr], y_dev[tr], X_dev[va], y_dev[va], wd)[0])
    s = torch.tensor(scores)
    results[wd] = s.mean().item()
    print(f"wd={wd:5.1f}  CV MSE {s.mean():.4f} +- {s.std() / k ** 0.5:.4f}")
best_wd = min(results, key=results.get)
test_mse, _ = train_eval(X_dev, y_dev, X_test, y_test, best_wd)
print(f"chosen wd={best_wd}; test MSE {test_mse:.4f}  (noise floor {0.3 ** 2:.4f})")
```

What you should see:

```text
wd=  0.0  CV MSE 0.2142 +- 0.0113
wd=  1.0  CV MSE 0.2695 +- 0.0164
wd= 10.0  CV MSE 0.3639 +- 0.0347
chosen wd=0.0; test MSE 0.1234  (noise floor 0.0900)
```

Each configuration costs five trainings. The standard error across folds (`std / sqrt(k)`) shows how much of the difference between settings is meaningful. Note that AdamW's decoupled weight decay multiplies the weights by $1-\eta\lambda$ each step ([Chapter 11](11-init-norm-regularization.md)), so useful values of `weight_decay` are much larger than typical $L_2$ coefficients. Here the smallest decay wins: with a 40-epoch budget this small network is not yet overfitting the 240 training points of each fold, so extra shrinkage only adds bias (in Exercise 10.13.7 a much larger network on noisy labels is in the opposite regime). After selection we refit on all 300 development points with the fixed epoch budget and touch the test set exactly once; the test MSE is the honest estimate. It comes out lower than the CV estimate (0.123 against 0.214) partly because the final model sees 25 % more data than each fold model and partly because 80 test points give a noisy number — exactly the uncertainty that 10.12.4 quantifies.

### 10.12.4 Paired bootstrap for "is model B better than model A on this test set?"

When retraining is expensive, a paired bootstrap over test examples quantifies test-set noise for one pair of trained models. Resample test indices with replacement, recompute the *difference* of accuracies on each resample, and read off a percentile interval.

```python
import torch
torch.set_num_threads(1)

torch.manual_seed(0)
N = 2000
y = torch.randint(0, 2, (N,))
correct_A = torch.rand(N) < 0.86                   # model A correct on ~86 %
fixes = ~correct_A & (torch.rand(N) < 0.25)        # B fixes ~25 % of A's errors ...
breaks = correct_A & (torch.rand(N) < 0.02)        # ... and breaks ~2 % of A's successes
correct_B = (correct_A | fixes) & ~breaks

acc_A, acc_B = correct_A.float().mean().item(), correct_B.float().mean().item()
B = 5000
idx = torch.randint(0, N, (B, N))
diff = correct_B[idx].float().mean(1) - correct_A[idx].float().mean(1)
lo, hi = torch.quantile(diff, torch.tensor([0.025, 0.975])).tolist()
print(f"acc A {acc_A:.4f}  acc B {acc_B:.4f}  diff {acc_B - acc_A:+.4f}")
print(f"95% paired bootstrap CI of the difference: [{lo:+.4f}, {hi:+.4f}]")
print(f"fraction of resamples where B <= A: {(diff <= 0).float().mean().item():.4f}")

# McNemar's test uses only discordant pairs
b = (correct_A & ~correct_B).sum().item()     # A right, B wrong
c = (~correct_A & correct_B).sum().item()     # A wrong, B right
from scipy.stats import binomtest
print(f"discordant pairs: A-only {b}, B-only {c};  McNemar exact p = {binomtest(b, b + c, 0.5).pvalue:.4f}")
```

What you should see:

```text
acc A 0.8750  acc B 0.8940  diff +0.0190
95% paired bootstrap CI of the difference: [+0.0095, +0.0290]
fraction of resamples where B <= A: 0.0000
discordant pairs: A-only 32, B-only 70;  McNemar exact p = 0.0002
```

Only the discordant examples carry information about which model is better; McNemar's test and the paired bootstrap both exploit that, which is why they are far more sensitive than comparing two independent confidence intervals.

## 10.13 Exercises with full solutions

### Exercise 10.13.1 ★ — Find the five bugs

The loop below trains, but it contains five bugs. Find them, explain each, and write the corrected loop.

```python
# no-check
model = make_model()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
history = []
model.train()
for epoch in range(10):
    for xb, yb in train_loader:
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        history.append(loss)
    val_acc = sum((model(xb).argmax(1) == yb).float().mean() for xb, yb in val_loader) / len(val_loader)
    scheduler.step()
```

<details markdown="1"><summary>Solution</summary>

1. **No `opt.zero_grad()`** — gradients accumulate across all steps, so the effective step grows without bound.
2. **`history.append(loss)`** stores the tensor with its graph: memory grows every step. Use `loss.item()` (or `loss.detach()`).
3. **Validation in train mode** — dropout is active and BatchNorm running stats are updated with validation data. Wrap with `model.eval()`.
4. **Validation builds graphs** — no `torch.no_grad()`, wasting memory and time.
5. **Mean of batch means** for accuracy — biased when the last batch is short; also `model.train()` is called only once, so after the first validation the model would stay in eval mode (once bug 3 is fixed). Count correct predictions and divide by the number of examples, and call `model.train()` at the top of every epoch.

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

torch.manual_seed(0)
X, y = torch.randn(330, 5), torch.randint(0, 3, (330,))
train_loader = DataLoader(TensorDataset(X[:250], y[:250]), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X[250:], y[250:]), batch_size=32)
model = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
history = []
for epoch in range(10):
    model.train()                                   # fix 5b
    for xb, yb in train_loader:
        opt.zero_grad()                             # fix 1
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        history.append(loss.item())                 # fix 2
    model.eval()                                    # fix 3
    correct = n = 0
    with torch.no_grad():                           # fix 4
        for xb, yb in val_loader:
            correct += (model(xb).argmax(1) == yb).sum().item()
            n += len(yb)
    val_acc = correct / n                           # fix 5a
    scheduler.step()
print(len(history), "steps logged; types:", type(history[0]).__name__, "; val examples:", n)
```

What you should see:

```text
80 steps logged; types: float ; val examples: 80
```

The labels are random here, so accuracy is meaningless; the point is the structure: 8 batches × 10 epochs = 80 Python floats logged, and validation counts all 80 examples.

</details>

### Exercise 10.13.2 ★ — Micro versus macro F1

For the 3-class predictions below, compute accuracy, micro-F1 and macro-F1 from a confusion matrix. Show that micro-F1 equals accuracy for single-label multi-class problems, and explain why macro-F1 is lower here.

```python
# no-check
y_true = [0]*90 + [1]*8 + [2]*2
y_pred = [0]*88 + [1]*2 + [1]*5 + [0]*3 + [0]*2
```

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

y_true = torch.tensor([0] * 90 + [1] * 8 + [2] * 2)
y_pred = torch.tensor([0] * 88 + [1] * 2 + [1] * 5 + [0] * 3 + [0] * 2)
K = 3
cm = torch.bincount(y_true * K + y_pred, minlength=K * K).reshape(K, K)
print(cm)
tp = cm.diag().float()
fp = cm.sum(0).float() - tp
fn = cm.sum(1).float() - tp
prec = tp / (tp + fp).clamp(min=1)
rec = tp / (tp + fn).clamp(min=1)
f1 = torch.where(prec + rec > 0, 2 * prec * rec / (prec + rec), torch.zeros(()))
micro_p = tp.sum() / (tp.sum() + fp.sum())
micro_r = tp.sum() / (tp.sum() + fn.sum())
micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r)
print("per-class F1:", [round(v, 3) for v in f1.tolist()])
print(f"accuracy {tp.sum().item() / cm.sum().item():.3f}  micro-F1 {micro_f1.item():.3f}  macro-F1 {f1.mean().item():.3f}")
```

What you should see:

```text
tensor([[88,  2,  0],
        [ 3,  5,  0],
        [ 2,  0,  0]])
per-class F1: [0.962, 0.667, 0.0]
accuracy 0.930  micro-F1 0.930  macro-F1 0.543
```

* Every wrong prediction is simultaneously a false positive (for the predicted class) and a false negative (for the true class), so $\sum FP=\sum FN$ and micro-precision = micro-recall = accuracy; hence micro-F1 = accuracy.
* Class 2 (two examples) is never predicted, so its F1 is 0; macro-F1 averages it with equal weight and drops to 0.543, far below the 0.93 accuracy. Macro-F1 exposes poor performance on rare classes that accuracy hides.
* `clamp(min=1)` avoids $0/0$ for a class that is never predicted; scikit-learn's `zero_division` argument makes the same choice explicit.

</details>

### Exercise 10.13.3 ★ — Weights-only artifact round trip

Train a small classifier for a few steps, save **only** its `state_dict` to a file in a temporary directory, load it into a freshly constructed model with `weights_only=True`, and verify that predictions are identical. Then show that loading into a model with a different hidden width fails with a clear error.

<details markdown="1"><summary>Solution</summary>

```python
import os, tempfile
import torch
from torch import nn
torch.set_num_threads(1)

def make(hidden=16):
    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 2))

torch.manual_seed(0)
m = make()
opt = torch.optim.Adam(m.parameters(), lr=1e-2)
X, y = torch.randn(64, 4), torch.randint(0, 2, (64,))
for _ in range(20):
    opt.zero_grad(); nn.functional.cross_entropy(m(X), y).backward(); opt.step()

path = os.path.join(tempfile.mkdtemp(), "model.pt")
torch.save(m.state_dict(), path)
print("file size (bytes) > 0:", os.path.getsize(path) > 0)

m2 = make()
m2.load_state_dict(torch.load(path, weights_only=True))
m.eval(); m2.eval()
with torch.no_grad():
    print("identical predictions:", torch.equal(m(X), m2(X)))

try:
    make(hidden=32).load_state_dict(torch.load(path, weights_only=True))
except RuntimeError as e:
    print("size mismatch detected:", "size mismatch" in str(e))
```

What you should see:

```text
file size (bytes) > 0: True
identical predictions: True
size mismatch detected: True
```

Line by line: the model is trained for 20 full-batch steps; `torch.save(m.state_dict(), path)` writes only tensors; a fresh `make()` provides the architecture (the state dict does not contain code); `weights_only=True` is sufficient because a state dict is an `OrderedDict` of tensors; equality is exact because both models perform the same operations on the same values. A width mismatch raises `RuntimeError` listing every `size mismatch for 0.weight ...`.

</details>

### Exercise 10.13.4 ★ — Epoch accuracy with and without `drop_last`

Using 1000 examples and batch size 64, compute the epoch accuracy of a fixed predictor (a) correctly, (b) as the mean of batch accuracies with `drop_last=False`, (c) with `drop_last=True`. Explain each difference.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

torch.manual_seed(0)
correct = torch.rand(1000) < 0.8
correct[-40:] = False                    # the last 40 examples are hard
ds = TensorDataset(correct.float())
print(f"(a) true accuracy           {correct.float().mean().item():.4f}")
l1 = DataLoader(ds, batch_size=64, drop_last=False)
print(f"(b) mean of batch means     {torch.stack([b[0].mean() for b in l1]).mean().item():.4f}  batches={len(l1)}")
l2 = DataLoader(ds, batch_size=64, drop_last=True)
seen = sum(len(b[0]) for b in l2)
print(f"(c) drop_last, weighted     {sum(b[0].sum() for b in l2).item() / seen:.4f}  seen={seen}")
```

What you should see:

```text
(a) true accuracy           0.7610
(b) mean of batch means     0.7432  batches=16
(c) drop_last, weighted     0.7927  seen=960
```

(a) is the definition. (b) gives the 40-example last batch (all wrong) the same weight as each full batch, pulling the average down. (c) silently skips the last 40 examples, i.e. evaluates on a different, easier set. Never use `drop_last=True` for evaluation.

</details>

### Exercise 10.13.5 ★★ — A rotating, atomic checkpoint manager

Write `CheckpointManager(directory, keep=3)` with `save(state, step)` that writes `ckpt_{step:08d}.pt` atomically, deletes all but the newest `keep` files, and `latest()` that returns the path of the newest checkpoint or `None`. Test it with 6 saves.

<details markdown="1"><summary>Solution</summary>

```python
import glob, os, tempfile
import torch
torch.set_num_threads(1)

class CheckpointManager:
    def __init__(self, directory, keep=3):
        self.dir, self.keep = directory, keep
        os.makedirs(directory, exist_ok=True)
    def _all(self):
        return sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))   # zero-padded => lexicographic = numeric
    def save(self, state, step):
        final = os.path.join(self.dir, f"ckpt_{step:08d}.pt")
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")         # same filesystem as final
        os.close(fd)
        try:
            torch.save(state, tmp)
            os.replace(tmp, final)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        for old in self._all()[:-self.keep]:
            os.remove(old)
        return final
    def latest(self):
        files = self._all()
        return files[-1] if files else None

d = tempfile.mkdtemp()
mgr = CheckpointManager(d, keep=3)
print("latest before any save:", mgr.latest())
for step in [100, 200, 300, 400, 500, 600]:
    mgr.save({"step": step, "w": torch.full((2,), float(step))}, step)
print([os.path.basename(p) for p in mgr._all()])
st = torch.load(mgr.latest(), weights_only=True)
print("latest step:", st["step"], " no temp files left:", not glob.glob(os.path.join(d, "*.tmp")))
```

What you should see:

```text
latest before any save: None
['ckpt_00000400.pt', 'ckpt_00000500.pt', 'ckpt_00000600.pt']
latest step: 600  no temp files left: True
```

Explanation: zero-padding the step makes lexicographic order equal numeric order; `mkstemp` in the *same* directory guarantees `os.replace` is a rename on one filesystem (a cross-filesystem move is not atomic); the `finally` block cleans up a temp file if `torch.save` raised; old files are deleted only after the new one is safely in place.

</details>

### Exercise 10.13.6 ★★ — Which checkpoint items are necessary?

Using the bit-exact resume test from 10.5, remove one item at a time (`gen`, `torch_rng`, `opt`, `sched`) from what is restored and report which removals break bit-exactness. Predict the answer before running.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(1)

def build(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(123)
    X = torch.randn(128, 6, generator=g); y = (X[:, :3].sum(1) > 0).long()
    model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 2))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True, generator=gen)
    return model, opt, sched, gen, loader

def train(model, opt, sched, loader, n):
    model.train()
    for _ in range(n):
        for xb, yb in loader:
            opt.zero_grad(); nn.functional.cross_entropy(model(xb), yb).backward(); opt.step()
        sched.step()

ref = build(0); train(ref[0], ref[1], ref[2], ref[4], 4)

for skip in [None, "gen", "torch_rng", "opt", "sched"]:
    m, o, s, g, l = build(0); train(m, o, s, l, 2)
    snap = {"model": {k: v.clone() for k, v in m.state_dict().items()},
            "opt": o.state_dict(), "sched": s.state_dict(),
            "gen": g.get_state(), "torch_rng": torch.get_rng_state()}
    import copy; snap = copy.deepcopy(snap)
    m, o, s, g, l = build(7)                         # fresh objects, other seed
    m.load_state_dict(snap["model"])
    if skip != "opt": o.load_state_dict(snap["opt"])
    if skip != "sched": s.load_state_dict(snap["sched"])
    if skip != "gen": g.set_state(snap["gen"])
    if skip != "torch_rng": torch.set_rng_state(snap["torch_rng"])
    train(m, o, s, l, 2)
    same = all(torch.equal(a, b) for a, b in zip(ref[0].state_dict().values(), m.state_dict().values()))
    print(f"skip {str(skip):10s} -> bit-identical: {same}")
```

What you should see:

```text
skip None       -> bit-identical: True
skip gen        -> bit-identical: False
skip torch_rng  -> bit-identical: False
skip opt        -> bit-identical: False
skip sched      -> bit-identical: False
```

Every item is necessary: the loader generator fixes the batch order, the global torch RNG fixes the dropout masks, the optimizer state carries Adam's moments and step counts (bias correction) and the current learning rate in its `param_groups`, and the scheduler state carries its epoch counter: without it, the fresh `StepLR` counts from zero again and the decay that should happen after epoch 3 never happens in this run.

A subtlety worth knowing: with `step_size=1` the scheduler state would *appear* unnecessary. `StepLR` is "chainable": at a decay step it multiplies the *current* group learning rate by `gamma`, and that current value was already restored with the optimizer's `param_groups`. Whenever the decay depends on the counter (`step_size > 1`, milestones, cosine, warmup), the counter matters. Save the scheduler state anyway; an ablation that "passes" by accident is not a proof.

</details>

### Exercise 10.13.7 ★★ — Early stopping on a maximized metric, with restoration

Implement early stopping that monitors validation **accuracy** (`mode="max"`), with patience 5, on an MLP trained on noisy labels so that it overfits. Report the best epoch, the last epoch, and verify that after restoration the model's validation accuracy equals the best value.

<details markdown="1"><summary>Solution</summary>

```python
import copy
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
X = torch.randn(400, 10)
y = (X[:, 0] + X[:, 1] > 0).long()
flip = torch.rand(400) < 0.25
y = torch.where(flip, 1 - y, y)                   # 25 % label noise invites overfitting
Xtr, ytr, Xva, yva = X[:200], y[:200], X[200:], y[200:]

model = nn.Sequential(nn.Linear(10, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
def val_acc():
    model.eval()
    with torch.no_grad():
        return (model(Xva).argmax(1) == yva).float().mean().item()

best, best_state, best_epoch, counter, patience = -1.0, None, -1, 0, 5
for epoch in range(200):
    model.train()
    for idx in torch.randperm(200).split(20):
        opt.zero_grad(); nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx]).backward(); opt.step()
    acc = val_acc()
    if acc > best:                                  # mode="max", min_delta=0
        best, best_state, best_epoch, counter = acc, copy.deepcopy(model.state_dict()), epoch, 0
    else:
        counter += 1
        if counter >= patience:
            break
last_acc = acc
model.load_state_dict(best_state)
print(f"best epoch {best_epoch} acc {best:.3f}; stopped at epoch {epoch} with acc {last_acc:.3f}")
print("restored acc equals best:", val_acc() == best)
```

What you should see:

```text
best epoch 2 acc 0.620; stopped at epoch 7 with acc 0.575
restored acc equals best: True
```

Because `mode="max"`, improvement means `acc > best`. With accuracy (a coarse metric on 200 examples, steps of 0.005) ties are common; a tie does not count as improvement here, which favors the earlier model. Restoring the deep-copied state reproduces the best accuracy exactly.

</details>

### Exercise 10.13.8 ★★ — Token-weighted gradient accumulation

Variable-length sequences are padded to the length of each micro-batch. The correct loss is the mean over all *real* tokens in the accumulated batch. Write the accumulation loop with a padding mask and verify that its gradient equals that of one big batch with the global token mean.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
torch.set_num_threads(1)

torch.manual_seed(0)
V, D = 20, 8
emb, head = nn.Embedding(V, D), nn.Linear(D, V)
params = list(emb.parameters()) + list(head.parameters())
lengths = torch.tensor([3, 9, 4, 12, 5, 7])
seqs = [torch.randint(0, V, (int(n),)) for n in lengths]

def token_losses(batch):
    L = max(len(s) for s in batch)
    tok = torch.zeros(len(batch), L, dtype=torch.long)
    mask = torch.zeros(len(batch), L, dtype=torch.bool)
    for i, s in enumerate(batch):
        tok[i, :len(s)] = s; mask[i, :len(s)] = True
    logits = head(emb(tok[:, :-1]))                       # predict next token
    loss = nn.functional.cross_entropy(logits.reshape(-1, V), tok[:, 1:].reshape(-1), reduction="none")
    return loss, mask[:, 1:].reshape(-1)

# reference: all six sequences in one batch, mean over real target tokens
for p in params: p.grad = None
l, m = token_losses(seqs)
(l[m].sum() / m.sum()).backward()
ref = [p.grad.clone() for p in params]

# accumulation over three micro-batches of two sequences
total_tokens = sum(len(s) - 1 for s in seqs)
for p in params: p.grad = None
for j in range(0, 6, 2):
    l, m = token_losses(seqs[j:j + 2])
    (l[m].sum() / total_tokens).backward()
print("token-weighted accumulation matches:", all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(ref, params)))

# naive: mean per micro-batch / 3
for p in params: p.grad = None
for j in range(0, 6, 2):
    l, m = token_losses(seqs[j:j + 2])
    (l[m].mean() / 3).backward()
print("naive per-micro-batch mean matches:  ", all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(ref, params)))
print("total target tokens:", total_tokens)
```

What you should see:

```text
token-weighted accumulation matches: True
naive per-micro-batch mean matches:   False
total target tokens: 34
```

The total number of target tokens (34) must be known before the first backward of the accumulated step: count it from the micro-batches up front (it is cheap: just the lengths). In distributed training the count must also be all-reduced across ranks.

</details>

### Exercise 10.13.9 ★★ — Decoupling randomness with separate generators

Show that with a single global seed, adding an extra (unused) layer to the model changes the data order of a shuffling loader that uses the global RNG, and that giving the loader its own generator removes the coupling.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
torch.set_num_threads(1)

def first_batch(extra_layer, own_generator):
    torch.manual_seed(0)
    layers = [nn.Linear(4, 4)] + ([nn.Linear(4, 4)] if extra_layer else [])
    model = nn.Sequential(*layers)                       # initialization consumes global RNG
    gen = torch.Generator().manual_seed(0) if own_generator else None
    loader = DataLoader(list(range(10)), batch_size=5, shuffle=True, generator=gen)
    return next(iter(loader)).tolist()

for own in (False, True):
    a, b = first_batch(False, own), first_batch(True, own)
    print(f"own generator={own}:  {a} vs {b}  same={a == b}")
```

What you should see:

```text
own generator=False:  [2, 6, 7, 9, 0] vs [8, 9, 5, 1, 0]  same=False
own generator=True:  [3, 7, 5, 2, 0] vs [3, 7, 5, 2, 0]  same=True
```

Without its own generator the loader draws its permutation seed from the global RNG *after* initialization has consumed a different number of random numbers, so architecture changes silently change the data order, confounding ablations. A dedicated generator makes the data order a function of its own seed only.

</details>

### Exercise 10.13.10 ★★ — `OneCycleLR` with gradient accumulation

With 103 micro-batches per epoch, accumulation of 4 and 5 epochs, compute the correct `total_steps` for `OneCycleLR`, run the schedule, and confirm that it ends exactly at the final learning rate without raising. Show what happens if you pass `epochs * len(loader)` instead.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
torch.set_num_threads(1)

def run(total_steps, n_micro=103, accum=4, epochs=5):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=total_steps)
    updates, last_used = 0, None
    for _ in range(epochs):
        for i in range(1, n_micro + 1):
            if i % accum == 0 or i == n_micro:
                last_used = opt.param_groups[0]["lr"]      # lr used by this update
                opt.step(); sched.step(); updates += 1
    return updates, last_used

correct = 5 * math.ceil(103 / 4)
u, lr = run(correct)
print(f"correct total_steps {correct}: {u} updates, lr of the last update {lr:.1e}")
wrong = 5 * 103
u, lr = run(wrong)
print(f"wrong total_steps {wrong}: {u} updates, lr of the last update {lr:.4f} (schedule only {u / wrong:.0%} complete)")
try:
    run(correct - 1)
except ValueError as e:
    print("too few steps raises:", str(e)[:60])
```

What you should see:

```text
correct total_steps 130: 130 updates, lr of the last update 4.0e-07
wrong total_steps 515: 130 updates, lr of the last update 0.0941 (schedule only 25% complete)
too few steps raises: Tried to step 130 times. The specified number of total steps
```

Each epoch performs $\lceil 103/4\rceil=26$ updates (25 full groups plus a leftover of 3 micro-batches), so `total_steps = 130`, and the last update uses the minimum learning rate `max_lr / (div_factor * final_div_factor)` $=0.1/(25\cdot10^4)=4\times10^{-7}$. (We record the LR *before* each `opt.step()`; after the very last `sched.step()` the scheduler has already moved one position past the end of the schedule, so reading `param_groups` after the loop shows a value that is never used.) Counting micro-batches stretches the schedule by $4\times$: training ends while the learning rate is still near its peak. Too few steps raises a `ValueError` on the extra `step()`.

</details>

### Exercise 10.13.11 ★★ — Streaming approximate AUROC with a histogram

Exact AUROC needs all scores. Implement a streaming approximation that accumulates two 1000-bin histograms of sigmoid scores (positives and negatives) and integrates. Compare with the exact rank AUROC on 100 000 examples fed in batches.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from scipy.stats import rankdata
torch.set_num_threads(1)

class StreamingAUROC:
    def __init__(self, bins=1000):
        self.bins = bins
        self.pos = torch.zeros(bins, dtype=torch.float64)
        self.neg = torch.zeros(bins, dtype=torch.float64)
    def update(self, probs, labels):
        idx = (probs * self.bins).long().clamp(0, self.bins - 1)
        self.pos += torch.bincount(idx[labels == 1], minlength=self.bins)
        self.neg += torch.bincount(idx[labels == 0], minlength=self.bins)
    def compute(self):
        # P(score_pos > score_neg) + 0.5 P(same bin)
        neg_below = torch.cumsum(self.neg, 0) - self.neg
        num = (self.pos * neg_below).sum() + 0.5 * (self.pos * self.neg).sum()
        return (num / (self.pos.sum() * self.neg.sum())).item()

torch.manual_seed(0)
labels = (torch.rand(100_000) < 0.2).long()
logits = torch.randn(100_000) + 1.5 * labels
probs = torch.sigmoid(logits)
m = StreamingAUROC()
for p, l in zip(probs.split(4096), labels.split(4096)):
    m.update(p, l)
ranks = torch.from_numpy(rankdata(probs.numpy()))
npos = labels.sum().item(); nneg = len(labels) - npos
exact = ((ranks[labels == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)).item()
print(f"streaming {m.compute():.5f}   exact {exact:.5f}")
```

What you should see:

```text
streaming 0.85638   exact 0.85637
```

The memory cost is two fixed arrays regardless of the dataset size, and the error is bounded by the probability mass of positive–negative pairs that fall into the same bin (each such pair is counted as ½). It is small when scores are spread out; for very peaked scores, bin in logit space instead.

</details>

### Exercise 10.13.12 ★★★ — Bit-exact mid-epoch resumption

Using the `ResumableRandomSampler` idea from 10.5, train an MLP for 2 epochs of 10 batches each, "crash" after batch 13 (in the second epoch), save, rebuild, resume from the exact batch, and verify bit-identical parameters against an uninterrupted run.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.utils.data import Sampler, DataLoader, TensorDataset
torch.set_num_threads(1)

class ResumableRandomSampler(Sampler):
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0
    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())
    def __len__(self):
        return self.n - self.start

g = torch.Generator().manual_seed(0)
X = torch.randn(80, 5, generator=g); y = torch.randn(80, 1, generator=g)
BS, EPOCHS = 8, 2

def build():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))
    return m, torch.optim.Adam(m.parameters(), lr=1e-2), ResumableRandomSampler(80, seed=5)

def run(m, opt, sampler, start_epoch=0, start_batch=0, crash_at=None):
    gstep = start_epoch * 10 + start_batch
    for epoch in range(start_epoch, EPOCHS):
        skip = start_batch if epoch == start_epoch else 0
        sampler.set_epoch(epoch, start=skip * BS)
        for xb, yb in DataLoader(TensorDataset(X, y), batch_size=BS, sampler=sampler):
            if gstep == crash_at:
                return {"model": {k: v.clone() for k, v in m.state_dict().items()},
                        "opt": opt.state_dict(), "epoch": epoch, "batch": gstep - epoch * 10}
            opt.zero_grad(); nn.functional.mse_loss(m(xb), yb).backward(); opt.step()
            gstep += 1
    return None

mA, oA, sA = build(); run(mA, oA, sA)
mB, oB, sB = build(); ck = run(mB, oB, sB, crash_at=13)
import copy; ck = copy.deepcopy(ck)
print("crashed at epoch", ck["epoch"], "batch", ck["batch"])
mC, oC, sC = build()
mC.load_state_dict(ck["model"]); oC.load_state_dict(ck["opt"])
run(mC, oC, sC, start_epoch=ck["epoch"], start_batch=ck["batch"])
print("bit-identical:", all(torch.equal(a, b) for a, b in zip(mA.parameters(), mC.parameters())))
```

What you should see:

```text
crashed at epoch 1 batch 3
bit-identical: True
```

Key points: (1) the permutation is a pure function of `(seed, epoch)`, so only `epoch` and `batch` need saving; (2) `start = batch * BS` skips exactly the consumed samples without loading them; (3) the global step is reconstructed from epoch and batch; (4) we snapshot the state *before* the step at the crash index, i.e. after 13 completed updates. No dropout here; with dropout, also save `torch.get_rng_state()`.

</details>

### Exercise 10.13.13 ★★★ — A learning-rate range test

Implement the LR range test (Smith, 2017): increase the learning rate exponentially from $10^{-6}$ to $10$ over 100 steps on a fresh copy of the model, record the smoothed loss, stop when the loss exceeds 4× its minimum, and suggest an LR one order of magnitude below the loss minimum. The model and optimizer used for real training must be untouched.

<details markdown="1"><summary>Solution</summary>

```python
import copy, math
import torch
from torch import nn
torch.set_num_threads(1)

def lr_range_test(model, opt_cls, loss_fn, batches, lr_min=1e-6, lr_max=10.0, steps=100, beta=0.9):
    model = copy.deepcopy(model)                         # never touch the real model
    opt = opt_cls(model.parameters(), lr=lr_min)
    gamma = (lr_max / lr_min) ** (1 / (steps - 1))
    lrs, losses, avg, best = [], [], 0.0, float("inf")
    for t in range(steps):
        xb, yb = batches[t % len(batches)]
        loss = loss_fn(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
        avg = beta * avg + (1 - beta) * loss.item()
        sm = avg / (1 - beta ** (t + 1))
        lrs.append(opt.param_groups[0]["lr"]); losses.append(sm)
        best = min(best, sm)
        if sm > 4 * best or math.isnan(sm):
            break
        for g in opt.param_groups:
            g["lr"] *= gamma
    i_min = min(range(len(losses)), key=losses.__getitem__)
    return lrs, losses, lrs[i_min] / 10

torch.manual_seed(0)
X = torch.randn(2000, 20); w = torch.randn(20, 1)
y = (X @ w > 0).long().squeeze(1)
batches = list(zip(X.split(64), y.split(64)))
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))
before = copy.deepcopy(model.state_dict())
lrs, losses, suggestion = lr_range_test(model, torch.optim.Adam, nn.CrossEntropyLoss(), batches)
print(f"stopped after {len(lrs)} steps at lr {lrs[-1]:.2e}; min smoothed loss {min(losses):.3f}, last {losses[-1]:.3f}")
print(f"suggested lr: {suggestion:.2e}")
print("original model untouched:", all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
```

What you should see:

```text
stopped after 84 steps at lr 7.39e-01; min smoothed loss 0.263, last 1.380
suggested lr: 1.23e-02
original model untouched: True
```

The exponential schedule multiplies the LR by $\gamma=(10^7)^{1/99}\approx1.18$ per step; the run stops early because the smoothed loss blows up past four times its minimum once the LR approaches 1, which is exactly the divergence the test is designed to find; the bias-corrected EMA smooths the noisy loss; deep-copying protects the caller's model. The suggestion is a starting point, not an oracle: confirm it with a short real run.

</details>

### Exercise 10.13.14 ★★★ — Bootstrap confidence interval for a test metric

Write `bootstrap_ci(metric_fn, preds, targets, B=2000, alpha=0.05, seed=0)` that returns the point estimate and a percentile confidence interval. Use it for macro-F1 on a 3-class problem with 600 test examples. Compare the width with the binomial formula for accuracy.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

def macro_f1(pred, y, K=3):
    cm = torch.bincount(y * K + pred, minlength=K * K).reshape(K, K).double()
    tp = cm.diag(); p = tp / cm.sum(0).clamp(min=1); r = tp / cm.sum(1).clamp(min=1)
    return torch.where(p + r > 0, 2 * p * r / (p + r), torch.zeros(())).mean().item()

def accuracy(pred, y):
    return (pred == y).double().mean().item()

def bootstrap_ci(metric_fn, preds, targets, B=2000, alpha=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(targets)
    stats = torch.tensor([metric_fn(preds[i], targets[i])
                          for i in torch.randint(0, n, (B, n), generator=g)])
    lo, hi = torch.quantile(stats, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=stats.dtype)).tolist()
    return metric_fn(preds, targets), lo, hi

torch.manual_seed(0)
y = torch.randint(0, 3, (600,))
pred = torch.where(torch.rand(600) < 0.8, y, torch.randint(0, 3, (600,)))
for name, fn in [("macro-F1", macro_f1), ("accuracy", accuracy)]:
    est, lo, hi = bootstrap_ci(fn, pred, y)
    print(f"{name:9s} {est:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  width {hi - lo:.4f}")
a = accuracy(pred, y)
print(f"binomial width for accuracy: {2 * 1.96 * (a * (1 - a) / 600) ** 0.5:.4f}")
```

What you should see:

```text
macro-F1  0.8679  95% CI [0.8412, 0.8948]  width 0.0536
accuracy  0.8683  95% CI [0.8417, 0.8950]  width 0.0533
binomial width for accuracy: 0.0541
```

The bootstrap width for accuracy agrees with the binomial normal approximation, which validates the implementation; for macro-F1, where no simple formula exists, the bootstrap is the practical tool. Resampling whole examples assumes they are independent: for grouped data (several frames per molecule) resample groups instead.

</details>

### Exercise 10.13.15 ★★★ — Grouped $k$-fold

Materials datasets often contain several entries per composition. Write `group_kfold(groups, k, seed)` that assigns whole groups to folds while roughly balancing fold sizes (greedy: sort groups by size descending, put each into the currently smallest fold after a seeded shuffle for ties). Verify no group appears in two folds and report fold sizes.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)

def group_kfold(groups, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    uniq, inverse, counts = torch.unique(groups, return_inverse=True, return_counts=True)
    order = torch.randperm(len(uniq), generator=g)            # random tie-breaking
    order = order[torch.argsort(counts[order], descending=True, stable=True)]
    fold_of_group = torch.empty(len(uniq), dtype=torch.long)
    sizes = [0] * k
    for gi in order.tolist():
        f = min(range(k), key=sizes.__getitem__)
        fold_of_group[gi] = f
        sizes[f] += counts[gi].item()
    fold_of_row = fold_of_group[inverse]
    for f in range(k):
        yield (fold_of_row != f).nonzero().squeeze(1), (fold_of_row == f).nonzero().squeeze(1)

torch.manual_seed(0)
n_groups = 60
group_sizes = torch.randint(1, 12, (n_groups,))
groups = torch.repeat_interleave(torch.arange(n_groups), group_sizes)   # e.g. composition ids
print("rows:", len(groups))
sizes, seen = [], {}
for f, (tr, va) in enumerate(group_kfold(groups, 5)):
    sizes.append(len(va))
    for gid in groups[va].unique().tolist():
        assert gid not in seen, "group leaked across folds"
        seen[gid] = f
    assert set(groups[tr].unique().tolist()).isdisjoint(groups[va].unique().tolist())
print("fold sizes:", sizes, " groups covered:", len(seen))
```

What you should see:

```text
rows: 425
fold sizes: [85, 85, 85, 85, 85]  groups covered: 60
```

The greedy "largest group into the smallest fold" heuristic balances fold sizes closely even though groups range from 1 to 11 rows. The assertions check the two leakage conditions: no group in two validation folds, and no group in both the training and validation part of any fold.

</details>

## 10.14 Projects

!!! example "Project 10.1 — Your own trainer library"
    Turn the `Trainer` of 10.10 into a small package with tests. Add: mixed precision (autocast + `GradScaler`, testable on CPU with bfloat16 autocast), a JSONL logger callback, a `CheckpointManager` (Exercise 10.13.5), automatic resume from `last.pt`, and gradient-norm logging. Write `pytest` tests for: bit-exact resume (10.5), accumulation equivalence (10.8), early-stopping restoration (10.6) and metric accumulation with an uneven last batch (10.3). Deliverable: a repository you will reuse in Chapters 13–22.

!!! example "Project 10.2 — How noisy are my numbers? (science angle)"
    Take a small scientific regression task — for example the formation energy of binary Lennard-Jones clusters computed with a cheap analytic potential, or the pendulum of 10.12.1 with added friction (solve the ODE with `scipy.integrate.solve_ivp`). Train the same configuration with 10 seeds and 5 different random splits (50 runs). Decompose the variance of the test MAE into seed variance and split variance (a two-way random-effects ANOVA). Which dominates? How many seeds do you need to resolve a 5 % improvement with a paired test at $p<0.05$?

!!! example "Project 10.3 — Pre-emption-proof training on a cluster"
    Write a SLURM job script (`--signal=USR1@120`, `--requeue`) and a training script that saves on the signal and every 15 minutes, keeps the last three checkpoints, and resumes automatically, including mid-epoch. Prove correctness by killing the job at random times five times and comparing the final weights with an uninterrupted run (bitwise on CPU, to a tolerance on GPU with deterministic algorithms).

!!! example "Project 10.4 — Learning curves and the data question"
    For a fixed model, train on 5 %, 10 %, 20 %, 40 % and 80 % of a synthetic dataset (several seeds each) and fit a power law $\text{error}(n)=a n^{-b}+c$ to the test error. Estimate how much data is needed to halve the error, and compare with what you get from choosing a bigger model at fixed data. This is the small-scale version of scaling-law studies ([Chapter 16](16-language-models.md)).

## 10.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Reliable model comparison with few, expensive runs | Variance decomposition (seeds, splits, data order), paired designs, sequential testing; benchmarks that report variance | NeurIPS Datasets & Benchmarks, JMLR, TMLR |
| Exactly reproducible large-scale training | Deterministic kernels at speed, batch-invariant reductions, deterministic collective communication | MLSys, SC, ICML |
| Automatic stopping and budget allocation | Learning-curve extrapolation, successive halving / Hyperband, Bayesian optimization with early stopping | ICML, NeurIPS, AutoML Conf |
| Fault-tolerant training at scale | Asynchronous, in-memory checkpointing, elastic restarts, redundant optimizer state | MLSys, OSDI, SOSP |
| Honest evaluation for scientific ML | Out-of-distribution splits (by chemistry, structure, temperature), uncertainty-aware metrics, leakage audits | npj Comput. Mater., Digital Discovery, Nature Machine Intelligence |

## 10.16 Summary

* The training step is `zero_grad → forward → loss → backward → step`; `backward` accumulates, so clearing is mandatory. `train()/eval()` switch layer behavior; `no_grad()/inference_mode()` switch autograd. You need both for evaluation.
* Train fits parameters, validation fits everything else, test is looked at once. Fit preprocessing on train only; split by group or time when rows are correlated; stratify for imbalance; use $k$-fold when data are scarce.
* Epoch metrics are sample-weighted: accumulate sums and counts (or confusion matrices, scores) and compute non-linear metrics (F1, AUROC, RMSE) once at the end.
* Log configuration once and metrics as JSON lines; never log tensors that hold graphs.
* A resumable checkpoint contains model, optimizer, scheduler, loop counters, callbacks and all RNG states; write it atomically and test bit-exact resume. Load untrusted files with `weights_only=True`.
* Early stopping needs a deep copy of the best state and restoration at the end; `state_dict()` returns references.
* Reproducibility: seed all RNGs, give the loader its own generator, seed workers, enable deterministic algorithms when debugging; report mean ± CI over seeds and compare configurations with paired tests.
* Gradient accumulation equals a big batch only with the right normalization (`/k` for equal micro-batches, `sum / N` in general) and without BatchNorm; schedulers count optimizer updates.

**Quiz:** [100 questions on this chapter](../quizzes/10-training-loop-quiz.md)

**Further reading:**

* PyTorch documentation: "Saving and Loading Models", `torch.load` (`weights_only`), "Reproducibility" notes, `torch.optim.lr_scheduler`, `torch.utils.data` (samplers, generators, worker seeding) — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
* L. Prechelt, "Early Stopping — But When?", in *Neural Networks: Tricks of the Trade* (1998).
* L. N. Smith, "Cyclical Learning Rates for Training Neural Networks", WACV (2017).
* X. Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks", MLSys (2021).
* T. G. Dietterich, "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms", Neural Computation (1998).
* S. Kapoor and A. Narayanan, "Leakage and the Reproducibility Crisis in Machine-Learning-Based Science", Patterns (2023).
* P. Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", arXiv (2017) — warmup and the linear scaling rule.
