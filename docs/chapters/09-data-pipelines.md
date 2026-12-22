# Chapter 9 — Data pipelines

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Write map-style `Dataset`s and streaming `IterableDataset`s for scientific and ML data, and compose them with `Subset`, `random_split`, `ConcatDataset` and `StackDataset`.
    2. Explain the pipeline inside `DataLoader` (sampler → batch sampler → fetcher → `collate_fn` → pinning) and predict batch shapes, counts and order.
    3. Choose and write samplers: sequential, random, weighted, subset, batch samplers, length-bucketing and token-budget batching.
    4. Write `collate_fn`s for variable-length sequences (padding, lengths, masks) and for graph-like data (concatenation with batch indices).
    5. Use multiple worker processes correctly: the `__main__` guard, seeding with `worker_init_fn` and generators, `get_worker_info` sharding, `persistent_workers`, `prefetch_factor`, `pin_memory`.
    6. Build transform pipelines and augmentation on tensors, compute normalization statistics on the training split only, and avoid data leakage.
    7. Shard data across processes with `DistributedSampler` and across ranks *and* workers for iterable datasets.
    8. Handle imbalanced and variable-length data, and diagnose and fix data-loading bottlenecks.

**Prerequisites:** [Chapter 2](02-tensors-basics.md) (tensors, NumPy interop), [Chapter 7](07-nn-module.md) (modules) and [Chapter 8](08-losses-optimizers.md) (losses, including class weights). Training-loop structure is in [Chapter 10](10-training-loop.md); this chapter is about feeding it.

---

## 9.1 The Dataset abstraction

PyTorch separates three questions that are easy to tangle together:

1. **What is one example?** A `Dataset` answers it: given an index (map-style) or by iteration (iterable-style), it returns one sample, typically a tuple `(input, target)` or a dict.
2. **In what order and grouping?** A `Sampler` produces indices; a batch sampler groups them.
3. **How do examples become a batch?** A `collate_fn` merges a list of samples into batched tensors.

`DataLoader` wires the three together and optionally runs the first and third in worker processes. Keeping the questions separate is what lets you change the order (shuffling, weighting, distributed sharding) without touching how a sample is read, and change batching (padding) without touching either.

### Map-style datasets

A map-style dataset implements `__len__` and `__getitem__(i)`. Nothing else is required: it is a protocol, and subclassing `torch.utils.data.Dataset` mainly gives you `+` (concatenation) and documentation value.

As a running example we use a synthetic spectroscopy dataset: each sample is a 1D spectrum made of a few Gaussian peaks on a noisy baseline, and the target is the class of material (which determines peak positions) plus a continuous property (a "band gap" that shifts the peaks).

```python
import math
import torch
from torch.utils.data import Dataset

class SyntheticSpectra(Dataset):
    """Spectra on a grid of n_points energies; label = material class, target = band gap."""
    peak_centers = torch.tensor([[1.0, 2.5, 4.0], [1.5, 3.0, 4.5], [0.8, 2.0, 3.6]])

    def __init__(self, n_samples, n_points=128, noise=0.05, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.energy = torch.linspace(0.0, 6.0, n_points)
        self.labels = torch.randint(0, 3, (n_samples,), generator=g)
        self.gaps = 0.5 + torch.rand(n_samples, generator=g)
        self.noise = noise * torch.randn(n_samples, n_points, generator=g)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        c, gap = self.labels[i], self.gaps[i]
        centers = self.peak_centers[c] + 0.3 * (gap - 1.0)            # the gap shifts all peaks
        spectrum = torch.exp(-((self.energy[:, None] - centers) ** 2) / 0.02).sum(1)
        return spectrum + self.noise[i], c, gap

ds = SyntheticSpectra(1000)
x, c, gap = ds[0]
print(len(ds), x.shape, x.dtype, c.item(), round(gap.item(), 4))
print("peak maxima near energies:", ds.energy[(x > 0.9 * x.max())].numpy().round(2))
```

What you should see:

```text
1000 torch.Size([128]) torch.float32 2 0.9575
peak maxima near energies: [0.76 0.8  1.98 2.03 3.54 3.59 3.64]
```

Each `__getitem__` builds one spectrum on demand. The randomness is drawn once in `__init__` with a private generator, so the dataset is **deterministic**: `ds[0]` returns the same spectrum every time and in every worker process. That is a design rule worth adopting: randomness that defines *the data* belongs to the dataset's construction; randomness that is *augmentation* belongs to a transform (Section 9.7).

### `TensorDataset` and in-memory data

If the whole dataset fits in memory as tensors, `TensorDataset(*tensors)` indexes all of them along the first dimension. For small and medium scientific datasets this is often the fastest possible pipeline (and for really small ones, indexing the tensors yourself with a random permutation is faster still: Section 9.11).

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(0)
X, y = torch.randn(10, 3), torch.arange(10)
ds = TensorDataset(X, y)
print(len(ds), [t.shape for t in ds[4]], ds[4][1].item())
print(ds[2:5][1])                       # slicing works because tensors support it
try:
    TensorDataset(torch.randn(10, 3), torch.arange(9))
except AssertionError as e:
    print("AssertionError:", e)
```

What you should see:

```text
10 [torch.Size([3]), torch.Size([])] 4
tensor([2, 3, 4])
AssertionError: Size mismatch between tensors
```

### Composing datasets: `Subset`, `random_split`, `ConcatDataset`, `StackDataset`

```python
import torch
from torch.utils.data import (TensorDataset, Subset, random_split,
                              ConcatDataset, StackDataset)

base = TensorDataset(torch.arange(10).float(), torch.arange(10) % 3)
sub = Subset(base, [0, 2, 4])
print("Subset:", len(sub), sub[1], "indices", sub.indices)

g = torch.Generator().manual_seed(42)
train, val, test = random_split(base, [0.7, 0.2, 0.1], generator=g)   # fractions allowed
print("split sizes:", len(train), len(val), len(test), "| val indices:", val.indices)

more = TensorDataset(torch.arange(100, 103).float(), torch.zeros(3, dtype=torch.long))
cat = ConcatDataset([base, more])
print("Concat:", len(cat), cat[10], cat[-1], "| cumulative sizes:", cat.cumulative_sizes)
print("base + more:", len(base + more))

images = TensorDataset(torch.randn(5, 2))
props = TensorDataset(torch.arange(5))
stacked = StackDataset(x=images, y=props)                 # zip datasets as a dict
print("Stack:", stacked[3])
```

What you should see:

```text
Subset: 3 (tensor(2.), tensor(2)) indices [0, 2, 4]
split sizes: 7 2 1 | val indices: [9, 3]
Concat: 13 (tensor(100.), tensor(0)) (tensor(102.), tensor(0)) | cumulative sizes: [10, 13]
base + more: 13
Stack: {'x': (tensor([-0.0013, -1.0767]),), 'y': (tensor(3),)}
```

Points to remember. `random_split` with a seeded `Generator` is reproducible, and with fractions it rounds sizes so they add up. `Subset` and `random_split` keep a reference to the base dataset plus a list of indices, so they cost no memory. `ConcatDataset` maps a global index to (dataset, local index) with a binary search on `cumulative_sizes`. `StackDataset` zips datasets of equal length into tuples or dicts, which is convenient for multi-modal data; each value is whatever the inner dataset returns, here the 1-tuples produced by `TensorDataset`.

!!! warning "Dataset pitfalls"
    * Do heavy, deterministic preprocessing once (in `__init__` or offline), not in every `__getitem__` call.
    * Do not keep open file handles, database connections or CUDA tensors in a dataset that is sent to worker processes; open them lazily in the worker (Section 9.5).
    * `random_split` without a generator uses the global RNG, so your validation set changes whenever upstream code consumes random numbers. Always pass a seeded generator, or save the split indices to disk.
    * A dataset that returns CUDA tensors forces `num_workers=0` (CUDA cannot be re-initialized in forked workers). Return CPU tensors and move batches to the GPU in the training loop.

---

## 9.2 Inside DataLoader

### What happens when you iterate

```python
# no-check  (simplified logic of a single-process DataLoader iterator)
sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
batch_sampler = BatchSampler(sampler, batch_size, drop_last)
for indices in batch_sampler:                       # e.g. [17, 3, 42, 8]
    samples = [dataset[i] for i in indices]         # the "fetcher"
    batch = collate_fn(samples)                     # default_collate stacks
    if pin_memory:
        batch = pin(batch)
    yield batch
```

With `num_workers > 0` the same steps run in worker processes: the main process sends lists of indices to workers through queues, each worker fetches and collates a whole batch, and the main process receives batches (in order, by default) and pins them in a background thread.

### Batch counts and `drop_last`

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

ds = TensorDataset(torch.arange(10))
for drop_last in (False, True):
    dl = DataLoader(ds, batch_size=4, drop_last=drop_last)
    print(f"drop_last={drop_last}: len={len(dl)}, batch sizes={[b[0].numel() for b in dl]}")
dl = DataLoader(ds, batch_size=4)
print("first batch:", next(iter(dl)))
print("batch_size=None:", next(iter(DataLoader(ds, batch_size=None))))
```

What you should see:

```text
drop_last=False: len=3, batch sizes=[4, 4, 2]
drop_last=True: len=2, batch sizes=[4, 4]
first batch: [tensor([0, 1, 2, 3])]
batch_size=None: [tensor(0)]
```

`len(loader)` is $\lceil N/B\rceil$ without `drop_last` and $\lfloor N/B\rfloor$ with it. `drop_last=True` matters when a tiny last batch would hurt (BatchNorm with a batch of 1 fails in training, [Chapter 7](07-nn-module.md)) or when every batch must have the same shape (compiled models, [Chapter 23](23-performance.md)). Note that `TensorDataset` samples are tuples, so each batch is a list `[tensor]`. With `batch_size=None` automatic batching is disabled and samples come one by one, uncollated (useful when the dataset already returns batches).

### Shuffling and epochs

`shuffle=True` creates a `RandomSampler` that draws a **new permutation at every epoch** (every new `iter(loader)`). To make the sequence of permutations reproducible, pass `generator=torch.Generator().manual_seed(s)`; otherwise the global RNG is used.

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

ds = TensorDataset(torch.arange(8))
g = torch.Generator().manual_seed(0)
dl = DataLoader(ds, batch_size=8, shuffle=True, generator=g)
for epoch in range(3):
    print(f"epoch {epoch}:", next(iter(dl))[0].tolist())

g2 = torch.Generator().manual_seed(0)
dl2 = DataLoader(ds, batch_size=8, shuffle=True, generator=g2)
print("same seed, same sequence:", next(iter(dl2))[0].tolist())
```

What you should see:

```text
epoch 0: [5, 3, 1, 7, 2, 6, 4, 0]
epoch 1: [2, 0, 5, 6, 4, 1, 3, 7]
epoch 2: [6, 3, 7, 2, 4, 1, 5, 0]
same seed, same sequence: [5, 3, 1, 7, 2, 6, 4, 0]
```

Each epoch gets a different order, and a loader built with the same seed reproduces the sequence. To *resume* mid-training at the exact same data order, you must also save and restore the generator's state (`g.get_state()` / `g.set_state()`), which [Chapter 10](10-training-loop.md) covers.

### Where time goes

A useful mental model: the loader is a producer, the training step a consumer. If producing one batch takes longer than consuming it, the GPU idles. You can measure the two separately (Section 9.11). On CPU-only examples like ours, both run on the same cores, so workers help mostly when `__getitem__` does real work (decoding, augmentation, file I/O).

!!! warning "DataLoader pitfalls"
    * Validation and test loaders should use `shuffle=False` (deterministic metrics, comparable predictions) and usually `drop_last=False` (evaluate every example).
    * `shuffle=True` together with a `sampler` raises a `ValueError`: the sampler decides the order.
    * A `DataLoader` over an `IterableDataset` cannot shuffle by index; see Section 9.6.
    * Iterating a loader twice in one epoch (e.g. calling `next(iter(loader))` for a debug batch and then looping) starts two independent passes; with workers that also starts two sets of processes.

---

## 9.3 Samplers

A sampler is any iterable of indices (and, optionally, a `__len__`). PyTorch ships:

| Sampler | Yields |
|---|---|
| `SequentialSampler(ds)` | `0, 1, ..., N-1` |
| `RandomSampler(ds, replacement=False, num_samples=None, generator=None)` | a permutation; with replacement, `num_samples` draws |
| `SubsetRandomSampler(indices)` | a permutation of the given indices |
| `WeightedRandomSampler(weights, num_samples, replacement=True)` | indices drawn with probability $\propto$ weight |
| `BatchSampler(sampler, batch_size, drop_last)` | lists of indices |
| `DistributedSampler(ds, num_replicas, rank, shuffle, seed, drop_last)` | this rank's share (Section 9.8) |

```python
import torch
from torch.utils.data import (SequentialSampler, RandomSampler, SubsetRandomSampler,
                              WeightedRandomSampler, BatchSampler)

data = range(6)
g = torch.Generator().manual_seed(0)
print("sequential :", list(SequentialSampler(data)))
print("random     :", list(RandomSampler(data, generator=g)))
print("replacement:", list(RandomSampler(data, replacement=True, num_samples=10, generator=g)))
print("subset     :", list(SubsetRandomSampler([10, 20, 30], generator=g)))
w = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 8.0])
print("weighted   :", list(WeightedRandomSampler(w, num_samples=10, generator=g)))
print("batches    :", list(BatchSampler(SequentialSampler(data), batch_size=4, drop_last=False)))
```

What you should see:

```text
sequential : [0, 1, 2, 3, 4, 5]
random     : [2, 5, 3, 0, 1, 4]
replacement: [5, 2, 0, 3, 4, 2, 0, 0, 2, 3]
subset     : [30, 10, 20]
weighted   : [3, 5, 5, 5, 5, 5, 5, 5, 5, 5]
batches    : [[0, 1, 2, 3], [4, 5]]
```

Indices with weight zero never appear; index 5, with weight 8 out of a total of 10, is drawn with probability 0.8 (here 9 times in 10 draws). Note that `SubsetRandomSampler` yields the stored indices themselves (10, 20, 30), so it must be used with the *full* dataset, not with a subset.

### Writing your own sampler: bucketing by length

For variable-length data, batching examples of similar length reduces padding (Section 9.10). A bucketing batch sampler sorts indices by length within large random chunks, cuts them into batches and shuffles the batches. It yields *lists* of indices, so it is passed as `batch_sampler=`.

```python
import torch
from torch.utils.data import Sampler

class BucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, bucket_factor=20, generator=None):
        self.lengths = torch.as_tensor(lengths)
        self.batch_size, self.bucket = batch_size, batch_size * bucket_factor
        self.generator = generator

    def __iter__(self):
        perm = torch.randperm(len(self.lengths), generator=self.generator)
        batches = []
        for start in range(0, len(perm), self.bucket):
            chunk = perm[start:start + self.bucket]
            chunk = chunk[torch.argsort(self.lengths[chunk])]          # sort within the chunk
            batches += [chunk[i:i + self.batch_size].tolist() for i in range(0, len(chunk), self.batch_size)]
        order = torch.randperm(len(batches), generator=self.generator)
        for b in order.tolist():
            yield batches[b]

    def __len__(self):
        return sum((min(self.bucket, len(self.lengths) - s) + self.batch_size - 1) // self.batch_size
                   for s in range(0, len(self.lengths), self.bucket))

g = torch.Generator().manual_seed(0)
lengths = torch.randint(5, 200, (1000,), generator=g)
def padding_waste(batches):
    total = sum(len(b) * lengths[b].max().item() for b in batches)
    return 1 - lengths.sum().item() / total
random_batches = [torch.randperm(1000, generator=g)[i:i + 32].tolist() for i in range(0, 1000, 32)]
bucket_batches = list(BucketBatchSampler(lengths, 32, generator=g))
print("batches:", len(bucket_batches), "| __len__:", len(BucketBatchSampler(lengths, 32)))
print(f"padding fraction, random batches   : {padding_waste(random_batches):.3f}")
print(f"padding fraction, bucketed batches : {padding_waste(bucket_batches):.3f}")
print("every index exactly once:", sorted(i for b in bucket_batches for i in b) == list(range(1000)))
```

What you should see:

```text
batches: 32 | __len__: 32
padding fraction, random batches   : 0.485
padding fraction, bucketed batches : 0.057
every index exactly once: True
```

With random batching about half of every padded batch is wasted compute; bucketing cuts that to a few percent while still randomizing which examples meet in a batch and in which order batches arrive.

!!! warning "Sampler pitfalls"
    * Pass a batch sampler as `batch_sampler=`, not `sampler=`; with `batch_sampler`, do not also pass `batch_size`, `shuffle`, `sampler` or `drop_last` (PyTorch raises).
    * A sampler that uses the global RNG gives different orders in different runs; accept a `generator`.
    * Implement `__len__` correctly, or progress bars and schedulers that rely on `len(loader)` will be wrong.

---

## 9.4 Collation: from samples to batches

### What `default_collate` does

`torch.utils.data.default_collate` is applied recursively to the list of samples:

| Element type | Result |
|---|---|
| tensor | `torch.stack` along a new dim 0 (shapes must match) |
| NumPy array | converted to a tensor, then stacked |
| Python `int` / `float` / `bool` | a 1-D tensor of dtype `int64` / `float64` / `bool` |
| `str` / `bytes` | left as a list |
| dict (any `Mapping`) | dict with each key collated |
| tuple / list | collated position-wise (transposed) |
| namedtuple | namedtuple of collated fields |

```python
import numpy as np
import torch
from torch.utils.data import default_collate

samples = [
    {"x": torch.ones(3), "y": 1, "w": 0.5, "name": "a", "arr": np.zeros(2)},
    {"x": torch.zeros(3), "y": 0, "w": 1.5, "name": "b", "arr": np.ones(2)},
]
batch = default_collate(samples)
for k, v in batch.items():
    print(f"{k:5s}", type(v).__name__, getattr(v, "shape", None), getattr(v, "dtype", None), v if k in ("y", "name") else "")

try:
    default_collate([torch.ones(3), torch.ones(4)])
except RuntimeError as e:
    print("RuntimeError:", str(e)[:70])
```

What you should see:

```text
x     Tensor torch.Size([2, 3]) torch.float32 
y     Tensor torch.Size([2]) torch.int64 tensor([1, 0])
w     Tensor torch.Size([2]) torch.float64 
name  list None None ['a', 'b']
arr   Tensor torch.Size([2, 2]) torch.float64 
RuntimeError: stack expects each tensor to be equal size, but got [3] at entry 0 and
```

Note the float64 dtype for Python floats: if your dataset returns a plain Python float as a regression target, the batch is `float64`, and `F.mse_loss(float32_pred, float64_target)` then upcasts the computation (and backward) or raises in some losses. Return float32 tensors from `__getitem__`, or cast in `collate_fn`.

### Padding variable-length sequences

Stacking requires equal shapes. For sequences of different lengths (text, time series, molecular trajectories), a custom `collate_fn` pads them to the longest in the batch, and returns the true lengths and a mask so that the model and the loss can ignore padding.

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

class VarLenSeqs(Dataset):
    def __init__(self, n=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.lens = torch.randint(2, 7, (n,), generator=g)
        self.seqs = [torch.randint(1, 50, (int(L),), generator=g) for L in self.lens]
        self.labels = torch.randint(0, 2, (n,), generator=g)
    def __len__(self):
        return len(self.seqs)
    def __getitem__(self, i):
        return self.seqs[i], self.labels[i]

PAD = 0
def pad_collate(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded = pad_sequence(seqs, batch_first=True, padding_value=PAD)     # (B, T_max)
    mask = torch.arange(padded.shape[1])[None, :] < lengths[:, None]       # True = real token
    return padded, lengths, mask, torch.stack(labels)

dl = DataLoader(VarLenSeqs(), batch_size=4, collate_fn=pad_collate)
padded, lengths, mask, labels = next(iter(dl))
print(padded)
print("lengths", lengths.tolist(), "| mask row 0", mask[0].int().tolist(), "| labels", labels.tolist())

# a masked mean over time: padding contributes nothing
emb = torch.nn.Embedding(50, 8, padding_idx=PAD)
h = emb(padded)                                              # (B, T, 8)
mean = (h * mask[..., None]).sum(1) / lengths[:, None]
print(mean.shape)
```

What you should see:

```text
tensor([[17, 43, 23, 20, 17,  5],
        [ 5, 45, 12, 24, 21,  3],
        [47,  3, 40, 19, 30,  0],
        [25, 30,  0,  0,  0,  0]])
lengths [6, 6, 5, 2] | mask row 0 [1, 1, 1, 1, 1, 1] | labels [0, 1, 1, 0]
torch.Size([4, 8])
```

`padding_idx=PAD` makes the embedding of the pad token zero and keeps it out of gradient updates; the mask makes the pooling exact. For recurrent networks, `pack_padded_sequence` avoids computing over padding at all ([Chapter 14](14-rnns.md)); for attention, the mask becomes a key-padding mask ([Chapter 15](15-attention-transformers.md)).

### Collating graphs and point clouds: concatenate, do not pad

Molecules and crystals have different numbers of atoms. Padding wastes memory when sizes vary a lot; the standard alternative is to **concatenate** all nodes of the batch into one big set and keep a `batch` vector that says which graph each node belongs to; edge indices are shifted by the number of nodes of the preceding graphs. Per-graph quantities are then computed with `index_add_`/`scatter` ([Chapter 17](17-graph-neural-networks.md)).

```python
import torch
from torch.utils.data import DataLoader

def random_molecule(n_atoms, g):
    pos = torch.randn(n_atoms, 3, generator=g)
    z = torch.randint(1, 9, (n_atoms,), generator=g)                     # atomic numbers
    d = torch.cdist(pos, pos)
    src, dst = torch.nonzero((d < 1.5) & (d > 0), as_tuple=True)        # edges within a cutoff
    energy = -(1.0 / (d + torch.eye(n_atoms))).triu(1).sum()             # toy target
    return {"pos": pos, "z": z, "edge_index": torch.stack([src, dst]), "energy": energy}

def graph_collate(samples):
    n = torch.tensor([s["pos"].shape[0] for s in samples])
    offsets = torch.cumsum(n, 0) - n                                     # start index of each graph
    return {
        "pos": torch.cat([s["pos"] for s in samples]),
        "z": torch.cat([s["z"] for s in samples]),
        "edge_index": torch.cat([s["edge_index"] + o for s, o in zip(samples, offsets)], dim=1),
        "batch": torch.repeat_interleave(torch.arange(len(samples)), n),
        "energy": torch.stack([s["energy"] for s in samples]),
        "n_atoms": n,
    }

g = torch.Generator().manual_seed(0)
mols = [random_molecule(int(k), g) for k in torch.randint(3, 8, (6,), generator=g)]
dl = DataLoader(mols, batch_size=3, collate_fn=graph_collate)            # a list is a valid dataset
b = next(iter(dl))
print("atoms per graph:", b["n_atoms"].tolist(), "| total", b["pos"].shape[0])
print("batch vector   :", b["batch"].tolist())
print("edge index range per graph ok:",
      all((b["batch"][b["edge_index"][0]] == b["batch"][b["edge_index"][1]]).tolist()))
per_graph_z = torch.zeros(3).index_add_(0, b["batch"], b["z"].float())   # sum over atoms per graph
print("sum of Z per graph:", per_graph_z.tolist())
```

What you should see:

```text
atoms per graph: [7, 7, 6] | total 20
batch vector   : [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
edge index range per graph ok: True
sum of Z per graph: [35.0, 35.0, 28.0]
```

The check confirms that every edge connects two atoms of the same molecule after shifting. Note also that a plain Python list is a valid map-style dataset (it has `__len__` and `__getitem__`).

!!! warning "Collation pitfalls"
    * `default_collate` fails with "stack expects each tensor to be equal size" as soon as sample shapes differ; that is your cue to write a `collate_fn`.
    * Keep `collate_fn` cheap and picklable (a top-level function or a class instance, not a lambda) when using workers with the `spawn` start method.
    * Python floats become float64 tensors; strings stay lists. Decide dtypes explicitly.
    * Shifting edge indices is the most common bug in hand-written graph batching; always test that no edge crosses graphs.

---

## 9.5 Worker processes

### Why processes, and what they cost

Python's global interpreter lock prevents threads from running Python code in parallel, and `__getitem__` is usually Python code (decoding, parsing, augmentation). So `DataLoader(num_workers=k)` starts $k$ **processes**. Each worker gets a copy of the dataset object (by `fork` on Linux, by pickling under `spawn` on macOS and Windows), receives batches of indices from the main process, runs `dataset[i]` and `collate_fn`, and sends the batch back through shared memory. The main process keeps up to `prefetch_factor * num_workers` batches in flight (default `prefetch_factor=2`).

Consequences:

* Start-up costs time (new processes, imports). With `persistent_workers=True` the workers survive between epochs.
* **Every script that uses workers must protect its entry point** with `if __name__ == "__main__":`. Under `spawn`, each worker re-imports the main module; without the guard it would re-run the training script recursively. Under `fork` (Linux default) it works without the guard, but your code then breaks on other platforms, so always use it.
* Objects that cannot be pickled (open files, lambdas under `spawn`, CUDA tensors) cannot be sent to workers.
* Each worker holds its own copy of the dataset. Under `fork` the copy is lazy (copy-on-write), but Python's reference counting writes to every object it touches, so a dataset stored as a **list of millions of Python objects** is gradually copied into every worker ("copy-on-read" memory growth). Store large datasets as NumPy arrays or tensors (one object each), not as lists of small objects.

```python
import os
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info

class WhoLoadsMe(Dataset):
    def __len__(self):
        return 8
    def __getitem__(self, i):
        info = get_worker_info()                       # None in the main process
        wid = -1 if info is None else info.id
        return torch.tensor([i, wid])

if __name__ == "__main__":
    print("num_workers=0:", next(iter(DataLoader(WhoLoadsMe(), batch_size=8)))[:, 1].tolist())
    dl = DataLoader(WhoLoadsMe(), batch_size=2, num_workers=2)
    for batch in dl:
        print("indices", batch[:, 0].tolist(), "-> loaded by worker", batch[0, 1].item())
```

What you should see:

```text
num_workers=0: [-1, -1, -1, -1, -1, -1, -1, -1]
indices [0, 1] -> loaded by worker 0
indices [2, 3] -> loaded by worker 1
indices [4, 5] -> loaded by worker 0
indices [6, 7] -> loaded by worker 1
```

Whole batches are assigned to workers round-robin, and the main process returns them **in order** (batch 0 from worker 0, batch 1 from worker 1, ...), regardless of which worker finishes first. `DataLoader(in_order=False)` lets batches arrive out of order when a slow sample would otherwise stall the pipeline, at the cost of determinism.

### Randomness in workers

Each worker is seeded with `base_seed + worker_id`, where `base_seed` is drawn from the loader's `generator` (or the global RNG) at the start of each epoch. PyTorch applies this seed to `torch` and Python's `random` module, and (in PyTorch 2.x) to NumPy's global RNG too. So random augmentations differ between workers and between epochs, and they are reproducible if you seed the loader's generator.

```python
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info

class RandomDraws(Dataset):
    def __len__(self):
        return 4
    def __getitem__(self, i):
        wid = get_worker_info().id
        return torch.tensor([wid, torch.rand(()).item(), np.random.rand(), random.random()])

def seed_info(worker_id):
    info = get_worker_info()
    print(f"worker {worker_id}: torch initial seed {info.seed}", flush=True)

if __name__ == "__main__":
    for run in range(2):
        g = torch.Generator().manual_seed(123)
        dl = DataLoader(RandomDraws(), batch_size=1, num_workers=2, generator=g,
                        worker_init_fn=seed_info if run == 0 else None)
        rows = torch.cat(list(dl))
        print(f"run {run}: worker, torch, numpy, random ->")
        print(rows.numpy().round(4))
```

What you should see:

```text
worker 0: torch initial seed 3624216819017203053
worker 1: torch initial seed 3624216819017203054
run 0: worker, torch, numpy, random ->
[[0.     0.7683 0.4791 0.8428]
 [1.     0.9147 0.126  0.7961]
 [0.     0.8738 0.9756 0.491 ]
 [1.     0.9824 0.0442 0.0438]]
run 1: worker, torch, numpy, random ->
[[0.     0.7683 0.4791 0.8428]
 [1.     0.9147 0.126  0.7961]
 [0.     0.8738 0.9756 0.491 ]
 [1.     0.9824 0.0442 0.0438]]
```

The two runs, built with the same generator seed, produce identical draws; within a run, the two workers draw different numbers from all three libraries. Use `worker_init_fn` for per-worker setup (open a file handle or database connection, set per-worker seeds for other libraries, configure sharding), and `get_worker_info()` inside the dataset to find out which worker you are in.

!!! tip "Choosing `num_workers`"
    Start with `num_workers` equal to the number of CPU cores available per GPU (often 4 to 8), measure batches per second (Section 9.11) and adjust. More workers than cores rarely help. For in-memory tensor datasets, `num_workers=0` is often fastest: the inter-process overhead exceeds the work per sample.

### Pinned memory and asynchronous copies

On a machine with a GPU, `pin_memory=True` makes the loader place batches in page-locked host memory. Copies from pinned memory to the GPU can be asynchronous: `x.to("cuda", non_blocking=True)` returns immediately and overlaps the copy with computation ([Chapter 23](23-performance.md)). For custom batch types, define a `pin_memory()` method on the batch class so the loader can pin it.

```python
# gpu-only  (pinned memory and non-blocking copies need a CUDA device)
loader = DataLoader(ds, batch_size=256, num_workers=8, pin_memory=True,
                    persistent_workers=True, prefetch_factor=4)
for xb, yb in loader:
    xb = xb.to("cuda", non_blocking=True)
    yb = yb.to("cuda", non_blocking=True)
    loss = loss_fn(model(xb), yb)
```

!!! warning "Worker pitfalls"
    * Forgetting the `__main__` guard: infinite process spawning or `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase` under `spawn`.
    * Workers that hang usually come from a deadlock in `__getitem__` (e.g. a thread pool inside it after `fork`); set `timeout=` to turn hangs into errors, and test with `num_workers=0` first.
    * Exceptions inside a worker are re-raised in the main process with the worker's traceback; read the "Original Traceback" part.
    * Opening a file in `__init__` and reading it in workers shares one file offset across processes under `fork`; open files lazily per worker.

---

## 9.6 IterableDataset: streaming data

A map-style dataset needs random access and a known length. When data arrive as a stream (a large file read sequentially, a database cursor, a simulation generating samples on the fly, shards in object storage), use `torch.utils.data.IterableDataset` and implement `__iter__`. The `DataLoader` then pulls samples in order and batches them; samplers and `shuffle=True` do not apply.

### The duplication trap and sharding by worker

With `num_workers=k`, **each worker gets a copy of the iterable and iterates it fully**, so naive code returns every sample $k$ times. Use `get_worker_info()` to split the work, for instance by giving each worker a disjoint subset of files (shards):

```python
import os
import tempfile
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

class ShardedLines(IterableDataset):
    """Stream integer records from several text shards."""
    def __init__(self, files, shard_by_worker=True):
        self.files, self.shard_by_worker = files, shard_by_worker
    def __iter__(self):
        files = self.files
        info = get_worker_info()
        if self.shard_by_worker and info is not None:
            files = files[info.id::info.num_workers]          # this worker's shards only
        for path in files:
            with open(path) as f:                            # opened lazily, inside the worker
                for line in f:
                    yield torch.tensor(int(line))

if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    files = []
    for s in range(4):                                       # 4 shards x 5 records
        path = os.path.join(tmp, f"shard{s}.txt")
        with open(path, "w") as f:
            f.write("\n".join(str(100 * s + j) for j in range(5)))
        files.append(path)
    for shard in (False, True):
        dl = DataLoader(ShardedLines(files, shard_by_worker=shard), batch_size=5, num_workers=2)
        values = torch.cat(list(dl)).tolist()
        print(f"shard_by_worker={shard}: {len(values)} records, {len(set(values))} unique")
    print(sorted(torch.cat(list(dl)).tolist())[:7], "...")
```

What you should see:

```text
shard_by_worker=False: 40 records, 20 unique
shard_by_worker=True: 20 records, 20 unique
[0, 1, 2, 3, 4, 100, 101] ...
```

Without sharding the two workers each stream all 20 records (40 in total); with sharding by file, each record appears once. Sharding by file is cheap and keeps reads sequential; if there are fewer files than workers, shard by record instead (`if k % num_workers == worker_id`), which reads every file in every worker but yields disjoint records.

### Shuffling a stream: the shuffle buffer

You cannot permute a stream you cannot hold in memory, but you can approximate shuffling with a **buffer**: keep $K$ samples, emit a random one and replace it with the next incoming sample. Larger buffers give better mixing. Combine it with shuffling the *order of shards* every epoch.

```python
import random
import torch
from torch.utils.data import IterableDataset, DataLoader

class ShuffleBuffer(IterableDataset):
    def __init__(self, source, buffer_size, seed=0):
        self.source, self.buffer_size, self.seed = source, buffer_size, seed
        self.epoch = 0
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        buf = []
        for x in self.source:
            if len(buf) < self.buffer_size:
                buf.append(x)
                continue
            j = rng.randrange(self.buffer_size)
            yield buf[j]
            buf[j] = x
        rng.shuffle(buf)
        yield from buf

stream = range(20)                                           # stands in for a sorted stream
for K in (1, 4, 20):
    out = list(ShuffleBuffer(stream, K))
    max_disp = max(abs(v - i) for i, v in enumerate(out))
    print(f"buffer {K:2d}: {out[:10]} ...  max displacement {max_disp}")
ds = ShuffleBuffer(range(10), 5)
for epoch in range(2):
    ds.set_epoch(epoch)
    print(f"epoch {epoch}:", torch.cat(list(DataLoader(ds, batch_size=5))).tolist())
```

What you should see:

```text
buffer  1: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] ...  max displacement 0
buffer  4: [3, 4, 0, 2, 5, 8, 7, 9, 10, 1] ...  max displacement 8
buffer 20: [10, 18, 16, 14, 0, 17, 11, 2, 3, 9] ...  max displacement 17
epoch 0: [3, 5, 0, 2, 4, 7, 8, 1, 9, 6]
epoch 1: [1, 4, 0, 2, 7, 9, 8, 5, 6, 3]
```

With buffer size 1 the stream is untouched. With a small buffer the output stays close to the input order: no item can be emitted more than about $K$ places *early* (it must first enter the buffer), although an unlucky item can be *delayed* a long way (item 1 left the size-4 buffer eight places late). Streams that are sorted (by date, by class, by simulation run) therefore need large buffers or pre-shuffled shards. Setting a per-epoch seed gives a different but reproducible order each epoch.

!!! warning "IterableDataset pitfalls"
    * Always shard by `get_worker_info()` (and by distributed rank, Section 9.8), or you will train on duplicated data without any error.
    * `len()` is undefined unless you implement `__len__`; if you do, it is only a hint and the DataLoader warns when the actual number of samples differs.
    * With several workers, batches from different workers interleave, so the sample order is not the stream order.
    * `drop_last` applies per worker: each worker may produce its own short final batch.

---

## 9.7 Transforms and augmentation

A **transform** is a function applied to a sample, usually inside `__getitem__`: normalization, type conversion, cropping, adding noise. **Augmentation** is a random transform used during training to enlarge the effective dataset with label-preserving variations (a rotated image is still a cat; a spectrum with a slightly shifted baseline is still the same material). Without torchvision, transforms are just callables; composing them is a three-line class.

```python
import torch

class Compose:
    def __init__(self, *fns):
        self.fns = fns
    def __call__(self, x):
        for f in self.fns:
            x = f(x)
        return x

class Standardize:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std
    def __call__(self, x):
        return (x - self.mean) / self.std

class RandomShift:
    """Shift a 1D signal by up to max_shift bins (circular), a cheap augmentation."""
    def __init__(self, max_shift):
        self.max_shift = max_shift
    def __call__(self, x):
        k = int(torch.randint(-self.max_shift, self.max_shift + 1, ()))
        return torch.roll(x, k, dims=-1)

class GaussianNoise:
    def __init__(self, sigma):
        self.sigma = sigma
    def __call__(self, x):
        return x + self.sigma * torch.randn_like(x)

torch.manual_seed(0)
x = torch.zeros(10); x[4] = 1.0
train_tf = Compose(RandomShift(2), GaussianNoise(0.01), Standardize(0.1, 0.3))
eval_tf = Compose(Standardize(0.1, 0.3))
print("train:", train_tf(x).numpy().round(2))
print("train:", train_tf(x).numpy().round(2))
print("eval :", eval_tf(x).numpy().round(2))
```

What you should see:

```text
train: [-0.33 -0.32 -0.31 -0.32 -0.31 -0.33  2.99 -0.32 -0.35 -0.32]
train: [-0.32 -0.31 -0.36 -0.36 -0.37 -0.32  3.01 -0.29 -0.33 -0.36]
eval : [-0.33 -0.33 -0.33 -0.33  3.   -0.33 -0.33 -0.33 -0.33 -0.33]
```

The two training calls differ (random shift and noise); the evaluation transform is deterministic. Keep separate transform pipelines for training and evaluation, and pass them to separate dataset instances.

### Normalization statistics: fit on train only

Normalization constants (mean and standard deviation per feature or per channel) are *parameters of the preprocessing* and must be estimated on the **training split only**. Estimating them on the whole dataset leaks information from the validation and test sets, a mild but real form of data leakage; in time-series and in scientific data where the test set is deliberately out of distribution (new compositions, higher temperatures), the leak can be large. Compute them once, store them with the model (as buffers, [Chapter 7](07-nn-module.md)) and reuse them at inference.

```python
import torch
from torch.utils.data import TensorDataset, random_split, DataLoader

torch.manual_seed(0)
X = torch.randn(1000, 4) * torch.tensor([1.0, 10.0, 0.1, 5.0]) + torch.tensor([0.0, 50.0, -1.0, 3.0])
full = TensorDataset(X)
train, val = random_split(full, [800, 200], generator=torch.Generator().manual_seed(0))

def streaming_mean_std(loader):
    """Exact mean/std over a loader, without holding the data: sums in float64."""
    n, s, ss = 0, 0.0, 0.0
    for (xb,) in loader:
        xb = xb.double()
        n += xb.shape[0]; s = s + xb.sum(0); ss = ss + (xb ** 2).sum(0)
    mean = s / n
    std = (ss / n - mean ** 2).clamp_min(0).sqrt()
    return mean.float(), std.float()

mean, std = streaming_mean_std(DataLoader(train, batch_size=128))
print("train mean:", mean.numpy().round(3))
print("train std :", std.numpy().round(3))
Xtr = X[train.indices]
print("matches direct computation:", torch.allclose(mean, Xtr.mean(0), atol=1e-4),
      torch.allclose(std, Xtr.std(0, unbiased=False), atol=1e-4))
```

What you should see:

```text
train mean: [ 2.0000e-03  5.0223e+01 -1.0010e+00  2.9690e+00]
train std : [ 0.973 10.445  0.098  4.961]
matches direct computation: True True
```

Accumulating sums in float64 avoids the cancellation that the formula $\mathbb{E}[x^2]-\mathbb{E}[x]^2$ suffers in float32 when the mean is large compared with the standard deviation (feature 1 here has mean 50 and standard deviation 10). For very large or badly scaled data, use Welford's algorithm ([Chapter 6](06-numerics-linalg.md)).

### Where to apply transforms

| Where | Pros | Cons |
|---|---|---|
| in `__getitem__` (per sample) | simple; runs in workers in parallel | Python overhead per sample |
| in `collate_fn` (per batch, CPU) | vectorized over the batch | still on CPU |
| in the training step on the GPU (per batch) | fastest for heavy augmentation; frees CPU | must be written with batched tensor ops; uses GPU memory |
| offline (preprocessed files) | zero cost at train time | no randomness; storage cost |

For CPU-bound pipelines, moving augmentation onto the GPU as batched tensor operations is often the single largest speed-up.

!!! warning "Transform pitfalls"
    * Augmentation must preserve the label. A horizontal flip is fine for most photographs, wrong for text and for chiral molecules; a shift is fine for a translation-invariant signal, wrong for an absolute energy axis whose position is the label.
    * Never apply random augmentation to the validation or test set (test-time augmentation is a separate, deliberate technique).
    * Transforms that call `torch.rand` inside workers depend on worker seeding (Section 9.5); avoid creating your own unseeded `np.random.default_rng()` in `__init__`, which is copied identically into every worker.

---

## 9.8 Sharding across processes: DistributedSampler

In data-parallel training ([Chapter 24](24-distributed-training.md)), $R$ processes (ranks) each train on a different part of every epoch. `DistributedSampler(dataset, num_replicas=R, rank=r, shuffle=True, seed=0, drop_last=False)` gives rank $r$ every $R$-th index of a (shuffled) permutation. When $N$ is not divisible by $R$, it **pads** by repeating indices from the start so that every rank gets the same number of samples (ranks must perform the same number of steps or the collective operations hang). Call `sampler.set_epoch(epoch)` at the start of each epoch, otherwise every epoch uses the same permutation.

The sampler only needs `num_replicas` and `rank`, so we can demonstrate it without starting any processes:

```python
import torch
from torch.utils.data import DistributedSampler

data = list(range(10))
for epoch in range(2):
    parts = []
    for rank in range(3):
        s = DistributedSampler(data, num_replicas=3, rank=rank, shuffle=True, seed=0)
        s.set_epoch(epoch)
        parts.append(list(s))
    flat = sorted(i for p in parts for i in p)
    print(f"epoch {epoch}: {parts}  -> {len(flat)} samples, duplicates: {len(flat) - len(set(flat))}")

s = DistributedSampler(data, num_replicas=3, rank=0, shuffle=False, drop_last=True)
print("drop_last=True, rank 0:", list(s), "len", len(s))
s = DistributedSampler(data, num_replicas=3, rank=0, shuffle=True)
print("without set_epoch, two epochs equal:", list(s) == list(s))
```

What you should see:

```text
epoch 0: [[4, 5, 0, 2], [1, 3, 8, 4], [7, 9, 6, 1]]  -> 12 samples, duplicates: 2
epoch 1: [[5, 2, 9, 4], [6, 0, 3, 5], [1, 8, 7, 6]]  -> 12 samples, duplicates: 2
drop_last=True, rank 0: [0, 3, 6] len 3
without set_epoch, two epochs equal: True
```

Ten samples over three ranks become 12 with padding (two samples seen twice per epoch), or 9 with `drop_last=True` (one sample unseen per epoch). The permutation changes with `set_epoch`; without it every epoch is identical.

!!! warning "Distributed-data pitfalls"
    * Forgetting `sampler.set_epoch(epoch)` repeats the same order every epoch.
    * With padding, validation metrics computed with a `DistributedSampler` count a few samples twice; for exact evaluation, gather predictions and deduplicate, or evaluate on one rank.
    * For an `IterableDataset`, you must shard twice: across ranks (`torch.distributed.get_rank()`) and across the workers of each rank (`get_worker_info()`); the global shard id is `rank * num_workers + worker_id` out of `world_size * num_workers`.

---

## 9.9 Imbalanced data

Real datasets are rarely balanced: rare diseases, rare defects, rare superconductors, rare events in detector data. A classifier trained on 99 % negatives can reach 99 % accuracy by always answering "negative". Three families of remedies:

1. **Change the sampling**: oversample the minority class (`WeightedRandomSampler` with weights $\propto1/n_c$) or undersample the majority.
2. **Change the loss**: class weights in `CrossEntropyLoss(weight=...)`, `pos_weight` in `BCEWithLogitsLoss`, focal loss ([Chapter 8](08-losses-optimizers.md)).
3. **Change the decision**: train normally, then choose the decision threshold on a validation set to optimize the metric you care about (F1, recall at fixed precision); report precision-recall curves, not accuracy.

Sampling and loss weighting have similar expected gradients (both reweight each class's contribution) but different variances: oversampling repeats the same minority examples many times per epoch (risk of overfitting them), while loss weighting sees each example once but with large weights (noisier gradients).

```python
import torch
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

torch.manual_seed(0)
n_major, n_minor = 950, 50
X = torch.cat([torch.randn(n_major, 2), torch.randn(n_minor, 2) + 2.0])
y = torch.cat([torch.zeros(n_major), torch.ones(n_minor)]).long()
ds = TensorDataset(X, y)

class_counts = torch.bincount(y)
sample_w = (1.0 / class_counts.float())[y]                  # each class gets equal total weight
sampler = WeightedRandomSampler(sample_w, num_samples=len(ds), replacement=True,
                                generator=torch.Generator().manual_seed(0))
plain = DataLoader(ds, batch_size=100, shuffle=True, generator=torch.Generator().manual_seed(0))
balanced = DataLoader(ds, batch_size=100, sampler=sampler)
print("minority per batch, plain   :", [int(b[1].sum()) for b in plain][:6])
print("minority per batch, balanced:", [int(b[1].sum()) for b in balanced][:6])
drawn = torch.cat([b[1] for b in balanced])
idx = torch.tensor(list(sampler))
print("distinct minority examples seen in one epoch:", len(set(idx[y[idx] == 1].tolist())), "of", n_minor)

def train_and_recall(loader, class_weight=None, epochs=15):
    torch.manual_seed(1)
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight)
    for _ in range(epochs):
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = model(X).argmax(1)
    recall = (pred[y == 1] == 1).float().mean().item()
    precision = (y[pred == 1] == 1).float().mean().item() if (pred == 1).any() else float("nan")
    return recall, precision

for name, loader, w in [("plain", plain, None),
                        ("weighted sampler", balanced, None),
                        ("class-weighted loss", plain, (class_counts.sum() / (2 * class_counts.float())))]:
    r, p = train_and_recall(loader, w)
    print(f"{name:20s} minority recall {r:.2f}  precision {p:.2f}")
```

What you should see:

```text
minority per batch, plain   : [6, 4, 6, 8, 4, 2]
minority per batch, balanced: [47, 54, 50, 45, 54, 54]
distinct minority examples seen in one epoch: 50 of 50
plain                minority recall 0.54  precision 0.82
weighted sampler     minority recall 0.94  precision 0.40
class-weighted loss  minority recall 0.94  precision 0.38
```

Both remedies raise minority recall at the cost of precision; which trade-off is right depends on the application. The weighted sampler draws with replacement, so in one "epoch" of 1000 draws it sees each minority example about ten times and a subset of the majority examples not at all.

### Stratified splitting

With rare classes, a random split can leave the validation set with very few or no minority examples. Split each class separately:

```python
import torch
from torch.utils.data import Subset, TensorDataset

def stratified_split(labels, val_fraction, generator):
    train_idx, val_idx = [], []
    for c in labels.unique():
        idx = torch.nonzero(labels == c).squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=generator)]
        n_val = int(round(val_fraction * len(idx)))
        val_idx += idx[:n_val].tolist(); train_idx += idx[n_val:].tolist()
    return train_idx, val_idx

y = torch.cat([torch.zeros(950), torch.ones(50)]).long()
ds = TensorDataset(torch.arange(1000), y)
tr, va = stratified_split(y, 0.2, torch.Generator().manual_seed(0))
train, val = Subset(ds, tr), Subset(ds, va)
print("val size", len(val), "| minority in val:", int(y[va].sum()), "| in train:", int(y[tr].sum()))
```

What you should see:

```text
val size 200 | minority in val: 10 | in train: 40
```

!!! warning "Imbalance pitfalls"
    * Never evaluate on a resampled (balanced) validation set unless the deployment distribution is balanced; metrics must reflect the real class frequencies.
    * `WeightedRandomSampler` weights are per *sample*, not per class. Pass `class_weight[y]`.
    * Oversampling before splitting puts copies of the same example in train and validation: split first, then resample the training set only.

---

## 9.10 Variable-length data and token-budget batching

Padding to the longest sequence in a batch wastes compute proportional to the spread of lengths (Section 9.3). Bucketing reduces the spread; **token-budget batching** goes one step further: instead of a fixed number of sequences per batch, each batch holds as many sequences as fit in a budget of $B_\text{tok}$ padded tokens. Short sequences come in large batches, long ones in small batches, and memory use per step is nearly constant, which lets you run close to the memory limit without out-of-memory errors on the occasional long batch.

```python
import torch
from torch.utils.data import Sampler

class TokenBudgetBatchSampler(Sampler):
    """Batches whose padded size (n_seqs * max_len) stays below max_tokens."""
    def __init__(self, lengths, max_tokens, shuffle=True, generator=None):
        self.lengths = torch.as_tensor(lengths)
        self.max_tokens, self.shuffle, self.generator = max_tokens, shuffle, generator

    def _batches(self):
        order = torch.argsort(self.lengths, stable=True)
        batches, cur, cur_max = [], [], 0
        for i in order.tolist():
            L = int(self.lengths[i])
            if L > self.max_tokens:
                raise ValueError(f"sequence {i} of length {L} exceeds the token budget")
            new_max = max(cur_max, L)
            if cur and new_max * (len(cur) + 1) > self.max_tokens:
                batches.append(cur); cur, cur_max = [], 0
                new_max = L
            cur.append(i); cur_max = new_max
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self):
        batches = self._batches()
        if self.shuffle:
            perm = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[p] for p in perm]
        yield from batches

    def __len__(self):
        return len(self._batches())

g = torch.Generator().manual_seed(0)
lengths = torch.cat([torch.randint(5, 30, (900,), generator=g), torch.randint(200, 400, (100,), generator=g)])
sampler = TokenBudgetBatchSampler(lengths, max_tokens=2048, generator=g)
batches = list(sampler)
sizes = [len(b) for b in batches]
padded = [len(b) * int(lengths[b].max()) for b in batches]
print("number of batches:", len(batches), "| batch sizes min/max:", min(sizes), max(sizes))
print("padded tokens per batch min/max:", min(padded), max(padded), "(budget 2048)")
print("padding fraction:", round(1 - lengths.sum().item() / sum(padded), 3))
print("covers every index once:", sorted(i for b in batches for i in b) == list(range(len(lengths))))
```

What you should see:

```text
number of batches: 26 | batch sizes min/max: 3 203
padded tokens per batch min/max: 406 2047 (budget 2048)
padding fraction: 0.04
covers every index once: True
```

Batch sizes range from a handful of long sequences to more than a hundred short ones, while every batch stays within the token budget and padding is almost eliminated. Sorting globally makes batches very homogeneous but less random; the bucketing sampler of Section 9.3 is the usual compromise. Note that with variable batch sizes, a loss averaged per batch weights examples unequally across batches; average per token or per example over the epoch when that matters ([Chapter 16](16-language-models.md)).

---

## 9.11 Performance: finding and fixing data bottlenecks

### Measure first

The question is always: does the training step wait for data? Time the loader alone (iterate without training) and the training step alone (repeat one cached batch). If the loader is slower, data loading is the bottleneck.

```python
import time
import torch
from torch.utils.data import Dataset, TensorDataset, DataLoader

torch.set_num_threads(1)          # measure the data path, not parallel kernels

N, D = 20000, 32
X, y = torch.randn(N, D), torch.randint(0, 10, (N,))

class PerItem(Dataset):                          # typical hand-written dataset
    def __len__(self):
        return N
    def __getitem__(self, i):
        return X[i], y[i]

class Batched(PerItem):                          # also fetch whole batches at once
    def __getitems__(self, indices):
        idx = torch.as_tensor(indices)
        return X[idx], y[idx]

def identity_collate(batch):
    return batch

def time_loader(make_loader, repeats=3):
    best = float("inf")
    for _ in range(repeats):                    # best of 3 runs: robust to background load
        loader = make_loader()
        t = time.perf_counter()
        n = sum(1 for _ in loader)
        best = min(best, time.perf_counter() - t)
    return n, best

def manual_batches(bs, g):
    perm = torch.randperm(N, generator=g)
    for s in range(0, N, bs):
        idx = perm[s:s + bs]
        yield X[idx], y[idx]

g = torch.Generator().manual_seed(0)
for name, make_loader in [
    ("TensorDataset + default collate", lambda: DataLoader(TensorDataset(X, y), batch_size=256, shuffle=True, generator=g)),
    ("per-item __getitem__", lambda: DataLoader(PerItem(), batch_size=256, shuffle=True, generator=g)),
    ("__getitems__ (batched fetch)", lambda: DataLoader(Batched(), batch_size=256, shuffle=True, generator=g,
                                                        collate_fn=identity_collate)),
    ("manual permutation indexing", lambda: manual_batches(256, g)),
]:
    n, sec = time_loader(make_loader)
    print(f"{name:32s} {n} batches in {sec * 1000:7.1f} ms")
```

What you should see:

```text
TensorDataset + default collate  79 batches in   252.2 ms
per-item __getitem__             79 batches in   251.3 ms
__getitems__ (batched fetch)     79 batches in    26.9 ms
manual permutation indexing      79 batches in    12.2 ms
```

The absolute times depend on the machine and on what else is running (we take the best of three runs and use one thread so that background load matters less), but the ordering is robust: calling `__getitem__` once per sample and stacking costs far more than fetching a whole batch with one advanced-indexing operation. When a map-style dataset defines `__getitems__(indices)`, the DataLoader calls it with the whole list of indices for a batch; here it returns an already-batched tuple, so the collate function just passes it through. For in-memory tensors, plain permutation indexing without a DataLoader is the fastest of all.

### Large arrays on disk: memory mapping

For datasets larger than RAM but stored as a dense array (simulation snapshots, spectra, images of fixed size), `np.memmap` (or `np.load(..., mmap_mode="r")`) maps the file into memory: the operating system reads pages on demand and caches them, workers share the page cache, and `__getitem__` is a cheap slice.

```python
import os
import tempfile
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class MemmapDataset(Dataset):
    def __init__(self, path, shape, dtype=np.float32):
        self.path, self.shape, self.dtype = path, shape, dtype
        self.data = None                                     # opened lazily (per worker)
    def __len__(self):
        return self.shape[0]
    def __getitem__(self, i):
        if self.data is None:
            self.data = np.memmap(self.path, dtype=self.dtype, mode="r", shape=self.shape)
        return torch.from_numpy(np.array(self.data[i]))     # copy: the map is read-only

if __name__ == "__main__":
    path = os.path.join(tempfile.mkdtemp(), "snapshots.f32")
    shape = (2000, 64)
    arr = np.memmap(path, dtype=np.float32, mode="w+", shape=shape)
    arr[:] = np.arange(shape[0], dtype=np.float32)[:, None] + np.linspace(0, 1, shape[1], dtype=np.float32)
    arr.flush(); del arr
    print("file size (MB):", round(os.path.getsize(path) / 2 ** 20, 3))
    ds = MemmapDataset(path, shape)
    dl = DataLoader(ds, batch_size=500, num_workers=2)
    total = sum(b[:, 0].sum().item() for b in dl)
    print("sum of first column:", total, "expected:", sum(range(2000)))
```

What you should see:

```text
file size (MB): 0.488
sum of first column: 1999000.0 expected: 1999000
```

Two details: the memmap is opened lazily inside each worker (memmap objects can be pickled, but opening per worker avoids sharing state), and `np.array(self.data[i])` copies the slice so that the returned tensor does not point into a read-only mapping (`torch.from_numpy` on a read-only array warns).

### A checklist for slow pipelines

1. Measure loader throughput alone. If it exceeds the training step's throughput, stop optimizing data.
2. Move work out of `__getitem__`: preprocess offline, cache decoded data, store arrays instead of many small files.
3. Batch the work: `__getitems__`, vectorized collate, augmentation on the GPU.
4. Parallelize: `num_workers`, `persistent_workers=True`, a larger `prefetch_factor`.
5. Overlap with the GPU: `pin_memory=True` and `non_blocking=True` copies.
6. Check the storage: many small files on a network filesystem are slow; pack them into large shards (tar, HDF5, NumPy arrays, or a streaming format) and stream them with an `IterableDataset`.

---

## 9.12 Worked examples

### Worked example 1 — A complete pipeline for a spectroscopy classifier

We build train, validation and test sets of synthetic spectra with a deliberately imbalanced class distribution, compute normalization statistics on the training split, apply augmentation only to training data, balance training batches with a weighted sampler, and train a small 1D CNN. Every component is one of the tools above.

```python
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler

class Spectra(Dataset):
    centers = torch.tensor([[1.0, 2.5, 4.0], [1.5, 3.0, 4.5], [0.8, 2.0, 3.6]])
    def __init__(self, n, class_probs, n_points=96, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.e = torch.linspace(0.0, 6.0, n_points)
        self.labels = torch.multinomial(torch.tensor(class_probs), n, replacement=True, generator=g)
        self.shift = 0.15 * torch.randn(n, generator=g)
        self.noise = 0.08 * torch.randn(n, n_points, generator=g)
        self.transform = None
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        c = self.labels[i]
        x = torch.exp(-((self.e[:, None] - self.centers[c] - self.shift[i]) ** 2) / 0.03).sum(1) + self.noise[i]
        if self.transform is not None:
            x = self.transform(x)
        return x.unsqueeze(0), c                                 # (channels=1, length)

class TrainTransform:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std
    def __call__(self, x):
        x = x * (1 + 0.05 * torch.randn(()))                     # random intensity scale
        x = x + 0.02 * torch.randn_like(x)                       # extra noise
        return (x - self.mean) / self.std

class EvalTransform:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std
    def __call__(self, x):
        return (x - self.mean) / self.std

def main():
    probs = [0.80, 0.15, 0.05]                                   # imbalanced classes
    full = Spectra(3000, probs, seed=0)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(full), generator=g).tolist()
    tr_idx, va_idx, te_idx = perm[:2000], perm[2000:2500], perm[2500:]

    raw = torch.stack([full[i][0] for i in tr_idx])              # statistics from train only
    mean, std = raw.mean().item(), raw.std().item()

    train_ds = Spectra(3000, probs, seed=0); train_ds.transform = TrainTransform(mean, std)
    eval_ds = Spectra(3000, probs, seed=0); eval_ds.transform = EvalTransform(mean, std)
    train, val, test = Subset(train_ds, tr_idx), Subset(eval_ds, va_idx), Subset(eval_ds, te_idx)

    y_tr = full.labels[tr_idx]
    w = (1.0 / torch.bincount(y_tr).float())[y_tr]
    sampler = WeightedRandomSampler(w, num_samples=len(train), generator=torch.Generator().manual_seed(1))
    train_dl = DataLoader(train, batch_size=64, sampler=sampler, num_workers=2, persistent_workers=True)
    val_dl = DataLoader(val, batch_size=256)
    test_dl = DataLoader(test, batch_size=256)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv1d(1, 8, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                          nn.Conv1d(8, 16, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
                          nn.Flatten(), nn.Linear(16 * 8, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def per_class_recall(loader):
        model.eval(); correct = torch.zeros(3); total = torch.zeros(3)
        with torch.no_grad():
            for xb, yb in loader:
                pred = model(xb).argmax(1)
                total += torch.bincount(yb, minlength=3)
                correct += torch.bincount(yb[pred == yb], minlength=3)
        return (correct / total).numpy().round(3)

    for epoch in range(4):
        model.train()
        for xb, yb in train_dl:
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {epoch}: loss {loss.item():.3f}  val recall per class {per_class_recall(val_dl)}")
    print("test class counts:", torch.bincount(full.labels[te_idx], minlength=3).tolist(),
          "| test recall per class:", per_class_recall(test_dl))

if __name__ == "__main__":
    main()
```

What you should see:

```text
epoch 0: loss 0.358  val recall per class [0.862 0.967 0.846]
epoch 1: loss 0.757  val recall per class [0.942 0.967 0.846]
epoch 2: loss 0.137  val recall per class [0.952 0.967 0.923]
epoch 3: loss 0.045  val recall per class [0.961 0.967 1.   ]
test class counts: [409, 62, 29] | test recall per class: [0.949 0.952 1.   ]
```

Read the design rather than the numbers. One deterministic base dataset defines the data; two instances with different transforms give the augmented training view and the clean evaluation view of the *same* samples; index lists define the split; statistics come from training indices only; the sampler balances classes in training batches while validation and test keep the true class frequencies; per-class recall exposes what plain accuracy would hide (the rarest class has only 29 test examples, so its recall is the noisiest number). One modelling detail matters here: the class is encoded in the *positions* of the peaks, so the network pools to 8 coarse bins (`AdaptiveAvgPool1d(8)`) rather than to a single global average, which would throw the position information away; with global pooling this model stays at chance level.

### Worked example 2 — A sequence-classification pipeline with bucketing and masks

Synthetic task: classify whether an integer sequence contains the pattern "7 followed later by 3". Lengths vary from 5 to 60. We combine the bucketing batch sampler (Section 9.3), the padding collate function (Section 9.4) and a masked mean-pooling model, and compare the padding overhead with plain random batching.

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, Sampler

class PatternSeqs(Dataset):
    def __init__(self, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.seqs, self.labels = [], []
        for _ in range(n):
            L = int(torch.randint(5, 61, (), generator=g))
            s = torch.randint(1, 10, (L,), generator=g)
            sevens = (s == 7).nonzero()
            label = int(len(sevens) > 0 and (s[sevens[0, 0]:] == 3).any())
            self.seqs.append(s); self.labels.append(label)
        self.lengths = torch.tensor([len(s) for s in self.seqs])
    def __len__(self):
        return len(self.seqs)
    def __getitem__(self, i):
        return self.seqs[i], self.labels[i]

class BucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, bucket_factor=10, generator=None):
        self.lengths, self.bs, self.bucket, self.g = lengths, batch_size, batch_size * bucket_factor, generator
    def __iter__(self):
        perm = torch.randperm(len(self.lengths), generator=self.g)
        batches = []
        for s in range(0, len(perm), self.bucket):
            chunk = perm[s:s + self.bucket]
            chunk = chunk[torch.argsort(self.lengths[chunk])]
            batches += [chunk[i:i + self.bs].tolist() for i in range(0, len(chunk), self.bs)]
        for k in torch.randperm(len(batches), generator=self.g).tolist():
            yield batches[k]
    def __len__(self):
        return sum(-(-min(self.bucket, len(self.lengths) - s) // self.bs) for s in range(0, len(self.lengths), self.bucket))

def collate(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    x = pad_sequence(seqs, batch_first=True, padding_value=0)
    mask = torch.arange(x.shape[1])[None] < lengths[:, None]
    return x, mask, torch.tensor(labels)

class MaskedConvClassifier(nn.Module):
    def __init__(self, vocab=10, d=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.conv = nn.Conv1d(d, d, kernel_size=5, padding=2)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.out = nn.Linear(d, 2)
    def forward(self, x, mask):
        h = self.emb(x)
        h = torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2) * mask[..., None]
        h, _ = self.gru(h)
        h = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.out(h)

train, val = PatternSeqs(2000, seed=0), PatternSeqs(500, seed=1)
print("positive fraction:", round(sum(train.labels) / len(train), 3))
g = torch.Generator().manual_seed(0)
bucket_dl = DataLoader(train, batch_sampler=BucketBatchSampler(train.lengths, 32, generator=g), collate_fn=collate)
random_dl = DataLoader(train, batch_size=32, shuffle=True, generator=g, collate_fn=collate)
for name, dl in (("random", random_dl), ("bucketed", bucket_dl)):
    real = padded = 0
    for x, mask, _ in dl:
        real += int(mask.sum()); padded += mask.numel()
    print(f"{name:8s} batches {len(dl)}  padding fraction {1 - real / padded:.3f}")

torch.manual_seed(0)
model = MaskedConvClassifier()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
val_dl = DataLoader(val, batch_size=128, collate_fn=collate)
for epoch in range(3):
    model.train()
    for x, mask, yb in bucket_dl:
        loss = nn.functional.cross_entropy(model(x, mask), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); correct = 0
    with torch.no_grad():
        for x, mask, yb in val_dl:
            correct += (model(x, mask).argmax(1) == yb).sum().item()
    print(f"epoch {epoch}: val accuracy {correct / len(val):.3f}")
```

What you should see:

```text
positive fraction: 0.769
random   batches 63  padding fraction 0.449
bucketed batches 63  padding fraction 0.084
epoch 0: val accuracy 0.784
epoch 1: val accuracy 0.818
epoch 2: val accuracy 0.898
```

Bucketing removes most of the padding; on a GPU, that translates almost directly into a faster epoch. The model learns the order-dependent pattern because the recurrent layer reads the sequence in order (masked positions are zeroed before the GRU and excluded from the mean). [Chapter 14](14-rnns.md) shows how packed sequences let the GRU skip padding entirely.

### Worked example 3 — A sharded streaming pipeline that is correct across ranks and workers

We simulate two data-parallel ranks, each with two workers, reading eight shard files. Every (rank, worker) pair must read a disjoint set of shards, the union must cover everything, and shard order should change every epoch while remaining identical on all ranks (so that the global assignment stays a partition).

```python
import os
import random
import tempfile
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

class ShardStream(IterableDataset):
    def __init__(self, files, rank, world_size, seed=0):
        self.files, self.rank, self.world, self.seed, self.epoch = files, rank, world_size, seed, 0
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __iter__(self):
        info = get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        files = list(self.files)
        random.Random(self.seed + self.epoch).shuffle(files)      # same order on every rank
        global_id, n_global = self.rank * nw + wid, self.world * nw
        for path in files[global_id::n_global]:
            with open(path) as f:
                for line in f:
                    yield int(line)

if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    files = []
    for s in range(8):
        p = os.path.join(tmp, f"part-{s:02d}.txt")
        with open(p, "w") as f:
            f.write("\n".join(str(1000 * s + j) for j in range(10)))
        files.append(p)
    for epoch in range(2):
        seen = []
        for rank in range(2):                                     # in real life: separate processes
            ds = ShardStream(files, rank=rank, world_size=2)
            ds.set_epoch(epoch)
            vals = [v for b in DataLoader(ds, batch_size=10, num_workers=2) for v in b.tolist()]
            print(f"epoch {epoch} rank {rank}: {len(vals)} records, shards {sorted({v // 1000 for v in vals})}")
            seen += vals
        print(f"epoch {epoch}: total {len(seen)}, unique {len(set(seen))}")
```

What you should see:

```text
epoch 0 rank 0: 40 records, shards [0, 1, 3, 4]
epoch 0 rank 1: 40 records, shards [2, 5, 6, 7]
epoch 0: total 80, unique 80
epoch 1 rank 0: 40 records, shards [0, 3, 6, 7]
epoch 1 rank 1: 40 records, shards [1, 2, 4, 5]
epoch 1: total 80, unique 80
```

Each rank reads exactly half of the shards, split again between its two workers; the union is the full dataset with no duplicates; the shard assignment changes between epochs because all ranks shuffle the file list with the same epoch-dependent seed.

---

## 9.13 Exercises with full solutions

**Exercise 9.1 ★ — A dataset for function regression.** Write a map-style dataset that samples $f(x,y)=\sin(\pi x)\cos(\pi y)$ on a regular $n\times n$ grid in $[-1,1]^2$, returning `(coords, value)` with `coords` a float32 tensor of shape `(2,)` and `value` of shape `(1,)`. Check its length, one item and a batch from a `DataLoader`.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
from torch.utils.data import Dataset, DataLoader

class GridFunction(Dataset):
    def __init__(self, n):
        t = torch.linspace(-1, 1, n)
        X, Y = torch.meshgrid(t, t, indexing="ij")
        self.coords = torch.stack([X.flatten(), Y.flatten()], 1)          # (n*n, 2)
        self.values = (torch.sin(math.pi * self.coords[:, 0]) *
                       torch.cos(math.pi * self.coords[:, 1])).unsqueeze(1)  # (n*n, 1)
    def __len__(self):
        return self.coords.shape[0]
    def __getitem__(self, i):
        return self.coords[i], self.values[i]

ds = GridFunction(5)
print(len(ds), ds[7])
xb, yb = next(iter(DataLoader(ds, batch_size=4)))
print(xb.shape, yb.shape, xb.dtype)
```

```text
25 (tensor([-0.5000,  0.0000]), tensor([-1.]))
torch.Size([4, 2]) torch.Size([4, 1]) torch.float32
```

The grid is computed once in `__init__`; `__getitem__` only indexes. Index 7 is row 1, column 2 of the grid: $x=-0.5$, $y=0$, so $f=\sin(-\pi/2)\cos 0=-1$.

</details>

**Exercise 9.2 ★ — Count the batches.** For $N=103$ samples and `batch_size=10`, predict `len(loader)` and the size of the last batch with `drop_last=False` and `True`. Then do the same with a `DistributedSampler` of 4 replicas (rank 0) and `batch_size=10`.

<details markdown="1"><summary>Solution</summary>

Without `drop_last`: $\lceil103/10\rceil=11$ batches, the last with 3 samples. With `drop_last`: 10 batches of 10. With 4 replicas, each rank gets $\lceil103/4\rceil=26$ indices (padding to 104), so 3 batches (10, 10, 6).

```python
import torch
from torch.utils.data import TensorDataset, DataLoader, DistributedSampler

ds = TensorDataset(torch.arange(103))
for dl_drop in (False, True):
    dl = DataLoader(ds, batch_size=10, drop_last=dl_drop)
    print(f"drop_last={dl_drop}: len {len(dl)}, last batch {[len(b[0]) for b in dl][-1]}")
s = DistributedSampler(ds, num_replicas=4, rank=0, shuffle=False)
dl = DataLoader(ds, batch_size=10, sampler=s)
print("rank 0:", len(s), "indices,", len(dl), "batches, sizes", [len(b[0]) for b in dl])
```

```text
drop_last=False: len 11, last batch 3
drop_last=True: len 10, last batch 10
rank 0: 26 indices, 3 batches, sizes [10, 10, 6]
```

</details>

**Exercise 9.3 ★ — The float64 target.** A dataset returns `(torch.randn(3), float(value))`. Show the dtype of the batched target, explain why it matters, and fix it in two ways (in the dataset and in a `collate_fn`).

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import Dataset, DataLoader, default_collate

class Bad(Dataset):
    def __len__(self):
        return 8
    def __getitem__(self, i):
        return torch.randn(3), float(i) / 8          # Python float target

class Good(Bad):
    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, torch.tensor(y, dtype=torch.float32)

def float32_collate(batch):
    x, y = default_collate(batch)
    return x, y.float()

print("bad    :", next(iter(DataLoader(Bad(), batch_size=4)))[1].dtype)
print("dataset:", next(iter(DataLoader(Good(), batch_size=4)))[1].dtype)
print("collate:", next(iter(DataLoader(Bad(), batch_size=4, collate_fn=float32_collate)))[1].dtype)
pred = torch.zeros(4, requires_grad=True)
y64 = next(iter(DataLoader(Bad(), batch_size=4)))[1]
print("loss dtype with float64 target:", torch.nn.functional.mse_loss(pred, y64).dtype)
```

```text
bad    : torch.float64
dataset: torch.float32
collate: torch.float32
loss dtype with float64 target: torch.float64
```

Python floats collate to float64. Mixing them with float32 predictions silently promotes the loss computation to float64 (slower, and on GPUs much slower) and makes dtypes inconsistent across the code base. Converting in `__getitem__` is the cleanest fix.

</details>

**Exercise 9.4 ★ — A split you can reproduce forever.** Split 1000 samples 80/10/10 with `random_split` and a seeded generator, save the index lists to a JSON file in a temporary directory, reload them and rebuild identical `Subset`s.

<details markdown="1"><summary>Solution</summary>

```python
import json
import os
import tempfile
import torch
from torch.utils.data import TensorDataset, random_split, Subset

ds = TensorDataset(torch.arange(1000))
parts = random_split(ds, [0.8, 0.1, 0.1], generator=torch.Generator().manual_seed(2024))
path = os.path.join(tempfile.mkdtemp(), "split.json")
with open(path, "w") as f:
    json.dump({name: p.indices for name, p in zip(["train", "val", "test"], parts)}, f)

with open(path) as f:
    saved = json.load(f)
rebuilt = {k: Subset(ds, v) for k, v in saved.items()}
print({k: len(v) for k, v in rebuilt.items()})
print("identical:", all(rebuilt[k].indices == p.indices for k, p in zip(["train", "val", "test"], parts)))
print("disjoint:", len(set(saved["train"]) | set(saved["val"]) | set(saved["test"])) == 1000)
```

```text
{'train': 800, 'val': 100, 'test': 100}
identical: True
disjoint: True
```

A seeded generator makes the split reproducible with the same PyTorch version; saved indices make it reproducible with *any* version and let collaborators use exactly the same test set. In scientific work, write the split file once and commit it.

</details>

**Exercise 9.5 ★★ — A transformer-ready collate function.** Write a collate function that pads token sequences, returns a dict with `input_ids`, `key_padding_mask` (True at padding positions, as `nn.MultiheadAttention` expects) and `labels`, and test it with `nn.MultiheadAttention` to show that padded keys get zero attention weight.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

def transformer_collate(batch, pad_id=0):
    seqs, labels = zip(*batch)
    ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(s) for s in seqs])
    key_padding_mask = torch.arange(ids.shape[1])[None] >= lengths[:, None]   # True = ignore
    return {"input_ids": ids, "key_padding_mask": key_padding_mask, "labels": torch.tensor(labels)}

torch.manual_seed(0)
batch = [(torch.tensor([5, 6, 7]), 1), (torch.tensor([8]), 0)]
b = transformer_collate(batch)
print(b["input_ids"].tolist(), b["key_padding_mask"].tolist())
emb = nn.Embedding(10, 8, padding_idx=0)
mha = nn.MultiheadAttention(8, num_heads=2, batch_first=True)
h = emb(b["input_ids"])
_, w = mha(h, h, h, key_padding_mask=b["key_padding_mask"])
print("attention to padded keys in sequence 1:", w[1, :, 1:].abs().max().item())
```

```text
[[5, 6, 7], [8, 0, 0]] [[False, False, False], [False, True, True]]
attention to padded keys in sequence 1: 0.0
```

The convention matters: in `key_padding_mask`, `True` means "ignore this key". Many bugs come from passing the opposite mask (True for real tokens), which makes the model attend *only* to padding.

</details>

**Exercise 9.6 ★★ — Sharding a single stream by record.** You have one large stream (a single file or generator) and three workers. Implement an `IterableDataset` that gives each worker every third record, and verify that the union over workers is exactly the original stream.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

class RecordSharded(IterableDataset):
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        info = get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        for k in range(self.n):                      # every worker reads the whole stream ...
            if k % nw == wid:                        # ... but yields only its share
                yield torch.tensor([k, wid])

if __name__ == "__main__":
    out = torch.cat(list(DataLoader(RecordSharded(20), batch_size=4, num_workers=3)))
    print("records:", sorted(out[:, 0].tolist()) == list(range(20)), "| count", len(out))
    for w in range(3):
        print(f"worker {w}:", out[out[:, 1] == w, 0].tolist())
```

```text
records: True | count 20
worker 0: [0, 3, 6, 9, 12, 15, 18]
worker 1: [1, 4, 7, 10, 13, 16, 19]
worker 2: [2, 5, 8, 11, 14, 17]
```

Every worker still *reads* the entire stream (cheap for a generator, wasteful for a large file), which is why sharding by file is preferred when there are enough files.

</details>

**Exercise 9.7 ★★ — Step-based training with an infinite sampler.** Many large-scale runs count optimizer steps instead of epochs. Write an `InfiniteSampler` that yields indices forever, reshuffling at each pass with a seeded generator, and use `itertools.islice` to draw exactly 7 batches of 4 from a dataset of 10.

<details markdown="1"><summary>Solution</summary>

```python
import itertools
import torch
from torch.utils.data import Sampler, TensorDataset, DataLoader

class InfiniteSampler(Sampler):
    def __init__(self, n, seed=0):
        self.n, self.seed = n, seed
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.randperm(self.n, generator=g).tolist()

ds = TensorDataset(torch.arange(10))
dl = DataLoader(ds, batch_size=4, sampler=InfiniteSampler(10))
batches = [b[0].tolist() for b in itertools.islice(dl, 7)]
print(batches)
counts = torch.bincount(torch.tensor(sum(batches, [])), minlength=10)
print("each index seen:", counts.tolist())
```

```text
[[4, 1, 7, 5], [3, 9, 0, 8], [6, 2, 3, 9], [4, 2, 7, 8], [6, 0, 5, 1], [4, 0, 8, 5], [9, 1, 6, 3]]
each index seen: [3, 3, 2, 3, 3, 3, 3, 2, 3, 3]
```

The sampler has no `__len__`, so `len(dl)` raises; that is expected in step-based training. Batches cross pass boundaries (a batch may contain the end of one permutation and the start of the next), so after 28 draws every index has been seen two or three times. Do not use `drop_last` semantics or "epoch" logic with such a loader.

</details>

**Exercise 9.8 ★★ — Expected class proportions under weighted sampling.** With class counts $(900, 90, 10)$ and per-sample weights $w_i=n_{c(i)}^{-\alpha}$, the expected fraction of class $c$ in sampled batches is $n_c^{1-\alpha}/\sum_k n_k^{1-\alpha}$. Verify this for $\alpha\in\{0,0.5,1\}$ empirically.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import WeightedRandomSampler

counts = torch.tensor([900.0, 90.0, 10.0])
y = torch.repeat_interleave(torch.arange(3), counts.long())
for alpha in (0.0, 0.5, 1.0):
    w = counts[y] ** (-alpha)
    s = WeightedRandomSampler(w, num_samples=200_000, generator=torch.Generator().manual_seed(0))
    emp = torch.bincount(y[torch.tensor(list(s))], minlength=3).float() / 200_000
    theory = counts ** (1 - alpha) / (counts ** (1 - alpha)).sum()
    print(f"alpha {alpha}: empirical {emp.numpy().round(3)}  theory {theory.numpy().round(3)}")
```

```text
alpha 0.0: empirical [0.9  0.09 0.01]  theory [0.9  0.09 0.01]
alpha 0.5: empirical [0.703 0.222 0.074]  theory [0.703 0.222 0.074]
alpha 1.0: empirical [0.333 0.334 0.334]  theory [0.333 0.333 0.333]
```

$\alpha=0$ keeps the natural distribution, $\alpha=1$ balances classes exactly, and $\alpha=0.5$ is a common compromise ("square-root sampling") that boosts rare classes without repeating them as often.

</details>

**Exercise 9.9 ★★ — A custom batch type.** Write a dataclass `Batch(x, y, mask)` with `to(device)` and `pin_memory()` methods, return it from a `collate_fn`, and show that the `DataLoader` and the training step can use it like a tensor tuple.

<details markdown="1"><summary>Solution</summary>

```python
from dataclasses import dataclass
import torch
from torch.utils.data import DataLoader

@dataclass
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor

    def to(self, device, non_blocking=False):
        return Batch(*(t.to(device, non_blocking=non_blocking) for t in (self.x, self.y, self.mask)))

    def pin_memory(self):                          # called by the DataLoader when pin_memory=True
        return Batch(self.x.pin_memory(), self.y.pin_memory(), self.mask.pin_memory())

    def __len__(self):
        return self.x.shape[0]

def collate(samples):
    x = torch.stack([s[0] for s in samples]); y = torch.stack([s[1] for s in samples])
    return Batch(x, y, torch.ones(len(samples), dtype=torch.bool))

data = [(torch.randn(3), torch.tensor(i % 2)) for i in range(10)]
for b in DataLoader(data, batch_size=4, collate_fn=collate):
    b = b.to("cpu")                                # "cuda" on a GPU machine
    print(type(b).__name__, len(b), b.x.shape, b.y.tolist())
```

```text
Batch 4 torch.Size([4, 3]) [0, 1, 0, 1]
Batch 4 torch.Size([4, 3]) [0, 1, 0, 1]
Batch 2 torch.Size([2, 3]) [0, 1]
```

Making batches proper objects with named fields, instead of positional tuples, removes a whole class of "I swapped `x` and `y`" bugs and makes adding a field (a mask, a weight) painless.

</details>

**Exercise 9.10 ★★ — Sliding windows without copies.** For a univariate time series of length $T$, build a forecasting dataset whose sample $i$ is (window `series[i:i+L]`, target `series[i+L:i+L+H]`). Use `Tensor.unfold` so that all windows are views of the original storage, and check that the dataset holds no copy.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import Dataset, DataLoader

class Windows(Dataset):
    def __init__(self, series, L, H):
        self.series = series
        self.win = series.unfold(0, L + H, 1)        # (T - L - H + 1, L + H), a view
        self.L = L
    def __len__(self):
        return self.win.shape[0]
    def __getitem__(self, i):
        w = self.win[i]
        return w[:self.L], w[self.L:]

t = torch.arange(20.0)
ds = Windows(t, L=5, H=2)
print(len(ds), ds[0], ds[13])
print("shares storage:", ds.win.untyped_storage().data_ptr() == t.untyped_storage().data_ptr())
print("strides of the window view:", ds.win.stride())
xb, yb = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
print(xb.shape, yb.shape)
```

```text
14 (tensor([0., 1., 2., 3., 4.]), tensor([5., 6.])) (tensor([13., 14., 15., 16., 17.]), tensor([18., 19.]))
shares storage: True
strides of the window view: (1, 1)
torch.Size([3, 5]) torch.Size([3, 2])
```

`unfold(0, size, step)` creates a view with stride `(step, 1)`: a $T\times(L+H)$ "matrix" that uses only $T$ numbers of memory ([Chapter 3](03-tensors-advanced.md)). Only the batch produced by `default_collate` (which stacks) allocates new memory. For a split into train and validation, split the *series in time* first, then window each part, so that no window straddles the boundary.

</details>

**Exercise 9.11 ★★★ — A minimal DataLoader.** Implement `mini_loader(dataset, batch_size, shuffle, drop_last, collate_fn, generator)` as a generator function using `RandomSampler`/`SequentialSampler` and `BatchSampler`, and check that it yields exactly the same batches as `torch.utils.data.DataLoader` with the same seed.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import (DataLoader, TensorDataset, RandomSampler, SequentialSampler,
                              BatchSampler, default_collate)

def mini_loader(dataset, batch_size=1, shuffle=False, drop_last=False,
                collate_fn=default_collate, generator=None):
    if generator is not None:
        # DataLoader's iterator first draws a base seed (used to seed workers) from the generator
        torch.empty((), dtype=torch.int64).random_(generator=generator)
    sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    for indices in BatchSampler(sampler, batch_size, drop_last):
        yield collate_fn([dataset[i] for i in indices])

ds = TensorDataset(torch.arange(23), torch.arange(23) * 10)
ours = list(mini_loader(ds, 5, shuffle=True, generator=torch.Generator().manual_seed(7)))
ref = list(DataLoader(ds, 5, shuffle=True, generator=torch.Generator().manual_seed(7)))
print("same number of batches:", len(ours) == len(ref))
print("identical:", all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ours, ref)))
print("first batch:", ours[0])
```

```text
same number of batches: True
identical: True
first batch: [tensor([17, 21,  3, 10, 13]), tensor([170, 210,  30, 100, 130])]
```

The single-process DataLoader really is this loop; workers, pinning and prefetching are layered around it. The batches agree because `RandomSampler` with an explicit generator is exactly what `shuffle=True` builds internally, with one subtlety: every time an iterator is created, the DataLoader first draws a 64-bit base seed (used to seed workers) from the same generator, so the permutation starts one draw later. Without the extra `random_` call, the two loaders give different orders, a good illustration that "same seed" only means "same results" when the sequence of random draws is also the same.

</details>

**Exercise 9.12 ★★★ — DistributedSampler from scratch.** Implement `my_distributed_indices(n, num_replicas, rank, shuffle, seed, epoch, drop_last)` and match `DistributedSampler` for several configurations.

<details markdown="1"><summary>Solution</summary>

```python
import math
import torch
from torch.utils.data import DistributedSampler

def my_distributed_indices(n, num_replicas, rank, shuffle=True, seed=0, epoch=0, drop_last=False):
    if shuffle:
        g = torch.Generator().manual_seed(seed + epoch)
        idx = torch.randperm(n, generator=g).tolist()
    else:
        idx = list(range(n))
    if drop_last:
        per_rank = n // num_replicas
        idx = idx[:per_rank * num_replicas]
    else:
        per_rank = math.ceil(n / num_replicas)
        total = per_rank * num_replicas
        pad = total - n
        idx += (idx * math.ceil(pad / n))[:pad] if pad > 0 else []
    return idx[rank::num_replicas]

ok = True
for n in (10, 11, 3):
    for R in (2, 3, 4):
        for drop_last in (False, True):
            for epoch in (0, 1):
                for r in range(R):
                    s = DistributedSampler(list(range(n)), num_replicas=R, rank=r, seed=5, drop_last=drop_last)
                    s.set_epoch(epoch)
                    ok &= list(s) == my_distributed_indices(n, R, r, seed=5, epoch=epoch, drop_last=drop_last)
print("all configurations match:", ok)
print("n=3, R=4 (padding repeats samples):",
      [my_distributed_indices(3, 4, r, shuffle=False) for r in range(4)])
```

```text
all configurations match: True
n=3, R=4 (padding repeats samples): [[0], [1], [2], [0]]
```

The permutation is seeded with `seed + epoch` (hence `set_epoch`), padding repeats the start of the permuted list (several times if $n<R$), and rank $r$ takes positions $r, r+R, r+2R,\dots$.

</details>

**Exercise 9.13 ★★★ — A resumable sampler.** Write a sampler with `state_dict()`/`load_state_dict()` that records the epoch seed and how many indices have been consumed, so that training interrupted in the middle of an epoch resumes with exactly the remaining indices.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import Sampler, TensorDataset, DataLoader

class ResumableRandomSampler(Sampler):
    def __init__(self, n, seed=0):
        self.n, self.seed, self.epoch, self.consumed = n, seed, 0, 0
    def set_epoch(self, epoch):
        self.epoch, self.consumed = epoch, 0
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.n, generator=g).tolist()
        for i in perm[self.consumed:]:
            self.consumed += 1
            yield i
    def __len__(self):
        return self.n - self.consumed
    def state_dict(self):
        return {"epoch": self.epoch, "consumed": self.consumed}
    def load_state_dict(self, sd):
        self.epoch, self.consumed = sd["epoch"], sd["consumed"]

ds = TensorDataset(torch.arange(12))
full = [b[0].tolist() for b in DataLoader(ds, batch_size=4, sampler=ResumableRandomSampler(12))]

s1 = ResumableRandomSampler(12)
it = iter(DataLoader(ds, batch_size=4, sampler=s1))
first = [next(it)[0].tolist()]                  # train one batch, then "crash"
state = {"consumed": 4, "epoch": s1.epoch}      # save what the TRAINING LOOP has consumed
s2 = ResumableRandomSampler(12); s2.load_state_dict(state)
rest = [b[0].tolist() for b in DataLoader(ds, batch_size=4, sampler=s2)]
print("uninterrupted:", full)
print("resumed      :", first + rest)
print("identical:", full == first + rest)
```

```text
uninterrupted: [[8, 0, 5, 9], [7, 4, 2, 10], [3, 1, 11, 6]]
resumed      : [[8, 0, 5, 9], [7, 4, 2, 10], [3, 1, 11, 6]]
identical: True
```

A subtlety: the DataLoader prefetches, so the sampler's own `consumed` counter runs ahead of the batches the training loop has actually used (with workers, by up to `prefetch_factor * num_workers` batches). Save the count of samples *consumed by training* (batches processed times batch size), as done here, not the sampler's internal counter.

</details>

**Exercise 9.14 ★★★ — Welford statistics over a loader.** Implement a batched Welford (Chan et al.) update of mean and variance, apply it to data with mean $10^4$ and standard deviation 1 in float32, and compare with the naive $\mathbb{E}[x^2]-\mathbb{E}[x]^2$ formula in float32.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

def welford(loader):
    n, mean, m2 = 0, None, None
    for (xb,) in loader:
        b = xb.shape[0]
        bmean = xb.mean(0)
        bm2 = ((xb - bmean) ** 2).sum(0)
        if mean is None:
            n, mean, m2 = b, bmean, bm2
            continue
        delta = bmean - mean
        tot = n + b
        mean = mean + delta * b / tot
        m2 = m2 + bm2 + delta ** 2 * n * b / tot
        n = tot
    return mean, (m2 / n).sqrt()

def naive(loader):
    n, s, ss = 0, 0.0, 0.0
    for (xb,) in loader:
        n += xb.shape[0]; s = s + xb.sum(0); ss = ss + (xb ** 2).sum(0)
    m = s / n
    return m, (ss / n - m ** 2).clamp_min(0).sqrt()

torch.manual_seed(0)
X = (1e4 + torch.randn(100_000, 1)).float()
dl = DataLoader(TensorDataset(X), batch_size=1000)
ref_std = X.double().std(unbiased=False).item()
print(f"reference std (float64)  {ref_std:.5f}")
print(f"Welford   std (float32)  {welford(dl)[1].item():.5f}")
print(f"naive     std (float32)  {naive(dl)[1].item():.5f}")
```

```text
reference std (float64)  1.00124
Welford   std (float32)  1.00124
naive     std (float32)  4.00000
```

The naive formula subtracts two numbers of size $10^8$ that agree in all the digits float32 keeps, so the result is rounding noise (here a standard deviation of 4 instead of 1). Welford's update works with deviations from the running mean and stays accurate. The pairwise merging formula for two groups (sizes $n_a,n_b$, difference of means $\delta$): $M_2=M_{2,a}+M_{2,b}+\delta^2n_an_b/(n_a+n_b)$.

</details>

**Exercise 9.15 ★★★ — Augmentation that does not depend on `num_workers`.** Worker seeding makes augmentation reproducible for a *fixed* number of workers, but changing `num_workers` changes which RNG stream each sample uses. Make augmentation a deterministic function of `(seed, epoch, index)` and show that the batches are identical with 0 and 2 workers.

<details markdown="1"><summary>Solution</summary>

```python
import torch
from torch.utils.data import Dataset, DataLoader

class DeterministicAug(Dataset):
    def __init__(self, n, seed=0):
        self.n, self.seed, self.epoch = n, seed, 0
    def set_epoch(self, e):
        self.epoch = e
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        g = torch.Generator().manual_seed(hash((self.seed, self.epoch, i)) % (2 ** 63))
        noise = torch.randn(3, generator=g)               # augmentation drawn from its own stream
        return torch.full((3,), float(i)) + noise

def batches(num_workers, epoch):
    ds = DeterministicAug(8); ds.set_epoch(epoch)
    kw = dict(num_workers=num_workers, persistent_workers=False) if num_workers else {}
    return torch.cat(list(DataLoader(ds, batch_size=4, **kw)))

if __name__ == "__main__":
    a, b = batches(0, epoch=0), batches(2, epoch=0)
    print("0 vs 2 workers identical:", torch.equal(a, b))
    print("epochs differ:", not torch.equal(batches(0, epoch=0), batches(0, epoch=1)))
    print(a[:2].numpy().round(3))
```

```text
0 vs 2 workers identical: True
epochs differ: True
[[-0.334 -0.576  0.17 ]
 [ 0.468  2.518  0.534]]
```

Python's `hash` of a tuple of integers is deterministic across processes (string hashing is randomized per process, integer hashing is not), so every worker derives the same seed for the same sample. This "counter-based" approach to randomness makes results independent of parallelism, which is valuable for debugging and for exact reproducibility across machines. Remember to call `set_epoch` on the dataset; with `persistent_workers=True` the workers hold their own copy of the dataset, so the epoch must be propagated another way (for instance through the sampler's indices).

</details>

---

## 9.14 Projects

!!! example "Project 9.1 — A data loader for a simulation archive (science)"
    Generate a few thousand snapshots of a physical simulation (for example a 2D Ising model with Metropolis sampling at several temperatures, or a damped wave equation on a grid) and store them as a small number of large NumPy shards plus a metadata table (temperature, time step, seed). Write both a map-style dataset over memory-mapped shards and an `IterableDataset` that streams shards with a shuffle buffer, both correctly sharded across workers. Measure throughput versus `num_workers`, batch size and shard size, and train a temperature regressor to check that both pipelines give the same model. Split by *simulation seed*, not by snapshot, and explain why (correlated snapshots leak between splits).

!!! example "Project 9.2 — Data-leakage audit"
    Take three datasets with structure (time series, molecules with shared scaffolds, spectra measured on the same samples at different temperatures). For each, compare a naive random split with a structure-aware split (time-based, scaffold-based, sample-based), training the same model. Quantify how much the naive split overestimates test performance, and write a checklist for leakage in scientific data.

!!! example "Project 9.3 — A token-budget pipeline for a small language model"
    Build the complete data side of a character-level language model ([Chapter 16](16-language-models.md)): tokenization, packing or bucketing, token-budget batching, a resumable sampler, and per-token loss normalization. Measure the fraction of padding and tokens per second for random batching, bucketing and packing (concatenate documents with separator tokens and cut fixed-length chunks), and discuss the effect of packing on attention across document boundaries.

!!! example "Project 9.4 — Profiling the input pipeline"
    Write a benchmark harness that reports batches per second of a loader alone, of the training step alone, and of the combination, together with CPU utilization per worker. Use it to tune a deliberately slow dataset (with artificial decode cost) until the training step is the bottleneck. Document every change and its effect; [Chapter 12](12-debugging-profiling.md) shows how to read `torch.profiler` traces for the same purpose.

---

## 9.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Data selection and curriculum: which examples to train on, in which order | Influence functions, gradient-based scoring, learned data mixtures, deduplication at scale | NeurIPS, ICML, ICLR |
| Scalable, deterministic, resumable data loading for very large training runs | Streaming shard formats, stateful data loaders with checkpointable state, counter-based randomness | MLSys, VLDB, OSDI workshops |
| Leakage-free evaluation for scientific ML | Structure-aware splits (scaffold, composition, time, simulation seed), out-of-distribution benchmarks | Digital Discovery, npj Computational Materials, NeurIPS Datasets and Benchmarks |
| Learning under class imbalance and long tails | Logit adjustment, balanced losses, decoupled representation and classifier training, calibrated thresholds | CVPR, ICLR, NeurIPS |
| Data augmentation with physical symmetries | Symmetry-aware augmentation versus equivariant architectures, learned augmentation policies | ICML, NeurIPS, Physical Review Letters (ML methods) |

---

## 9.16 Summary

* A `Dataset` defines one example (map-style: `__len__`/`__getitem__`; iterable: `__iter__`); a sampler defines order; a `collate_fn` defines batching; `DataLoader` combines them, optionally in worker processes.
* Keep datasets deterministic, store large data as arrays (not lists of objects), open files lazily per worker, and return CPU float32 tensors.
* `len(loader)` is $\lceil N/B\rceil$ or $\lfloor N/B\rfloor$ with `drop_last`; `shuffle=True` draws a new permutation each epoch, reproducible with a seeded `generator`.
* Samplers: sequential, random, subset, weighted, batch and distributed; custom batch samplers implement bucketing and token budgets.
* `default_collate` stacks tensors, turns Python floats into float64 and leaves strings as lists; write a `collate_fn` for variable-length data (pad plus lengths plus mask) or graphs (concatenate plus batch vector plus shifted edges).
* Workers need the `__main__` guard; they are seeded per worker and epoch; `get_worker_info()` lets iterable datasets shard their stream; `persistent_workers`, `prefetch_factor` and `pin_memory` tune throughput.
* Compute normalization statistics on the training split only; apply augmentation only to training data; split before resampling.
* `DistributedSampler` pads to equal shares and needs `set_epoch`; iterable datasets must be sharded across ranks and workers.
* Measure loader throughput before optimizing; batched fetching (`__getitems__`), memory mapping and GPU-side augmentation are the big wins.

**Quiz:** [100 questions on this chapter](../quizzes/09-data-pipelines-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.utils.data` (pytorch.org/docs/stable/data.html), covering dataset types, samplers, batching and collation, multi-process loading, memory pinning and `get_worker_info`.
* PyTorch documentation: `torch.nn.utils.rnn.pad_sequence` and `pack_padded_sequence`; `DistributedSampler` in the distributed training notes.
* T. F. Chan, G. H. Golub and R. J. LeVeque, "Algorithms for computing the sample variance: analysis and recommendations", The American Statistician (1983).
* B. P. Welford, "Note on a method for calculating corrected sums of squares and products", Technometrics (1962).
* N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique", JAIR (2002).
* B. Kang et al., "Decoupling Representation and Classifier for Long-Tailed Recognition", ICLR (2020).
* A. K. Menon et al., "Long-tail learning via logit adjustment", ICLR (2021).
* M. Ott et al., "fairseq: A Fast, Extensible Toolkit for Sequence Modeling", NAACL Demonstrations (2019) (token-budget batching in practice).
