# Chapter 9 quiz — Data pipelines

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 9](../chapters/09-data-pipelines.md), grouped by the sections of the chapter. **Single** questions have exactly one correct option; **multiple** questions ("select all that apply") have one or more. Predict shapes, counts and orders before opening the explanation; each explanation discusses every option. All outputs quoted were produced with PyTorch 2.x on CPU.

---

## Part A — The Dataset abstraction (Q1–Q11)

**Q1 (single).** Which methods must a map-style dataset implement for `DataLoader` with default settings?

- (A) `__iter__` and `__next__`
- (B) `forward` and `__len__`
- (C) `collate` and `__getitem__`
- (D) `__len__` and `__getitem__`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: that is the iterator protocol, used by iterable-style datasets (`__iter__` only).
- (B) Wrong: `forward` belongs to modules.
- (C) Wrong: collation is the `DataLoader`'s `collate_fn`.
- (D) Right: random access by index plus a length (the default `RandomSampler`/`SequentialSampler` need the length).

</details>

**Q2 (multiple — select all that apply).** Which of these are valid map-style datasets for a `DataLoader`?

- (A) A Python list of `(tensor, label)` tuples
- (B) `TensorDataset(X, y)` with `X.shape[0] == y.shape[0]`
- (C) A subclass of `torch.utils.data.Dataset` implementing `__len__` and `__getitem__`
- (D) A NumPy array of shape `(N, D)`
- (E) A Python generator function

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: a list has `__len__` and `__getitem__` (Section 9.4 batched a list of molecule dicts).
- (B) Right.
- (C) Right.
- (D) Right: indexing an array returns rows, and `default_collate` converts NumPy arrays to tensors.
- (E) Wrong: a generator has neither a length nor random access; wrap it in an `IterableDataset`.

</details>

**Q3 (single).** What does `TensorDataset(torch.randn(10, 3), torch.arange(9))` do?

- (A) Truncates both tensors to 9 rows
- (B) Pads the second tensor with zeros
- (C) Raises `AssertionError: Size mismatch between tensors`
- (D) Works until the 10th item is requested

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: no silent truncation.
- (B) Wrong.
- (C) Right (Section 9.1).
- (D) Wrong: the check happens in the constructor.

</details>

**Q4 (single).** `TensorDataset(X, y)[4]` returns:

- (A) A dict `{"X": ..., "y": ...}`
- (B) A tensor that concatenates `X[4]` and `y[4]`
- (C) A tuple `(X[4], y[4])`
- (D) A list `[X[4], y[4]]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: `StackDataset` with keyword arguments returns dicts.
- (B) Wrong: shapes may differ; nothing is concatenated.
- (C) Right: a tuple of one row per tensor (verified `type(ds[0])` is `tuple`).
- (D) Wrong: it is a tuple; after collation, the batch is a list.

</details>

**Q5 (multiple — select all that apply).** About `random_split`, which statements are true?

- (A) It accepts absolute lengths or fractions summing to 1
- (B) Without a `generator` it uses the global RNG, so the split can change when upstream code consumes random numbers
- (C) With fractions `[0.33, 0.33, 0.34]` on 10 samples it returns sizes `[4, 3, 3]`
- (D) It copies the data into new tensors
- (E) Lengths that do not sum to the dataset size raise `ValueError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: always pass a seeded generator or save the indices.
- (C) Right (verified): floors give `[3, 3, 3]` and the remaining sample goes to the first split.
- (D) Wrong: it returns `Subset`s, which store indices only.
- (E) Right: "Sum of input lengths does not equal the length of the input dataset!".

</details>

**Q6 (single).** `Subset(Subset(ds, [5, 6, 7, 8]), [0, 2])[1]` returns which element of `ds`?

- (A) `ds[2]`
- (B) `ds[7]`
- (C) `ds[6]`
- (D) `ds[1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

The outer subset's position 1 is inner position 2, which is base index 7 (verified).

- (A) Wrong: indices are composed, not taken literally.
- (B) Right.
- (C) Wrong: that would be inner position 1.
- (D) Wrong.

</details>

**Q7 (multiple — select all that apply).** Which are true about `ConcatDataset`?

- (A) `len(ConcatDataset([a, b])) == len(a) + len(b)`
- (B) It finds the source dataset of a global index by binary search on `cumulative_sizes`
- (C) `a + b` for two `Dataset`s builds a `ConcatDataset`
- (D) It accepts `IterableDataset`s
- (E) Negative indices work

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right.
- (C) Right: `Dataset.__add__` (printed `base + more: 13`).
- (D) Wrong: `AssertionError: ConcatDataset does not support IterableDataset` (use `ChainDataset` for iterables).
- (E) Right: `cat[-1]` returned the last element of the second dataset.

</details>

**Q8 (single).** Why does the `SyntheticSpectra` dataset of Section 9.1 draw all its random numbers in `__init__` with a private generator?

- (A) To make `__getitem__` faster only
- (B) So that the dataset is deterministic: `ds[i]` is the same every time and in every worker process
- (C) Because `__getitem__` cannot use random numbers
- (D) To save memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: speed is a side benefit, not the reason.
- (B) Right: randomness that *defines the data* belongs to construction; augmentation is separate.
- (C) Wrong: it can (that is how augmentation works).
- (D) Wrong: it stores the noise, which costs memory.

</details>

**Q9 (multiple — select all that apply).** Which belong in a dataset that will be used with worker processes?

- (A) Large arrays stored as NumPy arrays or tensors
- (B) An open file handle created in `__init__` and read in every worker
- (C) CUDA tensors
- (D) Lazily opened resources created on first use inside the worker
- (E) Paths to files and small metadata

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D, E.**

- (A) Right: one object each, so no copy-on-read growth.
- (B) Wrong: under `fork` the offset is shared between processes; under `spawn` the handle cannot be pickled.
- (C) Wrong: CUDA cannot be re-initialized in forked workers; return CPU tensors.
- (D) Right: e.g. the memmap in Section 9.11.
- (E) Right.

</details>

**Q10 (single).** `StackDataset(x=dsA, y=dsB)[3]` returns:

- (A) `{"x": dsA[3], "y": dsB[3]}`
- (B) `(dsA[3], dsB[3])`
- (C) `dsA[3] + dsB[3]`
- (D) An error, because keyword arguments are not allowed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: each value is whatever the inner dataset returns (Section 9.1 printed 1-tuples from `TensorDataset`s).
- (B) Wrong: that is what positional arguments give.
- (C) Wrong.
- (D) Wrong.

</details>

**Q11 (multiple — select all that apply).** A dataset returns CUDA tensors from `__getitem__`. Which consequences follow?

- (A) `num_workers > 0` fails or is unsafe, because CUDA cannot be used in forked workers
- (B) `pin_memory=True` is pointless for those tensors
- (C) The data loading cannot overlap with GPU computation through worker processes
- (D) It is the recommended pattern for speed
- (E) It is better to return CPU tensors and move batches in the training loop

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: pinning applies to CPU memory.
- (C) Right.
- (D) Wrong (except for small datasets kept entirely on the GPU and indexed directly, without a DataLoader).
- (E) Right.

</details>

---

## Part B — Inside DataLoader (Q12–Q22)

**Q12 (single).** For 103 samples and `batch_size=10`, what is `len(loader)` with `drop_last=False`?

- (A) 10
- (B) 103
- (C) 11
- (D) 10.3

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

$\lceil103/10\rceil=11$; the last batch has 3 samples (Exercise 9.2).

- (A) Wrong: that is with `drop_last=True`.
- (B) Wrong: that is `len(dataset)`.
- (C) Right.
- (D) Wrong: lengths are integers.

</details>

**Q13 (multiple — select all that apply).** In what order does a single-process `DataLoader` apply its components to produce a batch?

- (A) The sampler produces indices
- (B) The batch sampler groups indices into lists
- (C) The dataset is indexed for each index in the list
- (D) `collate_fn` merges the list of samples
- (E) The model's forward is called inside the loader

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: the "fetcher".
- (D) Right: then optional pinning.
- (E) Wrong: the loader knows nothing about the model.

</details>

**Q14 (single).** With `shuffle=True` and `generator=torch.Generator().manual_seed(0)`, iterating the same loader for three epochs gives:

- (A) The same permutation every epoch
- (B) Random permutations that cannot be reproduced
- (C) A sorted order in the first epoch
- (D) A different permutation each epoch, and the same sequence of permutations if the loader is rebuilt with the same seed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: the generator advances; Section 9.2 printed three different orders.
- (B) Wrong: the seeded generator makes them reproducible.
- (C) Wrong.
- (D) Right: "same seed, same sequence".

</details>

**Q15 (multiple — select all that apply).** When is `drop_last=True` useful?

- (A) When a final batch of size 1 would break BatchNorm in training mode
- (B) When every batch must have the same shape (e.g. compiled graphs)
- (C) For the validation loader, to save time
- (D) In distributed training, to keep all ranks in lockstep with equal batch counts
- (E) When the loss is averaged per batch and a tiny last batch would get disproportionate weight

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right.
- (B) Right.
- (C) Wrong: evaluation should see every example.
- (D) Right: unequal step counts hang collectives (though `DistributedSampler` already equalizes sample counts).
- (E) Right: a batch of 3 gets the same weight in the epoch average as a batch of 64.

</details>

**Q16 (single).** What does `next(iter(DataLoader(TensorDataset(torch.arange(10)), batch_size=None)))` return?

- (A) `[tensor(0)]`: a single sample without a batch dimension
- (B) `[tensor([0, 1, ..., 9])]`
- (C) `tensor(0)`
- (D) An error: `batch_size` must be positive

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

`batch_size=None` disables automatic batching; samples are returned one by one, passed through `default_convert` (which turned the 1-tuple into a list; Section 9.2 printed `[tensor(0)]`). There is no batch dimension.

- (A) Right: one sample, without stacking.
- (B) Wrong: no batching at all.
- (C) Wrong: the sample's structure (a sequence of one tensor) is kept, not unwrapped.
- (D) Wrong: `None` is a valid value.

</details>

**Q17 (single).** `DataLoader(ds, shuffle=True, sampler=SequentialSampler(ds))` raises:

- (A) Nothing; the sampler wins
- (B) `TypeError`
- (C) `ValueError: sampler option is mutually exclusive with shuffle`
- (D) A warning only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong.
- (B) Wrong.
- (C) Right (verified).
- (D) Wrong.

</details>

**Q18 (multiple — select all that apply).** Which `DataLoader` argument combinations raise `ValueError`?

- (A) `batch_sampler=...` together with `batch_size=4`
- (B) `persistent_workers=True` with `num_workers=0`
- (C) `prefetch_factor=2` with `num_workers=0`
- (D) `shuffle=True` with an `IterableDataset`
- (E) `drop_last=True` with `batch_size=4`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: "batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last".
- (B) Right: "persistent_workers option needs num_workers > 0".
- (C) Right.
- (D) Right: "expected unspecified shuffle option".
- (E) Wrong: a normal combination.

</details>

**Q19 (single).** With a `SubsetRandomSampler([1, 2, 3, 4, 5])` and `batch_size=3`, what is `len(loader)`?

- (A) 2, from the sampler length 5
- (B) 4, from the dataset length 10
- (C) 5
- (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

The loader's length comes from the sampler: $\lceil5/3\rceil=2$ (verified).

- (A) Right.
- (B) Wrong: that would ignore the sampler.
- (C) Wrong: that is the number of samples.
- (D) Wrong.

</details>

**Q20 (multiple — select all that apply).** To resume training mid-epoch with exactly the same data order, which are needed?

- (A) The state of the loader's random generator at the start of the epoch
- (B) The number of samples or batches already consumed by the training loop
- (C) The model's `state_dict`
- (D) Only the epoch number, if shuffling uses the global RNG
- (E) A sampler or loader that can skip the consumed part

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: `g.get_state()` / `set_state()`, or a seed derived from the epoch.
- (B) Right: Exercise 9.13 saves what training consumed, not the sampler's own (prefetched) counter.
- (C) Wrong: needed to resume *training*, but not to reproduce the data order.
- (D) Wrong: the global RNG is consumed by everything else.
- (E) Right.

</details>

**Q21 (single).** You call `next(iter(train_loader))` to inspect a batch before the training loop. What is the side effect with `num_workers=4`?

- (A) None
- (B) The first batch of the next epoch is skipped
- (C) The loader's length changes
- (D) An extra set of worker processes is started for that throwaway iterator

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: each `iter(loader)` starts its own pass (and, without persistent workers, its own workers).
- (B) Wrong: the next `iter()` starts a fresh pass.
- (C) Wrong.
- (D) Right: harmless but slow, and it also advances the shuffling generator, changing the first epoch's order.

</details>

**Q22 (multiple — select all that apply).** Which settings are appropriate for a validation loader?

- (A) `shuffle=False`
- (B) `drop_last=False`
- (C) A larger batch size than training, since no gradients are stored
- (D) The training augmentation transform
- (E) A `WeightedRandomSampler` to balance classes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: deterministic, comparable predictions.
- (B) Right: evaluate every example.
- (C) Right: inference memory is smaller.
- (D) Wrong: validation uses the deterministic evaluation transform.
- (E) Wrong: metrics must reflect real class frequencies.

</details>

---

## Part C — Samplers (Q23–Q32)

**Q23 (single).** What does `list(SubsetRandomSampler([10, 20, 30], generator=g))` contain?

- (A) A permutation of `0, 1, 2`
- (B) A permutation of `10, 20, 30`
- (C) Three random indices in `[0, 30)`
- (D) `[10, 20, 30]` in order

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

It yields the stored indices themselves (Section 9.3 printed `[30, 10, 20]`), so it must index the *full* dataset.

- (A) Wrong: those would be positions, not the stored indices.
- (B) Right.
- (C) Wrong.
- (D) Wrong: it permutes them.

</details>

**Q24 (multiple — select all that apply).** With weights `[0, 0, 1, 1, 0, 8]` and `WeightedRandomSampler(w, num_samples=10)` (replacement by default), which are true?

- (A) Indices 0, 1 and 4 never appear
- (B) Index 5 is drawn with probability 0.8 at each draw
- (C) The weights must sum to 1
- (D) Each draw is independent because `replacement=True`
- (E) `len(sampler)` is 10

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: zero weight means zero probability with replacement.
- (B) Right: $8/10$.
- (C) Wrong: weights are normalized internally.
- (D) Right.
- (E) Right: `num_samples`.

</details>

**Q25 (single).** `list(WeightedRandomSampler([1., 0., 0.], num_samples=2, replacement=False))` returns:

- (A) `[0, 0]`
- (B) A `RuntimeError`
- (C) `[0]`
- (D) `[0, 1]` or `[0, 2]`: after the only positive-weight index is used, a zero-weight index is drawn

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Verified output `[0, 1]`. Without replacement, once positive-weight indices are exhausted, remaining (zero-weight) indices fill the request, so "weight 0 means never" holds only with replacement.

- (A) Wrong: without replacement an index cannot repeat.
- (B) Wrong in this version (a subtle point: do not rely on zero weights to exclude samples when `replacement=False`).
- (C) Wrong: two samples were requested.
- (D) Right.

</details>

**Q26 (multiple — select all that apply).** Which statements about `BatchSampler(sampler, batch_size, drop_last)` are true?

- (A) It yields lists of indices
- (B) `len(BatchSampler(range(10), 4, False))` is 3 and with `drop_last=True` it is 2
- (C) It is passed to `DataLoader` as `batch_sampler=`
- (D) It shuffles the indices
- (E) It can wrap any sampler, including a `RandomSampler`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right (verified).
- (C) Right.
- (D) Wrong: order comes from the wrapped sampler.
- (E) Right.

</details>

**Q27 (single).** In Section 9.3, bucketing 1000 sequences with lengths uniform in $[5,200)$ into batches of 32 reduced the padding fraction from about:

- (A) 0.10 to 0.05
- (B) 0.90 to 0.50
- (C) It did not change
- (D) 0.49 to 0.06

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

Printed: 0.485 for random batches, 0.057 for bucketed ones. With random batching each batch is padded to a length near the global maximum, wasting about half.

- (A) Wrong.
- (B) Wrong.
- (C) Wrong.
- (D) Right.

</details>

**Q28 (multiple — select all that apply).** Which design choices in the `BucketBatchSampler` of Section 9.3 keep training random enough?

- (A) Indices are randomly permuted before being split into chunks
- (B) Sorting happens only within each chunk of `batch_size * bucket_factor`
- (C) The resulting batches are shuffled before being yielded
- (D) All batches are sorted globally by length
- (E) A generator controls all randomness

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: local sorting limits padding while keeping variety.
- (C) Right: otherwise lengths would increase within each chunk in a predictable order.
- (D) Wrong: global sorting is the least random option (it is what the token-budget sampler of Section 9.10 does, with batch-level shuffling).
- (E) Right.

</details>

**Q29 (single).** `RandomSampler(range(4), num_samples=10)` (no replacement) yields how many indices?

- (A) 4
- (B) 10, concatenating permutations as needed
- (C) An error, because 10 > 4 without replacement
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Verified: 10 indices. Recent PyTorch versions allow `num_samples` larger than the dataset without replacement by drawing successive permutations.

- (A) Wrong.
- (B) Right.
- (C) Wrong in PyTorch 2.x.
- (D) Wrong.

</details>

**Q30 (multiple — select all that apply).** A custom sampler should:

- (A) Accept a `torch.Generator` for reproducibility
- (B) Implement `__iter__`
- (C) Implement `__len__` if anything relies on `len(loader)`
- (D) Return tensors of data
- (E) Yield indices (or lists of indices, for a batch sampler)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right.
- (C) Right: progress bars and schedulers often use it.
- (D) Wrong: samplers produce indices; the dataset produces data.
- (E) Right.

</details>

**Q31 (single).** An `InfiniteSampler` without `__len__` is used for step-based training. What does `len(loader)` do?

- (A) Returns infinity
- (B) Raises `TypeError`
- (C) Returns the dataset length
- (D) Returns 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: Python lengths are integers.
- (B) Right: the loader's length is derived from the sampler, which has none (as for an `IterableDataset` without `__len__`: `TypeError: object of type ... has no len()`).
- (C) Wrong.
- (D) Wrong.

</details>

**Q32 (multiple — select all that apply).** In Exercise 9.7, 7 batches of 4 are drawn from 10 indices with an infinite reshuffling sampler. Which are true?

- (A) 28 indices are drawn in total
- (B) Every index appears two or three times
- (C) A batch may mix the end of one permutation with the start of the next
- (D) Each index appears exactly 2.8 times
- (E) `itertools.islice(loader, 7)` stops the otherwise infinite iteration

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: two full permutations (20) plus 8 from the third.
- (C) Right.
- (D) Wrong: counts are integers.
- (E) Right.

</details>

---

## Part D — Collation (Q33–Q43)

**Q33 (single).** What dtype does `default_collate` give to a list of Python floats?

- (A) `torch.float32`
- (B) `torch.float64`
- (C) `torch.float16`
- (D) It leaves them as a Python list

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: Python floats are double precision, and collate preserves that.
- (B) Right (Section 9.4 printed `float64` for `w`).
- (C) Wrong.
- (D) Wrong: strings stay lists; numbers become tensors.

</details>

**Q34 (multiple — select all that apply).** `default_collate([(True, 3, 2.5), (False, 4, 1.0)])` returns:

- (A) A list of three tensors (one per position)
- (B) A `bool` tensor `[True, False]`
- (C) An `int64` tensor `[3, 4]`
- (D) A `float64` tensor `[2.5, 1.0]`
- (E) A single `(2, 3)` tensor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

Tuples are collated position-wise ("transposed"); each position is converted by its type (verified).

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right.
- (E) Wrong: mixed types are never merged into one tensor.

</details>

**Q35 (single).** `default_collate([torch.ones(3), torch.ones(4)])` raises:

- (A) `RuntimeError: stack expects each tensor to be equal size ...`
- (B) `ValueError: shapes differ`
- (C) Nothing; it pads automatically
- (D) `TypeError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the cue to write a padding `collate_fn`.
- (B) Wrong type and message.
- (C) Wrong: no automatic padding.
- (D) Wrong.

</details>

**Q36 (multiple — select all that apply).** A padding `collate_fn` for variable-length token sequences should return:

- (A) The padded tensor of shape `(B, T_max)`
- (B) The true lengths
- (C) A mask distinguishing real tokens from padding
- (D) The labels stacked into a tensor
- (E) The sequences sorted alphabetically

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: `pad_sequence(..., batch_first=True)`.
- (B) Right: needed by `pack_padded_sequence` and masked means.
- (C) Right: for attention, pooling and losses.
- (D) Right.
- (E) Wrong: irrelevant (sorting by length is sometimes useful, alphabetical never).

</details>

**Q37 (single).** For `nn.MultiheadAttention`, what does `True` mean in `key_padding_mask`?

- (A) The position is padding and must be ignored
- (B) The position is a real token to attend to
- (C) The position is the query
- (D) The position is masked for causality

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: Exercise 9.5 showed zero attention to padded keys.
- (B) Wrong: the opposite; passing a "True = real" mask is a common bug (Exercise 9.5).
- (C) Wrong.
- (D) Wrong: causality uses `attn_mask`.

</details>

**Q38 (multiple — select all that apply).** In the masked mean pooling `(h * mask[..., None]).sum(1) / lengths[:, None]`, which are true?

- (A) Padding positions contribute zero to the sum
- (B) Dividing by the true length gives the exact mean over real tokens
- (C) Dividing by `T_max` instead would bias short sequences towards zero
- (D) `mask[..., None]` broadcasts the mask over the feature dimension
- (E) The result has shape `(B, T_max)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right.
- (E) Wrong: summing over time gives `(B, d)` (printed `torch.Size([4, 8])`).

</details>

**Q39 (single).** `nn.Embedding(50, 8, padding_idx=0)` does what for token 0?

- (A) Raises an error if token 0 appears
- (B) Its embedding is initialized to zero and receives no gradient updates
- (C) It is removed from the sequence
- (D) It is mapped to the last embedding row

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (B) Right.
- (C) Wrong: shapes are unchanged.
- (D) Wrong.

</details>

**Q40 (multiple — select all that apply).** In graph batching by concatenation (Section 9.4), which are correct?

- (A) Node features of all graphs are concatenated along dimension 0
- (B) Edge indices of graph $k$ are shifted by the number of nodes in graphs $0..k-1$
- (C) A `batch` vector maps every node to its graph
- (D) Per-graph sums can be computed with `index_add_` over the `batch` vector
- (E) Graphs are padded to the largest number of atoms

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right: `offsets = cumsum(n) - n`.
- (C) Right: `repeat_interleave(arange(B), n)`.
- (D) Right: the "sum of Z per graph" line.
- (E) Wrong: that is the alternative the concatenation approach avoids.

</details>

**Q41 (single).** Atom counts per graph are `[7, 7, 6]`. What are the edge-index offsets?

- (A) `[0, 7, 14]`
- (B) `[7, 14, 20]`
- (C) `[0, 7, 7]`
- (D) `[1, 8, 15]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

$\mathrm{cumsum}=[7,14,20]$, minus $n$ gives $[0,7,14]$.

- (A) Right.
- (B) Wrong: that is the cumulative sum, the *end* of each graph.
- (C) Wrong.
- (D) Wrong: indices are 0-based.

</details>

**Q42 (multiple — select all that apply).** `default_collate` applied to namedtuple samples `P(a=tensor(2), b=int)` returns:

- (A) A namedtuple `P`
- (B) Field `a` stacked into shape `(B, 2)`
- (C) Field `b` as an `int64` tensor
- (D) A plain dict
- (E) A list of namedtuples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

Verified: `P(a=tensor([[1., 1.], [0., 0.]]), b=tensor([1, 2]))`.

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Wrong.
- (E) Wrong: the structure is transposed into one namedtuple of batches.

</details>

**Q43 (single).** Why should a `collate_fn` be a top-level function or class instance rather than a lambda when using workers?

- (A) Lambdas are slower
- (B) Lambdas cannot return dicts
- (C) PyTorch forbids lambdas everywhere
- (D) Under the `spawn` start method, the function must be pickled to send to workers, and lambdas cannot be pickled

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong.
- (C) Wrong: lambdas work with `num_workers=0`.
- (D) Right: works under `fork` (Linux) but breaks on macOS/Windows.

</details>

---

## Part E — Worker processes (Q44–Q55)

**Q44 (single).** Why does `DataLoader` use processes rather than threads for `num_workers > 0`?

- (A) The global interpreter lock prevents Python code in `__getitem__` from running in parallel threads
- (B) Threads cannot share memory
- (C) Processes start faster than threads
- (D) CUDA requires processes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: decoding, parsing and augmentation in Python would serialize on the GIL.
- (B) Wrong: threads share memory by default; that is not the obstacle.
- (C) Wrong: processes are slower to start.
- (D) Wrong: workers should not use CUDA at all.

</details>

**Q45 (multiple — select all that apply).** Why must a training script that uses workers protect its entry point with `if __name__ == "__main__":`?

- (A) Under the `spawn` start method each worker re-imports the main module
- (B) Without the guard, importing the script in a worker would run the training code again (recursive process creation or a bootstrapping `RuntimeError`)
- (C) It is needed only on Linux
- (D) Code that works without it on Linux (`fork`) breaks on macOS and Windows (`spawn`)
- (E) It makes the workers faster

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right.
- (C) Wrong: the opposite; Linux's default `fork` does not re-import.
- (D) Right.
- (E) Wrong.

</details>

**Q46 (single).** With `num_workers=2` and `batch_size=2` over 8 samples, how are batches assigned and returned (default settings)?

- (A) Each worker loads alternate *samples*; batches are mixed
- (B) Worker 0 loads the first half of the data, worker 1 the second half
- (C) Whole batches go to workers round-robin (0, 1, 0, 1), and the main process returns them in order
- (D) Batches come back in whichever order workers finish

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: a worker fetches and collates a whole batch.
- (B) Wrong.
- (C) Right: Section 9.5 printed batches `[0, 1]`, `[2, 3]`, ... alternating between workers 0 and 1.
- (D) Wrong by default (`in_order=True`); `in_order=False` allows out-of-order delivery.

</details>

**Q47 (multiple — select all that apply).** About randomness inside workers in PyTorch 2.x, which are true?

- (A) Each worker is seeded with `base_seed + worker_id`
- (B) `base_seed` is drawn from the loader's generator (or the global RNG) at the start of each epoch
- (C) `torch`, Python's `random` and NumPy's global RNG are all seeded per worker
- (D) Two runs with the same loader generator seed produce identical draws
- (E) All workers produce identical random numbers unless you write a `worker_init_fn`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: Section 9.5 showed different torch, NumPy and `random` draws per worker.
- (D) Right: "run 0" and "run 1" matched.
- (E) Wrong: that was a real bug in old versions for NumPy; current PyTorch seeds NumPy too.

</details>

**Q48 (single).** What does `torch.utils.data.get_worker_info()` return when called in the main process (or with `num_workers=0`)?

- (A) An object with `id=0`
- (B) `None`
- (C) An error
- (D) The number of workers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: worker 0 is a real worker; the main process is distinguished by `None` (Section 9.5 mapped it to `-1`).
- (B) Right.
- (C) Wrong.
- (D) Wrong.

</details>

**Q49 (multiple — select all that apply).** Which attributes does the object returned by `get_worker_info()` inside a worker provide?

- (A) `id`
- (B) `num_workers`
- (C) `seed`
- (D) `dataset` (the worker's copy)
- (E) `rank` in distributed training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: printed in `seed_info`.
- (D) Right: useful to configure the copy in `worker_init_fn`.
- (E) Wrong: the distributed rank comes from `torch.distributed`.

</details>

**Q50 (single).** A dataset stores 50 million small Python objects in a list. With 8 forked workers, memory use grows during the epoch until the machine swaps. Why?

- (A) Fork copies the whole process immediately
- (B) Reference counting writes to every object a worker touches, so copy-on-write pages are gradually copied into each worker ("copy-on-read")
- (C) The DataLoader leaks batches
- (D) Pinned memory is never freed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: fork is lazy (copy-on-write).
- (B) Right: store the data as NumPy arrays or tensors (a few large objects).
- (C) Wrong.
- (D) Wrong: unrelated, and not on a CPU-only run.

</details>

**Q51 (multiple — select all that apply).** Which are good uses of `worker_init_fn`?

- (A) Opening a per-worker file handle or database connection
- (B) Seeding a third-party library's RNG from `get_worker_info().seed`
- (C) Configuring which shard of an iterable dataset this worker reads
- (D) Moving the model to the GPU
- (E) Changing the batch size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right.
- (B) Right.
- (C) Right: by modifying `get_worker_info().dataset`.
- (D) Wrong: the model lives in the main process.
- (E) Wrong: batching is decided by the main process's batch sampler.

</details>

**Q52 (single).** What does `persistent_workers=True` change?

- (A) Workers save their state to disk
- (B) The number of workers adapts automatically
- (C) Batches are cached across epochs
- (D) Workers are kept alive between epochs instead of being restarted

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong.
- (C) Wrong.
- (D) Right: saves start-up cost each epoch; the workers' dataset copies then persist too (so per-epoch changes to the dataset object in the main process are not seen by them).

</details>

**Q53 (multiple — select all that apply).** Which statements about `pin_memory=True` are correct?

- (A) It places batches in page-locked host memory
- (B) Combined with `.to("cuda", non_blocking=True)` it allows asynchronous host-to-device copies
- (C) On a machine without an accelerator it warns and does not pin
- (D) Custom batch classes can support it by defining a `pin_memory()` method
- (E) It makes CPU training faster

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: verified warning, `is_pinned()` returned `False`.
- (D) Right: Exercise 9.9.
- (E) Wrong: there is no device copy to accelerate.

</details>

**Q54 (single).** A loader with workers hangs forever without an error. What is the most useful first step?

- (A) Run with `num_workers=0` to see whether `__getitem__` itself hangs or raises, and set `timeout=` to turn silent hangs into errors
- (B) Increase `num_workers`
- (C) Enable `pin_memory`
- (D) Reinstall PyTorch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: single-process loading gives direct tracebacks; common causes are deadlocks from thread pools after `fork` or blocking I/O.
- (B) Wrong: makes it harder to debug.
- (C) Wrong.
- (D) Wrong.

</details>

**Q55 (multiple — select all that apply).** When is `num_workers=0` likely to be the fastest choice?

- (A) The data is an in-memory tensor and `__getitem__` only indexes it
- (B) `__getitem__` decodes large compressed images
- (C) Batches are tiny and the per-batch work is negligible compared with inter-process communication
- (D) The dataset is small and the model is large
- (E) Every sample requires a network request

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: indexing is cheap; IPC dominates.
- (B) Wrong: heavy per-sample work is exactly what workers parallelize.
- (C) Right.
- (D) Right: the training step dominates anyway.
- (E) Wrong: I/O latency benefits from parallel workers.

</details>

---

## Part F — IterableDataset (Q56–Q64)

**Q56 (single).** An `IterableDataset` yields 20 records and is loaded with `num_workers=2`, without using `get_worker_info()`. How many records does the loader produce?

- (A) 20
- (B) 10
- (C) 40
- (D) It raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

Each worker iterates its own full copy of the stream (Section 9.6 printed 40 records, 20 unique).

- (A) Wrong: that requires sharding.
- (B) Wrong.
- (C) Right.
- (D) Wrong: no error, which is why the bug is dangerous.

</details>

**Q57 (multiple — select all that apply).** Which sharding strategies give each record exactly once with $k$ workers?

- (A) Worker $w$ reads files `files[w::k]`
- (B) Worker $w$ yields records with index `i % k == w`
- (C) Every worker reads all files and yields all records
- (D) Worker $w$ yields records `i` with `i // k == w`
- (E) With $R$ ranks, global worker $r\cdot k+w$ reads `files[r*k + w :: R*k]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Right: sharding by file.
- (B) Right: sharding by record (Exercise 9.6).
- (C) Wrong: duplicates.
- (D) Wrong: for $i\ge k^2$ the condition never holds for any $w<k$, so most records are lost.
- (E) Right: Worked example 3.

</details>

**Q58 (single).** What does `DataLoader(iterable_ds, shuffle=True)` do?

- (A) Shuffles the stream with a buffer
- (B) Raises `ValueError: DataLoader with IterableDataset: expected unspecified shuffle option`
- (C) Ignores the argument
- (D) Shuffles each batch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: shuffling a stream must be implemented in the dataset (a shuffle buffer).
- (B) Right (verified).
- (C) Wrong.
- (D) Wrong.

</details>

**Q59 (multiple — select all that apply).** About a shuffle buffer of size $K$ (Section 9.6), which are true?

- (A) With $K=1$ the stream is unchanged
- (B) An item can be emitted earlier than its position by at most about $K$ places
- (C) An item can be delayed arbitrarily
- (D) A sorted stream needs a large buffer (or pre-shuffled shards) to be well mixed
- (E) It requires the whole dataset in memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right: an item may stay in the buffer for many steps.
- (D) Right.
- (E) Wrong: only $K$ items.

</details>

**Q60 (single).** Why does the shuffle-buffer dataset in Section 9.6 have a `set_epoch` method?

- (A) To reset the buffer size
- (B) Because `DataLoader` requires it
- (C) To count epochs for the scheduler
- (D) To change the random seed every epoch, so each epoch has a different but reproducible order

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong: it is a convention borrowed from `DistributedSampler`.
- (C) Wrong.
- (D) Right: the seed is `seed + epoch`.

</details>

**Q61 (multiple — select all that apply).** Which are true for an `IterableDataset` used with a `DataLoader`?

- (A) `sampler=` raises `ValueError`
- (B) `len(loader)` raises `TypeError` unless the dataset defines `__len__`
- (C) With several workers, batches from different workers interleave
- (D) `drop_last` applies per worker, so each worker may produce a short final batch
- (E) Batches are always in stream order

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right.
- (E) Wrong.

</details>

**Q62 (single).** Where should an `IterableDataset` open its files?

- (A) In `__init__`, so all workers share the handle
- (B) In the main training loop
- (C) Inside `__iter__` (i.e. inside the worker), so each worker has its own handle
- (D) In `collate_fn`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: shared offsets under `fork`, unpicklable under `spawn`.
- (B) Wrong.
- (C) Right: `with open(path)` inside `__iter__`, as in Section 9.6.
- (D) Wrong.

</details>

**Q63 (multiple — select all that apply).** When is an `IterableDataset` the right choice?

- (A) Data arrive as a stream from a large sequential file or a database cursor
- (B) Samples are generated on the fly by a simulator
- (C) You need random access by index for a `WeightedRandomSampler`
- (D) Data live in many shards in object storage and are read sequentially
- (E) The dataset is a small in-memory tensor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right.
- (C) Wrong: samplers need a map-style dataset.
- (D) Right.
- (E) Wrong: a `TensorDataset` (or direct indexing) is simpler and faster.

</details>

**Q64 (single).** There are 3 shard files and 8 workers. Sharding by file (`files[w::8]`) gives:

- (A) Perfect balance
- (B) Duplicated data
- (C) Five idle workers; better to shard by record or split files into more shards
- (D) An error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: only workers 0, 1, 2 get a file.
- (B) Wrong: each file is still read once.
- (C) Right: Section 9.6 recommends sharding by record when files are fewer than workers.
- (D) Wrong.

</details>

---

## Part G — Transforms and augmentation (Q65–Q72)

**Q65 (single).** Normalization statistics (mean and standard deviation) should be computed on:

- (A) The training split only, then reused for validation, test and inference
- (B) The whole dataset, for maximum accuracy
- (C) Each split separately
- (D) The test split, since that is what matters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: store them with the model (buffers, Chapter 7).
- (B) Wrong: leaks information from held-out data.
- (C) Wrong: the model would see differently scaled inputs at test time and the test set would still influence its own preprocessing.
- (D) Wrong.

</details>

**Q66 (multiple — select all that apply).** Which augmentations preserve the label?

- (A) A small circular shift of a translation-invariant 1D signal
- (B) A horizontal flip of a photograph of a cat
- (C) A mirror image of a chiral molecule when the label is its biological activity
- (D) Adding small Gaussian noise to a spectrum for material classification
- (E) Shifting a spectrum when the label is the energy of its main peak

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right.
- (C) Wrong: enantiomers can have different activity.
- (D) Right: within the noise level of the measurement.
- (E) Wrong: the shift changes the target itself.

</details>

**Q67 (single).** Why does Section 9.7 accumulate the sums for mean and variance in float64?

- (A) Because tensors are float64 by default
- (B) To avoid catastrophic cancellation in $\mathbb{E}[x^2]-\mathbb{E}[x]^2$ when the mean is large compared with the standard deviation
- (C) Because float32 cannot represent 50
- (D) To make the code faster

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the default float dtype is float32.
- (B) Right: Exercise 9.14 shows the float32 version failing badly for mean $10^4$, standard deviation 1.
- (C) Wrong.
- (D) Wrong.

</details>

**Q68 (multiple — select all that apply).** Where can transforms run, and what are the trade-offs?

- (A) In `__getitem__`: simple, parallel across workers, Python overhead per sample
- (B) In `collate_fn`: vectorized over a batch, still on CPU
- (C) On the GPU in the training step: fastest for heavy augmentation, uses GPU memory
- (D) Offline: zero cost at training time, but no randomness
- (E) Inside `optimizer.step()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right.
- (E) Wrong.

</details>

**Q69 (single).** In Worked example 1, why are there *two* instances of the base dataset (`train_ds` and `eval_ds`) with the same seed?

- (A) To give the same samples two different transforms: augmented for training, deterministic for evaluation
- (B) To double the data
- (C) Because `Subset` cannot share a dataset
- (D) To use different random splits

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right.
- (B) Wrong: index lists keep the splits disjoint.
- (C) Wrong: several `Subset`s can share one dataset, but they would then share its transform.
- (D) Wrong: the split is defined once by index lists.

</details>

**Q70 (multiple — select all that apply).** Which mistakes cause data leakage?

- (A) Computing normalization statistics on the full dataset
- (B) Oversampling the minority class before splitting
- (C) Random splitting of strongly correlated snapshots from the same simulation run
- (D) Using a seeded generator for the split
- (E) Selecting hyperparameters on the test set

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: copies of one example land in train and validation.
- (C) Right: split by run (Project 9.1).
- (D) Wrong: reproducibility, not leakage.
- (E) Right: the test set is then no longer held out.

</details>

**Q71 (single).** A transform creates `self.rng = np.random.default_rng()` in `__init__` and uses it in `__call__` with four workers. What is the problem?

- (A) None; NumPy is seeded per worker
- (B) `default_rng` cannot be pickled
- (C) It is too slow
- (D) The generator object is copied identically into every worker, which then draw identical "random" augmentations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: PyTorch seeds NumPy's *global* RNG per worker, not generator objects you created yourself.
- (B) Wrong: it can.
- (C) Wrong.
- (D) Right: seed such generators in `worker_init_fn` or use `torch` RNG / counter-based seeds (Exercise 9.15).

</details>

**Q72 (multiple — select all that apply).** Exercise 9.15 makes augmentation a deterministic function of `(seed, epoch, index)`. Which benefits follow?

- (A) Results are identical with 0 or 2 workers
- (B) Different epochs get different augmentations
- (C) Debugging is easier because a given sample's augmentation can be recomputed
- (D) It removes the need for a `__main__` guard
- (E) It relies on Python's integer-tuple hashing being identical across processes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: printed `True`.
- (B) Right.
- (C) Right.
- (D) Wrong.
- (E) Right: string hashing would be randomized per process; integer hashing is not.

</details>

---

## Part H — DistributedSampler (Q73–Q79)

**Q73 (single).** With 10 samples and 3 replicas (`drop_last=False`), how many indices does each rank get?

- (A) 4, with padding by repeated samples
- (B) 3
- (C) 3 or 4, depending on the rank
- (D) 10

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

$\lceil10/3\rceil=4$ per rank, 12 in total, so two samples appear twice per epoch (Section 9.8).

- (A) Right.
- (B) Wrong: that is with `drop_last=True`.
- (C) Wrong: all ranks get the same count so collectives stay in lockstep.
- (D) Wrong.

</details>

**Q74 (multiple — select all that apply).** What happens if you forget `sampler.set_epoch(epoch)`?

- (A) Every epoch uses the same permutation
- (B) Training still runs without errors
- (C) The model sees samples in the same order every epoch, which can hurt convergence
- (D) Ranks get overlapping data
- (E) PyTorch raises an error at the second epoch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: printed "without set_epoch, two epochs equal: True".
- (B) Right.
- (C) Right.
- (D) Wrong: the partition is still disjoint (apart from padding).
- (E) Wrong.

</details>

**Q75 (single).** `DistributedSampler(ds)` is constructed in a process that never called `init_process_group` and without `num_replicas`/`rank`. What happens?

- (A) It assumes one replica
- (B) It uses all CPU cores as replicas
- (C) It works but warns
- (D) `ValueError: Default process group has not been initialized ...`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong.
- (B) Wrong.
- (C) Wrong.
- (D) Right (verified); pass `num_replicas` and `rank` explicitly for testing, as in Section 9.8.

</details>

**Q76 (multiple — select all that apply).** Which statements about evaluation with a `DistributedSampler` are true?

- (A) Padding means a few samples are counted twice in the metrics
- (B) For exact metrics, gather predictions with their indices and deduplicate
- (C) Evaluating on rank 0 alone with a normal loader avoids the issue
- (D) `drop_last=True` evaluates every sample exactly once
- (E) `shuffle=False` is appropriate for evaluation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right.
- (C) Right: at the cost of not parallelizing evaluation.
- (D) Wrong: it drops the remainder, so some samples are never evaluated.
- (E) Right.

</details>

**Q77 (single).** With `drop_last=True`, 10 samples and 3 replicas, rank 0 receives:

- (A) 4 indices
- (B) 10 indices
- (C) 0 indices
- (D) 3 indices, and one sample is unseen per epoch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

$\lfloor10/3\rfloor=3$ per rank; $3\times3=9$, so one sample is left out (Section 9.8 printed `len 3`).

- (A) Wrong: that is with padding.
- (B) Wrong.
- (C) Wrong.
- (D) Right.

</details>

**Q78 (multiple — select all that apply).** In Exercise 9.12 (DistributedSampler from scratch), which details had to be reproduced to match PyTorch?

- (A) The permutation is generated with seed `seed + epoch`
- (B) Padding repeats indices from the start of the (permuted) list, several times if $n<R$
- (C) Rank $r$ takes positions $r, r+R, r+2R,\dots$
- (D) Rank $r$ takes a contiguous block of indices
- (E) With `drop_last=True`, the list is truncated to a multiple of $R$ before striding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: printed for $n=3$, $R=4$.
- (C) Right: strided, not contiguous.
- (D) Wrong.
- (E) Right.

</details>

**Q79 (single).** For an `IterableDataset` with 2 ranks and 2 workers per rank, which global shard id does worker 1 on rank 1 have (out of 4)?

- (A) 1
- (B) 3
- (C) 2
- (D) 4

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Global id $=\text{rank}\cdot\text{num\_workers}+\text{worker\_id}=1\cdot2+1=3$.

- (A) Wrong: that is the local worker id.
- (B) Right.
- (C) Wrong: that is worker 0 of rank 1.
- (D) Wrong: ids run from 0 to 3.

</details>

---

## Part I — Imbalanced data (Q80–Q87)

**Q80 (single).** Class counts are 950 and 50. Which per-sample weights make a `WeightedRandomSampler` draw both classes equally often?

- (A) Weight $1/950$ for class 0 samples and $1/50$ for class 1 samples
- (B) Weight 950 for class 0 samples and 50 for class 1 samples
- (C) Weight 1 for all samples
- (D) Weight 0.5 for all samples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Each class's total weight is then $950\cdot\tfrac1{950}=50\cdot\tfrac1{50}=1$.

- (A) Right: `(1 / class_counts)[y]` in Section 9.9.
- (B) Wrong: that makes the imbalance worse.
- (C) Wrong: reproduces the natural distribution.
- (D) Wrong: a constant weight, whatever its value, reproduces the natural distribution.

</details>

**Q81 (multiple — select all that apply).** Which statements compare oversampling with class-weighted losses correctly?

- (A) Both reweight the expected contribution of each class to the gradient
- (B) Oversampling repeats minority examples many times per epoch, risking overfitting them
- (C) Loss weighting sees each example once but with large weights, giving noisier gradients
- (D) Both always yield identical models
- (E) Both typically trade precision for minority recall

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: about ten times each in Section 9.9.
- (C) Right.
- (D) Wrong: different variance and optimization dynamics.
- (E) Right: the printed recalls rose while precision fell.

</details>

**Q82 (single).** With per-sample weights $n_c^{-\alpha}$, what fraction of draws comes from class $c$?

- (A) $n_c/\sum_kn_k$
- (B) $n_c^{1-\alpha}/\sum_kn_k^{1-\alpha}$
- (C) $n_c^{-\alpha}$
- (D) $1/C$ for every $\alpha$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

Class $c$ has $n_c$ samples of weight $n_c^{-\alpha}$, total $n_c^{1-\alpha}$ (Exercise 9.8).

- (A) Wrong: that is $\alpha=0$ only.
- (B) Right.
- (C) Wrong: a per-sample weight, not a fraction.
- (D) Wrong: that is $\alpha=1$ only.

</details>

**Q83 (multiple — select all that apply).** Which evaluation practices are right for imbalanced classification?

- (A) Report per-class recall and precision, or precision-recall curves
- (B) Evaluate on a validation set with the real class frequencies
- (C) Report accuracy only
- (D) Tune the decision threshold on the validation set
- (E) Balance the test set by oversampling

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right.
- (C) Wrong: 95 % accuracy is trivial with 95 % negatives.
- (D) Right.
- (E) Wrong: the metrics would not describe deployment.

</details>

**Q84 (single).** A random 80/20 split of a dataset with 50 minority examples out of 1000 is likely to give the validation set about how many minority examples, and why use stratification?

- (A) Exactly 10, so stratification is unnecessary
- (B) 0 always
- (C) 50
- (D) About 10 on average but with large fluctuations; stratification guarantees the proportion (exactly 10 in Section 9.9)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: random splits fluctuate (hypergeometric distribution, standard deviation about 2.8 here).
- (B) Wrong.
- (C) Wrong.
- (D) Right.

</details>

**Q85 (multiple — select all that apply).** Which are correct about `WeightedRandomSampler`?

- (A) The weights are per sample, so class weights must be expanded with `class_weight[y]`
- (B) It samples with replacement by default
- (C) With replacement, some majority examples may not be seen in an epoch
- (D) `num_samples` decides the epoch length
- (E) It can be combined with `shuffle=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right.
- (E) Wrong: a sampler and `shuffle` are mutually exclusive.

</details>

**Q86 (single).** "Square-root sampling" corresponds to which exponent $\alpha$ in weights $n_c^{-\alpha}$?

- (A) 0.5
- (B) 0
- (C) 1
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Class frequencies become proportional to $\sqrt{n_c}$ (Exercise 9.8).

- (A) Right.
- (B) Wrong: natural distribution.
- (C) Wrong: fully balanced.
- (D) Wrong: over-represents rare classes beyond balance.

</details>

**Q87 (multiple — select all that apply).** Which remedies for imbalance act on the *decision* rather than on training?

- (A) Choosing the classification threshold on a validation set
- (B) `pos_weight` in `BCEWithLogitsLoss`
- (C) Reporting precision at a fixed recall
- (D) Focal loss
- (E) Oversampling

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Right.
- (B) Wrong: changes the loss.
- (C) Right: an operating point chosen after training.
- (D) Wrong: changes the loss.
- (E) Wrong: changes sampling.

</details>

---

## Part J — Variable-length data (Q88–Q93)

**Q88 (single).** What is the main advantage of token-budget batching over a fixed number of sequences per batch?

- (A) Nearly constant memory per step, so you can run close to the memory limit without occasional out-of-memory errors on long batches
- (B) Fewer batches in total
- (C) It removes the need for masks
- (D) It makes every batch the same size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: short sequences come in large batches, long ones in small batches.
- (B) Wrong: not necessarily.
- (C) Wrong: padding remains within each batch.
- (D) Wrong: batch sizes vary widely (Section 9.10 printed a range from a handful to over a hundred).

</details>

**Q89 (multiple — select all that apply).** In the `TokenBudgetBatchSampler` of Section 9.10, which are true?

- (A) The padded size of a batch is `len(batch) * max_length_in_batch`
- (B) A single sequence longer than the budget raises an error
- (C) Indices are sorted by length before grouping
- (D) Batches are shuffled after grouping when `shuffle=True`
- (E) Every index appears exactly once per epoch

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.**

- (A) Right.
- (B) Right: otherwise it could never fit.
- (C) Right: globally (stable sort).
- (D) Right.
- (E) Right: printed "covers every index once: True".

</details>

**Q90 (single).** With variable batch sizes, a loss averaged per batch and then averaged over batches:

- (A) Weights examples in small batches more heavily than examples in large batches
- (B) Weights every example equally
- (C) Is undefined
- (D) Weights long sequences more

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

Each batch contributes equally regardless of its size; normalize per token or per example over the epoch if that matters (Chapter 16).

- (A) Right.
- (B) Wrong.
- (C) Wrong.
- (D) Wrong: with token budgets, long sequences sit in small batches, so per-example weight depends on the batch, not on length directly.

</details>

**Q91 (multiple — select all that apply).** In Worked example 2, which ingredients make the masked model correct?

- (A) `padding_idx=0` in the embedding
- (B) Multiplying activations by the mask before the GRU
- (C) A masked mean that divides by the true lengths
- (D) Sorting the validation set by label
- (E) The bucketing sampler reduces padding but is not needed for correctness

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Wrong: irrelevant.
- (E) Right: bucketing is about efficiency; masks are about correctness.

</details>

**Q92 (single).** Which PyTorch utility lets recurrent layers skip computation on padding entirely?

- (A) `pad_sequence`
- (B) `pack_padded_sequence`
- (C) `default_collate`
- (D) `torch.masked_fill`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it creates the padding.
- (B) Right: covered in Chapter 14.
- (C) Wrong.
- (D) Wrong: it zeroes values but the computation still runs.

</details>

**Q93 (multiple — select all that apply).** `series.unfold(0, L + H, 1)` for a 1D series of length $T$ (Exercise 9.10):

- (A) Returns a view of shape `(T - L - H + 1, L + H)`
- (B) Shares storage with the series
- (C) Has strides `(1, 1)`
- (D) Copies every window
- (E) Lets a forecasting dataset index windows without allocating memory per sample

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right: printed "shares storage: True".
- (C) Right: step 1 between windows, 1 between elements.
- (D) Wrong.
- (E) Right: only collation (stacking) allocates.

</details>

---

## Part K — Performance (Q94–Q100)

**Q94 (single).** How do you decide whether data loading is the bottleneck?

- (A) Look at GPU temperature
- (B) Time the loader alone and the training step alone (on a cached batch), and compare
- (C) Increase `num_workers` until the loss improves
- (D) Count the files

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (B) Right: Section 9.11.
- (C) Wrong: the loss does not measure throughput.
- (D) Wrong.

</details>

**Q95 (multiple — select all that apply).** About `__getitems__(indices)` on a map-style dataset, which are true?

- (A) If defined, the DataLoader calls it with the whole list of indices of a batch
- (B) It allows fetching a batch with one advanced-indexing operation
- (C) Its result is passed to `collate_fn`, so a pass-through collate is needed if it already returns batched tensors
- (D) It replaces the sampler
- (E) In Section 9.11 it was much faster than per-item `__getitem__`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right.
- (B) Right.
- (C) Right: `identity_collate`.
- (D) Wrong: the sampler still decides the indices.
- (E) Right.

</details>

**Q96 (single).** For a 50 MB in-memory tensor dataset and a tiny model on CPU, which is typically fastest?

- (A) `DataLoader` with 16 workers
- (B) Writing samples to disk and reading them back
- (C) Indexing the tensors with slices of a random permutation in the training loop
- (D) A per-item `Dataset` with `num_workers=4`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: inter-process overhead dominates.
- (B) Wrong.
- (C) Right: "manual permutation indexing" was the fastest row.
- (D) Wrong.

</details>

**Q97 (multiple — select all that apply).** Why does the `MemmapDataset` of Section 9.11 open the map lazily and copy each slice?

- (A) Opening inside each worker avoids sharing state across processes
- (B) The slice of a read-only map is not writable; `torch.from_numpy` on it warns, so it is copied
- (C) Memory maps cannot be read by more than one process
- (D) The operating system's page cache is shared between workers anyway
- (E) Copying is required to change the dtype

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right.
- (B) Right.
- (C) Wrong: they can, which is their strength.
- (D) Right: this is why memmaps are memory-efficient with many workers.
- (E) Wrong: the dtype is unchanged.

</details>

**Q98 (single).** Your training reads two million small files from a network filesystem and is I/O-bound. What is the most effective structural fix?

- (A) Pack the files into a few large shards (arrays, HDF5, tar) and stream them sequentially
- (B) Increase the learning rate
- (C) Set `pin_memory=True`
- (D) Use `drop_last=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: per-file metadata operations dominate on network filesystems.
- (B) Wrong.
- (C) Wrong: pinning does not help reading.
- (D) Wrong.

</details>

**Q99 (multiple — select all that apply).** Which items belong on a checklist for a slow input pipeline?

- (A) Preprocess and cache deterministic work offline
- (B) Batch the work (`__getitems__`, vectorized collate, GPU augmentation)
- (C) Tune `num_workers`, `persistent_workers` and `prefetch_factor`
- (D) Overlap copies with `pin_memory` and `non_blocking=True`
- (E) Reduce the model size until the data keeps up

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right.
- (B) Right.
- (C) Right.
- (D) Right.
- (E) Wrong: that changes the experiment instead of fixing the pipeline.

</details>

**Q100 (single).** Exercise 9.14 computes the standard deviation of data with mean $10^4$ and standard deviation 1 in float32. Which method is reliable?

- (A) Welford/Chan merging of per-batch means and squared deviations
- (B) The naive $\sqrt{\mathbb{E}[x^2]-\mathbb{E}[x]^2}$ in float32
- (C) Both, since float32 has 7 significant digits
- (D) Neither; only float64 works

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: works with deviations from running means.
- (B) Wrong: subtracts two nearly equal numbers of size $10^8$, losing all significant digits.
- (C) Wrong: 7 digits of $10^8$ leave nothing for a variance of 1.
- (D) Wrong: Welford in float32 matched the float64 reference closely.

</details>

---

## Score guide

| Score | Level | What to do next |
|---|---|---|
| 90–100 | Mastery | Move on to [Chapter 10](../chapters/10-training-loop.md); attempt Project 9.1 or 9.3. |
| 75–89 | Solid | Redo Exercises 9.11–9.15 without the solutions. |
| 60–74 | Developing | Rerun the examples of Sections 9.3–9.6 with different `num_workers`, batch sizes and samplers; retake in a week. |
| below 60 | Foundations missing | Review [Chapter 2](../chapters/02-tensors-basics.md) and [Chapter 7](../chapters/07-nn-module.md), then work through Chapter 9 again. |
