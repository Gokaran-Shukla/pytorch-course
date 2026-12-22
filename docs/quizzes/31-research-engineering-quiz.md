# Chapter 31 quiz — Research engineering with PyTorch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions, grouped by the concepts of [Chapter 31](../chapters/31-research-engineering.md). **Single** questions have exactly one correct option; **multiple** questions have one or more correct options and you must select all of them. Answer before opening each explanation; every explanation says why each option is right or wrong. Claimed outputs were checked with PyTorch 2.x, NumPy and SciPy.

---

## Part A — Reimplementing papers and equivalence testing (Q1–Q12)

**Q1 (single).** You have just reimplemented a paper's architecture. Which number should you check against the paper first, because a mismatch immediately reveals a misread architecture?

- (A) The final test accuracy.
- (B) The total number of parameters.
- (C) The training time per epoch.
- (D) The GPU memory usage.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It is cheap, deterministic and sensitive to layer sizes, biases, weight tying and missing blocks.

- (A) Wrong: it is the *last* thing to match and depends on everything else (data, schedule, seeds).
- (C), (D) Wrong: they depend on hardware and implementation details, not just architecture.

</details>

**Q2 (multiple — select all that apply).** Which are classic transcription bugs that reproduce *almost* the right number?

- (A) Using the unbiased instead of the biased variance in a normalization layer.
- (B) Averaging the loss over sequences instead of over tokens.
- (C) Applying weight decay to biases and normalization parameters when the paper excluded them.
- (D) Printing the loss every 10 steps instead of every 100.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right: each changes the optimization or the outputs slightly, so the model still trains but numbers drift.
- (D) Wrong: logging frequency does not change the computation.

</details>

**Q3 (single).** What are the default tolerances of `torch.testing.assert_close` for `float32` tensors?

- (A) `rtol=1e-5, atol=1e-8` (like `numpy.allclose`)
- (B) `rtol=1.3e-6, atol=1e-5`
- (C) `rtol=0, atol=0`
- (D) `rtol=1e-3, atol=1e-3`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (For `float64`: `rtol=1e-7, atol=1e-7`; see Exercise 31.1.)

- (A) Wrong: those are NumPy's `allclose` defaults (and `torch.allclose`'s), not `assert_close`'s.
- (C) Wrong: that is exact comparison, which you must request explicitly.
- (D) Wrong: far too loose as a default.

</details>

**Q4 (multiple — select all that apply).** Compared with `torch.equal(a, b)`, `torch.testing.assert_close(a, b)`

- (A) allows small numerical differences according to dtype-dependent tolerances.
- (B) raises an `AssertionError` with a report of the mismatches instead of returning `False`.
- (C) also checks that shapes, dtypes and devices match (by default).
- (D) treats two NaNs as equal by default.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) Right.
- (D) Wrong: NaN ≠ NaN unless you pass `equal_nan=True` (we checked: the default raises).

</details>

**Q5 (single).** A freshly initialized 10-class classifier has an initial cross-entropy of 2.31. What does that suggest?

- (A) A bug: the loss should start near 0.
- (B) Healthy initialization: the loss is close to $\log 10\approx2.303$, i.e. nearly uniform predictions.
- (C) The network is already trained.
- (D) The learning rate is too high.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a loss near 0 at initialization would mean confident correct predictions — suspicious (label leakage).
- (C) Wrong: chance-level loss means untrained.
- (D) Wrong: the initial loss is computed before any update.

</details>

**Q6 (multiple — select all that apply).** What belongs in a reimplementation spec sheet *before* coding?

- (A) Every hyperparameter, including those only in the appendix or tables.
- (B) The evaluation protocol (splits, test-time augmentation, checkpoint selection).
- (C) A list of ambiguities in the paper and how you plan to resolve them.
- (D) Only the equations of the main text; hyperparameters can be guessed later.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: guessed hyperparameters are a major source of failed reproductions.

</details>

**Q7 (single).** For `nn.MultiheadAttention(16, 4)`, what is the shape of `in_proj_weight`?

- (A) `(16, 16)`
- (B) `(48, 16)`
- (C) `(4, 16, 16)`
- (D) `(16, 48)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The query, key and value projections are packed into one `(3E, E)` matrix; Section 31.1 splits it with `chunk(3)`.

- (A) Wrong: that is `out_proj.weight`.
- (C) Wrong: heads are not a separate parameter dimension.
- (D) Wrong: weights are stored `(out, in)`.

</details>

**Q8 (single).** Which expression computes the variance used inside `nn.LayerNorm`?

- (A) `x.var(-1, keepdim=True)`
- (B) `x.var(-1, unbiased=False, keepdim=True)`
- (C) `x.std(-1, keepdim=True)`
- (D) `x.var(0, unbiased=False, keepdim=True)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** LayerNorm normalizes with the biased (population) variance over the normalized dimension(s).

- (A) Wrong: the default is unbiased (divides by $n-1$), the bug Section 31.1 catches.
- (C) Wrong: a standard deviation, and unbiased.
- (D) Wrong: dimension 0 is the batch; that would be a batch-norm-like statistic.

</details>

**Q9 (multiple — select all that apply).** Why compare *gradients* as well as forward outputs when testing a reimplementation?

- (A) A matching forward pass does not guarantee a matching backward pass (e.g. a stray `detach()` or a wrong custom backward).
- (B) It catches operations that are non-differentiable where the reference is differentiable.
- (C) Gradients can be compared with the same `assert_close` machinery.
- (D) Matching forward outputs always imply matching gradients.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: e.g. `x.detach() * 2` and `x * 2` have identical forward values but different gradients.

</details>

**Q10 (single).** What does the first line of the message raised by a failing `torch.testing.assert_close` on tensors look like?

- (A) `ValueError: tensors differ`
- (B) `Tensor-likes are not close!`
- (C) `RuntimeError: shape mismatch`
- (D) `False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It continues with the number of mismatched elements and the greatest absolute and relative differences (Section 31.1 printed this line).

- (A) Wrong: the exception type is `AssertionError`.
- (C) Wrong: shape mismatches have their own message; values here are the issue.
- (D) Wrong: it raises instead of returning a boolean.

</details>

**Q11 (single).** Which default initialization does PyTorch use for `nn.Linear` weights, a frequent source of mismatches with papers written in other frameworks?

- (A) Xavier normal.
- (B) Kaiming uniform with $a=\sqrt5$.
- (C) All zeros.
- (D) Orthogonal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** This gives a uniform distribution with bound $1/\sqrt{\text{fan\_in}}$ (Chapter 11).

- (A), (D) Wrong: available via `nn.init` but not the default.
- (C) Wrong: zero weights would make all hidden units identical.

</details>

**Q12 (multiple — select all that apply).** Which evaluation choices change reported numbers and must match the paper?

- (A) Selecting the best checkpoint by its *test* score (which also inflates results).
- (B) Evaluating with EMA weights instead of the raw weights.
- (C) Test-time augmentation.
- (D) The evaluation batch size, for a model with BatchNorm in `eval()` mode.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: in eval mode BatchNorm uses its running statistics, so outputs do not depend on the batch size (up to round-off).

</details>

---

## Part B — Experiment configuration (Q13–Q22)

**Q13 (multiple — select all that apply).** Why use typed dataclasses for configurations?

- (A) Defaults, names and types are declared in one place.
- (B) `dataclasses.asdict` turns them into JSON-serializable dictionaries.
- (C) They make typos in attribute names an error rather than a silently new variable (when accessed via `getattr` checks or IDEs).
- (D) They make the configuration automatically optimal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: tooling does not tune hyperparameters.

</details>

**Q14 (single).** What does `bool("false")` return in Python, and why does the override parser special-case booleans?

- (A) `False`; no special case is needed.
- (B) `True`, because any non-empty string is truthy, so `type(current)(value)` would turn `"false"` into `True`.
- (C) It raises `ValueError`.
- (D) `None`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** We checked: `bool("false")` is `True`.

- (A), (C), (D) Wrong.

</details>

**Q15 (multiple — select all that apply).** Which are configuration anti-patterns?

- (A) Storing only the command-line overrides with each run.
- (B) Storing derived values (e.g. `steps_per_epoch`) that can contradict the values they derive from.
- (C) Silently ignoring unknown keys.
- (D) Storing a hash of the full resolved configuration.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: if a default changes later, old runs become ambiguous.
- (B), (C) Right.
- (D) Wrong: that is good practice.

</details>

**Q16 (single).** Why does Section 31.2 hash configurations with `hashlib.sha256` rather than Python's built-in `hash()`?

- (A) `hash()` is slower.
- (B) `hash()` of strings is randomized per process (hash seed), so the same config would get different names in different runs.
- (C) `hash()` cannot hash strings.
- (D) SHA-256 produces shorter names.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: speed is irrelevant here.
- (C) Wrong: it can, but not stably across processes.
- (D) Wrong: we truncate the hex digest ourselves.

</details>

**Q17 (multiple — select all that apply).** In `json.dumps(asdict(cfg), sort_keys=True)`, the `sort_keys=True`

- (A) makes the string canonical, independent of field insertion order.
- (B) guarantees equal configs give equal hashes.
- (C) sorts list values.
- (D) is required for the JSON to be valid.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (C) Wrong: only dictionary keys are sorted; list order is meaningful and kept.
- (D) Wrong: JSON is valid with any key order.

</details>

**Q18 (single).** What does `json.loads(json.dumps((0.9, 0.999)))` return?

- (A) `(0.9, 0.999)`
- (B) `[0.9, 0.999]`
- (C) `"(0.9, 0.999)"`
- (D) It raises a `TypeError`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** JSON has no tuple type; tuples become arrays and come back as lists. That is why Section 31.2's round trip converts `betas` back to a tuple before comparing configs.

- (A) Wrong: type information is lost.
- (C) Wrong: it is serialized as an array, not a string.
- (D) Wrong: tuples are serializable.

</details>

**Q19 (multiple — select all that apply).** About the override parser of Section 31.2:

- (A) `argparse` handles only non-hyperparameter options such as `--out`; hyperparameters come as `key=value` positionals.
- (B) Dotted keys like `optim.lr` walk into nested dataclasses.
- (C) An unknown key raises `KeyError`.
- (D) The type of a value is guessed from how the string looks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the type comes from the field's current value (`type(current)(value)`), and JSON for containers.

</details>

**Q20 (single).** What happens when you define a dataclass field as `tags: list = []`?

- (A) Every instance shares one list, silently.
- (B) Class creation raises `ValueError` (mutable default not allowed; use `default_factory`).
- (C) It works and each instance gets a fresh list.
- (D) The field is ignored.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** We checked: "mutable default <class 'list'> for field tags is not allowed: use default_factory".

- (A) Wrong: that is what happens with a mutable default argument of a *function*; dataclasses refuse it.
- (C), (D) Wrong.

</details>

**Q21 (single).** With Hydra, which command runs the same training script for seeds 0, 1 and 2?

- (A) `python train.py seed=[0,1,2]`
- (B) `python train.py --multirun seed=0,1,2`
- (C) `python train.py --seeds 0 1 2`
- (D) `for s in 0 1 2; hydra train.py`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `--multirun` (or `-m`) with a comma-separated sweep.

- (A) Wrong: that sets `seed` to a list value.
- (C) Wrong: not Hydra syntax.
- (D) Wrong: not a command.

</details>

**Q22 (multiple — select all that apply).** What should be stored with every run so it can be reproduced?

- (A) The full resolved configuration.
- (B) The git commit and whether the working tree was dirty.
- (C) Library versions (Python, PyTorch, CUDA).
- (D) Only the overrides relative to the defaults.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: see Q15.

</details>

---

## Part C — Seeds and run-to-run variance (Q23–Q32)

**Q23 (multiple — select all that apply).** What does `torch.manual_seed(s)` do?

- (A) Seeds PyTorch's CPU generator.
- (B) Seeds the generators of all CUDA devices.
- (C) Seeds NumPy's global generator.
- (D) Seeds Python's `random` module.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (C), (D) Wrong: they need `np.random.seed` and `random.seed`, which is why `seed_everything` calls all three.

</details>

**Q24 (multiple — select all that apply).** Which are sources of run-to-run randomness in a typical training run?

- (A) Weight initialization.
- (B) The order of training examples.
- (C) Dropout masks.
- (D) Data augmentation.
- (E) Adam's bias correction.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) Wrong: bias correction is a deterministic function of the step count.

</details>

**Q25 (multiple — select all that apply).** About `seed_worker` passed as `DataLoader(worker_init_fn=seed_worker)`:

- (A) Each worker process seeds NumPy and `random` from `torch.initial_seed()`, which PyTorch sets differently for each worker.
- (B) Without it, NumPy-based augmentations can produce identical random numbers in different workers (in some start methods and versions).
- (C) It makes the order of batches random.
- (D) It is only needed when NumPy or `random` are used inside the dataset.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: batch order is controlled by the sampler (and its generator), not by workers.

</details>

**Q26 (single).** Why pass a dedicated `torch.Generator` to a `DataLoader` or `randperm`?

- (A) It is faster than the global generator.
- (B) It gives a random stream independent of the global one, so adding a dropout layer does not change the data order.
- (C) It makes training deterministic on GPUs.
- (D) It is required for `shuffle=True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no speed difference of note.
- (C) Wrong: GPU kernel non-determinism is a separate issue.
- (D) Wrong: optional.

</details>

**Q27 (single).** "Seed hacking" means

- (A) using a cryptographic random generator.
- (B) running many seeds and reporting the best one as if it were typical.
- (C) setting all seeds to 0.
- (D) changing the seed after each epoch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It is selection on noise and inflates results.

- (A), (C), (D) Wrong.

</details>

**Q28 (multiple — select all that apply).** Bitwise-identical results can be expected

- (A) for the same code, library versions and hardware, with deterministic algorithms.
- (B) across different GPU models.
- (C) across PyTorch versions.
- (D) on the same CPU machine for a simple CPU training run seeded identically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D.**

- (B), (C) Wrong: kernels, reduction orders and defaults differ; statistical reproducibility is the right goal there.

</details>

**Q29 (multiple — select all that apply).** About `torch.use_deterministic_algorithms(True)`:

- (A) Operations with only non-deterministic implementations then raise an error instead of running.
- (B) On CUDA it may require setting `CUBLAS_WORKSPACE_CONFIG`.
- (C) It may make training slower.
- (D) It makes results identical across different GPU models.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: determinism is per configuration, not across hardware.

</details>

**Q30 (single).** In Section 31.3's experiment, which source of variance dominated?

- (A) Data order.
- (B) Weight initialization.
- (C) Dropout.
- (D) Non-deterministic kernels.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Initialization alone gave std 0.23 points, data order alone 0.10, both together 0.26.

- (C) Wrong: the model has no dropout.
- (D) Wrong: CPU runs here are deterministic.

</details>

**Q31 (single).** Method A scores 92.5% and method B 92.8%, one run each; the seed standard deviation of this setup is 0.26 points. What can you conclude?

- (A) B is better.
- (B) A is better.
- (C) Nothing reliable: the difference is about one seed standard deviation, from one sample each.
- (D) B is better with $p<0.05$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** You need several paired seeds and a test.

- (A), (B), (D) Wrong for that reason.

</details>

**Q32 (multiple — select all that apply).** Good seed practice:

- (A) Fix the list of seeds before looking at results.
- (B) Use the same seeds for all compared methods.
- (C) Report results for all seeds (or a summary with $n$).
- (D) Choose the best seed separately for each method.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: seed hacking (Q27).

</details>

---

## Part D — Ablations and statistics (Q33–Q48)

**Q33 (single).** The 95% $t$-interval for the mean of $n$ seeds with mean $\bar x$ and sample standard deviation $s$ is

- (A) $\bar x\pm1.96\,s$
- (B) $\bar x\pm t_{0.975,n-1}\,s/\sqrt n$
- (C) $\bar x\pm s/n$
- (D) $\bar x\pm t_{0.975,n}\,s$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a prediction interval for one new run under normality (and with the normal quantile).
- (C) Wrong: the standard error is $s/\sqrt n$.
- (D) Wrong: missing $\sqrt n$, wrong degrees of freedom.

</details>

**Q34 (single).** With $n=3$ seeds, $t_{0.975,2}$ is approximately

- (A) 1.96
- (B) 2.26
- (C) 4.30
- (D) 12.7

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** `scipy.stats.t.ppf(0.975, 2)` = 4.303: three seeds give very wide intervals.

- (A) Wrong: the normal quantile ($n\to\infty$).
- (B) Wrong: that is for 9 degrees of freedom.
- (D) Wrong: that is for 1 degree of freedom.

</details>

**Q35 (multiple — select all that apply).** Why is a paired test much more powerful when two methods share seeds?

- (A) The seed effect common to both runs cancels in the differences.
- (B) The differences have a much smaller variance than either method's results.
- (C) Pairing doubles the number of samples.
- (D) Pairing is only valid if both methods use the same seeds (same initialization and data order where applicable).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: $n$ pairs give $n$ differences, not $2n$ independent samples.

</details>

**Q36 (multiple — select all that apply).** About the Wilcoxon signed-rank test:

- (A) It is a non-parametric paired test.
- (B) It uses the ranks of the absolute differences and their signs.
- (C) With $n=10$ pairs all favouring the same method, the exact two-sided $p$ is $2/2^{10}\approx0.00195$.
- (D) It assumes normally distributed differences.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** We checked $p=0.001953$ with SciPy.

- (D) Wrong: that is the paired $t$-test's assumption.

</details>

**Q37 (single).** Applying Holm–Bonferroni at $\alpha=0.05$ to $p=[0.001,0.012,0.03,0.04,0.2]$, which hypotheses are rejected?

- (A) The first four.
- (B) The first two.
- (C) Only the first.
- (D) None.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $0.001\le0.05/5$, $0.012\le0.05/4=0.0125$, then $0.03>0.05/3\approx0.0167$ stops.

- (A) Wrong: uncorrected.
- (C) Wrong: Bonferroni ($0.01$ for all) would reject only the first; Holm is less conservative.
- (D) Wrong.

</details>

**Q38 (single).** Ten independent comparisons of useless variants at level 0.05: probability of at least one false "win"?

- (A) 0.05
- (B) 0.10
- (C) about 0.40
- (D) 0.50

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $1-0.95^{10}=0.401$; Section 31.4's simulation gave 0.399.

- (A) Wrong: per-test rate.
- (B) Wrong.
- (D) Wrong.

</details>

**Q39 (multiple — select all that apply).** Benjamini–Hochberg versus Holm:

- (A) BH controls the false discovery rate.
- (B) Holm controls the family-wise error rate.
- (C) BH usually finds more true effects.
- (D) Holm always rejects at least as many hypotheses as BH.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the reverse tends to hold; BH is less conservative (Exercise 31.13).

</details>

**Q40 (single).** Exercise 31.5 found that the percentile bootstrap interval of the mean from $n=3$ normal samples

- (A) covers the true mean about 95% of the time.
- (B) under-covers badly.
- (C) over-covers.
- (D) is identical to the $t$-interval.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Resampling three numbers cannot represent the population's spread; use $t$-intervals for few seeds.

- (A), (C), (D) Wrong.

</details>

**Q41 (multiple — select all that apply).** For paired differences $d_i$, the effect size Cohen's $d$

- (A) is $\bar d/s_d$.
- (B) does not shrink as more seeds are added (unlike the $p$-value).
- (C) is reported alongside CIs to judge practical importance.
- (D) equals the $p$-value.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: unrelated quantities.

</details>

**Q42 (single).** Paired differences have $\sigma_d$ equal to the true improvement $\delta$. Approximately how many seeds give 80% power at $\alpha=0.05$ (normal approximation)?

- (A) 3
- (B) 8
- (C) 30
- (D) 100

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $n\approx(1.96+0.84)^2(\sigma_d/\delta)^2\approx7.8$.

- (A) Wrong: far too few.
- (C), (D) Wrong: would be needed for $\sigma_d/\delta\approx2$ or $3.6$.

</details>

**Q43 (multiple — select all that apply).** About a $2^k$ full factorial ablation:

- (A) It estimates interactions between factors as well as main effects.
- (B) It runs $2^k$ configurations (times the number of seeds).
- (C) One-factor-at-a-time ablations miss interactions.
- (D) It requires different seeds in each cell.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: using the same seeds in every cell makes contrasts paired, which is better.

</details>

**Q44 (single).** In a $2\times2$ design with mean outcomes $y_{00},y_{01},y_{10},y_{11}$ (first index dropout, second weight decay), the interaction is

- (A) $y_{11}-y_{00}$
- (B) $(y_{11}-y_{01})-(y_{10}-y_{00})$
- (C) $(y_{10}+y_{11})/2-(y_{00}+y_{01})/2$
- (D) $y_{11}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The effect of dropout with weight decay on, minus its effect with weight decay off.

- (A) Wrong: combined effect of both changes.
- (C) Wrong: main effect of dropout.
- (D) Wrong.

</details>

**Q45 (single).** The interquartile mean (IQM) of all task–run scores is

- (A) the median.
- (B) the mean of the scores between the 25th and 75th percentiles.
- (C) the mean of the per-task medians.
- (D) the mean of the best 50%.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `scipy.stats.trim_mean(x, 0.25)`; robust like the median but uses more data.

- (A), (C), (D) Wrong.

</details>

**Q46 (multiple — select all that apply).** Which are statistical pitfalls?

- (A) Reporting "mean ± std" without the number of seeds or saying what ± means.
- (B) Evaluating on the test set repeatedly while developing.
- (C) Treating $p<0.05$ as proof that an improvement is important.
- (D) Giving every method, including baselines, the same tuning budget.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: that is the fair practice.

</details>

**Q47 (single).** A paired test of accuracy differences gives $p=0.4$. Which statement is justified?

- (A) The methods have the same accuracy.
- (B) The data do not show a difference; the CI of the difference tells you how large a difference is still plausible.
- (C) The new method is worse.
- (D) Running more seeds cannot change the conclusion.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Absence of evidence is not evidence of absence.

- (A) Wrong: "not significant" ≠ "equal".
- (C) Wrong: nothing indicates direction.
- (D) Wrong: more seeds narrow the CI.

</details>

**Q48 (single).** In Section 31.4, the unpaired Welch test gave $p\approx0.16$ and the paired $t$-test $p\approx5\times10^{-5}$ on the same data. Why?

- (A) The Welch test has a bug.
- (B) The seed effect (std 0.8) is shared by both methods; the unpaired test treats it as noise, the paired test cancels it.
- (C) The paired test assumes larger samples.
- (D) The data were different.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong: same data, different (and here appropriate) model of the noise.

</details>

---

## Part E — Codebase layout and the registry pattern (Q49–Q55)

**Q49 (multiple — select all that apply).** Benefits of the `src/` layout with `pip install -e .`:

- (A) Scripts, tests and notebooks all import the same installed package.
- (B) You cannot accidentally import the working directory's copy instead of the installed package.
- (C) Edits to the source take effect without reinstalling (editable install).
- (D) It makes the code run faster.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: layout does not change execution speed.

</details>

**Q50 (multiple — select all that apply).** Which properties should a "pure" model module have?

- (A) It takes tensors and returns tensors.
- (B) It does no file I/O.
- (C) It knows nothing about the optimizer or the training loop.
- (D) It logs metrics to disk on every forward call.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: side effects in `forward` make models slow, untestable and unusable under `torch.compile` or export.

</details>

**Q51 (single).** In Section 31.5's registry, what does `@MODELS.register("mlp")` do?

- (A) Instantiates an MLP immediately.
- (B) Stores the class under the name `"mlp"` so `MODELS.build("mlp", ...)` can construct it from a config.
- (C) Downloads pretrained weights.
- (D) Registers a forward hook.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The decorator returns the class unchanged after recording it.

- (A), (C), (D) Wrong.

</details>

**Q52 (single).** What does `MODELS.build("transformer", d_in=5)` do when no such name was registered?

- (A) Returns `None`.
- (B) Raises `KeyError` listing the available names.
- (C) Builds an MLP as a fallback.
- (D) Registers a new empty model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 31.5 printed `unknown model 'transformer'; available: ['linear', 'mlp']`. Failing loudly with the alternatives is the point.

- (A), (C), (D) Wrong: silent fallbacks hide configuration typos.

</details>

**Q53 (multiple — select all that apply).** The registry pattern

- (A) replaces long `if/elif` chains on model names.
- (B) lets a config file choose components by string name.
- (C) should refuse to register the same name twice.
- (D) requires every model to have the same constructor arguments.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: `build(name, **kwargs)` passes model-specific arguments (the `Linear` model even accepts and ignores extra ones).

</details>

**Q54 (multiple — select all that apply).** Which are codebase anti-patterns?

- (A) A single 3,000-line `train.py` with model, data, training and plotting.
- (B) Files like `train_v2_final_fixed.py`.
- (C) Loading the dataset at module import time.
- (D) Experiment settings stored in versioned JSON config files.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: that is recommended.

</details>

**Q55 (single).** Where should the numbers in a paper's tables come from?

- (A) Copied by hand from a notebook's output.
- (B) A script that reads the logged run results and writes the table.
- (C) The best run remembered by the author.
- (D) The training log printed to the terminal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Rerunning an experiment then updates the paper automatically and nothing is mistyped.

- (A), (C), (D) Wrong: not reproducible.

</details>

---

## Part F — Testing ML code (Q56–Q68)

**Q56 (single).** Which test most directly catches normalization over the wrong axis (statistics computed across the batch)?

- (A) A shape test.
- (B) A batch-independence test: an example's output must not change when the other examples in its batch change.
- (C) A test that the loss is finite.
- (D) A test that the model has parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 31.6's `batch_leak` mutant passed the shape logic but failed this test.

- (A) Wrong: shapes are unchanged by the bug.
- (C), (D) Wrong: too weak.

</details>

**Q57 (multiple — select all that apply).** Which tests catch real, silent ML bugs?

- (A) Overfitting a tiny batch to near-zero loss.
- (B) Changing future tokens must not change past outputs of a causal model.
- (C) Every parameter receives a non-zero gradient after one backward pass.
- (D) The loss is a Python float.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: says nothing about correctness.

</details>

**Q58 (single).** Why must `torch.autograd.gradcheck` run in `float64`?

- (A) `float32` is not differentiable.
- (B) Finite differences with a tiny step need double precision; in `float32` round-off is comparable to the change being measured, so even correct gradients fail.
- (C) `gradcheck` only accepts `float64` and raises otherwise.
- (D) Gradients are always computed in `float64` anyway.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 31.14 showed a correct `Cube` function failing in `float32` (with a warning).

- (A) Wrong.
- (C) Wrong: it warns but runs (and usually fails).
- (D) Wrong.

</details>

**Q59 (multiple — select all that apply).** Mutation testing of a test suite means

- (A) deliberately introducing plausible bugs into the code.
- (B) checking that at least one test fails for each mutant.
- (C) a way to measure whether tests are strong enough.
- (D) randomly changing the tests until they pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the code is mutated, not the tests, and the goal is failing tests.

</details>

**Q60 (single).** A causal attention test changes positions 4 and 5 of a length-6 input. Which outputs must be unchanged?

- (A) All six.
- (B) Positions 0–3.
- (C) Positions 4–5.
- (D) None.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Outputs at positions 0–3 may only depend on inputs 0–3.

- (A) Wrong: positions 4 and 5 depend on themselves.
- (C) Wrong: the reverse.
- (D) Wrong.

</details>

**Q61 (single).** Why must a batch-independence test run with the model in `eval()` mode when it contains BatchNorm?

- (A) BatchNorm cannot run in train mode.
- (B) In train mode BatchNorm legitimately normalizes with batch statistics, so outputs depend on the other examples by design.
- (C) `eval()` disables gradients.
- (D) It does not matter.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong.
- (C) Wrong: `eval()` has nothing to do with gradients.
- (D) Wrong: the test would fail spuriously.

</details>

**Q62 (multiple — select all that apply).** Golden (regression) tests

- (A) store outputs of the current model for fixed inputs and weights.
- (B) detect unintended behaviour changes during refactoring.
- (C) must be regenerated deliberately, in a reviewed change, when behaviour is meant to change.
- (D) prove the model is correct.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: they only prove the model is *unchanged*.

</details>

**Q63 (multiple — select all that apply).** About `torch.testing.assert_close(a, b, rtol=0, atol=0)`:

- (A) It demands exact equality of values (same dtype).
- (B) It is appropriate for a determinism test.
- (C) It treats `-0.0` and `0.0` as equal.
- (D) It treats two NaNs as equal by default.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** We checked the signed-zero case passes.

- (D) Wrong: needs `equal_nan=True`.

</details>

**Q64 (single).** How are `unittest` tests in `tests/test_models.py` discovered and run from the repository root?

- (A) `python tests`
- (B) `python -m unittest discover tests`
- (C) `pip test`
- (D) `torch.test()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Discovery finds files matching `test*.py` (and `pytest -q` also runs `unittest.TestCase` classes).

- (A), (C), (D) Wrong.

</details>

**Q65 (single).** A DeepSet's outputs are compared on `x` and `x[:, perm]`. What property is being tested?

- (A) Translation invariance.
- (B) Permutation invariance over set elements.
- (C) Causality.
- (D) Determinism.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong.

</details>

**Q66 (multiple — select all that apply).** Useful data tests include

- (A) no overlap between training and test examples (after hashing rows).
- (B) the label distribution of each split.
- (C) normalization statistics computed on the training split only.
- (D) fitting the input scaler on the test set for best accuracy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: leakage.

</details>

**Q67 (single).** For a pair-distance energy model, why does $\sum_i\mathbf F_i=0$ hold?

- (A) Because forces are always zero at equilibrium.
- (B) Because the energy is invariant to translating all atoms, so its gradient summed over atoms vanishes.
- (C) Because of rotation invariance.
- (D) Because the network uses SiLU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\frac{d}{d\epsilon}E(\mathbf R+\epsilon\mathbf t)=\sum_i\nabla_iE\cdot\mathbf t=0$ for all $\mathbf t$.

- (A) Wrong: holds for any configuration.
- (C) Wrong: rotation invariance gives zero total torque instead.
- (D) Wrong.

</details>

**Q68 (single).** Exercise 31.8 draws a random rotation with `torch.linalg.qr`. Why does it flip a column when $\det Q<0$?

- (A) QR always returns a reflection.
- (B) An orthogonal matrix with determinant $-1$ is a reflection; flipping one column gives a proper rotation ($\det=+1$).
- (C) To normalize the columns.
- (D) To make $Q$ symmetric.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Energies are also invariant to reflections, but forces of chiral models need not be; the test should use proper rotations.

- (A) Wrong: it may return either.
- (C) Wrong: columns are already unit length.
- (D) Wrong.

</details>

---

## Part G — Experiment tracking (Q69–Q76)

**Q69 (multiple — select all that apply).** Why log metrics as JSON Lines?

- (A) Append-only writing is robust to crashes: at worst the last line is truncated.
- (B) Each line is a self-contained JSON object that is easy to parse into a table.
- (C) It is human-readable.
- (D) It compresses data better than any binary format.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: text is bulky; it is chosen for robustness and simplicity, not size.

</details>

**Q70 (multiple — select all that apply).** Which quantities are worth logging during training?

- (A) Gradient norm.
- (B) Learning rate.
- (C) Throughput (samples per second).
- (D) Every intermediate tensor of the autograd graph.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: enormous and pointless; log summaries.

</details>

**Q71 (single).** A training loop does `history.append(loss)` (the tensor, not `loss.item()`). What happens?

- (A) Nothing; tensors and floats are the same.
- (B) Each stored loss keeps its autograd graph alive, so memory grows every step.
- (C) The loss is detached automatically.
- (D) Training becomes deterministic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A classic leak (Appendix B); store `loss.item()` or `loss.detach()`.

- (A), (C), (D) Wrong.

</details>

**Q72 (single).** Why can calling `.item()` on a CUDA tensor every step slow training?

- (A) `.item()` is computed on the CPU.
- (B) It forces a host–device synchronization, stalling the asynchronous GPU queue.
- (C) It copies the whole model to the CPU.
- (D) It disables cuDNN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Log every $k$ steps or accumulate on the device.

- (A), (C), (D) Wrong.

</details>

**Q73 (multiple — select all that apply).** Why record both the git commit and a "dirty" flag?

- (A) A commit hash alone does not describe uncommitted changes.
- (B) A dirty run cannot be exactly reproduced from the commit.
- (C) Git refuses to run dirty code.
- (D) Ideally also save the diff.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) Wrong: Git does not run code.

</details>

**Q74 (single).** Why does the run logger create its directory with `os.makedirs(..., exist_ok=False)`?

- (A) It is faster.
- (B) A name collision becomes an error instead of silently mixing two runs' files.
- (C) To delete old runs.
- (D) To make the directory read-only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong.

</details>

**Q75 (multiple — select all that apply).** About TensorBoard and Weights & Biases:

- (A) `SummaryWriter.add_scalar(tag, value, step)` writes a scalar to TensorBoard event files.
- (B) `wandb.init(config=cfg)` records the configuration with the run.
- (C) TensorBoard event files are written locally.
- (D) Both are required to use PyTorch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: both are optional packages; Section 31.7's 40-line logger needs neither.

</details>

**Q76 (single).** Which metric must never be used for model selection or early stopping?

- (A) Training loss.
- (B) Validation loss.
- (C) Test-set metric.
- (D) Validation accuracy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Selecting on test leaks it; the reported number is then biased upward.

- (A) Wrong: usable (though not ideal) for stopping.
- (B), (D) Wrong: these are what validation sets are for.

</details>

---

## Part H — Hyperparameter search (Q77–Q84)

**Q77 (single).** Two of five hyperparameters matter. A grid with two values per hyperparameter ($2^5=32$ runs) versus 32 random configurations: how many distinct values of each important hyperparameter does each method try?

- (A) Grid 32, random 2.
- (B) Grid 2, random 32 (almost surely).
- (C) Both 32.
- (D) Both 2.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Bergstra & Bengio's argument for random search.

- (A), (C), (D) Wrong.

</details>

**Q78 (single).** The learning rate is sampled log-uniformly between $10^{-4}$ and $10^{-1}$. What is the probability that it is below $10^{-3}$?

- (A) 0.01
- (B) 1/3
- (C) 0.5
- (D) 0.009

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The exponent is uniform on $[-4,-1]$; $[-4,-3]$ is one third of it.

- (A), (D) Wrong: those are (roughly) the uniform-sampling probabilities $\approx0.9\%$, which is why uniform sampling of scale parameters wastes trials.
- (C) Wrong.

</details>

**Q79 (single).** Successive halving with $n=27$ configurations and $\eta=3$ keeps how many configurations at each rung?

- (A) 27, 13, 6, 3, 1
- (B) 27, 9, 3, 1
- (C) 27, 3, 1
- (D) 27, 26, 25, …

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Keep the best $1/\eta$ each time.

- (A) Wrong: that is $\eta=2$.
- (C), (D) Wrong.

</details>

**Q80 (single).** With rungs at 1, 3, 9 and 27 epochs and continued (not restarted) training, how many epochs does successive halving spend in total for $n=27,\eta=3$?

- (A) 63
- (B) 81
- (C) 243
- (D) 729

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $27\cdot1+9\cdot2+3\cdot6+1\cdot18=81$ (Section 31.8 printed 81), against $27\times27=729$ for full training of all configurations.

- (A) Wrong: omits the last rung's 18 epochs.
- (C) Wrong: $27\times9$.
- (D) Wrong: full budget for all.

</details>

**Q81 (multiple — select all that apply).** Pitfalls of successive halving:

- (A) It can discard configurations that start slowly but finish best.
- (B) With single-seed evaluations the top of a large search is partly lucky.
- (C) It must use validation, not test, scores.
- (D) It is guaranteed to find the global optimum.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Section 31.8's winner even got *worse* at its final rung (0.905 best at 3 epochs, 0.892 at 27), a sign that longer training without early stopping overfits.

- (D) Wrong: no search guarantees that.

</details>

**Q82 (single).** Hyperband extends successive halving by

- (A) using Bayesian optimization.
- (B) running several brackets that trade the number of configurations against the starting budget, hedging against slow starters.
- (C) training each configuration with multiple seeds.
- (D) never discarding configurations.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: BOHB combines them, Hyperband itself is random.
- (C), (D) Wrong.

</details>

**Q83 (single).** The learning-rate range test

- (A) trains many short runs, each at a fixed learning rate.
- (B) increases the learning rate exponentially within one short run and watches where the loss falls fastest and where it explodes.
- (C) decreases the learning rate until the loss stops changing.
- (D) is a form of early stopping.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 31.9.

- (A) Wrong: that is a grid.
- (C), (D) Wrong.

</details>

**Q84 (multiple — select all that apply).** A fair comparison between a new method and baselines requires

- (A) the same tuning budget for every method.
- (B) reporting the search space of every method.
- (C) tuning the baselines, not just the new method.
- (D) using the defaults for baselines and a tuned configuration for the new method.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: the most common unfair comparison.

</details>

---

## Part I — FLOPs and scaling studies (Q85–Q92)

**Q85 (single).** How many FLOPs does the forward pass of `nn.Linear(128, 256)` on a batch of 64 cost, as counted by `FlopCounterMode`?

- (A) 2,097,152
- (B) 4,194,304
- (C) 8,388,608
- (D) 32,768

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $2\times64\times128\times256=4{,}194{,}304$ (one multiply and one add per weight per example; we checked the counter's value).

- (A) Wrong: counts only multiplies.
- (C) Wrong: forward plus a full backward-sized term.
- (D) Wrong: the number of weights.

</details>

**Q86 (single).** In Section 31.9, the measured forward+backward FLOPs (9.37M) were well below $6PB$ (13.6M). Why?

- (A) The counter ignores matrix multiplies.
- (B) The first layer's input does not require a gradient, so its input-gradient matmul is skipped.
- (C) ReLU is free.
- (D) The batch was smaller than reported.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The $6ND$ rule assumes both weight and input gradients for every layer.

- (A) Wrong: they are exactly what it counts.
- (C) Wrong: element-wise ops are not counted by default, but that does not explain the gap (ReLU is not in $6PB$ either).
- (D) Wrong.

</details>

**Q87 (single).** The "$6ND$" rule estimates

- (A) inference FLOPs per token.
- (B) training FLOPs for a model with $N$ parameters on $D$ tokens (about $2ND$ forward and $4ND$ backward).
- (C) memory in bytes.
- (D) the number of GPUs needed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: inference is about $2N$ per token.
- (C), (D) Wrong.

</details>

**Q88 (multiple — select all that apply).** About `torch.utils.flop_counter.FlopCounterMode`:

- (A) It is used as a context manager around the code to measure.
- (B) It reports counts per operator (e.g. `addmm`, `mm`).
- (C) `get_total_flops()` returns the total.
- (D) It measures wall-clock time.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: it counts operations analytically; time is measured with `torch.utils.benchmark` or the profiler.

</details>

**Q89 (single).** Why fit $L(N)=aN^{-b}+c$ rather than a pure power law $aN^{-b}$?

- (A) Three parameters always fit better.
- (B) Real losses approach an irreducible floor $c$ (noise, task entropy); ignoring it biases the exponent and the extrapolation.
- (C) A pure power law cannot be fitted in log space.
- (D) $c$ is the learning rate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 31.12: the pure fit predicted a loss below the floor.

- (A) Wrong: more parameters fit better in-sample but that is not the reason.
- (C) Wrong: a pure power law is linear in log space.
- (D) Wrong.

</details>

**Q90 (single).** In Section 31.9's teacher–student study, the fitted law predicted 0.00021 for the held-out largest model, which actually reached 0.00009. What is the right conclusion?

- (A) The largest model is buggy.
- (B) The fit from four points over one decade is not predictive; add sizes before extrapolating.
- (C) Scaling laws do not exist.
- (D) Report the exponent with three significant figures anyway.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong: the held-out check did its job.

</details>

**Q91 (multiple — select all that apply).** Good practice in scaling studies:

- (A) Hold out the largest model to test the fit.
- (B) Span one to two orders of magnitude or more.
- (C) Re-tune or transfer (e.g. with $\mu$P) the learning rate across sizes.
- (D) Fit a pure power law in log–log space even when a floor is visible.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: see Q89.

</details>

**Q92 (single).** Compute-optimal training (Hoffmann et al., 2022) suggests that for a fixed compute budget

- (A) parameters should grow much faster than training tokens.
- (B) parameters and training tokens should grow roughly in proportion.
- (C) tokens should be fixed.
- (D) the largest possible model should be trained for one step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Roughly equal scaling (about 20 tokens per parameter for their setup).

- (A) Wrong: that was the earlier (Kaplan et al.) recommendation that Chinchilla revised.
- (C), (D) Wrong.

</details>

---

## Part J — Writing up and releasing (Q93–Q100)

**Q93 (single).** When is it justified to bold the best result in a table?

- (A) Always, for the highest mean.
- (B) When its confidence interval does not overlap the runner-up's (otherwise mark a statistical tie).
- (C) When it is your method.
- (D) Never.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: highest mean may be noise.
- (C) Wrong: biased.
- (D) Wrong: bold is fine when justified.

</details>

**Q94 (multiple — select all that apply).** Which belong in a reproducibility checklist?

- (A) Code with pinned environment and one command per table or figure.
- (B) Number of seeds and the meaning of error bars.
- (C) Compute used (hardware, GPU-hours).
- (D) Only the final numbers; hyperparameters are proprietary.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: hyperparameters and search spaces are required for reproduction.

</details>

**Q95 (single).** In PyTorch 2.x, `torch.load(path)` by default

- (A) unpickles arbitrary Python objects.
- (B) uses `weights_only=True`, refusing to unpickle arbitrary objects.
- (C) loads only on GPU.
- (D) requires `safetensors`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A security default: loading untrusted pickles can execute code.

- (A) Wrong: only with `weights_only=False`.
- (C), (D) Wrong.

</details>

**Q96 (single).** What should you release so others can load your trained model robustly?

- (A) A pickled `nn.Module` object.
- (B) The `state_dict` plus the config needed to rebuild the model (ideally in `safetensors`).
- (C) A screenshot of the weights.
- (D) Only the training script.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: pickled modules break when code moves and are unsafe to load.
- (C), (D) Wrong.

</details>

**Q97 (multiple — select all that apply).** A model card should describe

- (A) intended use and out-of-scope uses.
- (B) training data and evaluation results.
- (C) limitations and known failure modes.
- (D) the authors' unrelated hobbies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Mitchell et al., 2019.)

- (D) Wrong.

</details>

**Q98 (multiple — select all that apply).** Good figure practice for learning curves:

- (A) Shaded confidence bands over seeds, with the number of seeds stated.
- (B) The same colour for the same method in every figure.
- (C) A log scale for quantities spanning orders of magnitude.
- (D) Different colours for the same method in different figures, for variety.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) Wrong: confuses readers.

</details>

**Q99 (single).** In scientific ML (e.g. a DFT-trained potential), what extra information is essential when reporting errors?

- (A) The colour scheme.
- (B) The reference method and its settings (functional, basis, k-points), units, and the error of the reference itself.
- (C) The number of lines of code.
- (D) Nothing extra.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A model error below the reference's own error is meaningless.

- (A), (C), (D) Wrong.

</details>

**Q100 (single).** Worked example 1 found a confidence interval for the ECE difference that excludes zero but an accuracy difference whose CI includes zero. What is the most defensible claim?

- (A) Label smoothing improves calibration and accuracy everywhere.
- (B) In this setting, label smoothing reduced ECE; no accuracy difference was detected, and the CI bounds how large one could be.
- (C) Label smoothing has no effect.
- (D) The study is invalid because one difference was not significant.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Claims should be scoped to the setting and stated with their uncertainty.

- (A) Wrong: over-generalizes and misreads the accuracy result.
- (C) Wrong: ignores the ECE result.
- (D) Wrong: mixed results are normal.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can run a research project whose results others can trust and reproduce. |
| 75–89 | Solid: revisit statistics (Part D) and testing (Part F) where you lost points. |
| 60–74 | Working knowledge: redo Exercises 31.5, 31.6, 31.8 and 31.10. |
| below 60 | Reread [Chapter 31](../chapters/31-research-engineering.md) and run every block. |
