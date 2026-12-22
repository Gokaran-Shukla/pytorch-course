# Chapter 31 — Research engineering with PyTorch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Turn a paper into a faithful, tested reimplementation: write a spec sheet, build components bottom-up, and verify each against a reference with dtype-appropriate tolerances.
    2. Manage experiment configurations with typed dataclasses, command-line overrides and config hashes, so every result can be traced to the exact settings that produced it.
    3. Treat the random seed as a source of variance: control it, measure it, and decide how many seeds an experiment needs.
    4. Design ablations and analyse them with confidence intervals, bootstrap, paired tests, multiple-comparison corrections and effect sizes.
    5. Lay out a research codebase (packages, registries, entry points) and test it: shape, gradient, invariance, overfitting, determinism and golden tests with `unittest`.
    6. Track experiments with a minimal self-made logger (JSONL, run directories, environment capture), run efficient hyperparameter searches (random search, successive halving), and count FLOPs to plan compute.
    7. Produce publication-quality tables and figures straight from logged results, and release code that others can reproduce.

**Prerequisites:** [Chapter 10](10-training-loop.md) (training loop, checkpointing, reproducibility basics), [Chapter 12](12-debugging-profiling.md) (debugging), [Chapter 5](05-autograd-advanced.md) (gradcheck). Some statistics helps; we derive what we use.

!!! note "Running the code"
    Every code block is self-contained and runs on a CPU in seconds to about a minute. Each block calls `torch.set_num_threads(1)` so that it behaves well (and times reproducibly) on shared machines; delete that line to use all cores of your own computer.

Research engineering is the craft that sits between "I have an idea" and "the paper's Table 2 is correct". Most failed research projects do not fail because the idea was bad but because a bug, an unfair baseline, an unlucky seed, or an untraceable configuration made the evidence worthless. This chapter is about building evidence you can trust.

---

## 31.1 From paper to code: reimplementation as a discipline

Reimplementing a paper is the fastest way to understand it and the standard first step of new research (you need the baseline). It is also where most silent bugs are born, because a paper is an *underspecified* program.

**The workflow we recommend.**

1. **Write a spec sheet before any code.** List every equation with its tensor shapes, every hyperparameter (from the main text, tables *and* appendix), the data pipeline (normalization, augmentation, splits), the optimizer and schedule, the evaluation protocol, and the headline numbers you aim to reproduce. Mark every ambiguity ("pre-norm or post-norm?", "is the loss averaged over tokens or sequences?").
2. **Find a reference to check against.** The authors' code, a well-known library, or a PyTorch built-in implementing the same component. Where none exists, a slow, obviously-correct NumPy or loop version is your reference.
3. **Build bottom-up and test each component** against the reference *before* composing them: same inputs, same weights, compare outputs and gradients with `torch.testing.assert_close`.
4. **Overfit a tiny batch**, then reproduce a small-scale result (a curve on a small dataset), and only then scale up.
5. **Resolve ambiguities by experiment**, and report how you resolved them.

### Component equivalence testing

`torch.testing.assert_close(actual, expected)` compares with tolerances chosen by dtype (for `float32`: `rtol=1.3e-6`, `atol=1e-5`; for `float64`: `rtol=1e-7`, `atol=1e-7`), checks shapes, dtypes and devices, and prints a helpful mismatch report. It is the right tool rather than `torch.equal` (bitwise) or a hand-written `max().abs() < 1e-6`.

Here we reimplement layer normalization and multi-head attention from their defining equations and check them against `nn.LayerNorm` and `nn.MultiheadAttention`, copying the weights across so the comparison is exact.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)

# --- LayerNorm from the paper: y = (x - mean) / sqrt(var + eps) * gamma + beta, biased variance
def my_layernorm(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * gamma + beta

ref = nn.LayerNorm(16)
with torch.no_grad():
    ref.weight.normal_(); ref.bias.normal_()
x = torch.randn(4, 7, 16)
torch.testing.assert_close(my_layernorm(x, ref.weight, ref.bias), ref(x))
print("LayerNorm forward matches")

# --- Multi-head attention from "Attention is all you need", eq. (1) and section 3.2.2
def my_mha(q, k, v, W_in, b_in, W_out, b_out, n_heads):
    B, T, E = q.shape
    Wq, Wk, Wv = W_in.chunk(3)            # nn.MultiheadAttention packs Q, K, V projections
    bq, bk, bv = b_in.chunk(3)
    def split(t):                          # (B, T, E) -> (B, heads, T, E/heads)
        return t.view(B, -1, n_heads, E // n_heads).transpose(1, 2)
    Q, K, V = split(q @ Wq.T + bq), split(k @ Wk.T + bk), split(v @ Wv.T + bv)
    att = (Q @ K.transpose(-2, -1) / math.sqrt(E // n_heads)).softmax(-1)
    out = (att @ V).transpose(1, 2).reshape(B, T, E)
    return out @ W_out.T + b_out

E, H = 16, 4
mha = nn.MultiheadAttention(E, H, batch_first=True)
x = torch.randn(2, 5, E, requires_grad=True)
ref_out, _ = mha(x, x, x, need_weights=False)
mine = my_mha(x, x, x, mha.in_proj_weight, mha.in_proj_bias, mha.out_proj.weight, mha.out_proj.bias, H)
torch.testing.assert_close(mine, ref_out)
g_ref, = torch.autograd.grad(ref_out.sum(), x)
g_mine, = torch.autograd.grad(mine.sum(), x)
torch.testing.assert_close(g_mine, g_ref)
print("MHA forward and input-gradient match; max |diff| =", (mine - ref_out).abs().max().item())

# What a failed comparison looks like: unbiased variance is a classic transcription bug
try:
    torch.testing.assert_close(
        (x.detach() - x.detach().mean(-1, keepdim=True)) / x.detach().var(-1, keepdim=True).add(1e-5).sqrt(),
        F.layer_norm(x.detach(), (E,)))
except AssertionError as e:
    print("caught:", str(e).splitlines()[0])
```

**What you should see:** `LayerNorm forward matches`, then `MHA forward and input-gradient match` with a maximum absolute difference of about $5\times10^{-8}$ (pure float32 round-off: the two implementations add the same numbers in a different order). The last line, `caught: Tensor-likes are not close!`, is the first line of the report that `assert_close` raises for the transcription bug (unbiased variance plus a missing epsilon-free layout); the full message continues with the number of mismatched elements and the greatest absolute and relative differences.

!!! warning "Reimplementation traps that reproduce *almost* the right number"
    - **Biased vs unbiased variance** (`unbiased=False` in LayerNorm/BatchNorm normalization, but the BatchNorm *running* variance is unbiased).
    - **Loss reduction**: mean over tokens vs mean over sequences vs sum; with padding, "mean over non-pad tokens" is yet another choice.
    - **Weight decay on biases and norm parameters** (most papers exclude them; `AdamW` applied to all parameters does not).
    - **Initialization**: PyTorch defaults (Kaiming-uniform with $a=\sqrt5$ for `nn.Linear`) differ from JAX/TF defaults; many papers silently rely on their framework's default.
    - **Epsilon placement**: $\sqrt{v}+\epsilon$ (Adam) vs $\sqrt{v+\epsilon}$; `eps=1e-8` vs `1e-6` matters in low precision.
    - **Learning-rate schedule granularity**: stepped per epoch vs per iteration; warm-up length in steps vs epochs.
    - **Evaluation protocol**: test-time augmentation, centre crop, EMA weights, best-checkpoint selection on the test set (do not!).

**Numbers to match, in order.** (1) Parameter count — print `sum(p.numel() for p in model.parameters())` and compare with the paper's table; a mismatch reveals architecture misreadings immediately. (2) Initial loss — for $K$-class cross-entropy at initialization it should be close to $\log K$. (3) Loss after a few hundred steps against the reference code with the same seed and data order, if available. (4) Final metric at small scale. (5) Final metric at full scale.

---

## 31.2 Experiment configuration

An experiment is fully specified by (code version, configuration, seed, data, environment). The configuration should be a **typed, serializable, hashable** object, not a scatter of global variables and `argparse` flags.

**Typed dataclasses** give defaults, type information and IDE support for free; `dataclasses.asdict` serializes them to JSON; a stable hash of the JSON names the run. Command-line overrides in dotted form (`optim.lr=3e-4 model.depth=6`) are parsed by walking the nested dataclasses and coercing strings to the declared field types.

```python
import dataclasses, hashlib, json
from dataclasses import dataclass, field, asdict

@dataclass
class ModelCfg:
    name: str = "mlp"
    width: int = 128
    depth: int = 3
    dropout: float = 0.1

@dataclass
class OptimCfg:
    name: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.999)

@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    seed: int = 0
    epochs: int = 10
    use_amp: bool = False
    tags: list = field(default_factory=list)

def _coerce(value: str, current):
    if isinstance(current, bool):
        if value.lower() in {"true", "1", "yes"}: return True
        if value.lower() in {"false", "0", "no"}: return False
        raise ValueError(f"not a bool: {value}")
    if isinstance(current, (int, float, str)):
        return type(current)(value)
    return json.loads(value)               # tuples, lists, dicts: give JSON on the command line

def apply_overrides(cfg, overrides):
    for item in overrides:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        obj = cfg
        for p in path:
            obj = getattr(obj, p)
        if not hasattr(obj, last):
            raise KeyError(f"unknown config key: {key}")
        new = _coerce(value, getattr(obj, last))
        if isinstance(getattr(obj, last), tuple):
            new = tuple(new)
        setattr(obj, last, new)
    return cfg

def config_hash(cfg, n=8):
    blob = json.dumps(asdict(cfg), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:n]

cfg = apply_overrides(Config(), ["optim.lr=1e-3", "model.depth=6", "use_amp=true",
                                 "optim.betas=[0.9, 0.95]", 'tags=["ablation", "no-dropout"]'])
print(json.dumps(asdict(cfg), indent=None))
print("hash:", config_hash(cfg), " default hash:", config_hash(Config()))
try:
    apply_overrides(Config(), ["optim.lrr=1"])
except KeyError as e:
    print("caught:", e)
# Round trip: rebuild the config from its JSON
d = json.loads(json.dumps(asdict(cfg)))
cfg2 = Config(model=ModelCfg(**d["model"]), optim=OptimCfg(**{**d["optim"], "betas": tuple(d["optim"]["betas"])}),
              **{k: v for k, v in d.items() if k not in ("model", "optim")})
print("round trip equal:", cfg2 == cfg, " same hash:", config_hash(cfg2) == config_hash(cfg))
```

**What you should see:** the resolved config as one line of JSON with `lr` 0.001, `depth` 6, `use_amp` true, `betas` `[0.9, 0.95]` (tuples serialize as JSON lists) and the two tags; its 8-character hash (`d82134fe`) differs from the default config's (`c95b1754`); the misspelled key raises `KeyError: 'unknown config key: optim.lrr'`; and the JSON round trip rebuilds an equal config with the same hash. The hash is stable across machines and Python sessions because `json.dumps(..., sort_keys=True)` produces a canonical string (Python's built-in `hash()` is salted per process and must not be used for this).

**Wiring it to `argparse`.** Use `argparse` only for the handful of things that are not hyperparameters (config file path, output directory, `--resume`) and pass everything else as `key=value` overrides:

```python
import argparse
parser = argparse.ArgumentParser(description="train")
parser.add_argument("--config", default=None, help="JSON file with a full config")
parser.add_argument("--out", default="runs")
parser.add_argument("overrides", nargs="*", help="key=value overrides, e.g. optim.lr=1e-3")
args = parser.parse_args(["--out", "runs/test", "optim.lr=1e-3", "model.width=256"])
print(args)
```

**What you should see:** `Namespace(config=None, out='runs/test', overrides=['optim.lr=1e-3', 'model.width=256'])`: the positional `overrides` list is ready to pass to `apply_overrides`. (We passed an explicit list to `parse_args` so the block runs anywhere; in a script you call `parse_args()` with no argument to read `sys.argv`.)

**Libraries.** Hydra (with OmegaConf) adds config groups, multi-run sweeps and a working-directory per run; `tyro` and `simple-parsing` generate CLIs directly from dataclasses. They are excellent but add dependencies; the 60 lines above are often enough. For reference, a Hydra entry point looks like this:

```python
# no-check  (requires the hydra-core package)
import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    # build model/optimizer from cfg.model, cfg.optim ...

if __name__ == "__main__":
    main()      # run as: python train.py optim.lr=1e-3 model=resnet --multirun seed=0,1,2
```

!!! warning "Configuration anti-patterns"
    - **Defaults that change silently.** If you change a default after running experiments, old run names no longer describe old runs. Store the *full resolved* config with every run, never only the overrides.
    - **Derived values in the config** (e.g. `steps_per_epoch`) that can contradict the values they derive from. Compute them in code.
    - **Unknown keys silently ignored.** A typo like `optim.lrr=1e-3` must be an error, as above.
    - **Floats in run names** (`lr0.0003`) collide and are unreadable; use the hash plus a human tag.

---

## 31.3 Seeds and run-to-run variance

[Chapter 10](10-training-loop.md) shows how to make a run reproducible. Research needs the complementary view: **the seed is a random variable**, and a single run is one sample from the distribution of outcomes your method produces. Sources of randomness in a typical run are: weight initialization, data order (shuffling), data augmentation, dropout masks, data-split selection, and non-deterministic GPU kernels (atomic adds in scatter/index_add, some cuDNN convolution algorithms).

```python
import os, random
import numpy as np, torch
torch.set_num_threads(1)

def seed_everything(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                  # seeds CPU and all CUDA devices
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # needed for deterministic cuBLAS
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):                  # pass as DataLoader(worker_init_fn=seed_worker)
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)

seed_everything(3)
a = (random.random(), np.random.rand(), torch.rand(1).item())
seed_everything(3)
b = (random.random(), np.random.rand(), torch.rand(1).item())
print("identical after reseeding:", a == b)
g = torch.Generator().manual_seed(123)       # pass as DataLoader(generator=g) for data order
print("generator draws:", torch.randperm(6, generator=g).tolist())
```

**What you should see:** `identical after reseeding: True` and `generator draws: [4, 5, 0, 3, 2, 1]`. A dedicated `torch.Generator` gives a stream that is independent of the global RNG, so adding a dropout layer (which consumes global random numbers) does not change the data order.

### Measuring seed variance and attributing it

The following experiment trains the same small classifier with 8 seeds and reports the spread. Then it fixes the data order and varies only the initialization (and vice versa) to see which source dominates. Using separate `torch.Generator` objects for initialization and for data order is the clean way to vary one source at a time.

```python
import statistics, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
centers = torch.randn(4, 10) * 0.9
def data(n, g):
    y = torch.randint(0, 4, (n,), generator=g)
    return centers[y] + torch.randn(n, 10, generator=g), y
gdata = torch.Generator().manual_seed(0)
xtr, ytr = data(600, gdata); xte, yte = data(4000, gdata)

def run(init_seed, order_seed, epochs=8):
    torch.manual_seed(init_seed)                          # controls initialization only
    net = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 4))
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    g = torch.Generator().manual_seed(order_seed)         # controls data order only
    for _ in range(epochs):
        for idx in torch.randperm(600, generator=g).split(32):
            loss = F.cross_entropy(net(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (net(xte).argmax(1) == yte).float().mean().item() * 100

both = [run(s, s) for s in range(8)]
init_only = [run(s, 0) for s in range(8)]
order_only = [run(0, s) for s in range(8)]
for name, r in [("init + order", both), ("init only", init_only), ("order only", order_only)]:
    print(f"{name:>13}: mean {statistics.mean(r):.2f}%  std {statistics.stdev(r):.2f}  "
          f"range [{min(r):.2f}, {max(r):.2f}]")
```

**What you should see:** mean test accuracy about 92.5–92.6% in all three settings. With both sources varying the standard deviation is about 0.26 percentage points and the range spans 0.7 points (92.18 to 92.87); varying only the initialization gives almost the same spread (0.23), while varying only the data order gives less than half (0.10). In this small problem initialization dominates; in large-scale training data order and augmentation often matter as much. The exact numbers depend on the setup, which is precisely why you measure them.

The lesson is quantitative: a "+0.3%" improvement from one run each is invisible against a seed standard deviation of this size. Before claiming an improvement, measure the noise floor of your setup.

!!! warning "Seeds: what not to do"
    - **Seed hacking.** Running many seeds and reporting the best one is selection on noise. Report all seeds, or mean ± CI, and fix the list of seeds *before* looking at results.
    - **Comparing methods with different seed sets.** Use the same seeds for all methods (it enables paired tests, Section 31.4).
    - **Believing determinism across hardware.** Bitwise reproducibility holds for the same code, library versions and hardware; across GPU models or PyTorch versions it does not, and should not be required — statistical reproducibility is the scientific standard.
    - **Seeding inside the training loop** (e.g. calling `torch.manual_seed(epoch)`) makes "different" runs share augmentation and dropout streams.

---

## 31.4 Ablations and statistics

An **ablation** removes or changes one component and measures the effect. Good ablations answer "which ingredient matters, and how much?" — they are the evidence behind every claim in the method section.

**Design rules.**

- Change one thing at a time against a fixed, strong baseline; for components that may interact, run a small full-factorial design ($2^k$ configurations).
- Give every variant the **same tuning budget** (a common unfair-comparison bug: the new method was tuned, the baseline was not).
- Use the same seeds, data splits and evaluation code for all variants.
- Decide the metric, the number of seeds and the statistical test *before* running.

### Confidence intervals

For $n$ seeds with mean $\bar x$ and sample standard deviation $s$, the 95% $t$-interval is $\bar x\pm t_{0.975,n-1}\,s/\sqrt n$. With $n=3$, $t_{0.975,2}=4.30$ — wide! The **bootstrap** resamples the runs with replacement to estimate the sampling distribution of any statistic (mean, median, interquartile mean) without a normality assumption, but it is unreliable for very small $n$.

### Paired comparisons

If method A and method B are run with the same seeds (same init and data order), their results are **paired**: the seed-to-seed variation is shared, and the differences $d_i=a_i-b_i$ have much smaller variance than either. A paired $t$-test on $d_i$ (or the Wilcoxon signed-rank test, which does not assume normality) is then far more powerful than an unpaired (Welch) test.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
n = 10
seed_effect = rng.normal(0, 0.8, n)                    # shared by both methods (same seeds)
a = 90.0 + seed_effect + rng.normal(0, 0.15, n)        # baseline
b = 90.3 + seed_effect + rng.normal(0, 0.15, n)        # new method: +0.3 true gain

def t_ci(x, conf=0.95):
    m, se = np.mean(x), stats.sem(x)
    h = se * stats.t.ppf((1 + conf) / 2, len(x) - 1)
    return m, m - h, m + h
for name, x in [("A", a), ("B", b), ("B - A", b - a)]:
    m, lo, hi = t_ci(x)
    print(f"{name:>5}: mean {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
print(f"Welch (unpaired) p = {stats.ttest_ind(b, a, equal_var=False).pvalue:.4f}")
print(f"paired t-test    p = {stats.ttest_rel(b, a).pvalue:.6f}")
print(f"Wilcoxon         p = {stats.wilcoxon(b, a).pvalue:.6f}")

# Bootstrap CI of the mean difference
boot = [rng.choice(b - a, n, replace=True).mean() for _ in range(10000)]
print(f"bootstrap 95% CI of mean diff [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")
# Effect size (Cohen's d for paired data)
d = b - a
print(f"paired Cohen's d = {d.mean() / d.std(ddof=1):.2f}")
```

**What you should see:** the two methods' 95% CIs overlap heavily ([89.60, 90.40] and [89.96, 90.78]) and the unpaired Welch test gives $p\approx0.16$ — no detectable difference. Yet the paired differences have a tight CI [0.254, 0.482] that excludes zero, the paired $t$-test gives $p\approx5\times10^{-5}$, the Wilcoxon test $p\approx0.002$ (its smallest possible value with $n=10$ when all differences have the same sign is $2/2^{10}=0.00195$), the bootstrap CI agrees, and the paired effect size is large ($d\approx2.3$). Same data, opposite conclusions: pairing removes the shared seed effect, which is the dominant source of variance.

### Multiple comparisons

Comparing $m$ variants against a baseline at level $0.05$ each gives a much higher chance of at least one false "win". The **Holm–Bonferroni** procedure controls the family-wise error rate: sort the $p$-values $p_{(1)}\le\dots\le p_{(m)}$, and reject $H_{(i)}$ while $p_{(i)}\le\alpha/(m-i+1)$; stop at the first failure.

```python
import numpy as np
def holm(pvals, alpha=0.05):
    p = np.asarray(pvals); order = np.argsort(p); m = len(p)
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject
pvals = [0.001, 0.012, 0.03, 0.04, 0.2]
print("uncorrected:", [p < 0.05 for p in pvals])
print("Holm:       ", holm(pvals).tolist())

# Simulation: 10 useless variants, how often does at least one look significant?
from scipy import stats
rng = np.random.default_rng(0)
trials, hits_raw, hits_holm = 2000, 0, 0
for _ in range(trials):
    ps = [stats.ttest_rel(rng.normal(0, 1, 8), rng.normal(0, 1, 8)).pvalue for _ in range(10)]
    hits_raw += any(p < 0.05 for p in ps)
    hits_holm += holm(ps).any()
print(f"P(at least one false win): uncorrected {hits_raw / trials:.3f}, Holm {hits_holm / trials:.3f}")
```

**What you should see:** four of the five $p$-values are below 0.05 uncorrected, but Holm rejects only the first two ($0.001\le0.05/5$, $0.012\le0.05/4$; then $0.03>0.05/3$ stops the procedure). In the simulation with ten useless variants, at least one looks "significant" about 40% of the time without correction (theory: $1-0.95^{10}=0.40$), and about 5% of the time with Holm.

### How many seeds?

For a paired design with difference standard deviation $\sigma_d$, detecting a true improvement $\delta$ at significance $\alpha$ with power $1-\beta$ needs roughly $n\approx\big((z_{1-\alpha/2}+z_{1-\beta})\,\sigma_d/\delta\big)^2$ seeds (use the $t$ distribution for small $n$). Estimate $\sigma_d$ from a pilot of 3–5 paired seeds. If $\sigma_d/\delta\approx1$, about 8 seeds give 80% power; if the improvement is half the noise, about 32.

!!! tip "Aggregate metrics across many tasks"
    When a method is evaluated on many tasks (RL games, benchmark suites), report the **interquartile mean** (IQM, the mean of the middle 50% of all runs) with stratified bootstrap confidence intervals, and performance profiles, rather than the mean of per-task means (Agarwal et al., 2021). The IQM is robust to outlier tasks and needs fewer runs than the median for the same precision.

!!! warning "Statistics pitfalls"
    - **"Mean ± std" without $n$.** State the number of seeds and whether the ± is a standard deviation, standard error or CI.
    - **Testing on the test set repeatedly** while developing. Every look is a comparison; keep a validation set for development and touch the test set once per final configuration.
    - **$p<0.05$ is not "important".** With many seeds a negligible improvement becomes significant; report the effect size and the CI.
    - **Ignoring the tuning budget.** A method with five extra hyperparameters, each tuned, has had more chances to look good.

---
## 31.5 Codebase layout

A research codebase lives longer than you expect: the "quick experiment" becomes the paper, the paper becomes a follow-up, and a student inherits it. A small amount of structure up front pays back many times.

```bash
myproject/
├── pyproject.toml            # package metadata + dependencies (pinned in a lock file)
├── README.md                 # install, reproduce Table 1 with one command, citation
├── configs/                  # JSON/YAML configs for every experiment in the paper
│   ├── base.json
│   └── ablations/no_dropout.json
├── src/myproject/            # the importable package ("src layout")
│   ├── __init__.py
│   ├── data/                 # datasets, transforms, splits (no model code here)
│   ├── models/               # nn.Modules only; no training logic, no I/O
│   ├── losses.py
│   ├── train.py              # the Trainer / training loop
│   ├── evaluate.py           # evaluation is separate from training
│   ├── registry.py           # name -> class lookup used by configs
│   └── utils/                # seeding, logging, checkpointing
├── scripts/                  # thin entry points: train.py, sweep.py, make_figures.py
├── tests/                    # unit tests (Section 31.6), run in CI
├── notebooks/                # exploration only; nothing the paper depends on
└── runs/                     # outputs (git-ignored): one directory per run
```

Principles behind the tree:

- **Install your code as a package** (`pip install -e .`) so scripts, tests and notebooks all import the same `myproject`, never a copy via `sys.path` hacks. The `src/` layout prevents accidentally importing the working directory instead of the installed package.
- **Models are pure.** An `nn.Module` takes tensors and returns tensors; it does not read files, log, or know about the optimizer. This makes models testable and reusable.
- **Configs select components by name** through a registry, so adding a model is one decorated class and zero `if/elif` chains.
- **Everything the paper reports is regenerated by a script** from logged results (`scripts/make_figures.py`), never by hand from a notebook.

### The registry pattern

```python
import torch, torch.nn as nn
torch.set_num_threads(1)

class Registry:
    def __init__(self, kind):
        self.kind, self._items = kind, {}
    def register(self, name=None):
        def deco(obj):
            key = name or obj.__name__.lower()
            if key in self._items:
                raise KeyError(f"{self.kind} '{key}' registered twice")
            self._items[key] = obj
            return obj
        return deco
    def build(self, name, **kwargs):
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} '{name}'; available: {sorted(self._items)}")
        return self._items[name](**kwargs)

MODELS = Registry("model")

@MODELS.register("mlp")
class MLP(nn.Module):
    def __init__(self, d_in, width=64, depth=2, d_out=1):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU()]; d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, d_out))
    def forward(self, x):
        return self.net(x)

@MODELS.register()
class Linear(nn.Module):
    def __init__(self, d_in, d_out=1, **unused):
        super().__init__(); self.lin = nn.Linear(d_in, d_out)
    def forward(self, x):
        return self.lin(x)

cfg = {"name": "mlp", "width": 32, "depth": 3}
model = MODELS.build(cfg.pop("name"), d_in=5, **cfg)
print(type(model).__name__, sum(p.numel() for p in model.parameters()), "parameters")
print(MODELS.build("linear", d_in=5)(torch.randn(2, 5)).shape)
try:
    MODELS.build("transformer", d_in=5)
except KeyError as e:
    print("caught:", e)
```

**What you should see:** `MLP 2337 parameters` (three hidden layers of width 32 on a 5-dimensional input: $5\cdot32+32+2(32\cdot32+32)+32+1=2337$), the output shape `torch.Size([2, 1])` of the registered `Linear` model, and a helpful error that lists the available names: `unknown model 'transformer'; available: ['linear', 'mlp']`.

!!! warning "Layout anti-patterns"
    - **The 3,000-line `train.py`** with model, data, training and plotting in one file: impossible to test or reuse.
    - **Copy-paste variants** (`train_v2_final_fixed.py`): use config flags and the registry instead, and let version control keep history.
    - **Hidden global state** (a module-level `DEVICE`, a dataset loaded at import time): imports become slow and tests interfere with each other.
    - **Notebooks as the source of truth**: out-of-order execution makes results irreproducible; move code that matters into the package.

---

## 31.6 Testing ML code

"It trains and the loss goes down" is not a test: a model with a broken attention mask or a leaky data split also trains and its loss also goes down. ML bugs are mostly *silent*, so tests must check properties that a bug would violate. Useful test families:

| Test | What it catches |
|---|---|
| **Shape/dtype** tests on random inputs, including batch size 1 and odd sequence lengths | broadcasting bugs, hard-coded sizes, `squeeze()` collapsing batch 1 |
| **Gradient check** (`torch.autograd.gradcheck` in `float64`) for custom ops and losses | wrong manual backward, non-differentiable ops |
| **Every parameter gets a gradient** after one backward | dead branches, detached tensors, unused modules |
| **Invariance / equivariance** (permutation, translation, rotation) | broken symmetry in GNNs, set models, physics models |
| **Masking / causality** (changing future tokens must not change past outputs) | attention-mask bugs, look-ahead leaks |
| **Overfit a tiny batch** to near-zero loss | capacity, optimizer and loss-wiring bugs |
| **Determinism** (same seed ⇒ same output) | uncontrolled randomness |
| **Train vs eval mode** behaviour | dropout/BatchNorm not switching |
| **Golden (regression) tests** against stored numbers | unintended changes when refactoring |
| **Data tests**: no overlap between splits, label distribution, normalization statistics | leakage, wrong preprocessing |

We write them with the standard library's `unittest` so they run anywhere; with `pytest` installed, the same test classes are discovered automatically and plain `assert` statements also work.

```python
import unittest, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)

class DeepSet(nn.Module):
    """Permutation-invariant set model: rho(sum_i phi(x_i))."""
    def __init__(self, d=3, h=32):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h))
        self.rho = nn.Sequential(nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x, mask=None):                 # x: (B, N, d), mask: (B, N) bool
        h = self.phi(x)
        if mask is not None:
            h = h * mask.unsqueeze(-1)
        return self.rho(h.sum(1)).squeeze(-1)

class CausalAttention(nn.Module):
    def __init__(self, d=8):
        super().__init__(); self.qkv = nn.Linear(d, 3 * d)
    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

class TestModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = DeepSet()

    def test_shapes_including_batch_of_one(self):
        for B, N in [(1, 1), (1, 7), (4, 5)]:
            self.assertEqual(self.model(torch.randn(B, N, 3)).shape, (B,))

    def test_permutation_invariance(self):
        x = torch.randn(2, 6, 3)
        perm = torch.randperm(6)
        torch.testing.assert_close(self.model(x), self.model(x[:, perm]))

    def test_padding_mask(self):
        x = torch.randn(1, 4, 3)
        padded = torch.cat([x, torch.randn(1, 3, 3) * 100], 1)     # junk in padded slots
        mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
        torch.testing.assert_close(self.model(x), self.model(padded, mask))

    def test_every_parameter_gets_gradient(self):
        self.model(torch.randn(3, 5, 3)).sum().backward()
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.abs().sum() > 0, name)

    def test_causality(self):
        att = CausalAttention()
        x = torch.randn(1, 6, 8)
        x2 = x.clone(); x2[:, 4:] = torch.randn(1, 2, 8)         # change the future
        torch.testing.assert_close(att(x)[:, :4], att(x2)[:, :4])

    def test_overfit_tiny_batch(self):
        x, y = torch.randn(8, 5, 3), torch.randn(8)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        for _ in range(300):
            loss = F.mse_loss(self.model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertLess(loss.item(), 1e-3)

    def test_custom_loss_gradcheck(self):
        def smooth_l1(a, b):                         # function under test
            d = (a - b).abs()
            return torch.where(d < 1, 0.5 * d ** 2, d - 0.5).sum()
        a = torch.randn(10, dtype=torch.float64, requires_grad=True)
        b = torch.randn(10, dtype=torch.float64) * 3
        self.assertTrue(torch.autograd.gradcheck(smooth_l1, (a, b)))

    def test_determinism(self):
        def build_and_run():
            torch.manual_seed(42); m = DeepSet(); return m(torch.ones(2, 3, 3))
        torch.testing.assert_close(build_and_run(), build_and_run(), rtol=0, atol=0)

suite = unittest.TestLoader().loadTestsFromTestCase(TestModels)
result = unittest.TextTestRunner(verbosity=1).run(suite)
print("tests run:", result.testsRun, " failures:", len(result.failures), " errors:", len(result.errors))
```

**What you should see:** `unittest`'s dots and an `OK` on standard error, then `tests run: 8  failures: 0  errors: 0`. Every test is a few lines and runs in well under a second; together they pin down shape handling (including the batch-of-one case), permutation invariance, padding masks, gradient flow, causality, trainability, the custom loss's gradient and determinism.

### Tests that catch real bugs

A test suite is only valuable if it fails on bugs. **Mutation testing** checks this: deliberately introduce a plausible bug and confirm a test fails. Here we break the DeepSet in two classic ways — using `mean` over a padded set without the mask, and leaking information across the batch with BatchNorm-like normalization over the set dimension of the whole batch — and watch the tests catch them.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)

class BuggyDeepSet(nn.Module):
    def __init__(self, bug):
        super().__init__()
        torch.manual_seed(0)
        self.phi = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32))
        self.rho = nn.Linear(32, 1); self.bug = bug
    def forward(self, x, mask=None):
        h = self.phi(x)
        if self.bug == "ignores_mask":
            return self.rho(h.mean(1)).squeeze(-1)                 # padded slots pollute the mean
        if self.bug == "batch_leak":
            h = (h - h.mean((0, 1))) / (h.std((0, 1)) + 1e-5)       # statistics across the batch
        if mask is not None:
            h = h * mask.unsqueeze(-1)
        return self.rho(h.sum(1)).squeeze(-1)

def padding_test(m):
    x = torch.randn(1, 4, 3)
    padded = torch.cat([x, torch.randn(1, 3, 3) * 100], 1)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    return torch.allclose(m(x), m(padded, mask), atol=1e-5)

def batch_independence_test(m):
    a, b = torch.randn(1, 5, 3), torch.randn(1, 5, 3)
    alone = m(torch.cat([a, a]))[0]               # batch of two copies of a
    mixed = m(torch.cat([a, b]))[0]               # a next to a different example
    return torch.allclose(alone, mixed, atol=1e-5)

torch.manual_seed(1)
for bug in [None, "ignores_mask", "batch_leak"]:
    m = BuggyDeepSet(bug)
    print(f"bug={str(bug):>12}: padding test {'pass' if padding_test(m) else 'FAIL'}, "
          f"batch-independence test {'pass' if batch_independence_test(m) else 'FAIL'}")
```

**What you should see:** the correct model passes both tests. The mask-ignoring bug is caught by the padding test (huge values in padded slots change the mean) but not by the batch-independence test. The batch-statistics bug is caught by both: normalizing with statistics over the whole batch makes example 0's output depend on example 1, and also lets padded junk leak in. Two cheap tests, three different bugs distinguished.

The batch-independence test ("an example's output must not depend on the other examples in its batch") is one of the highest-value tests in ML: it catches normalization over the wrong axis, `view` instead of `transpose`, and attention masks that mix batch elements. It must of course be run with the model in `eval()` mode if it contains BatchNorm.

### Golden tests

Before refactoring, save the outputs of the current model for fixed inputs and weights; after refactoring, assert the new outputs match. Store the expected values in the repository (small tensors as JSON or `.pt`).

```python
import io, torch, torch.nn as nn
torch.set_num_threads(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
x = torch.linspace(-1, 1, 12).view(3, 4)
buf = io.BytesIO()
torch.save({"state_dict": model.state_dict(), "x": x, "y": model(x).detach()}, buf)  # "golden file"

# ... later, after a refactor that fuses the layers into a new class ...
class Refactored(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(4, 8), nn.Linear(8, 2)
    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))
buf.seek(0)
golden = torch.load(buf)
new = Refactored()
mapping = {"0.weight": "fc1.weight", "0.bias": "fc1.bias", "2.weight": "fc2.weight", "2.bias": "fc2.bias"}
new.load_state_dict({mapping[k]: v for k, v in golden["state_dict"].items()})
torch.testing.assert_close(new(golden["x"]), golden["y"])
print("golden test passed:", tuple(golden["y"].shape))
```

**What you should see:** `golden test passed: (3, 2)`. The refactored module, loaded with the stored weights through an explicit name mapping, reproduces the stored outputs to `assert_close` tolerance. If you later change the architecture on purpose, regenerate the golden file in a separate, reviewed commit.

!!! tip "Running tests"
    Put test files in `tests/` named `test_*.py` and run `python -m unittest discover tests` (or `pytest -q`). Keep unit tests under a few seconds each on CPU: tiny models, tiny inputs. Mark slow integration tests (a full epoch on a small dataset) separately and run them in CI nightly. Test on CPU in `float64` when checking numerics; test on GPU only what is GPU-specific.

---

## 31.7 Experiment tracking

Every run should leave behind a self-describing directory:

```bash
runs/2026-03-14_153012_a1b2c3d4_ablation-no-dropout/
├── config.json         # full resolved config
├── meta.json           # code version (git commit + dirty flag), library versions, command line, start time
├── metrics.jsonl       # one JSON object per logged step/epoch
├── stdout.log
└── checkpoints/        # last.pt, best.pt (with optimizer, scheduler, RNG states)
```

JSON Lines (one JSON object per line) is append-only, robust to crashes (at worst the last line is truncated), human-readable and trivially loaded into pandas. A tracker can be 40 lines:

```python
import json, os, platform, subprocess, sys, tempfile, time
import torch
torch.set_num_threads(1)

class RunLogger:
    def __init__(self, root, config, tag=""):
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        self.dir = os.path.join(root, f"{stamp}_{tag}" if tag else stamp)
        os.makedirs(self.dir, exist_ok=False)
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2, sort_keys=True)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.environment(), f, indent=2)
        self._f = open(os.path.join(self.dir, "metrics.jsonl"), "a")

    @staticmethod
    def environment():
        def git(*args):
            try:
                return subprocess.run(["git", *args], capture_output=True, text=True, timeout=5).stdout.strip() or None
            except Exception:
                return None
        return {"python": sys.version.split()[0], "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(), "platform": platform.platform(),
                "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
                "argv": sys.argv, "start_time": time.time()}

    def log(self, step, **metrics):
        rec = {"step": step, "time": round(time.time(), 3),
               **{k: (v.item() if torch.is_tensor(v) else v) for k, v in metrics.items()}}
        self._f.write(json.dumps(rec) + "\n"); self._f.flush()

    def close(self):
        self._f.close()

def load_metrics(run_dir):
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]

torch.manual_seed(0)
root = tempfile.mkdtemp()
cfg = {"lr": 0.05, "width": 16, "seed": 0}
log = RunLogger(root, cfg, tag="demo")
model = torch.nn.Sequential(torch.nn.Linear(3, cfg["width"]), torch.nn.Tanh(), torch.nn.Linear(cfg["width"], 1))
opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
x = torch.randn(256, 3); y = x.sum(1, keepdim=True).sin()
for step in range(200):
    loss = ((model(x) - y) ** 2).mean()
    opt.zero_grad(); loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)   # just measures the norm
    opt.step()
    if step % 50 == 0 or step == 199:
        log.log(step, loss=loss, grad_norm=gnorm, lr=opt.param_groups[0]["lr"])
log.close()
print(sorted(os.listdir(log.dir)))
for r in load_metrics(log.dir):
    print({k: (round(v, 4) if isinstance(v, float) and k != "time" else v) for k, v in r.items() if k != "time"})
print("torch recorded in meta:", json.load(open(os.path.join(log.dir, "meta.json")))["torch"] == torch.__version__)
```

**What you should see:** the run directory contains `config.json`, `meta.json` and `metrics.jsonl`; the five logged records show the loss falling from about 0.99 to 0.19 and the gradient norm dropping from 2.28 to about 0.1 after the first rapid phase; and the recorded PyTorch version matches the running one. (`git_commit` is `None` here because the block runs outside a repository; in your project it records the commit.)

**What to log.** Training loss (every few steps), validation metrics (every epoch), learning rate, gradient norm (the single most useful health signal: spikes precede divergence), parameter norm, throughput (samples/s), and peak memory on GPU (`torch.cuda.max_memory_allocated`). Log the *validation metric used for model selection* separately from the test metric, and never select on test.

**Hosted trackers.** Weights & Biases, MLflow, Aim and TensorBoard add dashboards, comparison views and artifact storage. The API pattern is the same as ours:

```python
# no-check  (requires the wandb / tensorboard packages)
import wandb
run = wandb.init(project="myproject", config=cfg, tags=["ablation"])
for step in range(num_steps):
    ...
    wandb.log({"loss": loss.item(), "lr": sched.get_last_lr()[0]}, step=step)
run.finish()

from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter("runs/exp1")
writer.add_scalar("loss/train", loss.item(), step)
writer.add_histogram("weights/fc1", model.fc1.weight, step)
writer.close()
```

!!! warning "Tracking pitfalls"
    - **Logging tensors that hold the graph** (`log(loss=loss)` stored as a tensor in a Python list keeps every step's graph alive — a memory leak). Convert with `.item()` as above.
    - **Calling `.item()` every step on GPU** forces a host–device sync and slows training; log every $k$ steps or accumulate on the device.
    - **Dirty working tree.** A commit hash means nothing if the code had uncommitted changes; record the dirty flag (and ideally the diff).
    - **Overwriting run directories.** `exist_ok=False` makes a collision an error instead of silently mixing two runs.

---

## 31.8 Hyperparameter search

**Random beats grid** (Bergstra & Bengio, 2012). When only a few hyperparameters matter, a grid of $k^d$ points tries only $k$ distinct values of each important one; random search with the same budget tries as many distinct values as there are trials. Sample scale parameters (learning rate, weight decay) **log-uniformly**.

**Successive halving** (Jamieson & Talwalkar, 2016; the core of Hyperband and ASHA) exploits the fact that bad configurations are usually recognizably bad early: start $n$ configurations with a small budget, keep the best $1/\eta$, multiply their budget by $\eta$, repeat. With $\eta=3$ most of the compute goes to the few promising configurations.

```python
import math, random, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
centers = torch.randn(5, 20) * 0.6
def data(n):
    y = torch.randint(0, 5, (n,)); return centers[y] + torch.randn(n, 20), y
xtr, ytr = data(2000); xva, yva = data(2000)

def sample_config(rng):
    return {"lr": 10 ** rng.uniform(-4, -0.5), "wd": 10 ** rng.uniform(-6, -1),
            "width": rng.choice([16, 64, 256])}

class Trial:
    def __init__(self, cfg, seed):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.net = nn.Sequential(nn.Linear(20, cfg["width"]), nn.ReLU(), nn.Linear(cfg["width"], 5))
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        self.g = torch.Generator().manual_seed(seed)
        self.epochs = 0
    def train(self, epochs):
        for _ in range(epochs):
            for idx in torch.randperm(len(xtr), generator=self.g).split(64):
                loss = F.cross_entropy(self.net(xtr[idx]), ytr[idx])
                self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.epochs += epochs
    def val_acc(self):
        with torch.no_grad():
            return (self.net(xva).argmax(1) == yva).float().mean().item()

def successive_halving(n=27, min_epochs=1, eta=3, seed=0):
    rng = random.Random(seed)
    trials = [Trial(sample_config(rng), seed=i) for i in range(n)]
    budget, spent = min_epochs, 0
    while True:
        for t in trials:
            spent += budget - t.epochs
            t.train(budget - t.epochs)              # continue training up to this rung's budget
        scores = sorted(((t.val_acc(), i) for i, t in enumerate(trials)), reverse=True)
        print(f"rung: {len(trials):2d} configs at {budget} epochs; best val acc {scores[0][0]:.3f}")
        if len(trials) <= 1:
            return trials[0], spent
        trials = [trials[i] for _, i in scores[:max(1, len(trials) // eta)]]
        budget *= eta

best, spent = successive_halving()
print("best config:", {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in best.cfg.items()},
      f"val acc {best.val_acc():.3f} after {best.epochs} epochs")
print(f"epochs spent: {spent}  vs  {27 * 27} for training all 27 configs for 27 epochs")
```

**What you should see:** four rungs: 27 configurations after 1 epoch (best validation accuracy 0.896), 9 after 3 epochs (0.905), 3 after 9 (0.902) and the single survivor after 27 epochs (0.892). The winner has a learning rate of about $3.7\times10^{-3}$, negligible weight decay and width 64. Note that its accuracy *dropped* at the last rung: this small problem overfits with long training and no early stopping, so the rung scores are not monotone in budget — keep the best checkpoint per trial, or use early stopping inside each rung. The total cost is 81 epochs instead of 729.

Each surviving trial is *continued* (not restarted) at the next rung, so the cost of a rung is the number of survivors times the *additional* epochs: $27\times1+9\times2+3\times6+1\times18=81$ epochs instead of $27\times27=729$ for training every configuration to the full budget.

!!! warning "Search pitfalls"
    - **Selecting on the test set.** The search uses validation scores; report the chosen configuration's test score once.
    - **Report the search space and budget** for every method, including baselines. A baseline with a default learning rate against a tuned new method is not a fair comparison.
    - **Early-stopping bias.** Successive halving can discard configurations that start slowly but end best (e.g. small learning rates with long schedules); check that the winner is not at the edge of the search space.
    - **Noisy single-seed evaluations** make the top of a large search mostly lucky; re-run the top few configurations with several seeds before choosing.

---

## 31.9 Compute budgets, FLOPs and scaling studies

Planning compute is part of experimental design: how many runs × seeds × sizes can you afford, and is the experiment large enough to answer the question?

**Counting FLOPs.** A dense layer with $d_{in}\to d_{out}$ on $B$ examples costs $2Bd_{in}d_{out}$ FLOPs forward (a multiply and an add per weight per example) and about twice that backward, so training costs about $6\times$ (parameters) × (examples) FLOPs — the "$6ND$" rule for transformers (Kaplan et al., 2020). PyTorch counts FLOPs of real models with `torch.utils.flop_counter.FlopCounterMode`, which intercepts every operator:

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.utils.flop_counter import FlopCounterMode
torch.manual_seed(0)
B, d_in, h, d_out = 64, 128, 256, 10
model = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, d_out))
x = torch.randn(B, d_in)
counter = FlopCounterMode(display=False)
with counter:
    model(x).sum().backward()
total = counter.get_total_flops()
P = sum(p.numel() for p in model.parameters() if p.dim() > 1)       # weights only
print(f"measured forward+backward FLOPs: {total:,}")
print(f"6 * weights * batch            : {6 * P * B:,}")
print({str(k).split('.')[-1]: v for k, v in counter.get_flop_counts()["Global"].items()})
```

**What you should see:** a measured total of 9,371,648 FLOPs against $6PB=13{,}565{,}952$ from the rule of thumb, split into 4,521,984 for the forward matrix multiplies (`addmm`, exactly $2PB$ with $P=128\cdot256+256\cdot10=35{,}328$ weights and $B=64$) and 4,849,664 for the backward (`mm`). The backward is cheaper than $4PB$ because the first layer's *input* does not require a gradient, so only its weight gradient is computed: $2PB$ for all weight gradients plus $2\cdot64\cdot256\cdot10=327{,}680$ for the second layer's input gradient. The $6ND$ rule assumes every layer needs both gradients, which is a good approximation for deep networks whose first layer is a small fraction of the compute.

**Scaling studies.** To predict how a method behaves at a size you cannot afford, train a ladder of sizes and fit a power law $L(N)=aN^{-b}+c$ (the irreducible loss $c$ matters; fitting a pure power law in log-log space without it bends the curve). Fit in log space of the *reducible* part with `scipy.optimize.curve_fit`, and always check the fit on a held-out larger size before extrapolating.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from scipy.optimize import curve_fit
torch.manual_seed(0)
# A teacher network defines the task; students of growing width learn it
teacher = nn.Sequential(nn.Linear(8, 64), nn.Tanh(), nn.Linear(64, 1))
X = torch.randn(4000, 8); Xte = torch.randn(4000, 8)
with torch.no_grad():
    Y, Yte = teacher(X), teacher(Xte)
results = []
for width in [2, 4, 8, 16, 32]:
    torch.manual_seed(1)
    s = nn.Sequential(nn.Linear(8, width), nn.Tanh(), nn.Linear(width, 1))
    opt = torch.optim.Adam(s.parameters(), lr=1e-2)
    for step in range(1500):
        loss = F.mse_loss(s(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        test = F.mse_loss(s(Xte), Yte).item()
    n_params = sum(p.numel() for p in s.parameters())
    results.append((n_params, test))
    print(f"width {width:3d}: params {n_params:4d}  test MSE {test:.5f}")
N = np.array([r[0] for r in results], float); L = np.array([r[1] for r in results])
fit_N, fit_L = N[:-1], L[:-1]                       # hold out the largest model
def law(n, a, b, c):
    return a * n ** (-b) + c
(a, b, c), _ = curve_fit(law, fit_N, fit_L, p0=(1.0, 1.0, 1e-4), bounds=([0, 0, 0], [np.inf, 5, 1]), maxfev=20000)
print(f"fit: L(N) = {a:.3g} * N^-{b:.2f} + {c:.2g}")
print(f"predicted MSE at N={int(N[-1])}: {law(N[-1], a, b, c):.5f}   actual {L[-1]:.5f}")
```

**What you should see:** the test MSE falls from 0.0014 (21 parameters) to 0.00009 (321 parameters). Fitting the law to the four smaller models gives an exponent of about 0.72 and an irreducible term that collapses to essentially zero; the fit predicts 0.00021 for the held-out largest model, which actually reaches 0.00009 — the extrapolation is off by more than a factor of two. Four points over one decade cannot pin down three parameters, and here the curve steepens as the student approaches the teacher's capacity. This is exactly why we hold out the largest point: the honest conclusion is "the fit is not predictive yet; add sizes", not a scaling exponent with three significant figures.

!!! warning "Scaling-study pitfalls"
    - Hyperparameters (especially learning rate) must be re-tuned, or transferred with a principled parametrization such as $\mu$P, along the size ladder; a fixed learning rate makes larger models look worse.
    - Training length must scale with size (compute-optimal training: Hoffmann et al., 2022); undertrained large models bend the curve.
    - Few points over a narrow range fit almost any curve. Span at least one to two orders of magnitude and hold out the largest point.

---

## 31.10 Writing up: tables, figures and releases

The last mile turns logs into claims. Generate every table and figure by a script from the logged results, so that rerunning an experiment updates the paper and nothing is copied by hand.

**Tables.** Report mean ± 95% CI (or ± std, stated), the number of seeds, and bold the best result only if its CI does not overlap the runner-up (or mark "statistically tied").

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
results = {                                     # method -> dataset -> list of per-seed scores
    "Baseline":       {"QM-small": rng.normal(80.1, 0.6, 5), "Crystals": rng.normal(71.0, 1.0, 5)},
    "+ augmentation": {"QM-small": rng.normal(81.0, 0.6, 5), "Crystals": rng.normal(71.3, 1.0, 5)},
    "Ours":           {"QM-small": rng.normal(82.4, 0.5, 5), "Crystals": rng.normal(74.2, 0.9, 5)},
}
def ci(x):
    return stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
datasets = ["QM-small", "Crystals"]
best = {d: max(results, key=lambda m: np.mean(results[m][d])) for d in datasets}
lines = [r"\begin{tabular}{l" + "c" * len(datasets) + "}", r"\toprule",
         "Method & " + " & ".join(datasets) + r" \\", r"\midrule"]
for m, per in results.items():
    cells = []
    for d in datasets:
        s = f"{np.mean(per[d]):.1f} $\\pm$ {ci(per[d]):.1f}"
        cells.append(r"\textbf{" + s + "}" if m == best[d] else s)
    lines.append(f"{m} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
print("\n".join(lines))
print()
print("| Method | " + " | ".join(datasets) + " |")
print("|---|" + "---|" * len(datasets))
for m, per in results.items():
    print(f"| {m} | " + " | ".join(f"{np.mean(per[d]):.1f} ± {ci(per[d]):.1f}" for d in datasets) + " |")
```

**What you should see:** a complete LaTeX `tabular` (with `booktabs` rules) in which the best method per column is bold, followed by the same numbers as a Markdown table. Here "Ours" is best on both datasets (82.6 ± 0.5 and 73.9 ± 0.6) and its interval does not overlap the others, so the bold is justified. Paste the LaTeX into the paper with `\input{table1.tex}` written by the script, never by hand.

**Figures.** Learning curves with shaded confidence bands over seeds, log scales for anything spanning orders of magnitude, the same colour for the same method across all figures, and axis labels with units. Save vector formats (PDF) for papers.

```python
import os, tempfile, numpy as np, matplotlib.pyplot as plt
rng = np.random.default_rng(0)
steps = np.arange(1, 201)
fig, ax = plt.subplots(figsize=(5, 3.2))
for name, rate, color in [("Baseline", 0.010, "tab:blue"), ("Ours", 0.016, "tab:orange")]:
    runs = np.stack([np.exp(-rate * steps) + 0.05 + 0.02 * rng.standard_normal(len(steps)) for _ in range(5)])
    mean, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(len(runs))
    ax.plot(steps, mean, color=color, label=f"{name} (5 seeds)")
    ax.fill_between(steps, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.25, linewidth=0)
ax.set_xlabel("training step"); ax.set_ylabel("validation loss"); ax.set_yscale("log")
ax.legend(frameon=False); fig.tight_layout()
out = os.path.join(tempfile.mkdtemp(), "curves.pdf")
fig.savefig(out)
print("saved", os.path.basename(out), os.path.getsize(out) > 0)
```

**What you should see:** `saved curves.pdf True`. The figure shows two learning curves on a log axis, each with a shaded 95% band over five seeds; the legend states the number of seeds.

**The reproducibility checklist** (adapted from the NeurIPS and ICML checklists):

1. Code released with a license, an environment file with pinned versions, and a one-command script per table/figure.
2. All hyperparameters, search spaces and budgets reported, for every method including baselines.
3. Number of seeds, what the error bars mean, and the statistical test used.
4. Data: source, version, splits (release split indices), preprocessing, and any filtering.
5. Compute: hardware, total GPU-hours, and wall-clock per run.
6. Trained checkpoints released where possible, with a **model card**: intended use, training data, evaluation, limitations, and known failure modes.
7. For scientific ML: the reference method and its settings (e.g. DFT functional, basis, k-points), units, and the error of the reference itself.

!!! tip "Releasing checkpoints safely"
    Save `state_dict`s (not pickled whole modules), with the config needed to rebuild the model. Loading uses `torch.load(path, weights_only=True)`, the default in PyTorch 2.x, which refuses to unpickle arbitrary objects. Prefer the `safetensors` format for public weight files. See [Chapter 26](26-deployment.md) for export formats.

---
## 31.11 Worked examples

### Worked example 1 — A mini-paper: does label smoothing improve calibration?

We run a complete, small study end to end: hypothesis, design (paired seeds, fixed budget), metrics, statistics and a results table. Hypothesis: label smoothing ($\varepsilon=0.1$) lowers expected calibration error of an over-parameterized classifier without hurting accuracy.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from scipy import stats
centers = torch.randn(4, 6, generator=torch.Generator().manual_seed(0)) * 0.9
def data(n, g):
    y = torch.randint(0, 4, (n,), generator=g)
    return centers[y] + torch.randn(n, 6, generator=g), y
g = torch.Generator().manual_seed(1)
xtr, ytr = data(400, g); xte, yte = data(5000, g)

def ece(p, y, bins=15):
    conf, pred = p.max(1); acc = (pred == y).float(); e = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return e

def run(seed, smoothing):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(60):
        for idx in torch.randperm(400, generator=gen).split(50):
            loss = F.cross_entropy(net(xtr[idx]), ytr[idx], label_smoothing=smoothing)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        logits = net(xte)
    p = logits.softmax(1)
    return {"acc": (p.argmax(1) == yte).float().mean().item() * 100,
            "nll": F.cross_entropy(logits, yte).item(), "ece": ece(p, yte) * 100}

seeds = range(6)
res = {s: [run(seed, s) for seed in seeds] for s in [0.0, 0.1]}
print("| Metric | No smoothing | Smoothing 0.1 | Paired diff (95% CI) | p (paired t) |")
print("|---|---|---|---|---|")
for metric in ["acc", "nll", "ece"]:
    a = np.array([r[metric] for r in res[0.0]]); b = np.array([r[metric] for r in res[0.1]])
    d = b - a
    h = stats.sem(d) * stats.t.ppf(0.975, len(d) - 1)
    print(f"| {metric} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {b.mean():.3f} ± {b.std(ddof=1):.3f} | "
          f"{d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}] | {stats.ttest_rel(b, a).pvalue:.4f} |")
```

**What you should see:** a Markdown table. Accuracy is essentially unchanged (73.78% vs 73.87%; paired difference +0.09 with a 95% CI of [−0.49, +0.67] and $p\approx0.72$), while label smoothing lowers the NLL (0.870 → 0.711) and cuts the ECE from about 14.0% to about 5.0% (paired difference −9.1 points, CI [−9.5, −8.6]); the $p$-values print as 0.0000 because they are below $5\times10^{-5}$.

**Reading the table like a reviewer.** Each row compares the same six seeds under the two conditions, so the paired difference and its CI are the quantities that matter (the ± columns are seed standard deviations, shown for context). The claim "label smoothing reduces ECE" is supported if the CI of the ECE difference excludes 0; "without hurting accuracy" requires the accuracy CI to be narrow and to include 0 (or lie above it) — absence of significance alone is not evidence of no effect. Notice that one study is not the last word: the conclusion holds for *this* data regime, budget and architecture. A real paper would vary at least the dataset and model size, and would check that the result survives temperature scaling (smoothing and temperature scaling are partly redundant; see [Chapter 30](30-uncertainty-bayesian.md)).

### Worked example 2 — Porting a NumPy reference to PyTorch with equivalence tests

Scientific codes often exist first as NumPy/Fortran references. Here the reference computes Behler–Parrinello radial symmetry functions $G_i^{(\eta)}=\sum_{j\ne i}e^{-\eta r_{ij}^2}f_c(r_{ij})$ with cutoff $f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]$ for $r<r_c$ ([Chapter 28](28-ml-interatomic-potentials.md)). We port it to vectorized PyTorch, test values against the reference, and test the autograd derivatives against central finite differences of the *reference* — so the gradient test does not trust the port.

```python
import numpy as np, torch
torch.set_num_threads(1)

def g2_reference(pos, etas, rc):                      # slow, obviously correct loops
    n = len(pos); out = np.zeros((n, len(etas)))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            r = np.linalg.norm(pos[i] - pos[j])
            if r < rc:
                fc = 0.5 * (np.cos(np.pi * r / rc) + 1)
                out[i] += np.exp(-np.array(etas) * r ** 2) * fc
    return out

def g2_torch(pos, etas, rc):                          # vectorized port
    diff = pos[:, None, :] - pos[None, :, :]
    n = pos.shape[0]
    eye = torch.eye(n, dtype=torch.bool)
    r2 = (diff ** 2).sum(-1).masked_fill(eye, 1.0)    # avoid sqrt(0) on the diagonal (NaN gradient)
    r = r2.sqrt()
    fc = torch.where(r < rc, 0.5 * (torch.cos(torch.pi * r / rc) + 1), torch.zeros_like(r))
    fc = fc.masked_fill(eye, 0.0)
    return (torch.exp(-etas[None, None, :] * r[..., None] ** 2) * fc[..., None]).sum(1)

rng = np.random.default_rng(0)
pos = rng.uniform(0, 4, (12, 3)); etas = [0.1, 0.5, 2.0]; rc = 3.0
ref = g2_reference(pos, etas, rc)
P = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
out = g2_torch(P, torch.tensor(etas, dtype=torch.float64), rc)
torch.testing.assert_close(out, torch.tensor(ref))
print("values match; max |diff| =", float((out.detach().numpy() - ref).max()))

# derivative of a scalar summary w.r.t. one coordinate: autograd vs finite differences of the reference
w = rng.standard_normal(ref.shape)
(grad,) = torch.autograd.grad((out * torch.tensor(w)).sum(), P)
h, errs = 1e-6, []
for (a, c) in [(0, 0), (3, 1), (7, 2)]:
    pp, pm = pos.copy(), pos.copy(); pp[a, c] += h; pm[a, c] -= h
    fd = ((g2_reference(pp, etas, rc) - g2_reference(pm, etas, rc)) * w).sum() / (2 * h)
    errs.append(abs(fd - grad[a, c].item()))
    print(f"d/dpos[{a},{c}]: autograd {grad[a, c].item():+.8f}  finite diff {fd:+.8f}")
print("max gradient discrepancy", max(errs))
print("NaN in gradient:", bool(torch.isnan(grad).any()))
```

**What you should see:** `values match` with a maximum difference of about $4\times10^{-16}$ (double-precision round-off), three coordinate derivatives where autograd and finite differences agree to all eight printed decimals, a maximum discrepancy of about $5\times10^{-10}$ (the finite-difference truncation and round-off error), and `NaN in gradient: False`.

Two details carry the lesson. First, the natural hand-written port `r = (diff ** 2).sum(-1).sqrt()` would produce a correct *forward* value but a NaN *gradient*, because the derivative of $\sqrt{x}$ at $x=0$ (the diagonal $i=j$) is infinite and $0\times\infty$ is NaN even when the term is later masked; filling the diagonal before the square root avoids it (Appendix B lists this among the silent bugs; `torch.linalg.vector_norm` happens to define a zero subgradient at the origin, but relying on that is fragile). Second, the gradient test compares against finite differences of the *reference*, in `float64`, with a step $h=10^{-6}$ that balances truncation error ($O(h^2)$) against round-off ($O(\epsilon/h)$).

### Worked example 3 — A 2×2 factorial ablation with interaction

Two regularizers, dropout and weight decay, might be redundant. A full factorial design with 4 seeds per cell estimates both main effects *and* their interaction: $\text{interaction}=(y_{11}-y_{10})-(y_{01}-y_{00})$, i.e. how much the effect of dropout changes when weight decay is on.

```python
import itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
X = torch.randn(300, 30, generator=torch.Generator().manual_seed(0))
w = torch.zeros(30); w[:5] = 1.0
Y = X @ w + 0.5 * torch.randn(300, generator=torch.Generator().manual_seed(1))
Xte = torch.randn(3000, 30, generator=torch.Generator().manual_seed(2)); Yte = Xte @ w

def run(seed, dropout, wd):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(30, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    for _ in range(400):
        loss = F.mse_loss(net(X).squeeze(-1), Y); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return F.mse_loss(net(Xte).squeeze(-1), Yte).item()

levels = {"dropout": [0.0, 0.3], "wd": [0.0, 1.0]}
cells = {}
for d, wd in itertools.product(levels["dropout"], levels["wd"]):
    cells[(d, wd)] = np.array([run(s, d, wd) for s in range(4)])
    print(f"dropout={d}, wd={wd}: test MSE {cells[(d, wd)].mean():.4f} ± {cells[(d, wd)].std(ddof=1):.4f}")
y00, y01 = cells[(0.0, 0.0)], cells[(0.0, 1.0)]
y10, y11 = cells[(0.3, 0.0)], cells[(0.3, 1.0)]
main_dropout = ((y10 + y11) - (y00 + y01)).mean() / 2
main_wd = ((y01 + y11) - (y00 + y10)).mean() / 2
interaction = ((y11 - y01) - (y10 - y00)).mean()
print(f"main effect of dropout {main_dropout:+.4f}, of weight decay {main_wd:+.4f}, interaction {interaction:+.4f}")
```

**What you should see:** test MSE 0.348 with neither regularizer, 0.297 with weight decay only, 0.182 with dropout only and 0.165 with both. The main effect of dropout is about −0.149, that of weight decay about −0.034, and the interaction is about +0.033.

A one-factor-at-a-time ablation (toggle dropout with weight decay off, toggle weight decay with dropout off) would report the two effects from the $00$ corner only. The factorial design reveals whether the benefit of one regularizer shrinks when the other is present (a positive interaction term here means dropout's improvement is smaller once weight decay is on: partial redundancy). Because all four cells use the same seeds 0–3, the per-seed contrasts are paired.

---

## 31.12 Exercises with full solutions

**Exercise 31.1 ★ — Tolerances.** `torch.testing.assert_close` passes when $|a-b|\le \text{atol}+\text{rtol}\,|b|$ elementwise. Show that a relative perturbation of $10^{-6}$ passes for `float32` and fails for `float64`, and print the default tolerances.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
b32 = torch.full((4,), 3.0)
a32 = b32 * (1 + 1e-6)
b64, a64 = b32.double(), b32.double() * (1 + 1e-6)
for name, a, b in [("float32", a32, b32), ("float64", a64, b64)]:
    try:
        torch.testing.assert_close(a, b); print(name, "passes")
    except AssertionError as e:
        print(name, "fails:", str(e).splitlines()[0])
# explicit tolerances override the dtype defaults
torch.testing.assert_close(a64, b64, rtol=1e-5, atol=0); print("float64 with rtol=1e-5 passes")
```

**What you should see:** `float32 passes`, then `float64 fails: Tensor-likes are not close!` (the first line of the report), then `float64 with rtol=1e-5 passes`.

The defaults are `rtol=1.3e-6, atol=1e-5` for `float32` and `rtol=1e-7, atol=1e-7` for `float64` (documented in `torch.testing`). A relative error of $10^{-6}$ on values of size 3 is an absolute error $3\times10^{-6}$, below $10^{-5}+1.3\times10^{-6}\cdot3$ in single precision but above $10^{-7}+10^{-7}\cdot3$ in double precision. Choose tolerances to match the precision of the computation being compared, and loosen them explicitly (with a comment) when comparing, e.g., a fused kernel to a naive one.

</details>

**Exercise 31.2 ★ — Count parameters by hand.** For `nn.Sequential(nn.Linear(32, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 10))`, derive the parameter count and check it in code. Then list which parameters a typical "no weight decay on biases and norms" rule would exclude.

<details markdown="1"><summary>Solution</summary>

Linear(32, 64): $32\cdot64+64=2112$. LayerNorm(64): weight and bias, $128$. GELU: 0. Linear(64, 10): $64\cdot10+10=650$. Total $2890$.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)
m = nn.Sequential(nn.Linear(32, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 10))
print("total", sum(p.numel() for p in m.parameters()))
decay, no_decay = [], []
for name, p in m.named_parameters():
    (no_decay if p.dim() < 2 else decay).append(name)
print("decay:", decay)
print("no decay:", no_decay)
print("no-decay parameter count", sum(p.numel() for n, p in m.named_parameters() if n in no_decay))
```

**What you should see:** `total 2890`, the two weight matrices in the decay group, the two biases and both LayerNorm tensors in the no-decay group, and a no-decay count of 202.

The common rule "decay only tensors with `dim() >= 2`" excludes every bias and both LayerNorm vectors: $64+64+64+10=202$ parameters. Pass the two lists as separate parameter groups to the optimizer ([Chapter 8](08-losses-optimizers.md)).

</details>

**Exercise 31.3 ★ — The initial-loss sanity check.** For a 10-class classifier, compare the initial cross-entropy with $\log 10$ for (a) default initialization, (b) a final layer whose weights are multiplied by 50. Explain why (b) is a red flag.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
x, y = torch.randn(1024, 64), torch.randint(0, 10, (1024,))
for scale in [1.0, 50.0]:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    with torch.no_grad():
        net[2].weight.mul_(scale)
    print(f"final-layer scale {scale:>4}: initial loss {F.cross_entropy(net(x), y).item():.3f}  "
          f"(log 10 = {math.log(10):.3f})")
```

**What you should see:** an initial loss of about 2.33 with the default initialization, close to $\log10=2.303$, and about 18.1 when the final layer is scaled by 50.

With default initialization the logits are small, the softmax is nearly uniform and the loss is close to $\log 10\approx2.303$. With large final weights the network starts out confidently wrong on most examples, the loss is many times larger, and the first hundreds of steps are wasted shrinking the logits ("hockey-stick" loss curve). A large initial loss is the cheapest bug detector there is: check it before every new experiment. Many codebases zero-initialize the last layer for exactly this reason.

</details>

**Exercise 31.4 ★ — Validate configs at construction.** Add a `__post_init__` to a dataclass config that raises a clear error if `lr <= 0`, `dropout` is outside $[0,1)$, or `batch_size` is not a positive integer. Show it catching two bad configs.

<details markdown="1"><summary>Solution</summary>

```python
from dataclasses import dataclass

@dataclass
class TrainCfg:
    lr: float = 1e-3
    dropout: float = 0.1
    batch_size: int = 64
    def __post_init__(self):
        errors = []
        if not self.lr > 0: errors.append(f"lr must be > 0, got {self.lr}")
        if not 0 <= self.dropout < 1: errors.append(f"dropout must be in [0, 1), got {self.dropout}")
        if not (isinstance(self.batch_size, int) and self.batch_size > 0):
            errors.append(f"batch_size must be a positive int, got {self.batch_size!r}")
        if errors:
            raise ValueError("; ".join(errors))

print(TrainCfg())
for bad in [dict(lr=0.0), dict(dropout=1.0, batch_size="64")]:
    try:
        TrainCfg(**bad)
    except ValueError as e:
        print("caught:", e)
```

**What you should see:** the default config printed, then `lr must be > 0, got 0.0`, then both errors of the second config in one message: the dropout range and `batch_size must be a positive int, got '64'`.

Collecting all errors before raising reports every problem at once instead of one per run. `not self.lr > 0` (rather than `self.lr <= 0`) also rejects `NaN`, for which every comparison is false. The string `"64"` is caught because the CLI parser of Section 31.2 should have coerced it; a validator is the safety net for code paths that bypass the parser.

</details>

**Exercise 31.5 ★★ — Do error bars cover?** By simulation, estimate how often the 95% $t$-interval and the 95% percentile-bootstrap interval of the mean contain the true mean, for $n\in\{3,5,10\}$ normal samples.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
trials, B = 2000, 1000
for n in [3, 5, 10]:
    t_hit = boot_hit = 0
    for _ in range(trials):
        x = rng.normal(0.0, 1.0, n)
        h = stats.sem(x) * stats.t.ppf(0.975, n - 1)
        t_hit += abs(x.mean()) <= h
        means = rng.choice(x, (B, n), replace=True).mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        boot_hit += lo <= 0 <= hi
    print(f"n={n:2d}: t-interval coverage {t_hit / trials:.3f}   bootstrap coverage {boot_hit / trials:.3f}")
```

**What you should see:** $t$-interval coverage of 0.953, 0.949 and 0.946 for $n=3,5,10$, against bootstrap coverage of only 0.728, 0.832 and 0.900.

The $t$-interval is exact for normal data at every $n$ (coverage ≈ 0.95). The percentile bootstrap under-covers badly at $n=3$ and still noticeably at $n=10$: resampling three numbers cannot represent the uncertainty of the population. Use $t$-intervals (or exact nonparametric tests) for the handful of seeds typical in deep learning, and keep the bootstrap for larger samples (many test examples, many tasks).

</details>

**Exercise 31.6 ★★ — Power analysis by simulation.** In a paired design, seed-to-seed differences have standard deviation $\sigma_d=0.4$ and the true improvement is $\delta=0.3$. Estimate by simulation the power of a paired $t$-test at $\alpha=0.05$ for $n\in\{3,5,10,20\}$, and compare with the normal-approximation formula.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
delta, sd, trials = 0.3, 0.4, 4000
for n in [3, 5, 10, 20]:
    hits = sum(stats.ttest_1samp(rng.normal(delta, sd, n), 0).pvalue < 0.05 for _ in range(trials))
    approx = stats.norm.cdf(delta / (sd / np.sqrt(n)) - stats.norm.ppf(0.975))
    print(f"n={n:2d}: simulated power {hits / trials:.3f}   normal approximation {approx:.3f}")
```

**What you should see:** simulated power of about 0.12, 0.26, 0.55 and 0.89 for $n=3,5,10,20$, against normal-approximation values of 0.25, 0.39, 0.66 and 0.92.

With 3 or 5 seeds a real improvement of $0.75\sigma_d$ is usually *not* detected; about 15–20 seeds are needed for 80% power. The normal approximation is optimistic for small $n$ because it ignores the uncertainty in estimating $\sigma_d$ (the $t$ distribution's heavy tails). If seeds are expensive, reduce $\sigma_d$ instead: pair the runs, evaluate on more test data, or average over checkpoints.

</details>

**Exercise 31.7 ★★ — A leakage detector.** Write `split_overlap(a, b)` that hashes rows of two tensors and returns the number of rows of `b` that also occur in `a`. Use it to catch a split made *after* a data-augmentation step that duplicated samples.

<details markdown="1"><summary>Solution</summary>

```python
import hashlib, torch
torch.set_num_threads(1)
def row_hashes(t, decimals=6):
    """One hash per row; rounding makes the test robust to tiny float noise."""
    t = torch.round(t.double() * 10 ** decimals).to(torch.int64)
    return [hashlib.sha1(r.numpy().tobytes()).hexdigest() for r in t]
def split_overlap(a, b):
    seen = set(row_hashes(a))
    return sum(h in seen for h in row_hashes(b))

torch.manual_seed(0)
base = torch.randn(500, 8)
good = base[torch.randperm(500)]
print("clean split overlap:", split_overlap(good[:400], good[400:]))
augmented = torch.cat([base, base[:200]])          # oversampling duplicated 200 rows BEFORE splitting
leaky = augmented[torch.randperm(len(augmented))]
print("leaky split overlap:", split_overlap(leaky[:560], leaky[560:]))
```

**What you should see:** `clean split overlap: 0` and `leaky split overlap: 63`: 63 test rows are exact copies of training rows.

Duplicating (oversampling, augmenting, or simply having repeated measurements of the same material) *before* the train/test split puts copies of training rows into the test set, inflating test scores. Always split first, then augment the training split. For scientific data, "the same sample" is broader than byte-identical rows: split by material, molecule scaffold, crystal prototype or time, not by row.

</details>

**Exercise 31.8 ★★ — Testing physical symmetries.** For a pair-distance energy model $E=\sum_{i<j}\phi(r_{ij})$ with a small network $\phi$, write unit tests for (a) translation and rotation invariance of $E$, (b) rotation equivariance of forces $\mathbf F=-\nabla E$, and (c) Newton's third law $\sum_i\mathbf F_i=0$.

<details markdown="1"><summary>Solution</summary>

```python
import unittest, torch, torch.nn as nn
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

class PairEnergy(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
    def forward(self, R):                                   # R: (N, 3)
        i, j = torch.triu_indices(len(R), len(R), 1)
        r = (R[i] - R[j]).norm(dim=-1, keepdim=True)
        return self.phi(r).sum()

def forces(model, R):
    R = R.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(model(R), R)
    return -g

def random_rotation():
    Q, Rr = torch.linalg.qr(torch.randn(3, 3))
    Q = Q * torch.sign(torch.diagonal(Rr))                   # make the factorization unique
    if torch.det(Q) < 0: Q[:, 0] = -Q[:, 0]                  # proper rotation, det = +1
    return Q

class TestSymmetry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0); self.m = PairEnergy(); self.R = torch.randn(6, 3)
    def test_invariance(self):
        Q, t = random_rotation(), torch.randn(3)
        torch.testing.assert_close(self.m(self.R @ Q.T + t), self.m(self.R))
    def test_force_equivariance(self):
        Q = random_rotation()
        torch.testing.assert_close(forces(self.m, self.R @ Q.T), forces(self.m, self.R) @ Q.T)
    def test_newton_third_law(self):
        torch.testing.assert_close(forces(self.m, self.R).sum(0), torch.zeros(3), atol=1e-12, rtol=0)

r = unittest.TextTestRunner(verbosity=0).run(unittest.TestLoader().loadTestsFromTestCase(TestSymmetry))
print("ran", r.testsRun, "tests; failures", len(r.failures), "errors", len(r.errors))
```

**What you should see:** `ran 3 tests; failures 0 errors 0`.

Rotating positions as row vectors means `R @ Q.T`; forces, being vectors, must rotate the same way. Invariance of $E$ under translations implies $\sum_i\mathbf F_i=0$ exactly (to round-off), so the third test also catches a model that accidentally depends on absolute positions. The QR-based rotation is a standard way to draw a random orthogonal matrix; flipping a column ensures $\det Q=+1$. These three tests belong in the test suite of every interatomic potential ([Chapter 28](28-ml-interatomic-potentials.md)).

</details>

**Exercise 31.9 ★★ — Learning-rate range test.** Implement the LR range test (Smith, 2017): train for 200 steps while increasing the learning rate exponentially from $10^{-5}$ to $10$, record a smoothed loss, and report the learning rate with the steepest descent and the one at which the loss explodes.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
X = torch.randn(2048, 20); Y = (X[:, :3].sum(1) > 0).long()
net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))
opt = torch.optim.SGD(net.parameters(), lr=1e-5, momentum=0.9)
steps, lo, hi = 200, 1e-5, 10.0
gamma = (hi / lo) ** (1 / (steps - 1))
lrs, losses, smooth, best = [], [], None, float("inf")
for t in range(steps):
    lr = lo * gamma ** t
    for g in opt.param_groups: g["lr"] = lr
    idx = torch.randint(0, 2048, (64,))
    loss = F.cross_entropy(net(X[idx]), Y[idx])
    opt.zero_grad(); loss.backward(); opt.step()
    smooth = loss.item() if smooth is None else 0.9 * smooth + 0.1 * loss.item()
    lrs.append(lr); losses.append(smooth)
    best = min(best, smooth)
    if smooth > 4 * best or math.isnan(smooth):
        print(f"loss exploded at lr = {lr:.3g} (step {t})"); break
slopes = [(losses[i + 5] - losses[i]) / (math.log(lrs[i + 5]) - math.log(lrs[i])) for i in range(len(losses) - 5)]
i = min(range(len(slopes)), key=slopes.__getitem__)
print(f"steepest descent around lr = {lrs[i]:.3g}; suggested max lr ~ {lrs[i] * 3:.3g}")
```

**What you should see:** the loss explodes at a learning rate of about 1.9 (step 175), the steepest descent is around 0.10, and the suggested maximum learning rate is about 0.3.

The loss is flat at tiny learning rates, falls fastest in a middle range, and explodes once the rate is too large for the curvature. A common heuristic picks a maximum learning rate a few times the steepest-descent point but well below the explosion (for one-cycle schedules). The test costs one short run and replaces a coarse grid over learning rates. Its result depends on batch size, momentum and model, so rerun it when any of these change.

</details>

**Exercise 31.10 ★★ — An exact-resume test.** Train for 100 steps uninterrupted. Separately, train 50 steps, save model, optimizer and RNG state to a buffer, rebuild everything from scratch, load, and train 50 more. Assert the final weights are bitwise identical.

<details markdown="1"><summary>Solution</summary>

```python
import io, torch, torch.nn as nn
torch.set_num_threads(1)
X = torch.randn(512, 10, generator=torch.Generator().manual_seed(0))
Y = X.sum(1, keepdim=True)
def build():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
    return m, torch.optim.Adam(m.parameters(), lr=1e-3)
def steps(m, opt, n):
    for _ in range(n):
        idx = torch.randint(0, 512, (32,))                 # uses the global RNG
        loss = ((m(X[idx]) - Y[idx]) ** 2).mean()          # dropout also uses the global RNG
        opt.zero_grad(); loss.backward(); opt.step()

m1, o1 = build(); steps(m1, o1, 100)

m2, o2 = build(); steps(m2, o2, 50)
buf = io.BytesIO()
torch.save({"model": m2.state_dict(), "opt": o2.state_dict(), "rng": torch.get_rng_state()}, buf)
del m2, o2
buf.seek(0); ck = torch.load(buf)
m3, o3 = build()                                            # fresh objects (and a reseeded RNG!)
m3.load_state_dict(ck["model"]); o3.load_state_dict(ck["opt"]); torch.set_rng_state(ck["rng"])
steps(m3, o3, 50)
same = all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m3.state_dict().values()))
print("bitwise identical after resume:", same)
buf.seek(0); ck = torch.load(buf)
m4, o4 = build(); m4.load_state_dict(ck["model"]); o4.load_state_dict(ck["opt"])   # forgot the RNG
steps(m4, o4, 50)
print("identical without restoring RNG:", all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m4.state_dict().values())))
```

**What you should see:** `bitwise identical after resume: True` and `identical without restoring RNG: False`.

Exact resumption needs three things: model weights, optimizer state (Adam's moment estimates and step count) and the RNG state that drives batch sampling and dropout. Forgetting the RNG state gives a run that is statistically fine but not identical, which breaks debugging by bisection ("did my change or the restart cause this?"). With a `DataLoader`, also save the sampler's generator state or the epoch/step position ([Chapter 10](10-training-loop.md)).

</details>

**Exercise 31.11 ★★★ — Interquartile mean with stratified bootstrap.** Simulate 3 algorithms × 8 tasks × 5 runs of normalized scores with task-specific difficulty and occasional outlier runs. Compute the IQM of each algorithm and a 95% stratified-bootstrap CI (resample runs *within* each task).

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
tasks, runs = 8, 5
difficulty = rng.uniform(0.3, 1.0, tasks)
def simulate(skill):
    s = difficulty[:, None] * skill + rng.normal(0, 0.08, (tasks, runs))
    s[rng.random((tasks, runs)) < 0.05] += 1.5                  # rare outlier runs
    return s
algos = {"A": simulate(0.70), "B": simulate(0.75), "C": simulate(0.60)}
def iqm(scores):
    return stats.trim_mean(scores.ravel(), 0.25)                 # mean of the middle 50%
for name, s in algos.items():
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, runs, (tasks, runs))               # resample runs within each task
        boots.append(iqm(np.take_along_axis(s, idx, 1)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{name}: IQM {iqm(s):.3f}  95% CI [{lo:.3f}, {hi:.3f}]   (plain mean {s.mean():.3f})")
```

**What you should see:** IQMs of about 0.47, 0.56 and 0.41 for A, B and C with non-overlapping 95% CIs between B and the others; the plain means (0.46, 0.57, 0.39) are pulled around by the outlier runs.

`scipy.stats.trim_mean(x, 0.25)` drops the lowest and highest 25% of all task-run scores and averages the rest, so a few outlier runs barely move the IQM while they inflate the plain mean. Stratified resampling keeps the task composition fixed and only reflects run-to-run noise, which is the uncertainty we can reduce with more runs.

</details>

**Exercise 31.12 ★★★ — Why the irreducible term matters.** Generate synthetic losses $L(N)=5N^{-0.5}+0.2$ with 3% multiplicative noise for $N=10^2\ldots10^5$. Fit (a) a pure power law by linear regression in log–log space, (b) the three-parameter law with `curve_fit`, on $N\le10^4$ only. Compare their predictions at $N=10^6$ with the truth.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
from scipy.optimize import curve_fit
rng = np.random.default_rng(0)
N = np.logspace(2, 5, 13)
truth = lambda n: 5 * n ** -0.5 + 0.2
L = truth(N) * (1 + 0.03 * rng.standard_normal(len(N)))
fit = N <= 1e4
slope, intercept = np.polyfit(np.log(N[fit]), np.log(L[fit]), 1)
pure = lambda n: np.exp(intercept) * n ** slope
(a, b, c), _ = curve_fit(lambda n, a, b, c: a * n ** -b + c, N[fit], L[fit], p0=(1, 0.3, 0.1), maxfev=20000)
full = lambda n: a * n ** -b + c
print(f"pure power law: exponent {slope:.3f};   3-parameter fit: a={a:.2f}, b={b:.3f}, c={c:.3f}")
for n in [1e5, 1e6]:
    print(f"N={n:.0e}: truth {truth(n):.4f}  pure {pure(n):.4f}  3-param {full(n):.4f}")
```

**What you should see:** the pure power-law fit has an exponent of about −0.22 (the truth is −0.5), while the three-parameter fit recovers $a\approx4.9$, $b\approx0.50$, $c\approx0.20$. At $N=10^6$ the truth is 0.205, the three-parameter fit predicts 0.207 and the pure power law 0.083 — below the irreducible floor.

Over the fitting range the pure power law looks fine but its exponent is wrong (too shallow), because it must bend to accommodate the floor $c$; extrapolated two decades it predicts a loss *below* the irreducible floor of 0.2. The three-parameter fit recovers the exponent and the floor and extrapolates correctly. With real data, also check the residuals and test against a held-out larger size.

</details>

**Exercise 31.13 ★★★ — False discovery rate.** Implement the Benjamini–Hochberg procedure (reject the $k$ smallest $p$-values where $k=\max\{i:p_{(i)}\le i\alpha/m\}$). In a simulation with 20 variants of which 5 truly help, compare Holm and BH on average discoveries and false discoveries.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
from scipy import stats
def holm(p, alpha=0.05):
    order = np.argsort(p); rej = np.zeros(len(p), bool)
    for r, i in enumerate(order):
        if p[i] <= alpha / (len(p) - r): rej[i] = True
        else: break
    return rej
def bh(p, alpha=0.05):
    m = len(p); order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    rej = np.zeros(m, bool); rej[order[:k]] = True
    return rej
rng = np.random.default_rng(0)
truth = np.array([True] * 5 + [False] * 15)
stats_ = {"Holm": [0, 0, 0.0], "BH": [0, 0, 0.0]}   # discoveries, studies with >= 1 false discovery, sum of FDP
trials = 1000
for _ in range(trials):
    diffs = rng.normal(np.where(truth, 0.8, 0.0)[:, None], 1.0, (20, 10))    # 10 paired seeds each
    p = np.array([stats.ttest_1samp(d, 0).pvalue for d in diffs])
    for name, f in [("Holm", holm), ("BH", bh)]:
        r = f(p); false = (r & ~truth).sum()
        stats_[name][0] += r.sum(); stats_[name][1] += false > 0; stats_[name][2] += false / max(r.sum(), 1)
for name, (disc, any_false, fdp) in stats_.items():
    print(f"{name}: true+false discoveries per study {disc / trials:.2f}, "
          f"P(any false discovery) {any_false / trials:.3f}, mean false discovery proportion {fdp / trials:.3f}")
```

**What you should see:** Holm makes 0.74 discoveries per study on average with a 4.3% chance of any false discovery (and a mean false discovery proportion of 0.032); BH makes 1.19 discoveries per study, with an 8.5% chance of at least one false discovery and a mean false discovery proportion of 0.040 — at the level BH guarantees ($0.05\times15/20=0.0375$ in expectation) up to Monte Carlo error. Both find only a fraction of the five real effects: with 10 paired seeds an effect of $0.8\sigma$ is hard to detect after correcting for 20 comparisons.

Holm controls the probability of *any* false discovery (family-wise error rate ≤ 5%) and is therefore conservative: it finds fewer of the five real improvements. BH controls the expected *fraction* of false discoveries among the discoveries (the false discovery rate, here bounded by $0.05\times15/20$), and finds more real effects at the cost of a somewhat higher chance that at least one discovery is false. For a paper's main claims prefer family-wise control (Holm); for screening many candidates (architectures, materials) FDR control is the natural choice.

</details>

**Exercise 31.14 ★★★ — Gradcheck catches a wrong backward.** Write a custom `torch.autograd.Function` for $f(x)=x^3$ with (a) a correct backward and (b) a buggy backward that returns $2x^2$ times the upstream gradient. Show `gradcheck` passes (a) and fails (b), and explain why `gradcheck` must run in `float64`.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.set_num_threads(1)
class Cube(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return x ** 3
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors; return 3 * x ** 2 * g
class BadCube(Cube):
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors; return 2 * x ** 2 * g
x = torch.randn(5, dtype=torch.float64, requires_grad=True)
print("correct:", torch.autograd.gradcheck(Cube.apply, (x,)))
try:
    torch.autograd.gradcheck(BadCube.apply, (x,))
except Exception as e:
    print("buggy:", type(e).__name__, "-", str(e).splitlines()[0])
x32 = torch.randn(5, requires_grad=True)
print("float32 result:", torch.autograd.gradcheck(Cube.apply, (x32,), raise_exception=False))
```

**What you should see:** `correct: True`, then `buggy: GradcheckError - Jacobian mismatch for output 0 with respect to input 0,`, then `float32 result: False` (with a warning on standard error that the inputs are not double precision).

`gradcheck` compares the analytical Jacobian from `backward` with a central finite-difference Jacobian using step `eps=1e-6`. In `float32` the round-off in $f(x\pm\epsilon)$ is about $10^{-7}|f|$, comparable to the change $\epsilon f'$ being measured, so even a correct backward fails (and PyTorch warns that the inputs are not double precision). In `float64` round-off is $\sim10^{-16}$ and the comparison is meaningful. Add a `gradcheck` test for every custom `Function` and every hand-derived gradient ([Chapter 5](05-autograd-advanced.md)).

</details>

---

## 31.13 Projects

!!! example "Project 31.1 — Reproduce a published result, properly"
    Pick a well-known claim that is cheap to test on CPU, such as "AdamW's decoupled weight decay generalizes better than Adam with L2 regularization" (Loshchilov & Hutter, 2019) on a small image or tabular task. Write the spec sheet first, implement both optimizers yourself ([Chapter 8](08-losses-optimizers.md)) and test them against `torch.optim`, give both the same tuning budget (random search over learning rate and decay, 20 trials each), then run the best configurations with 10 paired seeds. Deliver: the spec sheet with resolved ambiguities, a results table with paired CIs, and a one-page "reproduction report" stating what reproduced, what did not, and why.

!!! example "Project 31.2 — A research template you will actually reuse"
    Build a small package following Section 31.5: dataclass configs with CLI overrides and hashing, a registry for models and datasets, a Trainer with exact resume, the JSONL run logger with environment capture, a test suite (shapes, gradients, invariance, overfit, determinism, golden) that runs in under 30 seconds, and a `make_figures.py` that rebuilds every table from `runs/`. Demonstrate it on two different problems (a classifier and a regression potential) without changing the framework code.

!!! example "Project 31.3 — A scaling study for a learned interatomic potential"
    Using the descriptor model of [Chapter 28](28-ml-interatomic-potentials.md) on a synthetic Lennard-Jones or Morse dataset, measure force error as a function of (a) training-set size and (b) model width, with 3 seeds per point and learning-rate re-tuning per size. Fit three-parameter power laws, hold out the largest point for validation, and answer: for a fixed compute budget, should you buy more reference calculations or a bigger model? Discuss the irreducible error (noise in the reference data, descriptor cutoff).

!!! example "Project 31.4 — A reproducibility audit"
    Take a public PyTorch research repository (any small one you like), and audit it against the checklist of Section 31.10: can you install it, does a single command reproduce a table, are seeds and splits fixed and reported, what is the seed variance, and do the reported numbers fall within your CI? Write the audit as a constructive issue for the authors, with concrete fixes.

---

## 31.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Reliable comparison of methods under huge tuning budgets and seed variance | Budget-aware evaluation, performance profiles, IQM with stratified bootstrap, pre-registered protocols | NeurIPS Datasets & Benchmarks, TMLR, JMLR |
| Predicting large-scale behaviour from small experiments | Scaling laws with better functional forms, $\mu$P hyperparameter transfer, compute-optimal ladders | ICML, NeurIPS, ICLR |
| Bitwise reproducibility on parallel hardware | Deterministic reductions and kernels at low cost, batch-invariant inference | MLSys, SC, OSDI |
| Detecting silent bugs and data leakage automatically | Property-based and metamorphic testing for ML, leakage detection in pipelines, invariance checks generated from physics | ICSE, FSE, MLSys |
| Reproducible scientific ML (materials, chemistry) | Standard splits by chemistry/structure, reported reference-method error, shared benchmark harnesses | npj Computational Materials, Digital Discovery, Nature Scientific Data |

---

## 31.15 Summary

- Reimplement papers from a written spec sheet, bottom-up, testing every component against a reference with `torch.testing.assert_close`; match parameter count and initial loss before anything else.
- Keep configurations typed (dataclasses), complete, validated, overridable from the command line, and hashed; store the full resolved config with every run.
- The seed is a random variable: control its sources separately, measure the noise floor, never cherry-pick, and use the same seeds across methods.
- Analyse ablations with paired designs, $t$-intervals (bootstrap only for larger samples), effect sizes, power analysis, and multiple-comparison corrections (Holm for claims, BH for screening); factorial designs reveal interactions.
- Structure code as an installable package with pure models, a registry, thin scripts and a test suite that checks shapes, gradients, symmetries, causality, batch independence, overfitting, determinism and golden outputs.
- Log every run to a self-describing directory (config, environment, JSONL metrics); log gradient norms; never log graph-holding tensors.
- Search with random search and successive halving, sample scale parameters log-uniformly, and count FLOPs (`FlopCounterMode`) and fit three-parameter scaling laws to plan compute.
- Generate tables and figures by script, report $n$ and what error bars mean, and release code, splits, configs and `state_dict` checkpoints with a model card.

**Quiz:** [100 questions on this chapter](../quizzes/31-research-engineering-quiz.md)

**Further reading:**

- PyTorch docs: Reproducibility notes (`torch.use_deterministic_algorithms`, DataLoader seeding), `torch.testing.assert_close`, `torch.autograd.gradcheck`, `torch.utils.flop_counter`, serialization semantics (`weights_only`) — [pytorch.org/docs](https://pytorch.org/docs/stable/index.html).
- Bergstra & Bengio (2012), *Random search for hyper-parameter optimization*; Li et al. (2018), *Hyperband*; Li et al. (2020), *A system for massively parallel hyperparameter tuning* (ASHA).
- Henderson et al. (2018), *Deep reinforcement learning that matters*; Agarwal et al. (2021), *Deep reinforcement learning at the edge of the statistical precipice*; Bouthillier et al. (2021), *Accounting for variance in machine learning benchmarks*.
- Dror, Baumer, Shlomov & Reichart (2018), *The hitchhiker's guide to testing statistical significance in NLP*; Benjamini & Hochberg (1995), *Controlling the false discovery rate*.
- Kaplan et al. (2020), *Scaling laws for neural language models*; Hoffmann et al. (2022), *Training compute-optimal large language models*; Yang et al. (2022), *Tensor Programs V* ($\mu$P).
- Pineau et al. (2021), *Improving reproducibility in machine learning research*; Mitchell et al. (2019), *Model cards for model reporting*; Kapoor & Narayanan (2023), *Leakage and the reproducibility crisis in ML-based science*.
- Smith (2017), *Cyclical learning rates for training neural networks* (LR range test); Karpathy (2019), *A recipe for training neural networks* (blog essay).
